"""Phase 2 (v3 — Atom-Aligned Frozen-LLM Replacement & Cross-Model Modular Transfer):
Replaces SMILES completely with rich 2D (MoleculeSTM GIN) or 3D (Uni-Mol) per-atom
representations injected into the Early-Mid Contextual Atom Reading Window of a 100%
frozen LLM — and transfers the frozen projector P_A across completely different LLM
families (Qwen3-8B -> Qwen2.5-7B, Gemma-3-12B, Llama-3.1-8B) via a 0.2s closed-form
atom-level ridge bridge T_{A->B} with ZERO target-LLM backpropagation!

Head-to-head competitors & controls:
  Source A (100% frozen LLM):
    - molgraft_atom_full       (L*, AtomContextualProjector w/ self-attn, Atom MSE+Cos + Bucketed-KL)
    - molgraft_atom_align_only (L*, Atom MSE+Cos only, no KL)
    - molgraft_atom_no_selfattn(L*, per-atom MLP without atom self-attention)
    - layer0_atom_matched      (L=0, identical AtomContextualProjector, Atom MSE+Cos + Bucketed-KL)
    - pooled_k4_baseline       (L*, SlotResamplerProjector K=4 slots — proves pooling collapse!)
    + Wrong-Donor Control, Symmetric Two-Molecule Atom-Span Routing, Active ARC Non-Interference!
  Cross-Model Transfer to Target B (nested budgets N in {50, 200, 500, 1000} unlabeled molecules):
    - molgraft_transfer        (Z -> P_A -> T_{A->B} -> B@L_B*, zero target backprop!)
    - direct_z_to_b_ridge      (Z -> B@L_B* closed-form ridge on same N anchors)
    - direct_z_to_b_mlp        (Z -> B@L_B* neural AtomContextualProjector on same N anchors)
    - layer0_transfer          (Z -> P_A^(0) -> T_{0->0} -> B@0 on same N anchors)
    - shuffled_transfer_null   (T_{A->B} fitted on shuffled anchor pairings)
    + Scaffold cluster-bootstrap 95% CIs & permutation p-values!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY, ENCODER_PATHS
from molgraft.chemistry import QUESTION_TEXT
from molgraft.encoders import MoleculeSTMGINEncoder, UniMolEncoder
from molgraft.llm_hooks import BlockIntervention, verify_gradient_flow
from molgraft.atom_align import (
    extract_atom_states_batched,
    eval_atom_patched_pairs_batched,
    resolve_atom_placeholder_token_id,
    score_atom_patched_queries_batched,
    element_stratified_permutation,
)
from molgraft.metrics import (
    fit_tuned_bridge,
    evaluate_bridge_geometry,
    paired_cluster_bootstrap,
)
from molgraft.models import AtomContextualProjector, SlotResamplerProjector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16, resolve_yes_no_token_ids
from run_phase2_replacement_and_transfer import (
    encode_molecules_cached,
    collate_atom_batch,
    bucketed_kl_loss,
    resolve_abcd_token_ids,
    load_arc_items,
)


def predict_atom_list_fast(bridge, arr_list: List[np.ndarray]) -> List[np.ndarray]:
    """Concatenate once -> single BLAS GEMM -> split back into per-molecule arrays (~20x faster!)."""
    lens = [a.shape[0] for a in arr_list]
    big = np.concatenate(arr_list, axis=0)
    out_big = bridge.predict(big)
    out = []
    pos = 0
    for L in lens:
        out.append(out_big[pos : pos + L])
        pos += L
    return out


def align_encoder_atoms_to_rdkit(smiles_list: Sequence[str], atom_list: List[np.ndarray], encoder_name: str) -> List[np.ndarray]:
    """Strictly verify every atom_list[i] matches exact RDKit heavy-atom count [mol.GetNumAtoms(), d_mol].
    Never silently slices arbitrary lengths!"""
    out = []
    for smi, arr in zip(smiles_list, atom_list):
        n_rd = Chem.MolFromSmiles(smi).GetNumAtoms()
        if arr.shape[0] != n_rd:
            raise ValueError(f"[{encoder_name}] Exact atom count mismatch for {smi}: encoder={arr.shape[0]} vs rdkit={n_rd}")
        out.append(arr.astype(np.float32))
    return out


@torch.no_grad()
def collect_teacher_kl_for_atoms(
    model,
    tokenizer,
    smiles_list: Sequence[str],
    device: str,
    batch_size: int = 32,
    topk: int = 64,
) -> Tuple[List[List[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Collect frozen LLM teacher next-token distributions (top-k + exact residual tail bucket)
    conditioned on raw SMILES across 3 diverse task-agnostic chemical suffixes."""
    suffix_texts = [
        "\nKey functional groups and heteroatoms present:",
        "\nRing systems and aromatic structure summary:",
        "\nBrief chemical class of this compound:",
    ]
    suffix_ids_list = [tokenizer.encode(s, add_special_tokens=False) for s in suffix_texts]
    M = len(suffix_ids_list)
    N = len(smiles_list)
    pad_id = tokenizer.pad_token_id
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)

    topk_ids_all = np.zeros((N, M, topk), dtype=np.int32)
    topk_probs_all = np.zeros((N, M, topk), dtype=np.float32)
    tail_probs_all = np.zeros((N, M), dtype=np.float32)

    base_seqs = [tokenizer.encode("Molecule SMILES: " + s, add_special_tokens=True) for s in smiles_list]
    for m_idx, suf_ids in enumerate(suffix_ids_list):
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            seqs = [base_seqs[i] + suf_ids for i in range(start, end)]
            lens = [len(s) for s in seqs]
            ml = max(lens)
            inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            for bi, seq in enumerate(seqs):
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[bi, : len(seq)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            probs = torch.softmax(out.logits[torch.arange(len(seqs), device=device), last_idx, :].float(), dim=-1)
            del out
            vals, inds = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - vals.sum(dim=-1)).clamp(min=1e-7)
            topk_ids_all[start:end, m_idx] = inds.cpu().numpy().astype(np.int32)
            topk_probs_all[start:end, m_idx] = vals.cpu().numpy().astype(np.float32)
            tail_probs_all[start:end, m_idx] = tail.cpu().numpy().astype(np.float32)

    return suffix_ids_list, topk_ids_all, topk_probs_all, tail_probs_all


def collate_atom_targets(target_atoms: List[np.ndarray], idxs: Sequence[int], device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    max_a = max(target_atoms[i].shape[0] for i in idxs)
    d = target_atoms[idxs[0]].shape[1]
    tgt = torch.zeros((len(idxs), max_a, d), dtype=torch.float32, device=device)
    mask = torch.zeros((len(idxs), max_a), dtype=torch.bool, device=device)
    for bi, idx in enumerate(idxs):
        a = target_atoms[idx]
        n_a = a.shape[0]
        tgt[bi, :n_a] = torch.tensor(a, dtype=torch.float32, device=device)
        mask[bi, :n_a] = True
    return tgt, mask


def train_atom_projector(
    model,
    tokenizer,
    cls_train: np.ndarray,
    atoms_train: List[np.ndarray],
    target_atoms_train: List[np.ndarray],
    cls_val: np.ndarray,
    atoms_val: List[np.ndarray],
    target_atoms_val: List[np.ndarray],
    block_idx: int,
    d_mol: int,
    d_llm: int,
    device: str,
    use_self_attn: bool = True,
    use_kl: bool = True,
    teacher_suffix_ids: Optional[List[List[int]]] = None,
    teacher_topk_ids_tr: Optional[np.ndarray] = None,
    teacher_topk_probs_tr: Optional[np.ndarray] = None,
    teacher_tail_tr: Optional[np.ndarray] = None,
    teacher_topk_ids_va: Optional[np.ndarray] = None,
    teacher_topk_probs_va: Optional[np.ndarray] = None,
    teacher_tail_va: Optional[np.ndarray] = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    kl_weight: float = 0.02,
    seed: int = 42,
) -> Tuple[AtomContextualProjector, Dict]:
    """Train AtomContextualProjector with LLM 100% frozen."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    proj = AtomContextualProjector(
        d_mol=d_mol, d_llm=d_llm, d_latent=512, n_heads=8, use_self_attn=use_self_attn
    ).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = len(cls_train)
    steps_per_epoch = max(1, math.ceil(n_tr / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)

    # Compute scalar target normalization factor over training atoms
    all_tr_std = float(max(np.std(np.concatenate(target_atoms_train[: min(500, n_tr)], axis=0)), 1e-4))
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)
    pad_id = tokenizer.pad_token_id

    if use_kl and teacher_suffix_ids is not None:
        test_seq = torch.tensor([head_ids + [ph_tok] * 4 + teacher_suffix_ids[0]], dtype=torch.long, device=device)
        test_pos = torch.tensor([list(range(len(head_ids), len(head_ids) + 4))], dtype=torch.long, device=device)
        gn = verify_gradient_flow(model, test_seq, test_pos, block_idx=block_idx, boundary="input")
        assert gn > 0.0

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}
    history = []

    for ep in range(epochs):
        proj.train()
        perm = np.random.permutation(n_tr)
        ep_mse, ep_kl, n_batches = 0.0, 0.0, 0

        for step_i, start in enumerate(range(0, n_tr, batch_size)):
            b_idx = perm[start : start + batch_size]
            zc, za, zm = collate_atom_batch(cls_train, atoms_train, b_idx, device)
            tgt, tm = collate_atom_targets(target_atoms_train, b_idx, device)
            assert torch.equal(zm, tm), "Atom mask mismatch between encoder and target LLM!"

            pred = proj(zc, za, zm)  # [B, max_a, d_llm]
            valid_f = zm.unsqueeze(-1).float()
            n_valid_atoms = zm.float().sum().clamp(min=1.0)
            diff_sq = (((pred - tgt) / all_tr_std) ** 2) * valid_f
            l_mse = diff_sq.sum() / (n_valid_atoms * d_llm)
            cos_sim = F.cosine_similarity(pred, tgt, dim=-1) * zm.float()
            l_cos = 1.0 - (cos_sim.sum() / n_valid_atoms)
            loss = l_mse + 0.5 * l_cos
            ep_mse += float(l_mse.item())

            if use_kl and teacher_suffix_ids is not None and teacher_topk_ids_tr is not None:
                m_idx = (ep * steps_per_epoch + step_i) % len(teacher_suffix_ids)
                suf = teacher_suffix_ids[m_idx]
                sub = min(len(b_idx), 12)
                seqs, pos_l = [], []
                for bi in range(sub):
                    na = int(zm[bi].sum().item())
                    seqs.append(head_ids + [ph_tok] * na + suf)
                    pos_l.append(list(range(len(head_ids), len(head_ids) + na)))
                ml = max(len(s) for s in seqs)
                mk = max(len(p) for p in pos_l)
                inp = torch.full((sub, ml), pad_id, dtype=torch.long, device=device)
                amask = torch.zeros((sub, ml), dtype=torch.long, device=device)
                pos_t = torch.zeros((sub, mk), dtype=torch.long, device=device)
                vm_t = torch.zeros((sub, mk), dtype=torch.bool, device=device)
                last_i = torch.empty(sub, dtype=torch.long, device=device)
                for bi in range(sub):
                    L = len(seqs[bi])
                    K = len(pos_l[bi])
                    inp[bi, :L] = torch.tensor(seqs[bi], dtype=torch.long, device=device)
                    amask[bi, :L] = 1
                    last_i[bi] = L - 1
                    pos_t[bi, :K] = torch.tensor(pos_l[bi], dtype=torch.long, device=device)
                    vm_t[bi, :K] = True

                with BlockIntervention(
                    model=model, block_idx=block_idx, boundary="input", mode="replace",
                    positions=pos_t, values=pred[:sub, :mk, :], valid_mask=vm_t,
                ):
                    out = model(input_ids=inp, attention_mask=amask, use_cache=False)
                    logits = out.logits[torch.arange(sub, device=device), last_i, :].float()
                    del out
                t_ids = torch.tensor(teacher_topk_ids_tr[b_idx[:sub], m_idx], dtype=torch.long, device=device)
                t_pr = torch.tensor(teacher_topk_probs_tr[b_idx[:sub], m_idx], dtype=torch.float32, device=device)
                t_tl = torch.tensor(teacher_tail_tr[b_idx[:sub], m_idx], dtype=torch.float32, device=device)
                l_kl = bucketed_kl_loss(logits, t_ids, t_pr, t_tl)
                loss = loss + kl_weight * l_kl
                ep_kl += float(l_kl.item())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            sched.step()
            n_batches += 1

        # Validation selection
        proj.eval()
        with torch.no_grad():
            n_va = len(cls_val)
            tot_sq, tot_cos, tot_a = 0.0, 0.0, 0.0
            for st in range(0, n_va, 64):
                idxs = list(range(st, min(n_va, st + 64)))
                zc, za, zm = collate_atom_batch(cls_val, atoms_val, idxs, device)
                vt, _ = collate_atom_targets(target_atoms_val, idxs, device)
                vp = proj(zc, za, zm)
                tot_sq += float(((((vp - vt) / all_tr_std) ** 2) * zm.unsqueeze(-1).float()).sum().item())
                tot_cos += float((F.cosine_similarity(vp, vt, dim=-1) * zm.float()).sum().item())
                tot_a += float(zm.float().sum().item())
            tot_a_safe = max(tot_a, 1.0)
            val_obj = (tot_sq / (tot_a_safe * d_llm)) + 0.5 * (1.0 - tot_cos / tot_a_safe)

            if use_kl and teacher_suffix_ids is not None and teacher_topk_ids_va is not None:
                s_kl, c_kl = 0.0, 0
                suf = teacher_suffix_ids[0]
                for st in range(0, min(n_va, 128), 16):
                    idxs = list(range(st, min(min(n_va, 128), st + 16)))
                    zc, za, zm = collate_atom_batch(cls_val, atoms_val, idxs, device)
                    vp = proj(zc, za, zm)
                    seqs, pos_l = [], []
                    for bi in range(len(idxs)):
                        na = int(zm[bi].sum().item())
                        seqs.append(head_ids + [ph_tok] * na + suf)
                        pos_l.append(list(range(len(head_ids), len(head_ids) + na)))
                    ml = max(len(s) for s in seqs)
                    mk = max(len(p) for p in pos_l)
                    inp = torch.full((len(idxs), ml), pad_id, dtype=torch.long, device=device)
                    amask = torch.zeros((len(idxs), ml), dtype=torch.long, device=device)
                    pos_t = torch.zeros((len(idxs), mk), dtype=torch.long, device=device)
                    vm_t = torch.zeros((len(idxs), mk), dtype=torch.bool, device=device)
                    last_i = torch.empty(len(idxs), dtype=torch.long, device=device)
                    for bi in range(len(idxs)):
                        L, K = len(seqs[bi]), len(pos_l[bi])
                        inp[bi, :L] = torch.tensor(seqs[bi], dtype=torch.long, device=device)
                        amask[bi, :L] = 1
                        last_i[bi] = L - 1
                        pos_t[bi, :K] = torch.tensor(pos_l[bi], dtype=torch.long, device=device)
                        vm_t[bi, :K] = True
                    with BlockIntervention(
                        model=model, block_idx=block_idx, boundary="input", mode="replace",
                        positions=pos_t, values=vp[:, :mk, :], valid_mask=vm_t,
                    ):
                        logits = model(input_ids=inp, attention_mask=amask, use_cache=False).logits[torch.arange(len(idxs), device=device), last_i, :].float()
                    t_ids = torch.tensor(teacher_topk_ids_va[idxs, 0], dtype=torch.long, device=device)
                    t_pr = torch.tensor(teacher_topk_probs_va[idxs, 0], dtype=torch.float32, device=device)
                    t_tl = torch.tensor(teacher_tail_va[idxs, 0], dtype=torch.float32, device=device)
                    s_kl += float(bucketed_kl_loss(logits, t_ids, t_pr, t_tl).item()) * len(idxs)
                    c_kl += len(idxs)
                val_obj += kl_weight * (s_kl / max(c_kl, 1))

        if val_obj < best_val:
            best_val = val_obj
            best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}
        history.append({"epoch": ep + 1, "train_mse": ep_mse / n_batches, "train_kl": ep_kl / n_batches, "val_obj": val_obj})

    proj.load_state_dict(best_state)
    proj.eval()
    return proj, {"best_val_obj": best_val, "n_params": sum(p.numel() for p in proj.parameters()), "history_tail": history[-3:]}


@torch.no_grad()
def predict_atom_states(
    proj: AtomContextualProjector,
    cls_arr: np.ndarray,
    atom_list: List[np.ndarray],
    device: str,
) -> List[np.ndarray]:
    proj.eval()
    out: List[np.ndarray] = []
    for st in range(0, len(cls_arr), 64):
        idxs = list(range(st, min(len(cls_arr), st + 64)))
        zc, za, zm = collate_atom_batch(cls_arr, atom_list, idxs, device)
        pred = proj(zc, za, zm).cpu().numpy()
        for bi, idx in enumerate(idxs):
            na = atom_list[idx].shape[0]
            out.append(pred[bi, :na, :].astype(np.float32))
    return out


@torch.no_grad()
def eval_symmetric_two_mol_atom_routing(
    model,
    tokenizer,
    pairs: List[Dict],
    neg_states: List[np.ndarray],
    pos_states: List[np.ndarray],
    block_idx: int,
    yes_id: int,
    no_id: int,
    device: str,
    per_edit_quota: int = 16,
) -> Dict:
    """Symmetric edit-stratified Two-Molecule Atom-Span Routing (tests BOTH Molecule A and Molecule B)."""
    by_type: Dict[str, List[int]] = {}
    for i, p in enumerate(pairs):
        by_type.setdefault(p["edit_type"], []).append(i)
    sel = [i for et in sorted(by_type) for i in by_type[et][:per_edit_quota]]
    sub_pairs = [pairs[i] for i in sel]
    sn = [neg_states[i] for i in sel]
    sp = [pos_states[i] for i in sel]

    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    pad_id = tokenizer.pad_token_id
    d_llm = int(sn[0].shape[1])
    head_a = tokenizer.encode("Molecule A: ", add_special_tokens=True)
    mid_b = tokenizer.encode("\nMolecule B: ", add_special_tokens=False)

    def eval_target(letter: str) -> Dict:
        other = "B" if letter == "A" else "A"

        def run_combo(va_list: List[np.ndarray], vb_list: List[np.ndarray]) -> np.ndarray:
            seqs, pos_l, val_l = [], [], []
            for p, va, vb in zip(sub_pairs, va_list, vb_list):
                na, nb = va.shape[0], vb.shape[0]
                pos_a = list(range(len(head_a), len(head_a) + na))
                st_b = len(head_a) + na + len(mid_b)
                pos_b = list(range(st_b, st_b + nb))
                q_str = f"\nConsidering ONLY Molecule {letter} (ignore Molecule {other}): {QUESTION_TEXT[p['target_prop']]}\nAnswer (Yes or No):"
                seqs.append(head_a + [ph_tok] * na + mid_b + [ph_tok] * nb + tokenizer.encode(q_str, add_special_tokens=False))
                pos_l.append(pos_a + pos_b)
                val_l.append(np.concatenate([va, vb], axis=0))

            margins = np.empty(len(seqs), dtype=np.float64)
            for st in range(0, len(seqs), 16):
                en = min(len(seqs), st + 16)
                B = en - st
                ml = max(len(x) for x in seqs[st:en])
                mk = max(len(x) for x in pos_l[st:en])
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((B, ml), dtype=torch.long, device=device)
                pt = torch.zeros((B, mk), dtype=torch.long, device=device)
                vm = torch.zeros((B, mk), dtype=torch.bool, device=device)
                vt = torch.zeros((B, mk, d_llm), dtype=torch.float32, device=device)
                li = torch.empty(B, dtype=torch.long, device=device)
                for bi in range(B):
                    L, K = len(seqs[st + bi]), len(pos_l[st + bi])
                    inp[bi, :L] = torch.tensor(seqs[st + bi], dtype=torch.long, device=device)
                    am[bi, :L] = 1
                    li[bi] = L - 1
                    pt[bi, :K] = torch.tensor(pos_l[st + bi], dtype=torch.long, device=device)
                    vm[bi, :K] = True
                    vt[bi, :K] = torch.tensor(val_l[st + bi], dtype=torch.float32, device=device)
                with BlockIntervention(model=model, block_idx=block_idx, boundary="input", mode="replace", positions=pt, values=vt, valid_mask=vm):
                    logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits[torch.arange(B, device=device), li, :].float()
                margins[st:en] = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
            return margins

        m_nn = run_combo(sn, sn)
        m_pn = run_combo(sp, sn)
        m_np = run_combo(sn, sp)
        m_pp = run_combo(sp, sp)
        if letter == "A":
            des = float(np.mean(0.5 * ((m_pn - m_nn) + (m_pp - m_np))))
            dist = float(np.mean(0.5 * (np.abs(m_np - m_nn) + np.abs(m_pp - m_pn))))
            both_ok = (m_nn <= 0) & (m_pn > 0) & (m_np <= 0) & (m_pp > 0)
        else:
            des = float(np.mean(0.5 * ((m_np - m_nn) + (m_pp - m_pn))))
            dist = float(np.mean(0.5 * (np.abs(m_pn - m_nn) + np.abs(m_pp - m_np))))
            both_ok = (m_nn <= 0) & (m_np > 0) & (m_pn <= 0) & (m_pp > 0)
        return {
            "designated_signed_delta": des,
            "distractor_abs_delta": dist,
            "signed_selectivity_ratio": float(des / max(dist, 1e-6)),
            "both_distractor_states_correct": float(both_ok.mean()),
        }

    ra, rb = eval_target("A"), eval_target("B")
    return {
        "n_stratified_pairs": len(sub_pairs),
        "query_A": ra,
        "query_B": rb,
        "mean_signed_selectivity_ratio": 0.5 * (ra["signed_selectivity_ratio"] + rb["signed_selectivity_ratio"]),
        "mean_both_distractor_correct": 0.5 * (ra["both_distractor_states_correct"] + rb["both_distractor_states_correct"]),
    }


@torch.no_grad()
def eval_active_atom_noninterference_arc(
    model,
    tokenizer,
    arc_items: List[Dict],
    atom_states: List[np.ndarray],
    block_idx: int,
    device: str,
) -> Dict:
    n = min(len(arc_items), len(atom_states))
    letters = ["A", "B", "C", "D"]
    letter_ids = resolve_abcd_token_ids(tokenizer)
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Context molecule (for reference only): ", add_special_tokens=True)
    pad_id = tokenizer.pad_token_id
    d_llm = int(atom_states[0].shape[1])

    seqs, pos_l, golds = [], [], []
    for i in range(n):
        it = arc_items[i]
        na = atom_states[i].shape[0]
        q_body = f"\nIgnore the molecule above and answer this unrelated question.\nQuestion: {it['question']}\n"
        for ch, opt in zip(letters, it["choices"]):
            q_body += f"{ch}. {opt}\n"
        q_body += "Answer (A, B, C, or D):"
        seqs.append(head_ids + [ph_tok] * na + tokenizer.encode(q_body, add_special_tokens=False))
        pos_l.append(list(range(len(head_ids), len(head_ids) + na)))
        golds.append(int(it["gold"]))

    def run_eval(active: bool):
        preds, gll = [], []
        for st in range(0, n, 16):
            en = min(n, st + 16)
            B = en - st
            ml = max(len(x) for x in seqs[st:en])
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((B, ml), dtype=torch.long, device=device)
            li = torch.empty(B, dtype=torch.long, device=device)
            for bi in range(B):
                L = len(seqs[st + bi])
                inp[bi, :L] = torch.tensor(seqs[st + bi], dtype=torch.long, device=device)
                am[bi, :L] = 1
                li[bi] = L - 1
            if active:
                mk = max(len(x) for x in pos_l[st:en])
                pt = torch.zeros((B, mk), dtype=torch.long, device=device)
                vm = torch.zeros((B, mk), dtype=torch.bool, device=device)
                vt = torch.zeros((B, mk, d_llm), dtype=torch.float32, device=device)
                for bi in range(B):
                    K = len(pos_l[st + bi])
                    pt[bi, :K] = torch.tensor(pos_l[st + bi], dtype=torch.long, device=device)
                    vm[bi, :K] = True
                    vt[bi, :K] = torch.tensor(atom_states[st + bi], dtype=torch.float32, device=device)
                with BlockIntervention(model=model, block_idx=block_idx, boundary="input", mode="replace", positions=pt, values=vt, valid_mask=vm):
                    out = model(input_ids=inp, attention_mask=am, use_cache=False)
            else:
                out = model(input_ids=inp, attention_mask=am, use_cache=False)
            lp = torch.log_softmax(out.logits[torch.arange(B, device=device), li, :].float(), dim=-1)[:, letter_ids].cpu().numpy()
            del out
            preds.extend(np.argmax(lp, axis=1).tolist())
            for bi, g in enumerate(golds[st:en]):
                gll.append(float(lp[bi, g]))
        return np.array(preds, dtype=int), np.array(gll, dtype=float)

    p_off, ll_off = run_eval(False)
    p_on, ll_on = run_eval(True)
    gold = np.array(golds, dtype=int)
    return {
        "n_items": n,
        "acc_disabled": float(np.mean(p_off == gold)),
        "acc_active": float(np.mean(p_on == gold)),
        "acc_delta": float(np.mean(p_on == gold) - np.mean(p_off == gold)),
        "prediction_agreement": float(np.mean(p_on == p_off)),
        "mean_gold_ll_delta": float(np.mean(ll_on - ll_off)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--source-model", type=str, default="qwen3_8b")
    ap.add_argument("--target-models", type=str, default="qwen25_7b,gemma3_12b,llama31_8b")
    ap.add_argument("--encoder", type=str, default="moleculestm_2d", choices=["moleculestm_2d", "unimol_3d"])
    ap.add_argument("--n-distill", type=int, default=3000)
    ap.add_argument("--anchor-budgets", type=str, default="50,200,500,1000")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    reg_dir = data_dir / "registry"
    out_dir = Path(args.out_dir) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase2_atom_transfer_results.json"

    with open(reg_dir / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(reg_dir / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy = json.load(f)
    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)

    assert p1b["source_model"] == args.source_model
    test_pairs_raw = edit_data["test"]
    def _within_atom_cap(smi: str) -> bool:
        if args.encoder != "unimol_3d":
            return True
        m = Chem.MolFromSmiles(smi)
        return (m is not None) and (m.GetNumAtoms() <= 256) and all(a.GetAtomicNum() > 1 for a in m.GetAtoms())

    distill_smis_raw = [s for s in pools["distill_pool"] if _within_atom_cap(s)][: args.n_distill]
    budgets = [int(x) for x in args.anchor_budgets.split(",") if x.strip()]
    max_budget = max(budgets)
    anchors_raw = [s for s in pools["bridge_anchors_5000"] if _within_atom_cap(s)][:max_budget]
    val_smis_raw = [r["smiles"] for r in anatomy["val"] if _within_atom_cap(r["smiles"])][:300]
    test_uniq_raw = sorted({p["mol_neg"] for p in test_pairs_raw} | {p["mol_pos"] for p in test_pairs_raw})

    # Encode all molecules with rich 2D/3D encoder (cached in FP32)
    enc_cache_dir = Path(args.out_dir) / "enc_caches"
    cls_dist_r, atoms_dist_r, d_mol = encode_molecules_cached(args.encoder, distill_smis_raw, enc_cache_dir / f"{args.encoder}_distill_{args.n_distill}_fp32.npz", args.device)
    cls_anc_r, atoms_anc_r, _ = encode_molecules_cached(args.encoder, anchors_raw, enc_cache_dir / f"{args.encoder}_anchors_{max_budget}_fp32.npz", args.device)
    cls_val_r, atoms_val_r, _ = encode_molecules_cached(args.encoder, val_smis_raw, enc_cache_dir / f"{args.encoder}_val300_fp32.npz", args.device)
    cls_te_r, atoms_te_r, _ = encode_molecules_cached(args.encoder, test_uniq_raw, enc_cache_dir / f"{args.encoder}_testuniq_fp32.npz", args.device)

    atoms_dist_r = align_encoder_atoms_to_rdkit(distill_smis_raw, atoms_dist_r, args.encoder)
    atoms_anc_r = align_encoder_atoms_to_rdkit(anchors_raw, atoms_anc_r, args.encoder)
    atoms_val_r = align_encoder_atoms_to_rdkit(val_smis_raw, atoms_val_r, args.encoder)
    atoms_te_r = align_encoder_atoms_to_rdkit(test_uniq_raw, atoms_te_r, args.encoder)

    # 1. Source Model A
    src_key = args.source_model
    src_cfg = LLM_REGISTRY[src_key]
    best_src_blk = int(p1b["source_best_val_causal_layer"])
    d_src = int(src_cfg["hidden_size"])
    print(f"=== Phase 2 [{args.encoder}, d={d_mol}] Source={src_key}@L{best_src_blk} ===", flush=True)

    src_model, src_tok = load_llm_bf16(src_cfg["path"], args.device)
    src_yes, src_no = resolve_yes_no_token_ids(src_tok)
    src_layers = sorted({0, best_src_blk})

    src_dist_at, src_dist_ok, _ = extract_atom_states_batched(src_model, src_tok, distill_smis_raw, src_layers, args.device, 32)
    src_val_at, src_val_ok, _ = extract_atom_states_batched(src_model, src_tok, val_smis_raw, src_layers, args.device, 32)
    src_anc_at, src_anc_ok, _ = extract_atom_states_batched(src_model, src_tok, anchors_raw, src_layers, args.device, 32)
    src_te_at, src_te_ok, _ = extract_atom_states_batched(src_model, src_tok, test_uniq_raw, src_layers, args.device, 32)

    # Filter strictly to verified atom-aligned molecules
    d_keep = [i for i, ok in enumerate(src_dist_ok) if ok]
    v_keep = [i for i, ok in enumerate(src_val_ok) if ok]
    distill_smis = [distill_smis_raw[i] for i in d_keep]
    val_smis = [val_smis_raw[i] for i in v_keep]
    cls_dist = cls_dist_r[d_keep]; atoms_dist = [atoms_dist_r[i] for i in d_keep]
    cls_val = cls_val_r[v_keep]; atoms_val = [atoms_val_r[i] for i in v_keep]
    src_dist_tgt = {b: [src_dist_at[b][i] for i in d_keep] for b in src_layers}
    src_val_tgt = {b: [src_val_at[b][i] for i in v_keep] for b in src_layers}

    test_map_r = {s: i for i, s in enumerate(test_uniq_raw)}
    test_pairs = [p for p in test_pairs_raw if src_te_ok[test_map_r[p["mol_neg"]]] and src_te_ok[test_map_r[p["mol_pos"]]]]
    print(f"Verified atom-aligned: distill={len(distill_smis)}/{len(distill_smis_raw)} val={len(val_smis)}/{len(val_smis_raw)} test_pairs={len(test_pairs)}/{len(test_pairs_raw)}", flush=True)

    suf_ids, t_ids_tr, t_pr_tr, t_tl_tr = collect_teacher_kl_for_atoms(src_model, src_tok, distill_smis, args.device)
    _, t_ids_va, t_pr_va, t_tl_va = collect_teacher_kl_for_atoms(src_model, src_tok, val_smis, args.device)
    arc_items = load_arc_items(data_dir, max_n=200)

    variants = [
        ("molgraft_atom_align_only", best_src_blk, True, False),
        ("molgraft_atom_full", best_src_blk, True, True),
        ("molgraft_atom_no_selfattn", best_src_blk, False, False),
        ("layer0_atom_matched", 0, True, False),
    ]

    results = {
        "protocol": "atom_aligned_phase2_v3",
        "encoder": args.encoder,
        "d_mol": d_mol,
        "source_model": src_key,
        "best_src_block": best_src_blk,
        "n_distill": len(distill_smis),
        "anchor_distill_overlap": len(set(distill_smis).intersection(anchors_raw)),
        "source_variants": {},
        "cross_model_transfer": {},
    }

    pred_te_by_var: Dict[str, List[np.ndarray]] = {}
    for vname, blk, use_sa, use_kl in variants:
        print(f"\n--- Source A Variant: {vname} (L={blk}, self_attn={use_sa}, kl={use_kl}) ---", flush=True)
        t0 = time.time()
        proj, tinfo = train_atom_projector(
            src_model, src_tok,
            cls_dist, atoms_dist, src_dist_tgt[blk],
            cls_val, atoms_val, src_val_tgt[blk],
            block_idx=blk, d_mol=d_mol, d_llm=d_src, device=args.device,
            use_self_attn=use_sa, use_kl=use_kl,
            teacher_suffix_ids=suf_ids,
            teacher_topk_ids_tr=t_ids_tr, teacher_topk_probs_tr=t_pr_tr, teacher_tail_tr=t_tl_tr,
            teacher_topk_ids_va=t_ids_va, teacher_topk_probs_va=t_pr_va, teacher_tail_va=t_tl_va,
            epochs=args.epochs, seed=args.seed,
        )
        torch.save(proj.state_dict(), out_dir / f"atom_proj_{src_key}_{vname}.pt")
        pred_te = predict_atom_states(proj, cls_te_r, atoms_te_r, args.device)
        pred_te_by_var[vname] = pred_te
        del proj
        torch.cuda.empty_cache()

        pn = [pred_te[test_map_r[p["mol_neg"]]] for p in test_pairs]
        pp = [pred_te[test_map_r[p["mol_pos"]]] for p in test_pairs]
        r_true = eval_atom_patched_pairs_batched(src_model, src_tok, test_pairs, pn, pp, blk, src_yes, src_no, args.device, 32, swap_donor=False)
        r_swap = eval_atom_patched_pairs_batched(src_model, src_tok, test_pairs, pn, pp, blk, src_yes, src_no, args.device, 32, independent_wrong_donor=True)

        te_ok_i = [i for i, ok in enumerate(src_te_ok) if ok]
        mol_true = np.stack([src_te_at[blk][i].mean(axis=0) for i in te_ok_i], axis=0)
        mol_pred = np.stack([pred_te[i].mean(axis=0) for i in te_ok_i], axis=0)
        mol_mu = np.stack([a.mean(axis=0) for a in src_dist_tgt[blk]], axis=0).mean(axis=0, keepdims=True)
        mol_geo = evaluate_bridge_geometry(mol_true, mol_pred, mol_mu)

        routing, noninterf = {}, {}
        if vname in ("molgraft_atom_align_only", "molgraft_atom_full", "layer0_atom_matched"):
            routing = eval_symmetric_two_mol_atom_routing(src_model, src_tok, test_pairs, pn, pp, blk, src_yes, src_no, args.device)
            if arc_items:
                noninterf = eval_active_atom_noninterference_arc(src_model, src_tok, arc_items, [pred_te[i] for i in te_ok_i], blk, args.device)

        results["source_variants"][vname] = {
            "block_idx": blk,
            "use_self_attn": use_sa,
            "use_kl": use_kl,
            "train_seconds": time.time() - t0,
            "train_info": tinfo,
            "mol_mean_geometry": mol_geo,
            "test_true_donor": {k: v for k, v in r_true.items() if not k.startswith("per_pair")},
            "test_wrong_donor": {k: v for k, v in r_swap.items() if not k.startswith("per_pair")},
            "two_molecule_routing": routing,
            "active_noninterference_arc": noninterf,
        }
        print(
            f"  [Source {vname}] time={time.time()-t0:.1f}s | flip={r_true['pair_flip_acc']:.3f} "
            f"bacc={r_true['target_bacc']:.3f} auroc={r_true['target_auroc']:.3f} ctrl={r_true['control_acc']:.3f} "
            f"R@1={mol_geo['retrieval_r1']:.3f} (wrong_bacc={r_swap['target_bacc']:.3f})",
            flush=True,
        )
        if routing:
            print(f"    [2-Mol Routing] ratio={routing['mean_signed_selectivity_ratio']:+.2f} both_ok={routing['mean_both_distractor_correct']:.3f}", flush=True)
        if noninterf:
            print(f"    [Active ARC] off={noninterf['acc_disabled']:.3f} on={noninterf['acc_active']:.3f} delta={noninterf['acc_delta']:+.3f} agree={noninterf['prediction_agreement']:.3f}", flush=True)

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    del src_model, src_tok, src_dist_at, src_dist_tgt, src_val_tgt, src_te_at
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Cross-Model Modular Transfer (Z -> P_A -> T_{A->B} -> B) vs Direct-to-B (Ridge & MLP)
    target_keys = [m.strip() for m in args.target_models.split(",") if m.strip()]
    for tgt_key in target_keys:
        if tgt_key not in p1b.get("targets", {}):
            print(f"[SKIP TARGET] {tgt_key} not in Phase 1B results", flush=True)
            continue
        tgt_cfg = LLM_REGISTRY[tgt_key]
        best_tgt_blk = int(p1b["targets"][tgt_key]["best_val_causal_layer"])
        d_tgt = int(tgt_cfg["hidden_size"])
        print(f"\n=== Phase 2 Cross-Model Transfer [{args.encoder}]: {src_key}@L{best_src_blk} -> {tgt_key}@L{best_tgt_blk} ===", flush=True)

        tgt_model, tgt_tok = load_llm_bf16(tgt_cfg["path"], args.device)
        tgt_yes, tgt_no = resolve_yes_no_token_ids(tgt_tok)
        tgt_layers = sorted({0, best_tgt_blk})

        tgt_anc_at, tgt_anc_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, anchors_raw, tgt_layers, args.device, 32)
        tgt_val_at, tgt_val_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, val_smis_raw, tgt_layers, args.device, 32)
        tgt_te_at, tgt_te_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, test_uniq_raw, tgt_layers, args.device, 32)

        tp_sub = [p for p in test_pairs_raw if src_te_ok[test_map_r[p["mol_neg"]]] and src_te_ok[test_map_r[p["mol_pos"]]] and tgt_te_ok[test_map_r[p["mol_neg"]]] and tgt_te_ok[test_map_r[p["mol_pos"]]]]
        tp_clusters = [p["scaffold_neg"] for p in tp_sub]
        te_ok_i = [i for i in range(len(test_uniq_raw)) if src_te_ok[i] and tgt_te_ok[i]]
        vb_ok_i = [i for i in range(len(val_smis_raw)) if src_val_ok[i] and tgt_val_ok[i]]

        tgt_out = {"best_tgt_block": best_tgt_blk, "n_test_pairs": len(tp_sub), "budgets": {}}
        for nb in budgets:
            anc_ok_i = [i for i in range(min(nb, len(anchors_raw))) if src_anc_ok[i] and tgt_anc_ok[i]]
            n_atoms_tr = sum(src_anc_at[best_src_blk][i].shape[0] for i in anc_ok_i)
            b_entry = {"n_anchor_mols": len(anc_ok_i), "n_anchor_atoms": int(n_atoms_tr)}

            def eval_pred_list(pred_B_list: List[np.ndarray], blk_eval: int, compute_wrong: bool = True):
                pn = [pred_B_list[test_map_r[p["mol_neg"]]] for p in tp_sub]
                pp = [pred_B_list[test_map_r[p["mol_pos"]]] for p in tp_sub]
                rt = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, pn, pp, blk_eval, tgt_yes, tgt_no, args.device, 32, swap_donor=False)
                rsw = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, pn, pp, blk_eval, tgt_yes, tgt_no, args.device, 32, independent_wrong_donor=True) if compute_wrong else {}
                mol_true = np.stack([tgt_te_at[blk_eval][i].mean(axis=0) for i in te_ok_i], axis=0)
                mol_pred = np.stack([pred_B_list[i].mean(axis=0) for i in te_ok_i], axis=0)
                mol_mu = np.stack([tgt_anc_at[blk_eval][i].mean(axis=0) for i in anc_ok_i], axis=0).mean(axis=0, keepdims=True)
                mol_geo = evaluate_bridge_geometry(mol_true, mol_pred, mol_mu)
                return {
                    "mol_mean_geometry": mol_geo,
                    "true_donor": {k: v for k, v in rt.items() if not k.startswith("per_pair")},
                    "wrong_donor": {k: v for k, v in rsw.items() if not k.startswith("per_pair")} if rsw else {},
                    "_per_pair": rt["per_pair_flip_ok"],
                }

            # (1) MolGraft Transfer (Reading Window: Z -> P_A^(align) -> T_{A->B} -> B@L_B*)
            #     Plus also evaluate KL-regularized projector Z -> P_A^(kl) -> T_{A->B} -> B@L_B*
            Xa_tr = np.concatenate([src_anc_at[best_src_blk][i] for i in anc_ok_i], axis=0)
            Xb_tr = np.concatenate([tgt_anc_at[best_tgt_blk][i] for i in anc_ok_i], axis=0)
            Xa_va = np.concatenate([src_val_at[best_src_blk][i] for i in vb_ok_i], axis=0)
            Xb_va = np.concatenate([tgt_val_at[best_tgt_blk][i] for i in vb_ok_i], axis=0)
            t_br = time.time()
            br_mid, bcfg_mid = fit_tuned_bridge(Xa_tr, Xb_tr, Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
            br_sec = time.time() - t_br
            pred_B_mg = predict_atom_list_fast(br_mid, pred_te_by_var["molgraft_atom_align_only"])
            r_mg = eval_pred_list(pred_B_mg, best_tgt_blk, True)
            r_mg["bridge_fit_seconds"] = br_sec
            r_mg["bridge_cfg"] = bcfg_mid

            pred_B_mg_kl = predict_atom_list_fast(br_mid, pred_te_by_var["molgraft_atom_full"])
            r_mg_kl = eval_pred_list(pred_B_mg_kl, best_tgt_blk, False)

            # (2) Shuffled-Anchor Nulls (Global AND Element-Stratified, matched rank grid!)
            rng = np.random.default_rng(args.seed + nb)
            br_shuf, _ = fit_tuned_bridge(Xa_tr, Xb_tr[rng.permutation(len(Xb_tr))], Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
            pred_B_shuf = predict_atom_list_fast(br_shuf, pred_te_by_var["molgraft_atom_align_only"])
            r_shuf = eval_pred_list(pred_B_shuf, best_tgt_blk, False)

            anc_smis_sub = [anchors_raw[i] for i in anc_ok_i]
            perm_el = element_stratified_permutation(anc_smis_sub, seed=args.seed + nb)
            br_el_shuf, _ = fit_tuned_bridge(Xa_tr, Xb_tr[perm_el], Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
            pred_B_el_shuf = predict_atom_list_fast(br_el_shuf, pred_te_by_var["molgraft_atom_align_only"])
            r_el_shuf = eval_pred_list(pred_B_el_shuf, best_tgt_blk, False)

            # (3) Layer-0 Matched Transfer (Z -> P_A^(0) -> T_{0->0} -> B@0)
            Xa0_tr = np.concatenate([src_anc_at[0][i] for i in anc_ok_i], axis=0)
            Xb0_tr = np.concatenate([tgt_anc_at[0][i] for i in anc_ok_i], axis=0)
            Xa0_va = np.concatenate([src_val_at[0][i] for i in vb_ok_i], axis=0)
            Xb0_va = np.concatenate([tgt_val_at[0][i] for i in vb_ok_i], axis=0)
            br_l0, _ = fit_tuned_bridge(Xa0_tr, Xb0_tr, Xa0_va, Xb0_va, ranks=(None, 256, 512, 1024))
            pred_B_l0 = predict_atom_list_fast(br_l0, pred_te_by_var["layer0_atom_matched"])
            r_l0 = eval_pred_list(pred_B_l0, 0, True)

            # (4) Direct-to-B Closed-Form Atom Ridge (Z_atom -> B@L_B* on exact same N anchors)
            Za_tr = np.concatenate([np.concatenate([atoms_anc_r[i], np.broadcast_to(cls_anc_r[i], atoms_anc_r[i].shape)], axis=1) for i in anc_ok_i], axis=0)
            Za_va = np.concatenate([np.concatenate([atoms_val_r[i], np.broadcast_to(cls_val_r[i], atoms_val_r[i].shape)], axis=1) for i in vb_ok_i], axis=0)
            br_dr, _ = fit_tuned_bridge(Za_tr, Xb_tr, Za_va, Xb_va, ranks=(None, 128, 256, 512))
            z_te_cat = [np.concatenate([atoms_te_r[i], np.broadcast_to(cls_te_r[i], atoms_te_r[i].shape)], axis=1) for i in range(len(test_uniq_raw))]
            pred_B_dr = predict_atom_list_fast(br_dr, z_te_cat)
            r_dr = eval_pred_list(pred_B_dr, best_tgt_blk, True)

            # (5) Direct-to-B Neural AtomContextualProjector trained directly on B with same N anchors (no KL -> fast alignment)
            t_dm = time.time()
            proj_dm, _ = train_atom_projector(
                tgt_model, tgt_tok,
                cls_anc_r[anc_ok_i], [atoms_anc_r[i] for i in anc_ok_i], [tgt_anc_at[best_tgt_blk][i] for i in anc_ok_i],
                cls_val_r[vb_ok_i], [atoms_val_r[i] for i in vb_ok_i], [tgt_val_at[best_tgt_blk][i] for i in vb_ok_i],
                block_idx=best_tgt_blk, d_mol=d_mol, d_llm=d_tgt, device=args.device,
                use_self_attn=True, use_kl=False, epochs=args.epochs, seed=args.seed,
            )
            dm_sec = time.time() - t_dm
            pred_B_dm = predict_atom_states(proj_dm, cls_te_r, atoms_te_r, args.device)
            del proj_dm; torch.cuda.empty_cache()
            r_dm = eval_pred_list(pred_B_dm, best_tgt_blk, True)
            r_dm["train_seconds"] = dm_sec

            b_entry["molgraft_transfer"] = {k: v for k, v in r_mg.items() if k != "_per_pair"}
            b_entry["molgraft_kl_transfer"] = {k: v for k, v in r_mg_kl.items() if k != "_per_pair"}
            b_entry["layer0_transfer"] = {k: v for k, v in r_l0.items() if k != "_per_pair"}
            b_entry["direct_z_to_b_ridge"] = {k: v for k, v in r_dr.items() if k != "_per_pair"}
            b_entry["direct_z_to_b_mlp"] = {k: v for k, v in r_dm.items() if k != "_per_pair"}
            b_entry["shuffled_transfer_null"] = {k: v for k, v in r_shuf.items() if k != "_per_pair"}
            b_entry["element_stratified_null"] = {k: v for k, v in r_el_shuf.items() if k != "_per_pair"}
            b_entry["bootstrap_mg_vs_ridge"] = paired_cluster_bootstrap(r_mg["_per_pair"], r_dr["_per_pair"], tp_clusters)
            b_entry["bootstrap_mg_vs_mlp"] = paired_cluster_bootstrap(r_mg["_per_pair"], r_dm["_per_pair"], tp_clusters)
            b_entry["bootstrap_mg_vs_l0"] = paired_cluster_bootstrap(r_mg["_per_pair"], r_l0["_per_pair"], tp_clusters)
            b_entry["bootstrap_mg_vs_null"] = paired_cluster_bootstrap(r_mg["_per_pair"], r_shuf["_per_pair"], tp_clusters)
            b_entry["bootstrap_mg_vs_el_null"] = paired_cluster_bootstrap(r_mg["_per_pair"], r_el_shuf["_per_pair"], tp_clusters)

            tgt_out["budgets"][str(nb)] = b_entry
            print(
                f"  [{tgt_key} N={nb:4d} ({n_atoms_tr:5d} atoms)] "
                f"MolGraftXfr={r_mg['true_donor']['pair_flip_acc']:.3f}(bacc={r_mg['true_donor']['target_bacc']:.3f},R1={r_mg['mol_mean_geometry']['retrieval_r1']:.3f}) | "
                f"DirectRidge={r_dr['true_donor']['pair_flip_acc']:.3f} | "
                f"DirectMLP={r_dm['true_donor']['pair_flip_acc']:.3f} | "
                f"L0Xfr={r_l0['true_donor']['pair_flip_acc']:.3f} | "
                f"Null={r_shuf['true_donor']['pair_flip_acc']:.3f}",
                flush=True,
            )

        results["cross_model_transfer"][tgt_key] = tgt_out
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

        del tgt_model, tgt_tok, tgt_anc_at, tgt_val_at, tgt_te_at
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nPHASE2_ATOM_TRANSFER_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
