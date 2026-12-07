"""Phase 2 & Pillar 3: Non-Destructive Frozen-LLM Representation Replacement (`MolGraft-Replace`),
Fair Depth Comparison (Mid-Layer vs Matched Layer-0 Behavioral), Selective-Use Active Tests,
and Cross-Model Modular Transfer (Z -> P_A -> T_{A->B} -> B vs Direct-to-B) — Codex-Audited v2.

Fixes applied from Codex review:
1. Verifies p1b["source_model"] == args.source_model and p1b["k_slots"] == args.k_slots.
2. Stores encoder caches in exact float32 (zero cold/warm rounding discrepancy) + conformer flags.
3. Fair depth comparison: `layer0_behav` vs `mid_behav` both trained with identical behavioral
   bucketed-KL objective (preserving teacher tail mass in an explicit residual bucket!), so
   Layer 0 is NEVER handicapped by constant input-embed slot MSE! Plus `mid_slot_kl` (MolGraft full)
   and `mid_global_kl` (global-only ablation).
4. Shallow cross-model transfer uses contextualized block-1 (`shallow_b1_transfer`) instead of
   zero-variance block-0, checking across-molecule variance per slot before fitting every bridge!
5. Symmetric Two-Molecule Span Routing: evaluates BOTH "answer A" and "answer B" on an
   edit-stratified sample, preserves sign in selectivity ratio, and reports fraction correct
   under BOTH distractor states.
6. Shared unique-4-token ARC scorer using exact choices.label lookup.
7. Keeps training targets on CPU and transfers only mini-batches to GPU; writes source results
   unconditionally before target loop.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY, ENCODER_PATHS
from molgraft.chemistry import QUESTION_TEXT
from molgraft.encoders import MoleculeSTMGINEncoder, UniMolEncoder
from molgraft.llm_hooks import (
    BlockIntervention,
    build_donor_prompt_and_slot_indices,
    build_recipient_prompt_and_slot_indices,
    verify_gradient_flow,
    READOUT_DELIMITER,
    SLOT_TOKENS_8,
)
from molgraft.metrics import (
    fit_tuned_bridge,
    evaluate_bridge_geometry,
    paired_cluster_bootstrap,
)
from molgraft.models import SlotResamplerProjector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import (
    load_llm_bf16,
    resolve_yes_no_token_ids,
    score_yes_no_batch,
    extract_donor_states_for_molecules,
)


def encode_molecules_cached(
    encoder_name: str,
    smiles_list: List[str],
    cache_path: Path,
    device: str,
    strict_atom_order: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """Encode molecules in exact float32 (no FP16 cache discrepancy) with ordered SMILES check."""
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        if d["smiles"].tolist() == smiles_list:
            cls_arr = d["cls"].astype(np.float32)
            atom_offsets = d["atom_offsets"]
            atoms_flat = d["atoms_flat"].astype(np.float32)
            atom_list = [atoms_flat[atom_offsets[i] : atom_offsets[i + 1]] for i in range(len(smiles_list))]
            return cls_arr, atom_list, int(cls_arr.shape[1])

    extra = {}
    if encoder_name == "moleculestm_2d":
        ckpt = str(Path(ENCODER_PATHS["moleculestm_dir"]) / "molecule_model.pth")
        enc = MoleculeSTMGINEncoder(ckpt, device=device)
        cls_arr, atom_list = enc.encode_batch(smiles_list)
        dim = enc.dim
        del enc
    elif encoder_name == "unimol_3d":
        wdir = ENCODER_PATHS["unimol_v1_dir"]
        enc = UniMolEncoder(wdir, device=device)
        cls_arr, atom_list, emb_ok, opt_ok = enc.encode_batch_from_smiles(
            smiles_list, return_atomic=True, strict_atom_order=strict_atom_order
        )
        assert atom_list is not None
        dim = enc.dim
        extra["embed_ok"] = np.array(emb_ok, dtype=bool)
        extra["opt_ok"] = np.array(opt_ok, dtype=bool)
        del enc
    else:
        raise ValueError(f"Unknown encoder: {encoder_name}")

    torch.cuda.empty_cache()
    cls_f32 = cls_arr.astype(np.float32)
    assert np.isfinite(cls_f32).all()
    offsets = [0]
    for a in atom_list:
        offsets.append(offsets[-1] + a.shape[0])
    atoms_flat = np.concatenate([a.astype(np.float32) for a in atom_list], axis=0)
    assert np.isfinite(atoms_flat).all()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        smiles=np.array(smiles_list, dtype=object),
        cls=cls_f32,
        atoms_flat=atoms_flat,
        atom_offsets=np.array(offsets, dtype=np.int64),
        **extra,
    )
    os.replace(tmp, cache_path)
    return cls_f32, [a.astype(np.float32) for a in atom_list], dim


def collate_atom_batch(
    cls_arr: np.ndarray, atom_list: List[np.ndarray], idxs: Sequence[int], device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_cls = torch.tensor(cls_arr[idxs], dtype=torch.float32, device=device)
    max_a = max(atom_list[i].shape[0] for i in idxs)
    d = cls_arr.shape[1]
    z_atoms = torch.zeros((len(idxs), max_a, d), dtype=torch.float32, device=device)
    mask = torch.zeros((len(idxs), max_a), dtype=torch.bool, device=device)
    for bi, idx in enumerate(idxs):
        a = atom_list[idx]
        n_a = a.shape[0]
        z_atoms[bi, :n_a] = torch.tensor(a, dtype=torch.float32, device=device)
        mask[bi, :n_a] = True
    return z_cls, z_atoms, mask


@torch.no_grad()
def collect_teacher_bucketed_kl_targets(
    model,
    tokenizer,
    smiles_list: List[str],
    k_slots: int,
    device: str,
    batch_size: int = 16,
    topk: int = 64,
) -> Tuple[List[List[int]], np.ndarray, np.ndarray, np.ndarray]:
    """Collect frozen LLM's own teacher next-token distributions across MULTIPLE task-agnostic
    structural probe suffixes (preserving exact teacher tail mass in a residual 'other' bucket!).

    Returns: (list_of_suffix_ids [M], topk_ids [N, M, topk], topk_probs [N, M, topk], tail_probs [N, M])
    """
    # 3 diverse task-agnostic self-supervised chemical probe suffixes (ZERO task labels!)
    suffix_texts = [
        "\nKey functional groups and heteroatoms present:",
        "\nRing systems and aromatic structure summary:",
        "\nBrief chemical class of this compound:",
    ]
    suffix_ids_list = [tokenizer.encode(s, add_special_tokens=False) for s in suffix_texts]
    M = len(suffix_ids_list)
    N = len(smiles_list)
    pad_id = tokenizer.pad_token_id

    topk_ids_all = np.zeros((N, M, topk), dtype=np.int32)
    topk_probs_all = np.zeros((N, M, topk), dtype=np.float32)
    tail_probs_all = np.zeros((N, M), dtype=np.float32)

    for m_idx, suf_ids in enumerate(suffix_ids_list):
        for start in range(0, N, batch_size):
            chunk = smiles_list[start : start + batch_size]
            seqs = []
            for smi in chunk:
                ids, _ = build_donor_prompt_and_slot_indices(tokenizer, smi, k_slots=k_slots)
                seqs.append(ids + suf_ids)
            lens = [len(s) for s in seqs]
            max_len = max(lens)
            inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
            for i, seq in enumerate(seqs):
                inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[i, : len(seq)] = 1
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            b_idx = torch.arange(len(seqs), device=device)
            probs = torch.softmax(out.logits[b_idx, last_idx, :].float(), dim=-1)
            del out
            vals, inds = torch.topk(probs, k=topk, dim=-1)
            tail = (1.0 - vals.sum(dim=-1)).clamp(min=1e-7)
            topk_ids_all[start : start + len(chunk), m_idx] = inds.cpu().numpy().astype(np.int32)
            topk_probs_all[start : start + len(chunk), m_idx] = vals.cpu().numpy().astype(np.float32)
            tail_probs_all[start : start + len(chunk), m_idx] = tail.cpu().numpy().astype(np.float32)

    return suffix_ids_list, topk_ids_all, topk_probs_all, tail_probs_all


def bucketed_kl_loss(
    student_logits: torch.Tensor,  # [B, V]
    teacher_ids: torch.Tensor,     # [B, topk]
    teacher_probs: torch.Tensor,   # [B, topk]
    teacher_tail: torch.Tensor,    # [B]
) -> torch.Tensor:
    """Exact bucketed KL(P_teacher || Q_student) over top-k tokens + explicit residual tail bucket."""
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    q_topk_log = torch.gather(log_q, dim=-1, index=teacher_ids)
    # Stable student tail probability = 1 - sum(q_topk)
    q_topk_sum = q_topk_log.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
    log_q_tail = torch.log((1.0 - q_topk_sum).clamp(min=1e-7))

    p_clamped = teacher_probs.clamp(min=1e-8)
    pt_clamped = teacher_tail.clamp(min=1e-8)
    kl_top = (p_clamped * (torch.log(p_clamped) - q_topk_log)).sum(dim=-1)
    kl_tail = pt_clamped * (torch.log(pt_clamped) - log_q_tail)
    return (kl_top + kl_tail).mean()


def train_slot_projector(
    model,
    tokenizer,
    cls_train: np.ndarray,
    atoms_train: List[np.ndarray],
    target_slots_train: Optional[np.ndarray],  # [N_tr, K, D] on CPU (None for behavioral-only!)
    cls_val: np.ndarray,
    atoms_val: List[np.ndarray],
    target_slots_val: Optional[np.ndarray],
    block_idx: int,
    k_slots: int,
    d_mol: int,
    d_llm: int,
    device: str,
    use_atoms: bool = True,
    use_slot_loss: bool = True,
    use_kl: bool = True,
    teacher_suffix_ids: Optional[List[List[int]]] = None,
    teacher_topk_ids_tr: Optional[np.ndarray] = None,
    teacher_topk_probs_tr: Optional[np.ndarray] = None,
    teacher_tail_tr: Optional[np.ndarray] = None,
    teacher_topk_ids_va: Optional[np.ndarray] = None,
    teacher_topk_probs_va: Optional[np.ndarray] = None,
    teacher_tail_va: Optional[np.ndarray] = None,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    kl_weight: float = 0.5,
    seed: int = 42,
) -> Tuple[SlotResamplerProjector, Dict]:
    """Train SlotResamplerProjector with LLM 100% frozen. Keeps targets on CPU to save VRAM."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    proj = SlotResamplerProjector(
        d_mol=d_mol, d_llm=d_llm, k_slots=k_slots, d_latent=512, n_heads=8, use_atoms=use_atoms
    ).to(device)
    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = len(cls_train)
    steps_per_epoch = max(1, math.ceil(n_tr / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)

    rec_base, rec_slots = build_recipient_prompt_and_slot_indices(tokenizer, k_slots=k_slots)
    rec_slots_t = torch.tensor(rec_slots, dtype=torch.long, device=device)
    rec_full_list: List[torch.Tensor] = []
    if use_kl and teacher_suffix_ids is not None:
        for suf in teacher_suffix_ids:
            rec_full_list.append(torch.tensor(rec_base + suf, dtype=torch.long, device=device))
        gn = verify_gradient_flow(model, rec_full_list[0].unsqueeze(0), rec_slots_t.unsqueeze(0), block_idx=block_idx, boundary="input")
        assert gn > 0.0

    slot_scale = float(max(np.std(target_slots_train), 1e-4)) if (use_slot_loss and target_slots_train is not None) else 1.0

    best_val = float("inf")
    best_state = None
    history = []

    for ep in range(epochs):
        proj.train()
        perm = np.random.permutation(n_tr)
        ep_mse, ep_kl, n_batches = 0.0, 0.0, 0

        for step_i, start in enumerate(range(0, n_tr, batch_size)):
            b_idx = perm[start : start + batch_size]
            zc, za, zm = collate_atom_batch(cls_train, atoms_train, b_idx, device)
            pred = proj(zc, za if use_atoms else None, zm if use_atoms else None)

            loss = torch.tensor(0.0, device=device)
            if use_slot_loss and target_slots_train is not None:
                tgt = torch.tensor(target_slots_train[b_idx], dtype=torch.float32, device=device)
                l_mse = F.mse_loss(pred / slot_scale, tgt / slot_scale)
                l_cos = (1.0 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
                loss = loss + l_mse + 0.5 * l_cos
                ep_mse += float(l_mse.item())

            if use_kl and teacher_topk_ids_tr is not None and len(rec_full_list) > 0:
                m_idx = (ep * steps_per_epoch + step_i) % len(rec_full_list)
                sub = min(len(b_idx), 16)
                inp_b = rec_full_list[m_idx].unsqueeze(0).expand(sub, -1)
                pos_b = rec_slots_t.unsqueeze(0).expand(sub, -1)
                with BlockIntervention(
                    model=model, block_idx=block_idx, boundary="input", mode="replace",
                    positions=pos_b, values=pred[:sub],
                ):
                    out = model(input_ids=inp_b, use_cache=False)
                    logits = out.logits[:, -1, :].float()
                    del out
                t_ids = torch.tensor(teacher_topk_ids_tr[b_idx[:sub], m_idx], dtype=torch.long, device=device)
                t_pr = torch.tensor(teacher_topk_probs_tr[b_idx[:sub], m_idx], dtype=torch.float32, device=device)
                t_tl = torch.tensor(teacher_tail_tr[b_idx[:sub], m_idx], dtype=torch.float32, device=device)
                l_kl = bucketed_kl_loss(logits, t_ids, t_pr, t_tl)
                loss = loss + (kl_weight if use_slot_loss else 1.0) * l_kl
                ep_kl += float(l_kl.item())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            sched.step()
            n_batches += 1

        # Validation checkpoint selection matching the active objective!
        proj.eval()
        val_score = 0.0
        with torch.no_grad():
            n_va = len(cls_val)
            if use_slot_loss and target_slots_val is not None:
                s_mse, s_cos, cnt = 0.0, 0.0, 0
                for st in range(0, n_va, 64):
                    b_idx = list(range(st, min(n_va, st + 64)))
                    zc, za, zm = collate_atom_batch(cls_val, atoms_val, b_idx, device)
                    vp = proj(zc, za if use_atoms else None, zm if use_atoms else None)
                    vt = torch.tensor(target_slots_val[b_idx], dtype=torch.float32, device=device)
                    s_mse += float(F.mse_loss(vp / slot_scale, vt / slot_scale, reduction="sum").item()) / (vp.size(1) * vp.size(2))
                    s_cos += float((1.0 - F.cosine_similarity(vp, vt, dim=-1)).mean(dim=-1).sum().item())
                    cnt += len(b_idx)
                val_score += (s_mse / cnt) + 0.5 * (s_cos / cnt)

            if use_kl and teacher_topk_ids_va is not None and len(rec_full_list) > 0:
                s_kl, cnt_kl = 0.0, 0
                # Score probe 0 on validation molecules for behavioral checkpoint selection
                for st in range(0, min(n_va, 160), 16):
                    b_idx = list(range(st, min(min(n_va, 160), st + 16)))
                    zc, za, zm = collate_atom_batch(cls_val, atoms_val, b_idx, device)
                    vp = proj(zc, za if use_atoms else None, zm if use_atoms else None)
                    inp_b = rec_full_list[0].unsqueeze(0).expand(len(b_idx), -1)
                    pos_b = rec_slots_t.unsqueeze(0).expand(len(b_idx), -1)
                    with BlockIntervention(
                        model=model, block_idx=block_idx, boundary="input", mode="replace",
                        positions=pos_b, values=vp,
                    ):
                        logits = model(input_ids=inp_b, use_cache=False).logits[:, -1, :].float()
                    t_ids = torch.tensor(teacher_topk_ids_va[b_idx, 0], dtype=torch.long, device=device)
                    t_pr = torch.tensor(teacher_topk_probs_va[b_idx, 0], dtype=torch.float32, device=device)
                    t_tl = torch.tensor(teacher_tail_va[b_idx, 0], dtype=torch.float32, device=device)
                    s_kl += float(bucketed_kl_loss(logits, t_ids, t_pr, t_tl).item()) * len(b_idx)
                    cnt_kl += len(b_idx)
                val_score += (kl_weight if use_slot_loss else 1.0) * (s_kl / max(cnt_kl, 1))

        if val_score < best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}
        history.append({"epoch": ep + 1, "train_mse": ep_mse / n_batches, "train_kl": ep_kl / n_batches, "val_obj": val_score})

    assert best_state is not None
    proj.load_state_dict(best_state)
    proj.eval()
    return proj, {"best_val_obj": best_val, "n_params": sum(p.numel() for p in proj.parameters()), "history_tail": history[-3:]}


@torch.no_grad()
def predict_slots(proj: SlotResamplerProjector, cls_arr: np.ndarray, atom_list: List[np.ndarray], device: str, use_atoms: bool = True) -> np.ndarray:
    proj.eval()
    out = []
    for start in range(0, len(cls_arr), 64):
        idxs = list(range(start, min(len(cls_arr), start + 64)))
        zc, za, zm = collate_atom_batch(cls_arr, atom_list, idxs, device)
        out.append(proj(zc, za if use_atoms else None, zm if use_atoms else None).cpu().numpy())
    return np.concatenate(out, axis=0)


def eval_symmetric_two_molecule_routing(
    model,
    tokenizer,
    pairs: List[Dict],
    slots_neg: np.ndarray,
    slots_pos: np.ndarray,
    block_idx: int,
    k_slots: int,
    device: str,
    yes_id: int,
    no_id: int,
    per_edit_quota: int = 16,
) -> Dict:
    """Symmetric edit-stratified Two-Molecule Span Routing (Codex P1 fix):
    Tests BOTH 'answer Molecule A' AND 'answer Molecule B' across all 4 (neg/pos) combos,
    preserving sign in selectivity_ratio and scoring joint correctness under BOTH distractor states.
    """
    # Edit-stratified subset so all edit types are equally represented
    by_type: Dict[str, List[int]] = {}
    for idx, p in enumerate(pairs):
        by_type.setdefault(p["edit_type"], []).append(idx)
    sel_idxs = []
    for et in sorted(by_type.keys()):
        sel_idxs.extend(by_type[et][:per_edit_quota])

    sub_pairs = [pairs[i] for i in sel_idxs]
    s_neg = slots_neg[sel_idxs]
    s_pos = slots_pos[sel_idxs]

    def eval_target_slot(target_letter: str) -> Dict:
        other_letter = "B" if target_letter == "A" else "A"
        prompts_ids, pos_all = [], []
        for p in sub_pairs:
            ids = tokenizer.encode(f"Molecule A: <UNKNOWN>{READOUT_DELIMITER}", add_special_tokens=True)
            slots_a = []
            for s_idx in range(k_slots):
                ids.extend(tokenizer.encode(SLOT_TOKENS_8[s_idx], add_special_tokens=False))
                slots_a.append(len(ids) - 1)
            ids.extend(tokenizer.encode(f"\nMolecule B: <UNKNOWN>{READOUT_DELIMITER}", add_special_tokens=False))
            slots_b = []
            for s_idx in range(k_slots):
                ids.extend(tokenizer.encode(SLOT_TOKENS_8[s_idx], add_special_tokens=False))
                slots_b.append(len(ids) - 1)
            q_str = (
                f"\nConsidering ONLY Molecule {target_letter} (ignore Molecule {other_letter}): "
                f"{QUESTION_TEXT[p['target_prop']]}\nAnswer (Yes or No):"
            )
            ids.extend(tokenizer.encode(q_str, add_special_tokens=False))
            prompts_ids.append(ids)
            pos_all.append(slots_a + slots_b)

        def run_combo(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
            vals = np.concatenate([va, vb], axis=1)
            m, _ = score_yes_no_batch(
                model, tokenizer, prompts_ids, device, yes_id, no_id, batch_size=16,
                intervention_cfg={"block_idx": block_idx, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vals},
            )
            return m

        m_nn = run_combo(s_neg, s_neg)
        m_pn = run_combo(s_pos, s_neg)
        m_np = run_combo(s_neg, s_pos)
        m_pp = run_combo(s_pos, s_pos)

        if target_letter == "A":
            des_delta = float(np.mean(0.5 * ((m_pn - m_nn) + (m_pp - m_np))))
            dist_delta = float(np.mean(0.5 * (np.abs(m_np - m_nn) + np.abs(m_pp - m_pn))))
            both_ok = (m_nn <= 0) & (m_pn > 0) & (m_np <= 0) & (m_pp > 0)
        else:
            des_delta = float(np.mean(0.5 * ((m_np - m_nn) + (m_pp - m_pn))))
            dist_delta = float(np.mean(0.5 * (np.abs(m_pn - m_nn) + np.abs(m_pp - m_np))))
            both_ok = (m_nn <= 0) & (m_np > 0) & (m_pn <= 0) & (m_pp > 0)

        return {
            "designated_signed_delta": des_delta,
            "distractor_abs_delta": dist_delta,
            "signed_selectivity_ratio": float(des_delta / max(dist_delta, 1e-6)),
            "both_distractor_states_correct": float(both_ok.mean()),
        }

    res_a = eval_target_slot("A")
    res_b = eval_target_slot("B")
    return {
        "n_stratified_pairs": len(sub_pairs),
        "query_A": res_a,
        "query_B": res_b,
        "mean_signed_selectivity_ratio": 0.5 * (res_a["signed_selectivity_ratio"] + res_b["signed_selectivity_ratio"]),
        "mean_both_distractor_correct": 0.5 * (res_a["both_distractor_states_correct"] + res_b["both_distractor_states_correct"]),
    }


def resolve_abcd_token_ids(tokenizer) -> List[int]:
    for cand in ([" A", " B", " C", " D"], ["A", "B", "C", "D"]):
        ids = [tokenizer.encode(c, add_special_tokens=False) for c in cand]
        if all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == 4:
            return [x[0] for x in ids]
    raise ValueError("Tokenizer does not have 4 unique single-token A/B/C/D options!")


def load_arc_items(data_dir: Path, max_n: int = 200) -> List[Dict]:
    arc_path = data_dir / "general_nlp" / "arc_challenge"
    if not arc_path.exists():
        return []
    from datasets import load_from_disk
    ds = load_from_disk(str(arc_path))["test"]
    out = []
    for row in ds:
        txt = row["choices"]["text"]
        lbls = [str(x) for x in row["choices"]["label"]]
        ak = str(row["answerKey"])
        if len(txt) == 4 and ak in lbls:
            out.append({"question": row["question"], "choices": txt, "gold": lbls.index(ak)})
        if len(out) >= max_n:
            break
    return out


def eval_active_injection_noninterference(
    model,
    tokenizer,
    arc_items: List[Dict],
    mol_slots: np.ndarray,
    block_idx: int,
    k_slots: int,
    device: str,
) -> Dict:
    n = min(len(arc_items), len(mol_slots))
    letters = ["A", "B", "C", "D"]
    letter_ids = resolve_abcd_token_ids(tokenizer)
    prompts_ids, pos_all, gold_idx = [], [], []
    for i in range(n):
        it = arc_items[i]
        ids = tokenizer.encode(f"Context molecule (for reference only): <UNKNOWN>{READOUT_DELIMITER}", add_special_tokens=True)
        slots = []
        for s_idx in range(k_slots):
            ids.extend(tokenizer.encode(SLOT_TOKENS_8[s_idx], add_special_tokens=False))
            slots.append(len(ids) - 1)
        q_body = f"\nIgnore the molecule above and answer this unrelated question.\nQuestion: {it['question']}\n"
        for ch, opt in zip(letters, it["choices"]):
            q_body += f"{ch}. {opt}\n"
        q_body += "Answer (A, B, C, or D):"
        ids.extend(tokenizer.encode(q_body, add_special_tokens=False))
        prompts_ids.append(ids)
        pos_all.append(slots)
        gold_idx.append(int(it["gold"]))

    pad_id = tokenizer.pad_token_id
    @torch.no_grad()
    def run_eval(active: bool):
        preds, gold_ll = [], []
        for start in range(0, n, 16):
            chunk = prompts_ids[start : start + 16]
            lens = [len(x) for x in chunk]
            ml = max(lens)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(chunk), ml), dtype=torch.long, device=device)
            for j, seq in enumerate(chunk):
                inp[j, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[j, : len(seq)] = 1
            if active:
                with BlockIntervention(
                    model=model, block_idx=block_idx, boundary="input", mode="replace",
                    positions=torch.tensor(pos_all[start : start + 16], dtype=torch.long, device=device),
                    values=torch.tensor(mol_slots[start : start + 16], dtype=torch.float32, device=device),
                ):
                    out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            else:
                out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            last_i = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            bi = torch.arange(len(chunk), device=device)
            lp = torch.log_softmax(out.logits[bi, last_i, :].float(), dim=-1)
            del out
            clp = lp[:, letter_ids].cpu().numpy()
            preds.extend(np.argmax(clp, axis=1).tolist())
            for j, g in enumerate(gold_idx[start : start + 16]):
                gold_ll.append(float(clp[j, g]))
        return np.array(preds, dtype=int), np.array(gold_ll, dtype=float)

    p_off, ll_off = run_eval(False)
    p_on, ll_on = run_eval(True)
    gold = np.array(gold_idx, dtype=int)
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
    ap.add_argument("--k-slots", type=int, default=4)
    ap.add_argument("--n-distill", type=int, default=3000)
    ap.add_argument("--anchor-budgets", type=str, default="200,1000,3000")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    reg_dir = data_dir / "registry"
    out_dir = Path(args.out_dir) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase2_replacement_and_transfer_results.json"

    with open(reg_dir / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(reg_dir / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy = json.load(f)
    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)

    # Strict metadata verification!
    assert p1b["source_model"] == args.source_model, f"Mismatch: {p1b['source_model']} vs {args.source_model}"
    assert int(p1b["k_slots"]) == int(args.k_slots), f"K mismatch: {p1b['k_slots']} vs {args.k_slots}"

    test_pairs = edit_data["test"]
    distill_smis = pools["distill_pool"][: args.n_distill]
    anchors_all = pools["bridge_anchors_5000"]
    val_bridge_smis = [r["smiles"] for r in anatomy["val"]]
    budgets = [int(x) for x in args.anchor_budgets.split(",") if x.strip()]
    max_budget = max(budgets)

    test_uniq = sorted({p["mol_neg"] for p in test_pairs} | {p["mol_pos"] for p in test_pairs})
    test_map = {s: i for i, s in enumerate(test_uniq)}
    test_clusters = [p["scaffold_neg"] for p in test_pairs]

    def index_pairs(states: np.ndarray, pairs: List[Dict], smap: Dict[str, int]):
        return states[[smap[p["mol_neg"]] for p in pairs]], states[[smap[p["mol_pos"]] for p in pairs]]

    enc_cache_dir = Path(args.out_dir) / "enc_caches"
    cls_dist, atoms_dist, d_mol = encode_molecules_cached(args.encoder, distill_smis, enc_cache_dir / f"{args.encoder}_distill_{args.n_distill}_fp32.npz", args.device)
    cls_anc, atoms_anc, _ = encode_molecules_cached(args.encoder, anchors_all[:max_budget], enc_cache_dir / f"{args.encoder}_anchors_{max_budget}_fp32.npz", args.device)
    cls_vb, atoms_vb, _ = encode_molecules_cached(args.encoder, val_bridge_smis, enc_cache_dir / f"{args.encoder}_valbridge_fp32.npz", args.device)
    cls_te, atoms_te, _ = encode_molecules_cached(args.encoder, test_uniq, enc_cache_dir / f"{args.encoder}_testuniq_fp32.npz", args.device)

    src_key = args.source_model
    best_src_blk = int(p1b["source_best_val_causal_layer"])
    print(f"=== Phase 2 [{args.encoder}] Source={src_key} | val-selected causal block L={best_src_blk} ===", flush=True)

    src_cfg = LLM_REGISTRY[src_key]
    src_model, src_tok = load_llm_bf16(src_cfg["path"], args.device)
    src_yes, src_no = resolve_yes_no_token_ids(src_tok)
    d_src = int(src_cfg["hidden_size"])

    # Extract Source A slots at block 1 (shallow contextualized) & best_src_blk (mid-layer)
    src_layers = sorted(set([1, best_src_blk]))
    src_dist_slots = extract_donor_states_for_molecules(src_model, src_tok, distill_smis, args.k_slots, src_layers, args.device)
    src_vb_slots = extract_donor_states_for_molecules(src_model, src_tok, val_bridge_smis, args.k_slots, src_layers, args.device)
    src_anc_slots = extract_donor_states_for_molecules(src_model, src_tok, anchors_all[:max_budget], args.k_slots, src_layers, args.device)
    src_te_slots = extract_donor_states_for_molecules(src_model, src_tok, test_uniq, args.k_slots, src_layers, args.device)

    suf_ids, t_ids_tr, t_pr_tr, t_tl_tr = collect_teacher_bucketed_kl_targets(src_model, src_tok, distill_smis, args.k_slots, args.device)
    _, t_ids_va, t_pr_va, t_tl_va = collect_teacher_bucketed_kl_targets(src_model, src_tok, val_bridge_smis, args.k_slots, args.device)
    arc_items = load_arc_items(data_dir, max_n=200)

    # Fair matched variants on Source A:
    # 1. mid_slot_kl (MolGraft-Replace full: Mid-Layer + Atom+Global + Slot + Bucketed-KL)
    # 2. mid_slot_only (Ablation: Slot alignment only, no KL)
    # 3. mid_global_kl (Ablation: Global CLS only, no atom cross-attention)
    # 4. mid_behav_only (Behavioral bucketed-KL only at Mid-Layer — exact apples-to-apples comparator for Layer 0!)
    # 5. layer0_behav_only (Behavioral bucketed-KL only at Layer 0 — NOT penalized by constant Layer-0 slots!)
    # 6. shallow_b1_slot_kl (Shallow contextualized block-1 + Slot + Bucketed-KL — fair shallow transfer baseline!)
    variants = [
        ("mid_slot_kl", best_src_blk, True, True, True),
        ("mid_slot_only", best_src_blk, True, True, False),
        ("mid_global_kl", best_src_blk, False, True, True),
        ("mid_behav_only", best_src_blk, True, False, True),
        ("layer0_behav_only", 0, True, False, True),
        ("shallow_b1_slot_kl", 1, True, True, True),
    ]

    results = {
        "encoder": args.encoder,
        "d_mol": d_mol,
        "source_model": src_key,
        "best_src_block": best_src_blk,
        "n_distill": args.n_distill,
        "k_slots": args.k_slots,
        "anchor_distill_overlap": len(set(distill_smis).intersection(anchors_all[:max_budget])),
        "source_variants": {},
        "cross_model_transfer": {},
    }

    trained_src_preds_te: Dict[str, np.ndarray] = {}
    for vname, blk, use_atoms, use_slot, use_kl in variants:
        print(f"\n--- Source A variant: {vname} (L={blk}, atoms={use_atoms}, slot={use_slot}, kl={use_kl}) ---", flush=True)
        t0 = time.time()
        proj, train_info = train_slot_projector(
            src_model, src_tok,
            cls_dist, atoms_dist, src_dist_slots[blk] if use_slot else None,
            cls_vb, atoms_vb, src_vb_slots[blk] if use_slot else None,
            block_idx=blk, k_slots=args.k_slots, d_mol=d_mol, d_llm=d_src,
            device=args.device, use_atoms=use_atoms, use_slot_loss=use_slot, use_kl=use_kl,
            teacher_suffix_ids=suf_ids,
            teacher_topk_ids_tr=t_ids_tr, teacher_topk_probs_tr=t_pr_tr, teacher_tail_tr=t_tl_tr,
            teacher_topk_ids_va=t_ids_va, teacher_topk_probs_va=t_pr_va, teacher_tail_va=t_tl_va,
            epochs=args.epochs, seed=args.seed,
        )
        torch.save(proj.state_dict(), out_dir / f"proj_{src_key}_{vname}.pt")
        pred_te = predict_slots(proj, cls_te, atoms_te, args.device, use_atoms=use_atoms)
        trained_src_preds_te[vname] = pred_te
        del proj
        torch.cuda.empty_cache()

        pn, pp = index_pairs(pred_te, test_pairs, test_map)
        r_true = eval_patched_states_on_pairs(src_model, src_tok, test_pairs, pn, pp, blk, args.k_slots, args.device, src_yes, src_no, swap_donor=False)
        r_swap = eval_patched_states_on_pairs(src_model, src_tok, test_pairs, pn, pp, blk, args.k_slots, args.device, src_yes, src_no, swap_donor=True)

        geo = (
            evaluate_bridge_geometry(src_te_slots[blk][:, -1, :], pred_te[:, -1, :], src_dist_slots[blk][:, -1, :].mean(axis=0, keepdims=True))
            if blk in src_te_slots else {}
        )
        routing, noninterf = {}, {}
        if vname in ("mid_slot_kl", "layer0_behav_only"):
            routing = eval_symmetric_two_molecule_routing(src_model, src_tok, test_pairs, pn, pp, blk, args.k_slots, args.device, src_yes, src_no)
            if arc_items:
                noninterf = eval_active_injection_noninterference(src_model, src_tok, arc_items, pred_te, blk, args.k_slots, args.device)

        results["source_variants"][vname] = {
            "block_idx": blk,
            "use_atoms": use_atoms,
            "use_slot_loss": use_slot,
            "use_kl": use_kl,
            "train_seconds": time.time() - t0,
            "train_info": train_info,
            "geometry_vs_native": geo,
            "test_true_donor": {k: v for k, v in r_true.items() if not k.startswith("per_pair")},
            "test_wrong_donor": {k: v for k, v in r_swap.items() if not k.startswith("per_pair")},
            "two_molecule_routing": routing,
            "active_noninterference_arc": noninterf,
        }
        print(
            f"  [Source {vname}] time={time.time()-t0:.1f}s | pair_flip={r_true['pair_flip_acc']:.3f} "
            f"bacc={r_true['target_bacc']:.3f} auroc={r_true['target_auroc']:.3f} ctrl={r_true['control_acc']:.3f} "
            f"(wrong_bacc={r_swap['target_bacc']:.3f})",
            flush=True,
        )
        if routing:
            print(f"    [Symmetric Routing] ratio={routing['mean_signed_selectivity_ratio']:+.2f} both_ok={routing['mean_both_distractor_correct']:.3f}", flush=True)
        if noninterf:
            print(f"    [Active ARC Non-Interference] disabled={noninterf['acc_disabled']:.3f} active={noninterf['acc_active']:.3f} delta={noninterf['acc_delta']:+.3f} agree={noninterf['prediction_agreement']:.3f}", flush=True)

    # Save source results unconditionally BEFORE target loop!
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    del src_model, src_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Cross-Model Transfer vs Direct-to-B
    target_keys = [m.strip() for m in args.target_models.split(",") if m.strip()]
    for tgt_key in target_keys:
        if tgt_key not in p1b.get("targets", {}):
            print(f"[SKIP TARGET] {tgt_key} not in Phase 1B results", flush=True)
            continue
        tgt_cfg = LLM_REGISTRY[tgt_key]
        best_tgt_blk = int(p1b["targets"][tgt_key]["best_val_causal_layer"])
        print(f"\n=== Cross-Model Transfer [{args.encoder}]: {src_key}@L{best_src_blk} -> {tgt_key}@L{best_tgt_blk} ===", flush=True)

        tgt_model, tgt_tok = load_llm_bf16(tgt_cfg["path"], args.device)
        tgt_yes, tgt_no = resolve_yes_no_token_ids(tgt_tok)
        d_tgt = int(tgt_cfg["hidden_size"])

        tgt_layers = sorted(set([1, best_tgt_blk]))
        tgt_anc_slots = extract_donor_states_for_molecules(tgt_model, tgt_tok, anchors_all[:max_budget], args.k_slots, tgt_layers, args.device)
        tgt_vb_slots = extract_donor_states_for_molecules(tgt_model, tgt_tok, val_bridge_smis, args.k_slots, tgt_layers, args.device)
        tgt_te_slots = extract_donor_states_for_molecules(tgt_model, tgt_tok, test_uniq, args.k_slots, tgt_layers, args.device)

        tgt_out = {"best_tgt_block": best_tgt_blk, "budgets": {}}
        for nb in budgets:
            b_entry = {}
            for reg_name, s_blk, t_blk, src_vname in [
                ("molgraft_mid_transfer", best_src_blk, best_tgt_blk, "mid_slot_kl"),
                ("shallow_b1_transfer", 1, 1, "shallow_b1_slot_kl"),
            ]:
                Xa_tr, Xb_tr = src_anc_slots[s_blk][:nb], tgt_anc_slots[t_blk][:nb]
                Xa_va, Xb_va = src_vb_slots[s_blk], tgt_vb_slots[t_blk]
                Z_proj_A_te = trained_src_preds_te[src_vname]

                pred_B = np.zeros_like(tgt_te_slots[t_blk])
                geo_list = []
                for k in range(args.k_slots):
                    assert Xa_tr[:, k, :].std() > 1e-6 and Xb_tr[:, k, :].std() > 1e-6
                    b_k, _ = fit_tuned_bridge(Xa_tr[:, k, :], Xb_tr[:, k, :], Xa_va[:, k, :], Xb_va[:, k, :])
                    pred_B[:, k, :] = b_k.predict(Z_proj_A_te[:, k, :])
                    geo_list.append(evaluate_bridge_geometry(tgt_te_slots[t_blk][:, k, :], pred_B[:, k, :], Xb_tr[:, k, :].mean(axis=0, keepdims=True)))

                pn, pp = index_pairs(pred_B, test_pairs, test_map)
                r_true = eval_patched_states_on_pairs(tgt_model, tgt_tok, test_pairs, pn, pp, t_blk, args.k_slots, args.device, tgt_yes, tgt_no, swap_donor=False)
                r_swap = eval_patched_states_on_pairs(tgt_model, tgt_tok, test_pairs, pn, pp, t_blk, args.k_slots, args.device, tgt_yes, tgt_no, swap_donor=True)
                b_entry[reg_name] = {
                    "geometry_mean_r2": float(np.mean([g["r2"] for g in geo_list])),
                    "geometry_mean_r1": float(np.mean([g["retrieval_r1"] for g in geo_list])),
                    "true_donor": {k: v for k, v in r_true.items() if not k.startswith("per_pair")},
                    "wrong_donor": {k: v for k, v in r_swap.items() if not k.startswith("per_pair")},
                    "per_pair_flip_ok": r_true["per_pair_flip_ok"],
                }

            # Direct-to-B Competitor #1: Closed-form Ridge Z_cls -> B@best_tgt_blk on nb target anchors
            pred_B_dr = np.zeros_like(tgt_te_slots[best_tgt_blk])
            geo_dr = []
            for k in range(args.k_slots):
                b_dr, _ = fit_tuned_bridge(cls_anc[:nb], tgt_anc_slots[best_tgt_blk][:nb, k, :], cls_vb, tgt_vb_slots[best_tgt_blk][:, k, :])
                pred_B_dr[:, k, :] = b_dr.predict(cls_te)
                geo_dr.append(evaluate_bridge_geometry(tgt_te_slots[best_tgt_blk][:, k, :], pred_B_dr[:, k, :], tgt_anc_slots[best_tgt_blk][:nb, k, :].mean(axis=0, keepdims=True)))
            pn_dr, pp_dr = index_pairs(pred_B_dr, test_pairs, test_map)
            r_dr = eval_patched_states_on_pairs(tgt_model, tgt_tok, test_pairs, pn_dr, pp_dr, best_tgt_blk, args.k_slots, args.device, tgt_yes, tgt_no, swap_donor=False)
            b_entry["direct_z_to_b_ridge"] = {
                "geometry_mean_r2": float(np.mean([g["r2"] for g in geo_dr])),
                "geometry_mean_r1": float(np.mean([g["retrieval_r1"] for g in geo_dr])),
                "true_donor": {k: v for k, v in r_dr.items() if not k.startswith("per_pair")},
                "per_pair_flip_ok": r_dr["per_pair_flip_ok"],
            }

            # Direct-to-B Competitor #2: Neural SlotResamplerProjector trained from scratch on B using nb anchors
            t_dir0 = time.time()
            proj_dir, _ = train_slot_projector(
                tgt_model, tgt_tok,
                cls_anc[:nb], atoms_anc[:nb], tgt_anc_slots[best_tgt_blk][:nb],
                cls_vb, atoms_vb, tgt_vb_slots[best_tgt_blk],
                block_idx=best_tgt_blk, k_slots=args.k_slots, d_mol=d_mol, d_llm=d_tgt,
                device=args.device, use_atoms=True, use_slot_loss=True, use_kl=False,
                epochs=args.epochs, seed=args.seed,
            )
            pred_B_nn = predict_slots(proj_dir, cls_te, atoms_te, args.device, use_atoms=True)
            del proj_dir
            torch.cuda.empty_cache()
            pn_nn, pp_nn = index_pairs(pred_B_nn, test_pairs, test_map)
            r_nn = eval_patched_states_on_pairs(tgt_model, tgt_tok, test_pairs, pn_nn, pp_nn, best_tgt_blk, args.k_slots, args.device, tgt_yes, tgt_no, swap_donor=False)
            geo_nn = evaluate_bridge_geometry(tgt_te_slots[best_tgt_blk][:, -1, :], pred_B_nn[:, -1, :], tgt_anc_slots[best_tgt_blk][:nb, -1, :].mean(axis=0, keepdims=True))
            b_entry["direct_z_to_b_neural_slotonly"] = {
                "train_seconds": time.time() - t_dir0,
                "geometry_last_slot": geo_nn,
                "true_donor": {k: v for k, v in r_nn.items() if not k.startswith("per_pair")},
                "per_pair_flip_ok": r_nn["per_pair_flip_ok"],
            }

            b_entry["bootstrap_transfer_vs_direct_ridge"] = paired_cluster_bootstrap(
                b_entry["molgraft_mid_transfer"]["per_pair_flip_ok"], b_entry["direct_z_to_b_ridge"]["per_pair_flip_ok"], test_clusters
            )
            b_entry["bootstrap_transfer_vs_direct_neural"] = paired_cluster_bootstrap(
                b_entry["molgraft_mid_transfer"]["per_pair_flip_ok"], b_entry["direct_z_to_b_neural_slotonly"]["per_pair_flip_ok"], test_clusters
            )
            for k_sub in ["molgraft_mid_transfer", "shallow_b1_transfer", "direct_z_to_b_ridge", "direct_z_to_b_neural_slotonly"]:
                b_entry[k_sub].pop("per_pair_flip_ok", None)

            tgt_out["budgets"][str(nb)] = b_entry
            print(
                f"  [Transfer {src_key}->{tgt_key} N={nb}] "
                f"MolGraft-Mid={b_entry['molgraft_mid_transfer']['true_donor']['pair_flip_acc']:.3f} (R@1={b_entry['molgraft_mid_transfer']['geometry_mean_r1']:.3f}) | "
                f"Shallow-B1={b_entry['shallow_b1_transfer']['true_donor']['pair_flip_acc']:.3f} | "
                f"Direct-Ridge={b_entry['direct_z_to_b_ridge']['true_donor']['pair_flip_acc']:.3f} | "
                f"Direct-Neural={b_entry['direct_z_to_b_neural_slotonly']['true_donor']['pair_flip_acc']:.3f}",
                flush=True,
            )

        results["cross_model_transfer"][tgt_key] = tgt_out
        del tgt_model, tgt_tok
        gc.collect()
        torch.cuda.empty_cache()
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nPHASE2_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
