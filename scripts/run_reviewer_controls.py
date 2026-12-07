"""Targeted Reviewer Mechanism & Fairness Controls (GPU 1).

Block A (Causal Injection-Window Controls on Qwen3-8B, 376 test minimal-edit pairs):
  1. Placeholder Per-Atom Patching across 6 depths L in {0, 4, 8, 12, 18, 24} with full
     continuous metrics: pair_flip_acc, directional_acc (Delta m > 0), mean_margin_shift,
     target_auroc, target_bacc, control_acc.
  2. Real-SMILES Molecule-Span Ablation (Necessity Curve, ZERO placeholder OOD shift):
     feed real SMILES prompts of x^- and x^+ and overwrite ONLY the molecule span at layer L
     with neutral-placeholder baseline states extracted at layer L.
  3. Post-Molecule (Question + Readout) Patching Recovery at L in {8, 12, 18, 24}:
     on the neutral-placeholder prompt, patch ONLY the post-molecule question/readout tokens
     with clean states from real SMILES prompts, directly testing whether late molecule-span
     patching fails because molecular info has already routed into the question/readout stream.

Block B (Bridge & Budget Fairness Controls on Qwen3-8B@L8 -> Llama-3.1-8B@L4, 3D Uni-Mol):
  1. Closed-Form Bridge Comparison across N in {50, 200, 500, 1000}:
     - MolGraft Truncated-SVD Ridge (exact method)
     - Full-Rank Ridge (alpha tuned, no rank truncation)
     - Orthogonal Procrustes (Schönemann 1966 / StateBridge-style rotation, d_A = d_B = 4096)
  2. Full-Budget Target-Trained Upper Bound: DirectMLP (AtomContextualProjector, 20 epochs)
     trained on ALL N=5,000 distillation molecules directly on Llama-3.1-8B@L4.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from molgraft.atom_align import (
    eval_atom_patched_pairs_batched,
    extract_atom_states_batched,
    resolve_atom_placeholder_token_id,
)
from molgraft.chemistry import QUESTION_TEXT
from molgraft.llm_hooks import BlockIntervention, get_transformer_layers
from molgraft.metrics import (
    AffineCrossModelBridge,
    fit_tuned_bridge,
    heldout_r2_vs_mean,
)
from run_phase1_causal import resolve_yes_no_token_ids
from molgraft.models import AtomContextualProjector
from molgraft.paths import LLM_REGISTRY
from run_phase2_atom_transfer import (
    align_encoder_atoms_to_rdkit,
    encode_molecules_cached,
    predict_atom_states,
    train_atom_projector,
)


def load_llm_bf16(model_path: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tok


def summarize_pair_margins(mn: np.ndarray, mp: np.ndarray, cn: np.ndarray, cp: np.ndarray, cgold: np.ndarray) -> Dict:
    dm = mp - mn
    pair_flip = ((mn <= 0.0) & (mp > 0.0)).astype(np.float64)
    dir_acc = (dm > 0.0).astype(np.float64)
    bacc = 0.5 * (float(np.mean(mn <= 0.0)) + float(np.mean(mp > 0.0)))
    auroc = float(roc_auc_score(np.concatenate([np.zeros(len(mn)), np.ones(len(mp))]), np.concatenate([mn, mp])))
    ctrl_acc = 0.5 * (float(np.mean((cn > 0.0).astype(int) == cgold)) + float(np.mean((cp > 0.0).astype(int) == cgold)))
    return {
        "n_pairs": int(len(mn)),
        "pair_flip_acc": float(np.mean(pair_flip)),
        "directional_acc": float(np.mean(dir_acc)),
        "mean_margin_shift": float(np.mean(dm)),
        "median_margin_shift": float(np.median(dm)),
        "target_auroc": auroc,
        "target_bacc": bacc,
        "control_acc": ctrl_acc,
    }


@torch.no_grad()
def run_real_smiles_clean_and_ablation(
    model,
    tokenizer,
    pairs: Sequence[Dict],
    depths: Sequence[int],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 32,
) -> Dict:
    """Measure (1) unpatched real-SMILES baseline and (2) Real-SMILES Molecule-Span Ablation
    (overwrite ONLY the SMILES span tokens at layer L with neutral-placeholder states at layer L).
    Zero placeholder distribution shift in the input prompt."""
    layers = get_transformer_layers(model)
    pad_id = tokenizer.pad_token_id
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)
    head_len = len(head_ids)
    cgold = np.array([int(p["control_val"]) for p in pairs], dtype=int)

    smi_toks_cache: Dict[str, List[int]] = {}
    max_smi_len = 0
    for p in pairs:
        for s in (p["mol_neg"], p["mol_pos"]):
            if s not in smi_toks_cache:
                toks = tokenizer.encode(s, add_special_tokens=False)
                smi_toks_cache[s] = toks
                max_smi_len = max(max_smi_len, len(toks))

    ph_seq = torch.tensor([head_ids + [ph_tok] * max_smi_len], dtype=torch.long, device=device)
    ph_am = torch.ones_like(ph_seq)
    ph_states_by_blk: Dict[int, torch.Tensor] = {}
    handles = []
    for blk in depths:
        def _make_hook(b_idx):
            def _pre(_mod, args):
                h = args[0] if isinstance(args, tuple) else args
                ph_states_by_blk[b_idx] = h[0, head_len:head_len + max_smi_len, :].detach().float().cpu()
            return _pre
        handles.append(layers[blk].register_forward_pre_hook(_make_hook(blk)))
    _ = model(input_ids=ph_seq, attention_mask=ph_am, use_cache=False)
    for h in handles:
        h.remove()

    def score_real_smiles(smiles_list: Sequence[str], questions: Sequence[str], ablate_blk: int = -1) -> np.ndarray:
        n = len(smiles_list)
        margins = np.zeros(n, dtype=np.float64)
        seqs, span_lens = [], []
        for s, q in zip(smiles_list, questions):
            stoks = smi_toks_cache[s]
            qtoks = tokenizer.encode(f"\nQuestion: {q}\nAnswer (Yes or No):", add_special_tokens=False)
            seqs.append(head_ids + stoks + qtoks)
            span_lens.append(len(stoks))
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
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
            if ablate_blk >= 0:
                mk = max(span_lens[st:en])
                d_llm = ph_states_by_blk[ablate_blk].shape[1]
                pt = torch.zeros((B, mk), dtype=torch.long, device=device)
                vm = torch.zeros((B, mk), dtype=torch.bool, device=device)
                vt = torch.zeros((B, mk, d_llm), dtype=torch.float32, device=device)
                base_ph = ph_states_by_blk[ablate_blk]
                for bi in range(B):
                    K = span_lens[st + bi]
                    pt[bi, :K] = torch.arange(head_len, head_len + K, device=device)
                    vm[bi, :K] = True
                    vt[bi, :K] = base_ph[:K].to(device)
                with BlockIntervention(
                    model=model, block_idx=ablate_blk, boundary="input", mode="replace",
                    positions=pt, values=vt, valid_mask=vm,
                ):
                    logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits[torch.arange(B, device=device), li, :].float()
            else:
                logits = model(input_ids=inp, attention_mask=am, use_cache=False).logits[torch.arange(B, device=device), li, :].float()
            margins[st:en] = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
        return margins

    sn = [p["mol_neg"] for p in pairs]
    sp = [p["mol_pos"] for p in pairs]
    qt = [QUESTION_TEXT[p["target_prop"]] for p in pairs]
    qc = [QUESTION_TEXT[p["control_prop"]] for p in pairs]

    mn0 = score_real_smiles(sn, qt, ablate_blk=-1)
    mp0 = score_real_smiles(sp, qt, ablate_blk=-1)
    cn0 = score_real_smiles(sn, qc, ablate_blk=-1)
    cp0 = score_real_smiles(sp, qc, ablate_blk=-1)
    out = {"clean_real_smiles": summarize_pair_margins(mn0, mp0, cn0, cp0, cgold), "ablation_by_depth": {}}
    print(f"  [Clean Real SMILES] flip={100*out['clean_real_smiles']['pair_flip_acc']:.1f}% dM={out['clean_real_smiles']['mean_margin_shift']:+.2f} dir={100*out['clean_real_smiles']['directional_acc']:.1f}%", flush=True)

    for blk in depths:
        mn = score_real_smiles(sn, qt, ablate_blk=blk)
        mp = score_real_smiles(sp, qt, ablate_blk=blk)
        cn = score_real_smiles(sn, qc, ablate_blk=blk)
        cp = score_real_smiles(sp, qc, ablate_blk=blk)
        out["ablation_by_depth"][str(blk)] = summarize_pair_margins(mn, mp, cn, cp, cgold)
        r = out["ablation_by_depth"][str(blk)]
        print(f"  [Real-SMILES Mol-Span Ablation L={blk:2d}] flip={100*r['pair_flip_acc']:.1f}% dM={r['mean_margin_shift']:+.2f} dir={100*r['directional_acc']:.1f}%", flush=True)
    return out


@torch.no_grad()
def run_post_mol_readout_patching(
    model,
    tokenizer,
    pairs: Sequence[Dict],
    depths: Sequence[int],
    yes_id: int,
    no_id: int,
    device: str,
    batch_size: int = 16,
) -> Dict:
    """Patch ONLY the post-molecule (question + readout) tokens from real SMILES runs
    into neutral-placeholder prompts at layer L."""
    layers = get_transformer_layers(model)
    pad_id = tokenizer.pad_token_id
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)
    head_len = len(head_ids)
    cgold = np.array([int(p["control_val"]) for p in pairs], dtype=int)

    def eval_post_mol_for_depth(blk: int, smiles_list: Sequence[str], questions: Sequence[str]) -> np.ndarray:
        n = len(smiles_list)
        margins = np.zeros(n, dtype=np.float64)
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            B = en - st
            clean_seqs, clean_q_starts, q_lens = [], [], []
            ph_seqs, ph_q_starts = [], []
            for s, q in zip(smiles_list[st:en], questions[st:en]):
                stoks = tokenizer.encode(s, add_special_tokens=False)
                qtoks = tokenizer.encode(f"\nQuestion: {q}\nAnswer (Yes or No):", add_special_tokens=False)
                clean_seqs.append(head_ids + stoks + qtoks)
                clean_q_starts.append(head_len + len(stoks))
                q_lens.append(len(qtoks))
                ph_seqs.append(head_ids + [ph_tok] * 8 + qtoks)
                ph_q_starts.append(head_len + 8)

            ml_c = max(len(x) for x in clean_seqs)
            inp_c = torch.full((B, ml_c), pad_id, dtype=torch.long, device=device)
            am_c = torch.zeros((B, ml_c), dtype=torch.long, device=device)
            for bi in range(B):
                L = len(clean_seqs[bi])
                inp_c[bi, :L] = torch.tensor(clean_seqs[bi], dtype=torch.long, device=device)
                am_c[bi, :L] = 1

            captured = {}
            def _cap(_mod, args):
                h = args[0] if isinstance(args, tuple) else args
                captured["h"] = h.detach()
            h_handle = layers[blk].register_forward_pre_hook(_cap)
            _ = model(input_ids=inp_c, attention_mask=am_c, use_cache=False)
            h_handle.remove()
            hc = captured["h"]

            ml_p = max(len(x) for x in ph_seqs)
            mk = max(q_lens)
            d_llm = hc.shape[-1]
            inp_p = torch.full((B, ml_p), pad_id, dtype=torch.long, device=device)
            am_p = torch.zeros((B, ml_p), dtype=torch.long, device=device)
            li_p = torch.empty(B, dtype=torch.long, device=device)
            pt = torch.zeros((B, mk), dtype=torch.long, device=device)
            vm = torch.zeros((B, mk), dtype=torch.bool, device=device)
            vt = torch.zeros((B, mk, d_llm), dtype=torch.float32, device=device)
            for bi in range(B):
                L = len(ph_seqs[bi])
                K = q_lens[bi]
                inp_p[bi, :L] = torch.tensor(ph_seqs[bi], dtype=torch.long, device=device)
                am_p[bi, :L] = 1
                li_p[bi] = L - 1
                pt[bi, :K] = torch.arange(ph_q_starts[bi], ph_q_starts[bi] + K, device=device)
                vm[bi, :K] = True
                vt[bi, :K] = hc[bi, clean_q_starts[bi]:clean_q_starts[bi] + K, :].float()

            with BlockIntervention(
                model=model, block_idx=blk, boundary="input", mode="replace",
                positions=pt, values=vt, valid_mask=vm,
            ):
                logits = model(input_ids=inp_p, attention_mask=am_p, use_cache=False).logits[torch.arange(B, device=device), li_p, :].float()
            margins[st:en] = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
        return margins

    sn = [p["mol_neg"] for p in pairs]
    sp = [p["mol_pos"] for p in pairs]
    qt = [QUESTION_TEXT[p["target_prop"]] for p in pairs]
    qc = [QUESTION_TEXT[p["control_prop"]] for p in pairs]

    res = {}
    for blk in depths:
        mn = eval_post_mol_for_depth(blk, sn, qt)
        mp = eval_post_mol_for_depth(blk, sp, qt)
        cn = eval_post_mol_for_depth(blk, sn, qc)
        cp = eval_post_mol_for_depth(blk, sp, qc)
        res[str(blk)] = summarize_pair_margins(mn, mp, cn, cp, cgold)
        r = res[str(blk)]
        print(f"  [Post-Mol Readout Patch L={blk:2d}] flip={100*r['pair_flip_acc']:.1f}% dM={r['mean_margin_shift']:+.2f} dir={100*r['directional_acc']:.1f}%", flush=True)
    return res


def fit_orthogonal_procrustes_bridge(X_a: np.ndarray, X_b: np.ndarray, X_va: np.ndarray, X_vb: np.ndarray):
    """Centered orthogonal Procrustes bridge (Schönemann 1966 / StateBridge-style):
    min_{W^T W = I} || (X_a - mu_a) W - (X_b - mu_b) ||_F^2. Requires d_A == d_B."""
    t0 = time.time()
    X64 = np.asarray(X_a, dtype=np.float64)
    Y64 = np.asarray(X_b, dtype=np.float64)
    mu_x = X64.mean(axis=0, keepdims=True)
    mu_y = Y64.mean(axis=0, keepdims=True)
    M = (X64 - mu_x).T @ (Y64 - mu_y)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt
    fit_s = time.time() - t0
    br = AffineCrossModelBridge(alpha=0.0, max_rank=None)
    br.mu_x = mu_x
    br.mu_y = mu_y
    br.W = W
    pred_va = br.predict(X_va)
    val_r2 = float(heldout_r2_vs_mean(X_vb, pred_va, mu_y))
    return br, {"alpha": 0.0, "max_rank": -1, "val_r2": val_r2, "fit_seconds": fit_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--phase2-dir", type=str, required=True)
    ap.add_argument("--out-file", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    reg_dir = data_dir / "registry"
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(reg_dir / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(reg_dir / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy = json.load(f)

    test_pairs_raw = edit_data["test"]

    def _within_3d_cap(smi: str) -> bool:
        m = Chem.MolFromSmiles(smi)
        return (m is not None) and (m.GetNumAtoms() <= 256) and all(a.GetAtomicNum() > 1 for a in m.GetAtoms())

    distill_smis_raw = [s for s in pools["distill_pool"] if _within_3d_cap(s)][:5000]
    anchors_raw = [s for s in pools["bridge_anchors_5000"] if _within_3d_cap(s)][:1000]
    val_smis_raw = [r["smiles"] for r in anatomy["val"] if _within_3d_cap(r["smiles"])][:300]
    test_uniq_raw = sorted({p["mol_neg"] for p in test_pairs_raw} | {p["mol_pos"] for p in test_pairs_raw})

    results = {"block_a_causal_controls": {}, "block_b_bridge_and_budget_controls": {}}

    # =========================================================================
    # BLOCK A: Qwen3-8B Causal Injection-Window Controls
    # =========================================================================
    print("=== BLOCK A: Qwen3-8B Causal Injection-Window Controls ===", flush=True)
    q3_cfg = LLM_REGISTRY["qwen3_8b"]
    q3_model, q3_tok = load_llm_bf16(q3_cfg["path"], args.device)
    yes_q3, no_q3 = resolve_yes_no_token_ids(q3_tok)

    depths_6 = [0, 4, 8, 12, 18, 24]
    test_states_by_blk, valid_t, _ = extract_atom_states_batched(
        q3_model, q3_tok, test_uniq_raw, depths_6, device=args.device, batch_size=32
    )
    t_idx = {s: i for i, s in enumerate(test_uniq_raw)}
    test_pairs = [p for p in test_pairs_raw if valid_t[t_idx[p["mol_neg"]]] and valid_t[t_idx[p["mol_pos"]]]]

    # A1: Full continuous metrics (including directional_acc) for placeholder per-atom patching
    a1 = {}
    for blk in depths_6:
        ns = [test_states_by_blk[blk][t_idx[p["mol_neg"]]] for p in test_pairs]
        ps = [test_states_by_blk[blk][t_idx[p["mol_pos"]]] for p in test_pairs]
        ev = eval_atom_patched_pairs_batched(q3_model, q3_tok, test_pairs, ns, ps, blk, yes_q3, no_q3, args.device, 32)
        dm = np.array(ev["per_pair_margin_shift"], dtype=np.float64)
        a1[str(blk)] = {
            "pair_flip_acc": ev["pair_flip_acc"],
            "directional_acc": float(np.mean(dm > 0.0)),
            "mean_margin_shift": ev["mean_margin_shift"],
            "median_margin_shift": float(np.median(dm)),
            "target_auroc": ev["target_auroc"],
            "target_bacc": ev["target_bacc"],
            "control_acc": ev["control_acc"],
        }
        print(f"  [Placeholder Atom Patch L={blk:2d}] flip={100*ev['pair_flip_acc']:.1f}% dir={100*np.mean(dm>0):.1f}% dM={ev['mean_margin_shift']:+.2f} AUROC={ev['target_auroc']:.3f}", flush=True)
    results["block_a_causal_controls"]["placeholder_atom_patching"] = a1

    # A2: Real-SMILES Molecule-Span Ablation (Necessity curve)
    results["block_a_causal_controls"]["real_smiles_mol_ablation"] = run_real_smiles_clean_and_ablation(
        q3_model, q3_tok, test_pairs, depths_6, yes_q3, no_q3, args.device, batch_size=32
    )

    # A3: Post-Molecule (Question + Readout) Patching Recovery
    results["block_a_causal_controls"]["post_mol_readout_patching"] = run_post_mol_readout_patching(
        q3_model, q3_tok, test_pairs, [8, 12, 18, 24], yes_q3, no_q3, args.device, batch_size=16
    )

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    # Extract Qwen3@L8 anchor + val states before freeing Qwen3
    print("\n=== Extracting Qwen3@L8 Anchor & Val States for Block B ===", flush=True)
    q3_anc_at, q3_anc_ok, _ = extract_atom_states_batched(q3_model, q3_tok, anchors_raw, [8], args.device, 32)
    q3_val_at, q3_val_ok, _ = extract_atom_states_batched(q3_model, q3_tok, val_smis_raw, [8], args.device, 32)

    del q3_model
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # BLOCK B: Bridge Comparison (Procrustes vs Full-Rank vs Trunc-SVD) + DirectMLP(N=5,000)
    # =========================================================================
    print("\n=== BLOCK B: Bridge Comparison & 5k Target Upper Bound (Qwen3@L8 -> Llama-3.1@L4, 3D Uni-Mol) ===", flush=True)
    enc_cache_dir = Path(args.phase2_dir) / "enc_caches"
    cls_dist_r, atoms_dist_r, d_mol = encode_molecules_cached("unimol_3d", distill_smis_raw, enc_cache_dir / "unimol_3d_distill_5000_fp32.npz", args.device)
    cls_val_r, atoms_val_r, _ = encode_molecules_cached("unimol_3d", val_smis_raw, enc_cache_dir / "unimol_3d_val300_fp32.npz", args.device)
    cls_te_r, atoms_te_r, _ = encode_molecules_cached("unimol_3d", test_uniq_raw, enc_cache_dir / "unimol_3d_testuniq_fp32.npz", args.device)
    atoms_dist_r = align_encoder_atoms_to_rdkit(distill_smis_raw, atoms_dist_r, "unimol_3d")
    atoms_val_r = align_encoder_atoms_to_rdkit(val_smis_raw, atoms_val_r, "unimol_3d")
    atoms_te_r = align_encoder_atoms_to_rdkit(test_uniq_raw, atoms_te_r, "unimol_3d")

    l_cfg = LLM_REGISTRY["llama31_8b"]
    l_model, l_tok = load_llm_bf16(l_cfg["path"], args.device)
    yes_l, no_l = resolve_yes_no_token_ids(l_tok)

    # Load saved 3D MolGraft (Align) source projector
    proj_path = Path(args.phase2_dir) / "unimol_3d" / "atom_proj_qwen3_8b_molgraft_atom_align_only.pt"
    proj_src = AtomContextualProjector(d_mol=d_mol, d_llm=4096, d_latent=512, n_heads=8, use_self_attn=True).to(args.device)
    proj_src.load_state_dict(torch.load(proj_path, map_location=args.device))
    proj_src.eval()

    pred_q3_test = predict_atom_states(proj_src, cls_te_r, atoms_te_r, args.device)
    pred_q3_map = {s: pred_q3_test[i] for i, s in enumerate(test_uniq_raw)}

    # Extract Llama-3.1@L4 states for anchors (1000), val (300), and full 5000 distill
    t0 = time.time()
    l_anc_at, l_anc_ok, _ = extract_atom_states_batched(l_model, l_tok, anchors_raw, [4], args.device, 32)
    l_val_at, l_val_ok, _ = extract_atom_states_batched(l_model, l_tok, val_smis_raw, [4], args.device, 32)
    l_dist_at, l_dist_ok, _ = extract_atom_states_batched(l_model, l_tok, distill_smis_raw, [4], args.device, 32)
    print(f"  Extracted Llama-3.1@L4 states: anc={sum(l_anc_ok)}, val={sum(l_val_ok)}, dist={sum(l_dist_ok)} in {time.time()-t0:.1f}s", flush=True)

    anc_idx = [i for i in range(len(anchors_raw)) if q3_anc_ok[i] and l_anc_ok[i]]
    val_idx = [i for i in range(len(val_smis_raw)) if q3_val_ok[i] and l_val_ok[i]]
    Xa_val = np.concatenate([q3_val_at[8][i] for i in val_idx], axis=0)
    Xb_val = np.concatenate([l_val_at[4][i] for i in val_idx], axis=0)

    bridge_cmp = {}
    for N in [50, 200, 500, 1000]:
        sub = anc_idx[:N]
        Xa = np.concatenate([q3_anc_at[8][i] for i in sub], axis=0)
        Xb = np.concatenate([l_anc_at[4][i] for i in sub], axis=0)
        bridge_cmp[str(N)] = {"n_mols": len(sub), "n_atoms": int(Xa.shape[0])}

        b_svd, cfg_svd = fit_tuned_bridge(Xa, Xb, Xa_val, Xb_val, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), ranks=(None, 256, 512, 1024))
        b_full, cfg_full = fit_tuned_bridge(Xa, Xb, Xa_val, Xb_val, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), ranks=(None,))
        b_proc, cfg_proc = fit_orthogonal_procrustes_bridge(Xa, Xb, Xa_val, Xb_val)

        for name, (br, bcfg) in [
            ("molgraft_svd_ridge", (b_svd, cfg_svd)),
            ("full_rank_ridge", (b_full, cfg_full)),
            ("orthogonal_procrustes", (b_proc, cfg_proc)),
        ]:
            mapped = {s: br.predict(pred_q3_map[s]) for s in test_uniq_raw}
            ns = [mapped[p["mol_neg"]] for p in test_pairs]
            ps = [mapped[p["mol_pos"]] for p in test_pairs]
            ev = eval_atom_patched_pairs_batched(l_model, l_tok, test_pairs, ns, ps, 4, yes_l, no_l, args.device, 32)
            dm = np.array(ev["per_pair_margin_shift"], dtype=np.float64)
            bridge_cmp[str(N)][name] = {
                "pair_flip_acc": ev["pair_flip_acc"],
                "directional_acc": float(np.mean(dm > 0.0)),
                "mean_margin_shift": ev["mean_margin_shift"],
                "target_auroc": ev["target_auroc"],
                "control_acc": ev["control_acc"],
                "val_r2": float(bcfg["val_r2"]),
                "alpha": bcfg["alpha"],
                "max_rank": bcfg["max_rank"],
            }
            print(
                f"  [Bridge N={N:4d} | {name:21s}] flip={100*ev['pair_flip_acc']:4.1f}% ctrl={100*ev['control_acc']:4.1f}% "
                f"dM={ev['mean_margin_shift']:+5.2f} valR2={bcfg['val_r2']:.3f} alpha={bcfg['alpha']} rank={bcfg['max_rank']}",
                flush=True,
            )
    results["block_b_bridge_and_budget_controls"]["bridge_ablation_qwen3_to_llama31_3d"] = bridge_cmp

    # B2: Full-budget Target-Trained Upper Bound: DirectMLP (N=5,000, 20 epochs) on Llama-3.1@L4
    print("\n=== Training Direct Target Upper Bound (DirectMLP N=5,000, 20 epochs on Llama-3.1@L4) ===", flush=True)
    d_keep = [i for i, ok in enumerate(l_dist_ok) if ok]
    v_keep = [i for i, ok in enumerate(l_val_ok) if ok]
    t0 = time.time()
    proj_5k, train_info = train_atom_projector(
        l_model, l_tok,
        cls_dist_r[d_keep], [atoms_dist_r[i] for i in d_keep], [l_dist_at[4][i] for i in d_keep],
        cls_val_r[v_keep], [atoms_val_r[i] for i in v_keep], [l_val_at[4][i] for i in v_keep],
        block_idx=4, d_mol=d_mol, d_llm=4096, device=args.device,
        use_self_attn=True, use_kl=False, epochs=20, batch_size=32, lr=1e-3, seed=42,
    )
    train_s = time.time() - t0
    pred_l_5k = predict_atom_states(proj_5k, cls_te_r, atoms_te_r, args.device)
    pred_l_map = {s: pred_l_5k[i] for i, s in enumerate(test_uniq_raw)}
    ns = [pred_l_map[p["mol_neg"]] for p in test_pairs]
    ps = [pred_l_map[p["mol_pos"]] for p in test_pairs]
    ev_5k = eval_atom_patched_pairs_batched(l_model, l_tok, test_pairs, ns, ps, 4, yes_l, no_l, args.device, 32)
    dm_5k = np.array(ev_5k["per_pair_margin_shift"], dtype=np.float64)
    results["block_b_bridge_and_budget_controls"]["direct_target_5k_upper_bound_llama31_3d"] = {
        "n_train_mols": len(d_keep),
        "epochs": 20,
        "train_seconds": train_s,
        "pair_flip_acc": ev_5k["pair_flip_acc"],
        "directional_acc": float(np.mean(dm_5k > 0.0)),
        "mean_margin_shift": ev_5k["mean_margin_shift"],
        "target_auroc": ev_5k["target_auroc"],
        "control_acc": ev_5k["control_acc"],
        "train_info": train_info,
    }
    print(
        f"==> [Direct Target Projector N={len(d_keep)} on Llama-3.1@L4] "
        f"flip={100*ev_5k['pair_flip_acc']:.1f}% ctrl={100*ev_5k['control_acc']:.1f}% "
        f"dM={ev_5k['mean_margin_shift']:+.2f} train_s={train_s:.1f}s",
        flush=True,
    )

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved all reviewer controls to {out_file}", flush=True)


if __name__ == "__main__":
    main()
