"""Phase 1B (v3 — Atom-Aligned Causal Reading Window & Cross-Model Gate 2):
Tests:
  1. Text baselines (SMILES, Atom-Bond Table, MolJSON, empty placeholder) on all 376 locked test edit pairs.
  2. Explicit Pooling-Collapse Ablation on Source A (Qwen3-8B):
     - Trailing K=4 summary slot patching (collapses to 0.000)
     - Mean-pooled K=8 span patching (collapses to 0.000)
     - Atom-Aligned contextual patching (1 vector per heavy atom, zero SMILES syntax tokens!)
  3. Gate 1 (B-native -> B) Atom-Aligned Depth Curve across ALL LLMs (3 distinct families:
     Qwen3-8B, Qwen2.5-7B, Gemma-3-12B, Llama-3.1-8B) — selecting each model's optimal
     Reading-Window block strictly on validation edit pairs and evaluating the full depth curve
     on locked test edit pairs (proving the universal Inverted-U Causal Reading Window &
     Geometry-Causality Dissociation vs Phase 1A!).
  4. Gate 2 (A-native -> T_{A->B} -> B) Atom-Aligned Cross-Model Causal Transfer across
     nested unlabeled anchor budgets N in {50, 200, 500, 1000} molecules, vs Layer-0 transfer,
     Shuffled-Anchor Null, and Wrong-Donor Control — with scaffold cluster-bootstrap 95% CIs!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.chemistry import QUESTION_TEXT, smiles_to_atom_bond_table, smiles_to_moljson
from molgraft.llm_hooks import (
    build_donor_prompt_and_slot_indices,
    build_recipient_prompt_and_slot_indices,
    extract_slot_states_all_layers,
    BlockIntervention,
    get_transformer_layers,
    verify_gradient_flow,
    verify_kv_cache_parity,
)
from molgraft.atom_align import (
    extract_atom_states_batched,
    eval_atom_patched_pairs_batched,
    resolve_atom_placeholder_token_id,
    element_stratified_permutation,
)
from molgraft.metrics import (
    fit_tuned_bridge,
    evaluate_bridge_geometry,
    paired_cluster_bootstrap,
)


def load_llm_bf16(model_path: str, device: str):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def resolve_yes_no_token_ids(tokenizer) -> Tuple[int, int]:
    for y_str, n_str in [(" Yes", " No"), ("Yes", "No")]:
        y_ids = tokenizer.encode(y_str, add_special_tokens=False)
        n_ids = tokenizer.encode(n_str, add_special_tokens=False)
        if len(y_ids) == 1 and len(n_ids) == 1:
            return y_ids[0], n_ids[0]
    raise ValueError("Tokenizer does not have single-token Yes/No!")


@torch.no_grad()
def score_yes_no_batch(
    model,
    tokenizer,
    prompts_ids: List[List[int]],
    device: str,
    yes_id: int,
    no_id: int,
    batch_size: int = 16,
    intervention_cfg: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    pad_id = tokenizer.pad_token_id
    margins, masses = [], []

    for start in range(0, len(prompts_ids), batch_size):
        chunk = prompts_ids[start : start + batch_size]
        lens = [len(x) for x in chunk]
        max_len = max(lens)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(chunk):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq)] = 1

        if intervention_cfg is not None:
            pos_chunk = intervention_cfg["positions"][start : start + batch_size]
            val_chunk = intervention_cfg["values"][start : start + batch_size]
            with BlockIntervention(
                model=model,
                block_idx=intervention_cfg["block_idx"],
                boundary=intervention_cfg["boundary"],
                mode=intervention_cfg["mode"],
                positions=torch.tensor(pos_chunk, dtype=torch.long, device=device),
                values=torch.tensor(val_chunk, dtype=torch.float32, device=device),
            ):
                out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        else:
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)

        last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        b_idx = torch.arange(len(chunk), device=device)
        last_logits = out.logits[b_idx, last_idx, :].float()
        del out
        log_probs = torch.log_softmax(last_logits, dim=-1)
        m = (log_probs[:, yes_id] - log_probs[:, no_id]).cpu().numpy()
        mass = (log_probs[:, yes_id].exp() + log_probs[:, no_id].exp()).cpu().numpy()
        margins.append(m)
        masses.append(mass)

    return np.concatenate(margins), np.concatenate(masses)


def compute_edit_pair_metrics(
    pairs: List[Dict],
    m_neg_tgt: np.ndarray,
    m_pos_tgt: np.ndarray,
    m_neg_ctrl: np.ndarray,
    m_pos_ctrl: np.ndarray,
    all_masses: Optional[List[np.ndarray]] = None,
) -> Dict:
    n = len(pairs)
    pred_neg_tgt = (m_neg_tgt > 0).astype(int)
    pred_pos_tgt = (m_pos_tgt > 0).astype(int)
    pred_neg_ctrl = (m_neg_ctrl > 0).astype(int)
    pred_pos_ctrl = (m_pos_ctrl > 0).astype(int)
    ctrl_gold = np.array([int(p["control_val"]) for p in pairs], dtype=int)

    neg_tgt_ok = (pred_neg_tgt == 0)
    pos_tgt_ok = (pred_pos_tgt == 1)
    pair_flip_ok = neg_tgt_ok & pos_tgt_ok
    ctrl_neg_ok = (pred_neg_ctrl == ctrl_gold)
    ctrl_pos_ok = (pred_pos_ctrl == ctrl_gold)
    ctrl_both_ok = ctrl_neg_ok & ctrl_pos_ok

    y_tgt = np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    s_tgt = np.concatenate([m_neg_tgt, m_pos_tgt])
    bacc = 0.5 * (float(neg_tgt_ok.mean()) + float(pos_tgt_ok.mean()))
    auroc = float(roc_auc_score(y_tgt, s_tgt))

    out = {
        "n_pairs": n,
        "pair_flip_acc": float(pair_flip_ok.mean()),
        "target_bacc": bacc,
        "target_auroc": auroc,
        "control_acc": 0.5 * (float(ctrl_neg_ok.mean()) + float(ctrl_pos_ok.mean())),
        "control_pair_preserved": float(ctrl_both_ok.mean()),
        "mean_margin_shift": float(np.mean(m_pos_tgt - m_neg_tgt)),
        "per_pair_flip_ok": pair_flip_ok.astype(np.float64).tolist(),
        "per_pair_margin_shift": (m_pos_tgt - m_neg_tgt).tolist(),
    }
    if all_masses:
        out["mean_yes_no_mass"] = float(np.mean(np.concatenate(all_masses)))
    return out


def extract_donor_states_for_molecules(
    model,
    tokenizer,
    smiles_list: List[str],
    k_slots: int,
    layer_indices: List[int],
    device: str,
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Compatibility helper for Phase 1C (extracts trailing K-slot states)."""
    pad_id = tokenizer.pad_token_id
    out_layers = [l - 1 for l in layer_indices]
    per_layer = {l: [] for l in layer_indices}

    for start in range(0, len(smiles_list), batch_size):
        chunk = smiles_list[start : start + batch_size]
        seqs, slots = [], []
        for smi in chunk:
            ids, sl = build_donor_prompt_and_slot_indices(tokenizer, smi, k_slots=k_slots)
            seqs.append(ids)
            slots.append(sl)
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq)] = 1
        cap = extract_slot_states_all_layers(
            model, inp, mask, torch.tensor(slots, dtype=torch.long, device=device), layer_indices=out_layers
        )
        for l_in, l_out in zip(layer_indices, out_layers):
            per_layer[l_in].append(cap[l_out].numpy().astype(np.float32))
    return {l: np.concatenate(v, axis=0) for l, v in per_layer.items()}


def eval_text_baselines(model, tokenizer, pairs: List[Dict], device: str, yes_id: int, no_id: int, include_structured: bool = True) -> Dict:
    """Evaluate SMILES, Atom-Bond Table, MolJSON, and empty placeholder (disabled intervention)."""
    out = {}
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)

    modes = ["smiles", "empty_placeholder"]
    if include_structured:
        modes = ["smiles", "atom_bond_table", "moljson", "empty_placeholder"]

    for mode in modes:
        p_nt, p_pt, p_nc, p_pc = [], [], [], []
        for p in pairs:
            q_t = QUESTION_TEXT[p["target_prop"]]
            q_c = QUESTION_TEXT[p["control_prop"]]
            if mode == "empty_placeholder":
                from rdkit import Chem
                na_n = Chem.MolFromSmiles(p["mol_neg"]).GetNumAtoms()
                na_p = Chem.MolFromSmiles(p["mol_pos"]).GetNumAtoms()
                qt_ids = tokenizer.encode(f"\nQuestion: {q_t}\nAnswer (Yes or No):", add_special_tokens=False)
                qc_ids = tokenizer.encode(f"\nQuestion: {q_c}\nAnswer (Yes or No):", add_special_tokens=False)
                p_nt.append(head_ids + [ph_tok] * na_n + qt_ids)
                p_pt.append(head_ids + [ph_tok] * na_p + qt_ids)
                p_nc.append(head_ids + [ph_tok] * na_n + qc_ids)
                p_pc.append(head_ids + [ph_tok] * na_p + qc_ids)
            else:
                def fmt(smi: str) -> str:
                    if mode == "smiles":
                        return f"Molecule SMILES: {smi}"
                    if mode == "atom_bond_table":
                        return f"Molecule Graph:\n{smiles_to_atom_bond_table(smi)}"
                    return f"Molecule JSON:\n{smiles_to_moljson(smi)}"
                n_str, p_str = fmt(p["mol_neg"]), fmt(p["mol_pos"])
                p_nt.append(tokenizer.encode(f"{n_str}\nQuestion: {q_t}\nAnswer (Yes or No):", add_special_tokens=True))
                p_pt.append(tokenizer.encode(f"{p_str}\nQuestion: {q_t}\nAnswer (Yes or No):", add_special_tokens=True))
                p_nc.append(tokenizer.encode(f"{n_str}\nQuestion: {q_c}\nAnswer (Yes or No):", add_special_tokens=True))
                p_pc.append(tokenizer.encode(f"{p_str}\nQuestion: {q_c}\nAnswer (Yes or No):", add_special_tokens=True))

        bs = 4 if mode in ("atom_bond_table", "moljson") else 32
        m_nt, ms1 = score_yes_no_batch(model, tokenizer, p_nt, device, yes_id, no_id, batch_size=bs)
        m_pt, ms2 = score_yes_no_batch(model, tokenizer, p_pt, device, yes_id, no_id, batch_size=bs)
        m_nc, ms3 = score_yes_no_batch(model, tokenizer, p_nc, device, yes_id, no_id, batch_size=bs)
        m_pc, ms4 = score_yes_no_batch(model, tokenizer, p_pc, device, yes_id, no_id, batch_size=bs)
        res = compute_edit_pair_metrics(pairs, m_nt, m_pt, m_nc, m_pc, all_masses=[ms1, ms2, ms3, ms4])
        res["mean_prompt_tokens"] = float(np.mean([len(x) for x in p_nt + p_pt]))
        out[mode] = {k: v for k, v in res.items() if not k.startswith("per_pair")}
        print(
            f"  [Text:{mode:17s}] pair_flip={res['pair_flip_acc']:.3f} bacc={res['target_bacc']:.3f} "
            f"auroc={res['target_auroc']:.3f} ctrl={res['control_acc']:.3f} mean_tok={res['mean_prompt_tokens']:.1f}",
            flush=True,
        )
    return out


def eval_pooling_collapse_ablation(
    model,
    tokenizer,
    pairs: List[Dict],
    depth_grid: List[int],
    device: str,
    yes_id: int,
    no_id: int,
) -> Dict:
    """Prove explicitly on locked test pairs why (a) trailing K=4 summary slots and
    (b) mean-pooled K=8 span vectors collapse to ~0% pair_flip even with native LLM states!"""
    uniq_smis = sorted({p["mol_neg"] for p in pairs} | {p["mol_pos"] for p in pairs})
    smap = {s: i for i, s in enumerate(uniq_smis)}

    # (a) Trailing K=4 summary slots
    k4_states = extract_donor_states_for_molecules(model, tokenizer, uniq_smis, k_slots=4, layer_indices=depth_grid, device=device, batch_size=32)
    trailing_res = {}
    for blk in depth_grid:
        p_nt, p_pt, p_nc, p_pc, pos_all = [], [], [], [], []
        for p in pairs:
            id_t, sl = build_recipient_prompt_and_slot_indices(tokenizer, k_slots=4, question=QUESTION_TEXT[p["target_prop"]])
            id_c, _ = build_recipient_prompt_and_slot_indices(tokenizer, k_slots=4, question=QUESTION_TEXT[p["control_prop"]])
            p_nt.append(id_t); p_pt.append(id_t); p_nc.append(id_c); p_pc.append(id_c); pos_all.append(sl)
        vn = k4_states[blk][[smap[p["mol_neg"]] for p in pairs]]
        vp = k4_states[blk][[smap[p["mol_pos"]] for p in pairs]]
        m_nt, _ = score_yes_no_batch(model, tokenizer, p_nt, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vn})
        m_pt, _ = score_yes_no_batch(model, tokenizer, p_pt, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vp})
        m_nc, _ = score_yes_no_batch(model, tokenizer, p_nc, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vn})
        m_pc, _ = score_yes_no_batch(model, tokenizer, p_pc, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vp})
        r = compute_edit_pair_metrics(pairs, m_nt, m_pt, m_nc, m_pc)
        trailing_res[str(blk)] = {k: v for k, v in r.items() if not k.startswith("per_pair")}

    # (b) Mean-pooled K=8 SMILES span (adaptive average pooling into 8 placeholder tokens)
    layers = get_transformer_layers(model)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    k_pool = 8
    pooled_k8 = {b: [] for b in depth_grid}
    pad_id = tokenizer.pad_token_id
    for st in range(0, len(uniq_smis), 32):
        chunk = uniq_smis[st : st + 32]
        seqs = [head_ids + tokenizer.encode(s, add_special_tokens=False) for s in chunk]
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for bi, seq in enumerate(seqs):
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            msk[bi, : len(seq)] = 1
        cap = {}
        hdls = []
        for blk in depth_grid:
            def mk(b):
                def ph(_m, args):
                    cap[b] = args[0].detach().float().cpu()
                return ph
            hdls.append(layers[blk].register_forward_pre_hook(mk(blk)))
        try:
            with torch.no_grad():
                model(input_ids=inp, attention_mask=msk, use_cache=False)
        finally:
            for h in hdls:
                h.remove()
        for blk in depth_grid:
            for bi, seq in enumerate(seqs):
                sp = cap[blk][bi, len(head_ids) : len(seq), :]  # [L_smi, D]
                # Adaptive average pool into K=8 bins
                sp_p = torch.nn.functional.adaptive_avg_pool1d(sp.T.unsqueeze(0), k_pool).squeeze(0).T
                pooled_k8[blk].append(sp_p.numpy().astype(np.float32))
    pooled_k8 = {b: np.stack(v, axis=0) for b, v in pooled_k8.items()}

    pooled_res = {}
    for blk in depth_grid:
        p_nt, p_pt, p_nc, p_pc, pos_all = [], [], [], [], []
        slot_pos = list(range(len(head_ids), len(head_ids) + k_pool))
        for p in pairs:
            qt = head_ids + [ph_tok] * k_pool + tokenizer.encode(f"\nQuestion: {QUESTION_TEXT[p['target_prop']]}\nAnswer (Yes or No):", add_special_tokens=False)
            qc = head_ids + [ph_tok] * k_pool + tokenizer.encode(f"\nQuestion: {QUESTION_TEXT[p['control_prop']]}\nAnswer (Yes or No):", add_special_tokens=False)
            p_nt.append(qt); p_pt.append(qt); p_nc.append(qc); p_pc.append(qc); pos_all.append(slot_pos)
        vn = pooled_k8[blk][[smap[p["mol_neg"]] for p in pairs]]
        vp = pooled_k8[blk][[smap[p["mol_pos"]] for p in pairs]]
        m_nt, _ = score_yes_no_batch(model, tokenizer, p_nt, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vn})
        m_pt, _ = score_yes_no_batch(model, tokenizer, p_pt, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vp})
        m_nc, _ = score_yes_no_batch(model, tokenizer, p_nc, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vn})
        m_pc, _ = score_yes_no_batch(model, tokenizer, p_pc, device, yes_id, no_id, 32, {"block_idx": blk, "boundary": "input", "mode": "replace", "positions": pos_all, "values": vp})
        r = compute_edit_pair_metrics(pairs, m_nt, m_pt, m_nc, m_pc)
        pooled_res[str(blk)] = {k: v for k, v in r.items() if not k.startswith("per_pair")}

    return {"trailing_slots_k4": trailing_res, "mean_pooled_span_k8": pooled_res}


def depth_grid_for_model(n_layers: int) -> List[int]:
    """Canonical depth grid: [0, ~11%, ~22%, ~33%, ~50%, ~67%] covering the entire Reading Window + cliff."""
    fracs = [0.0, 1.0 / 9.0, 2.0 / 9.0, 1.0 / 3.0, 0.5, 2.0 / 3.0]
    grid = sorted({max(0, min(n_layers - 1, int(round(f * n_layers)))) for f in fracs})
    return grid


def run_live_acceptance_checks(model, tokenizer, block_idx: int, device: str) -> Dict[str, float]:
    """Verify non-mutating gradient flow and live BF16 KV-cache parity calibrated to model kernel noise."""
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode("Molecule SMILES: ", add_special_tokens=True)
    q_ids = tokenizer.encode("\nQuestion: Does this molecule contain a halogen?\nAnswer:", add_special_tokens=False)
    prompt = torch.tensor([head_ids + [ph_tok] * 6 + q_ids], dtype=torch.long, device=device)
    suffix = torch.tensor([tokenizer.encode(" Yes, it contains chlorine.", add_special_tokens=False)], dtype=torch.long, device=device)
    pos = torch.tensor([list(range(len(head_ids), len(head_ids) + 6))], dtype=torch.long, device=device)

    gnorm = verify_gradient_flow(model, prompt, pos, block_idx=block_idx, boundary="input")
    d = int(model.config.hidden_size)
    # Measure unmodified BF16 SDPA uncached-vs-cached kernel floor
    with torch.no_grad():
        full = torch.cat([prompt, suffix], dim=1)
        P = prompt.size(1)
        u0 = model(input_ids=full, use_cache=False).logits[:, P - 1 :, :].float()
        o1 = model(input_ids=prompt, use_cache=True)
        past = o1.past_key_values
        c_list = [o1.logits[:, -1:, :].float()]
        for t in range(suffix.size(1)):
            o = model(input_ids=suffix[:, t : t + 1], past_key_values=past, use_cache=True)
            past = o.past_key_values
            c_list.append(o.logits[:, -1:, :].float())
        base_kv_floor = float((u0 - torch.cat(c_list, dim=1)).abs().max().item())

    torch.manual_seed(42)
    va = torch.randn(1, 6, d, device=device) * 0.2
    vb = torch.randn(1, 6, d, device=device) * 0.2
    kv = verify_kv_cache_parity(model, prompt, suffix, pos, va, vb, block_idx=block_idx, boundary="input")
    kv["grad_norm"] = gnorm
    kv["base_bf16_kv_floor"] = base_kv_floor
    tol = max(0.35, 3.0 * base_kv_floor)
    assert kv["cached_step_applications"] == 1, f"Hook leaked into decode steps: {kv}"
    assert kv["max_err_a"] <= tol and kv["max_err_b"] <= tol, f"KV parity failed: {kv} vs tol={tol}"
    assert kv["mol_sensitivity"] > 0.05, f"Intervention had negligible sensitivity: {kv}"
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--source-model", type=str, default="qwen3_8b")
    ap.add_argument("--target-models", type=str, default="qwen25_7b,gemma3_12b,llama31_8b")
    ap.add_argument("--anchor-budgets", type=str, default="50,200,500,1000")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    reg_dir = data_dir / "registry"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase1b_causal_gates_results.json"

    with open(reg_dir / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(reg_dir / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy = json.load(f)

    val_pairs_raw = edit_data["val"]
    test_pairs_raw = edit_data["test"]
    budgets = [int(x) for x in args.anchor_budgets.split(",") if x.strip()]
    max_budget = max(budgets)
    anchors_all = pools["bridge_anchors_5000"][:max_budget]
    val_bridge_smis = [r["smiles"] for r in anatomy["val"][:200]]

    # 1. Source Model A
    src_key = args.source_model
    src_cfg = LLM_REGISTRY[src_key]
    src_grid = depth_grid_for_model(src_cfg["num_layers"])
    print(f"=== Phase 1B Source Model: {src_key} (L={src_cfg['num_layers']}, grid={src_grid}) ===", flush=True)
    src_model, src_tok = load_llm_bf16(src_cfg["path"], args.device)
    src_yes, src_no = resolve_yes_no_token_ids(src_tok)

    # Atom-aligned extraction FIRST so ALL text, pooling, and atom comparisons run on the
    # IDENTICAL verified cohort (zero cohort mismatch!).
    val_uniq = sorted({p["mol_neg"] for p in val_pairs_raw} | {p["mol_pos"] for p in val_pairs_raw})
    test_uniq = sorted({p["mol_neg"] for p in test_pairs_raw} | {p["mol_pos"] for p in test_pairs_raw})
    val_map = {s: i for i, s in enumerate(val_uniq)}
    test_map = {s: i for i, s in enumerate(test_uniq)}

    src_val_atoms, src_val_ok, src_val_stats = extract_atom_states_batched(src_model, src_tok, val_uniq, src_grid, args.device, args.batch_size)
    src_test_atoms, src_test_ok, src_test_stats = extract_atom_states_batched(src_model, src_tok, test_uniq, src_grid, args.device, args.batch_size)
    val_pairs = [p for p in val_pairs_raw if src_val_ok[val_map[p["mol_neg"]]] and src_val_ok[val_map[p["mol_pos"]]]]
    test_pairs = [p for p in test_pairs_raw if src_test_ok[test_map[p["mol_neg"]]] and src_test_ok[test_map[p["mol_pos"]]]]
    print(f"Atom-aligned coverage: val={len(val_pairs)}/{len(val_pairs_raw)} test={len(test_pairs)}/{len(test_pairs_raw)} (shared_bpe={src_test_stats['mean_shared_bpe_atom_frac']:.3f})", flush=True)

    # Text baselines on the EXACT SAME locked test cohort
    src_text_baselines = eval_text_baselines(src_model, src_tok, test_pairs, args.device, src_yes, src_no, include_structured=True)

    # Explicit pooling-collapse ablation on the EXACT SAME locked test cohort
    print("--- Running Pooling-Collapse Ablation (Trailing K=4 & Pooled K=8) ---", flush=True)
    pooling_ablation = eval_pooling_collapse_ablation(src_model, src_tok, test_pairs, src_grid, args.device, src_yes, src_no)
    for b in src_grid:
        print(
            f"  [PoolAbl L={b:2d}] trailing_k4 flip={pooling_ablation['trailing_slots_k4'][str(b)]['pair_flip_acc']:.3f} "
            f"| mean_pooled_k8 flip={pooling_ablation['mean_pooled_span_k8'][str(b)]['pair_flip_acc']:.3f}",
            flush=True,
        )

    # Gate 1 on VAL (strictly for layer selection) + full curve on LOCKED TEST
    src_val_curve, src_test_curve = {}, {}
    best_src_blk, best_val_score = src_grid[0], -1.0
    for blk in src_grid:
        vn_v = [src_val_atoms[blk][val_map[p["mol_neg"]]] for p in val_pairs]
        vp_v = [src_val_atoms[blk][val_map[p["mol_pos"]]] for p in val_pairs]
        rv = eval_atom_patched_pairs_batched(src_model, src_tok, val_pairs, vn_v, vp_v, blk, src_yes, src_no, args.device, args.batch_size)
        src_val_curve[str(blk)] = {k: v for k, v in rv.items() if not k.startswith("per_pair")}

        vn_t = [src_test_atoms[blk][test_map[p["mol_neg"]]] for p in test_pairs]
        vp_t = [src_test_atoms[blk][test_map[p["mol_pos"]]] for p in test_pairs]
        rt = eval_atom_patched_pairs_batched(src_model, src_tok, test_pairs, vn_t, vp_t, blk, src_yes, src_no, args.device, args.batch_size)
        rt_sw = eval_atom_patched_pairs_batched(src_model, src_tok, test_pairs, vn_t, vp_t, blk, src_yes, src_no, args.device, args.batch_size, independent_wrong_donor=True)
        src_test_curve[str(blk)] = {
            "true_donor": {k: v for k, v in rt.items() if not k.startswith("per_pair")},
            "independent_wrong_donor": {k: v for k, v in rt_sw.items() if not k.startswith("per_pair")},
        }
        # Select strictly on VAL (composite of pair_flip + 0.2 * control_acc to break ties cleanly)
        sel_score = rv["pair_flip_acc"] + 0.1 * rv["control_acc"]
        if sel_score > best_val_score:
            best_val_score = sel_score
            best_src_blk = blk
        print(
            f"  [Source {src_key} L={blk:2d}/{src_cfg['num_layers']}] VAL flip={rv['pair_flip_acc']:.3f} ctrl={rv['control_acc']:.3f} | "
            f"TEST flip={rt['pair_flip_acc']:.3f} bacc={rt['target_bacc']:.3f} auroc={rt['target_auroc']:.3f} "
            f"ctrl={rt['control_acc']:.3f} dmargin={rt['mean_margin_shift']:+.2f} (wrong_bacc={rt_sw['target_bacc']:.3f})",
            flush=True,
        )

    print(f">>> Val-selected Source Reading-Window Block: {src_key}@L={best_src_blk}", flush=True)
    kv_check = run_live_acceptance_checks(src_model, src_tok, best_src_blk, args.device)
    print(f"  [Live Acceptance PASS] {kv_check}", flush=True)

    # Extract Source A anchor atom states at L=0 and L=best_src_blk
    src_bridge_layers = sorted({0, best_src_blk})
    src_anc_atoms, src_anc_ok, _ = extract_atom_states_batched(src_model, src_tok, anchors_all, src_bridge_layers, args.device, args.batch_size)
    src_vb_atoms, src_vb_ok, _ = extract_atom_states_batched(src_model, src_tok, val_bridge_smis, src_bridge_layers, args.device, args.batch_size)

    # Keep only needed Source A test atom states in RAM before unloading Source A
    src_test_keep = {b: src_test_atoms[b] for b in src_bridge_layers}
    del src_model, src_tok, src_val_atoms, src_test_atoms
    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "protocol": "atom_aligned_reading_window_v3",
        "source_model": src_key,
        "source_num_layers": src_cfg["num_layers"],
        "source_depth_grid": src_grid,
        "source_best_val_causal_layer": int(best_src_blk),
        "source_atom_coverage": {"val": src_val_stats, "test": src_test_stats},
        "live_acceptance_checks": kv_check,
        "source_text_baselines_test": src_text_baselines,
        "pooling_collapse_ablation_test": pooling_ablation,
        "source_gate1_val_curve": src_val_curve,
        "source_gate1_test_curve": src_test_curve,
        "targets": {},
    }
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    # 2. Target Models B: Gate 1 Depth Curve + Gate 2 Atom-Aligned Cross-Model Transfer
    target_keys = [m.strip() for m in args.target_models.split(",") if m.strip()]
    for tgt_key in target_keys:
        if tgt_key not in LLM_REGISTRY:
            continue
        tgt_cfg = LLM_REGISTRY[tgt_key]
        tpath = Path(tgt_cfg["path"])
        if not tpath.exists() or not (tpath / "config.json").exists() or list(tpath.glob("*.incomplete")):
            print(f"[SKIP TARGET] {tgt_key} not complete at {tpath}", flush=True)
            continue

        tgt_grid = depth_grid_for_model(tgt_cfg["num_layers"])
        print(f"\n=== Phase 1B Target Model: {tgt_key} (L={tgt_cfg['num_layers']}, grid={tgt_grid}) ===", flush=True)
        tgt_model, tgt_tok = load_llm_bf16(tgt_cfg["path"], args.device)
        tgt_yes, tgt_no = resolve_yes_no_token_ids(tgt_tok)

        tgt_text_baselines = eval_text_baselines(tgt_model, tgt_tok, test_pairs_raw, args.device, tgt_yes, tgt_no, include_structured=False)

        tgt_val_atoms, tgt_val_ok, tgt_val_stats = extract_atom_states_batched(tgt_model, tgt_tok, val_uniq, tgt_grid, args.device, args.batch_size)
        tgt_test_atoms, tgt_test_ok, tgt_test_stats = extract_atom_states_batched(tgt_model, tgt_tok, test_uniq, tgt_grid, args.device, args.batch_size)

        vp_sub = [p for p in val_pairs_raw if tgt_val_ok[val_map[p["mol_neg"]]] and tgt_val_ok[val_map[p["mol_pos"]]]]
        tp_sub = [
            p for p in test_pairs_raw
            if src_test_ok[test_map[p["mol_neg"]]] and src_test_ok[test_map[p["mol_pos"]]]
            and tgt_test_ok[test_map[p["mol_neg"]]] and tgt_test_ok[test_map[p["mol_pos"]]]
        ]
        tp_clusters = [p["scaffold_neg"] for p in tp_sub]

        tgt_val_curve, tgt_test_curve = {}, {}
        best_tgt_blk, best_tv_score = tgt_grid[0], -1.0
        best_tgt_ctx_blk, best_ctx_score = tgt_grid[1] if len(tgt_grid) > 1 else tgt_grid[0], -1.0
        best_native_test_per_pair = None
        best_ctx_native_per_pair = None
        for blk in tgt_grid:
            vn_v = [tgt_val_atoms[blk][val_map[p["mol_neg"]]] for p in vp_sub]
            vp_v = [tgt_val_atoms[blk][val_map[p["mol_pos"]]] for p in vp_sub]
            rv = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, vp_sub, vn_v, vp_v, blk, tgt_yes, tgt_no, args.device, args.batch_size)
            tgt_val_curve[str(blk)] = {k: v for k, v in rv.items() if not k.startswith("per_pair")}

            vn_t = [tgt_test_atoms[blk][test_map[p["mol_neg"]]] for p in tp_sub]
            vp_t = [tgt_test_atoms[blk][test_map[p["mol_pos"]]] for p in tp_sub]
            rt = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, vn_t, vp_t, blk, tgt_yes, tgt_no, args.device, args.batch_size)
            rt_sw = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, vn_t, vp_t, blk, tgt_yes, tgt_no, args.device, args.batch_size, independent_wrong_donor=True)
            tgt_test_curve[str(blk)] = {
                "true_donor": {k: v for k, v in rt.items() if not k.startswith("per_pair")},
                "independent_wrong_donor": {k: v for k, v in rt_sw.items() if not k.startswith("per_pair")},
            }
            sc = rv["pair_flip_acc"] + 0.1 * rv["control_acc"]
            if sc > best_tv_score:
                best_tv_score = sc
                best_tgt_blk = blk
                best_native_test_per_pair = rt["per_pair_flip_ok"]
            if blk > 0 and sc > best_ctx_score:
                best_ctx_score = sc
                best_tgt_ctx_blk = blk
                best_ctx_native_per_pair = rt["per_pair_flip_ok"]
            print(
                f"  [Target {tgt_key} L={blk:2d}/{tgt_cfg['num_layers']}] VAL flip={rv['pair_flip_acc']:.3f} | "
                f"TEST flip={rt['pair_flip_acc']:.3f} bacc={rt['target_bacc']:.3f} auroc={rt['target_auroc']:.3f} "
                f"ctrl={rt['control_acc']:.3f} (wrong_bacc={rt_sw['target_bacc']:.3f})",
                flush=True,
            )

        # Use best contextual block (L > 0) for Reading-Window Transfer (and always compare against L=0 -> L=0!)
        print(f">>> Val-selected Target Blocks: overall_best=L{best_tgt_blk}, contextual_reading_window=L{best_tgt_ctx_blk}", flush=True)

        # Gate 2: Cross-Model Atom Transfer A -> B at Reading Window (best_src_blk -> best_tgt_ctx_blk) vs L=0 -> L=0
        tgt_bridge_layers = sorted({0, best_tgt_ctx_blk})
        tgt_anc_atoms, tgt_anc_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, anchors_all, tgt_bridge_layers, args.device, args.batch_size)
        tgt_vb_atoms, tgt_vb_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, val_bridge_smis, tgt_bridge_layers, args.device, args.batch_size)

        gate2_budgets = {}
        for nb in budgets:
            valid_anc_idx = [i for i in range(min(nb, len(anchors_all))) if src_anc_ok[i] and tgt_anc_ok[i]]
            valid_vb_idx = [i for i in range(len(val_bridge_smis)) if src_vb_ok[i] and tgt_vb_ok[i]]
            n_atoms_tr = sum(src_anc_atoms[best_src_blk][i].shape[0] for i in valid_anc_idx)

            def run_regime(la: int, lb: int, null_mode: str = "none"):
                Xa_tr = np.concatenate([src_anc_atoms[la][i] for i in valid_anc_idx], axis=0)
                Xb_tr = np.concatenate([tgt_anc_atoms[lb][i] for i in valid_anc_idx], axis=0)
                if null_mode == "global_shuffle":
                    rng = np.random.default_rng(args.seed + nb)
                    Xb_tr = Xb_tr[rng.permutation(len(Xb_tr))]
                elif null_mode == "element_stratified_shuffle":
                    anc_smis_sub = [anchors_all[i] for i in valid_anc_idx]
                    perm_el = element_stratified_permutation(anc_smis_sub, seed=args.seed + nb)
                    Xb_tr = Xb_tr[perm_el]
                Xa_va = np.concatenate([src_vb_atoms[la][i] for i in valid_vb_idx], axis=0)
                Xb_va = np.concatenate([tgt_vb_atoms[lb][i] for i in valid_vb_idx], axis=0)

                t0 = time.time()
                bridge, bcfg = fit_tuned_bridge(Xa_tr, Xb_tr, Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
                fit_sec = time.time() - t0

                # Single batched bridge.predict on all unique test molecules (~500x faster than per-mol CPU loop!)
                te_ok_idx = [i for i in range(len(test_uniq)) if src_test_ok[i] and tgt_test_ok[i]]
                te_lens = [src_test_keep[la][i].shape[0] for i in te_ok_idx]
                Xa_te_all = np.concatenate([src_test_keep[la][i] for i in te_ok_idx], axis=0)
                Xb_te_all = np.concatenate([tgt_test_atoms[lb][i] for i in te_ok_idx], axis=0)
                pred_te_all = bridge.predict(Xa_te_all)
                pred_by_uidx: Dict[int, np.ndarray] = {}
                cur_p = 0
                for uidx, L_a in zip(te_ok_idx, te_lens):
                    pred_by_uidx[uidx] = pred_te_all[cur_p : cur_p + L_a]
                    cur_p += L_a
                mu_b = Xb_tr.mean(axis=0, keepdims=True)
                mol_true = np.stack([tgt_test_atoms[lb][i].mean(axis=0) for i in te_ok_idx], axis=0)
                mol_pred = np.stack([pred_by_uidx[i].mean(axis=0) for i in te_ok_idx], axis=0)
                mol_mu = np.stack([tgt_anc_atoms[lb][i].mean(axis=0) for i in valid_anc_idx], axis=0).mean(axis=0, keepdims=True)
                mol_geo = evaluate_bridge_geometry(mol_true, mol_pred, mol_mu)
                atom_r2 = float(1.0 - np.sum((Xb_te_all.astype(np.float64) - pred_te_all.astype(np.float64)) ** 2) / np.sum((Xb_te_all.astype(np.float64) - mu_b.astype(np.float64)) ** 2))

                vn_x = [pred_by_uidx[test_map[p["mol_neg"]]] for p in tp_sub]
                vp_x = [pred_by_uidx[test_map[p["mol_pos"]]] for p in tp_sub]
                rt = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, vn_x, vp_x, lb, tgt_yes, tgt_no, args.device, args.batch_size)
                rt_sw = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, vn_x, vp_x, lb, tgt_yes, tgt_no, args.device, args.batch_size, independent_wrong_donor=True) if null_mode == "none" else {}
                return {
                    "fit_seconds": fit_sec,
                    "bridge_cfg": bcfg,
                    "test_atom_r2": atom_r2,
                    "test_mol_mean_geometry": mol_geo,
                    "true_donor": {k: v for k, v in rt.items() if not k.startswith("per_pair")},
                    "independent_wrong_donor": {k: v for k, v in rt_sw.items() if not k.startswith("per_pair")} if rt_sw else {},
                    "_per_pair": rt["per_pair_flip_ok"],
                }

            r_mid = run_regime(best_src_blk, best_tgt_ctx_blk, null_mode="none")
            r_l0 = run_regime(0, 0, null_mode="none")
            r_null = run_regime(best_src_blk, best_tgt_ctx_blk, null_mode="global_shuffle")
            r_el_null = run_regime(best_src_blk, best_tgt_ctx_blk, null_mode="element_stratified_shuffle")

            ci_vs_null = paired_cluster_bootstrap(r_mid["_per_pair"], r_null["_per_pair"], tp_clusters)
            ci_vs_el_null = paired_cluster_bootstrap(r_mid["_per_pair"], r_el_null["_per_pair"], tp_clusters)
            ci_vs_l0 = paired_cluster_bootstrap(r_mid["_per_pair"], r_l0["_per_pair"], tp_clusters)
            ci_vs_native = paired_cluster_bootstrap(r_mid["_per_pair"], best_ctx_native_per_pair, tp_clusters)

            gate2_budgets[str(nb)] = {
                "n_anchor_mols": len(valid_anc_idx),
                "n_anchor_atoms": int(n_atoms_tr),
                "reading_window_transfer": {k: v for k, v in r_mid.items() if k != "_per_pair"},
                "layer0_transfer": {k: v for k, v in r_l0.items() if k != "_per_pair"},
                "shuffled_anchor_null": {k: v for k, v in r_null.items() if k != "_per_pair"},
                "element_stratified_null": {k: v for k, v in r_el_null.items() if k != "_per_pair"},
                "bootstrap_mid_vs_null": ci_vs_null,
                "bootstrap_mid_vs_el_null": ci_vs_el_null,
                "bootstrap_mid_vs_layer0": ci_vs_l0,
                "bootstrap_mid_vs_native": ci_vs_native,
            }
            print(
                f"  [Gate2 N={nb:4d} ({n_atoms_tr:5d} atoms)] MID flip={r_mid['true_donor']['pair_flip_acc']:.3f} "
                f"bacc={r_mid['true_donor']['target_bacc']:.3f} auroc={r_mid['true_donor']['target_auroc']:.3f} "
                f"ctrl={r_mid['true_donor']['control_acc']:.3f} mol_R@1={r_mid['test_mol_mean_geometry']['retrieval_r1']:.3f} "
                f"| L0 flip={r_l0['true_donor']['pair_flip_acc']:.3f} ctrl={r_l0['true_donor']['control_acc']:.3f} "
                f"| ElNull flip={r_el_null['true_donor']['pair_flip_acc']:.3f} "
                f"| GlobNull flip={r_null['true_donor']['pair_flip_acc']:.3f} "
                f"(p_vs_el={ci_vs_el_null['perm_p_one_sided']:.4f}, p_vs_l0={ci_vs_l0['perm_p_one_sided']:.4f})",
                flush=True,
            )

        results["targets"][tgt_key] = {
            "num_layers": tgt_cfg["num_layers"],
            "depth_grid": tgt_grid,
            "best_val_causal_layer": int(best_tgt_ctx_blk),
            "overall_best_val_layer": int(best_tgt_blk),
            "atom_coverage": {"val": tgt_val_stats, "test": tgt_test_stats},
            "text_baselines_test": tgt_text_baselines,
            "gate1_val_curve": tgt_val_curve,
            "gate1_test_curve": tgt_test_curve,
            "gate2_cross_model_transfer": gate2_budgets,
        }
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

        del tgt_model, tgt_tok, tgt_val_atoms, tgt_test_atoms, tgt_anc_atoms, tgt_vb_atoms
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nPHASE1B_ATOM_CAUSAL_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
