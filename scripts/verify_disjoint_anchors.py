"""Verify Phase 2 Cross-Model Atom Transfer under STRICT zero overlap between
source-projector distillation molecules (distill_pool[:5000]) and TWO independent
disjoint cross-model bridge anchor draws:
  - draw_0: eligible_pool[5000:6000]  (anchor_distill_overlap == 0)
  - draw_1: eligible_pool[6000:7000]  (anchor_distill_overlap == 0, draw_0 ∩ draw_1 == ∅)

Loads the already-trained frozen Source-A AtomContextualProjector checkpoints
(molgraft_atom_align_only & molgraft_atom_full) without any retraining, fits
T_{A->B} strictly on disjoint unseen anchors (N in {50, 200, 500, 1000}) for each
independent draw, and evaluates on all 376 locked scaffold-disjoint test edit pairs
across Qwen2.5-7B, Gemma-3-12B, and Llama-3.1-8B.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.metrics import evaluate_bridge_geometry, paired_cluster_bootstrap
from molgraft.models import AtomContextualProjector
from molgraft.atom_align import (
    extract_atom_states_batched,
    eval_atom_patched_pairs_batched,
    element_stratified_permutation,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16, resolve_yes_no_token_ids, fit_tuned_bridge
from run_phase2_replacement_and_transfer import encode_molecules_cached
from run_phase2_atom_transfer import (
    align_encoder_atoms_to_rdkit,
    predict_atom_states,
    predict_atom_list_fast,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--phase2-dir", type=str, required=True)
    ap.add_argument("--encoder", type=str, required=True, choices=["moleculestm_2d", "unimol_3d"])
    ap.add_argument("--source-model", type=str, default="qwen3_8b")
    ap.add_argument("--target-models", type=str, default="qwen25_7b,gemma3_12b,llama31_8b")
    ap.add_argument("--n-distill", type=int, default=5000)
    ap.add_argument("--anchor-budgets", type=str, default="50,200,500,1000")
    ap.add_argument("--n-draws", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    reg_dir = data_dir / "registry"
    p2_enc_dir = Path(args.phase2_dir) / args.encoder
    out_file = p2_enc_dir / "phase2_disjoint_anchors_results.json"

    with open(reg_dir / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(reg_dir / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy = json.load(f)
    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(p2_enc_dir / "phase2_atom_transfer_results.json") as f:
        p2_saved = json.load(f)
    saved_n_distill = int(p2_saved["n_distill"])
    if args.n_distill != saved_n_distill:
        raise ValueError(
            f"--n-distill ({args.n_distill}) must match saved Phase 2 projector n_distill ({saved_n_distill}) to guarantee zero overlap!"
        )

    def _within_atom_cap(smi: str) -> bool:
        if args.encoder != "unimol_3d":
            return True
        m = Chem.MolFromSmiles(smi)
        return (m is not None) and (m.GetNumAtoms() <= 256) and all(a.GetAtomicNum() > 1 for a in m.GetAtoms())

    eligible_pool = [s for s in pools["distill_pool"] if _within_atom_cap(s)]
    distill_set = set(eligible_pool[: args.n_distill])
    budgets = [int(x) for x in args.anchor_budgets.split(",") if x.strip()]
    max_budget = max(budgets)
    total_needed = args.n_draws * max_budget

    # Deduplicated unseen anchor pool strictly disjoint from distill_set!
    unseen_dedup: List[str] = []
    seen_u = set()
    for s in eligible_pool[args.n_distill :]:
        if s not in distill_set and s not in seen_u:
            seen_u.add(s)
            unseen_dedup.append(s)
            if len(unseen_dedup) >= total_needed:
                break

    assert len(unseen_dedup) == total_needed, f"Only {len(unseen_dedup)} disjoint anchors available (need {total_needed})!"
    assert len(distill_set.intersection(unseen_dedup)) == 0, "Disjoint anchor violation!"
    # Verify pairwise draw disjointness
    for d1 in range(args.n_draws):
        s1 = set(unseen_dedup[d1 * max_budget : (d1 + 1) * max_budget])
        for d2 in range(d1 + 1, args.n_draws):
            s2 = set(unseen_dedup[d2 * max_budget : (d2 + 1) * max_budget])
            assert len(s1.intersection(s2)) == 0, f"Overlap between draw {d1} and draw {d2}!"

    val_smis_raw = [r["smiles"] for r in anatomy["val"] if _within_atom_cap(r["smiles"])][:300]
    test_pairs_raw = edit_data["test"]
    test_uniq_raw = sorted({p["mol_neg"] for p in test_pairs_raw} | {p["mol_pos"] for p in test_pairs_raw})
    test_map_r = {s: i for i, s in enumerate(test_uniq_raw)}

    enc_cache_dir = Path(args.phase2_dir) / "enc_caches"
    cls_anc_r, atoms_anc_r, d_mol = encode_molecules_cached(
        args.encoder, unseen_dedup, enc_cache_dir / f"{args.encoder}_disjoint_anchors_{total_needed}_fp32.npz", args.device
    )
    cls_val_r, atoms_val_r, _ = encode_molecules_cached(
        args.encoder, val_smis_raw, enc_cache_dir / f"{args.encoder}_val300_fp32.npz", args.device
    )
    cls_te_r, atoms_te_r, _ = encode_molecules_cached(
        args.encoder, test_uniq_raw, enc_cache_dir / f"{args.encoder}_testuniq_fp32.npz", args.device
    )
    atoms_anc_r = align_encoder_atoms_to_rdkit(unseen_dedup, atoms_anc_r, args.encoder)
    atoms_val_r = align_encoder_atoms_to_rdkit(val_smis_raw, atoms_val_r, args.encoder)
    atoms_te_r = align_encoder_atoms_to_rdkit(test_uniq_raw, atoms_te_r, args.encoder)

    # Load Source A (Qwen3-8B) and extract states on all disjoint anchors + val + test
    src_key = args.source_model
    src_cfg = LLM_REGISTRY[src_key]
    best_src_blk = int(p1b["source_best_val_causal_layer"])
    d_src = int(src_cfg["hidden_size"])
    print(
        f"=== Disjoint-Anchor Verification [{args.encoder}] overlap=0 | n_draws={args.n_draws} x {max_budget} ===",
        flush=True,
    )

    src_model, src_tok = load_llm_bf16(src_cfg["path"], args.device)
    src_anc_at, src_anc_ok, _ = extract_atom_states_batched(src_model, src_tok, unseen_dedup, [best_src_blk], args.device, 32)
    src_val_at, src_val_ok, _ = extract_atom_states_batched(src_model, src_tok, val_smis_raw, [best_src_blk], args.device, 32)
    _, src_te_ok, _ = extract_atom_states_batched(src_model, src_tok, test_uniq_raw, [best_src_blk], args.device, 32)
    del src_model, src_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Load saved Source A projectors (align_only & full) and predict test atom states
    pred_te_by_var: Dict[str, List[np.ndarray]] = {}
    for vname in ["molgraft_atom_align_only", "molgraft_atom_full"]:
        ckpt = p2_enc_dir / f"atom_proj_{src_key}_{vname}.pt"
        proj = AtomContextualProjector(d_mol=d_mol, d_llm=d_src, d_latent=512, n_heads=8, use_self_attn=True).to(args.device)
        proj.load_state_dict(torch.load(ckpt, map_location=args.device, weights_only=True))
        proj.eval()
        pred_te_by_var[vname] = predict_atom_states(proj, cls_te_r, atoms_te_r, args.device)
        del proj
    torch.cuda.empty_cache()

    results = {
        "protocol": "disjoint_anchors_verification_v2_multidraw",
        "encoder": args.encoder,
        "source_model": src_key,
        "best_src_block": best_src_blk,
        "n_distill": args.n_distill,
        "n_draws": args.n_draws,
        "anchor_distill_overlap": 0,
        "inter_draw_overlap": 0,
        "cross_model_transfer": {},
    }

    for tgt_key in [t.strip() for t in args.target_models.split(",") if t.strip()]:
        tgt_cfg = LLM_REGISTRY[tgt_key]
        best_tgt_blk = int(p1b["targets"][tgt_key]["best_val_causal_layer"])
        print(f"\n=== Disjoint Transfer [{args.encoder}]: {src_key}@L{best_src_blk} -> {tgt_key}@L{best_tgt_blk} ===", flush=True)
        tgt_model, tgt_tok = load_llm_bf16(tgt_cfg["path"], args.device)
        tgt_yes, tgt_no = resolve_yes_no_token_ids(tgt_tok)

        tgt_anc_at, tgt_anc_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, unseen_dedup, [best_tgt_blk], args.device, 32)
        tgt_val_at, tgt_val_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, val_smis_raw, [best_tgt_blk], args.device, 32)
        tgt_te_at, tgt_te_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, test_uniq_raw, [best_tgt_blk], args.device, 32)

        tp_sub = [
            p for p in test_pairs_raw
            if src_te_ok[test_map_r[p["mol_neg"]]] and src_te_ok[test_map_r[p["mol_pos"]]]
            and tgt_te_ok[test_map_r[p["mol_neg"]]] and tgt_te_ok[test_map_r[p["mol_pos"]]]
        ]
        tp_clusters = [p["scaffold_neg"] for p in tp_sub]
        te_ok_i = [i for i in range(len(test_uniq_raw)) if src_te_ok[i] and tgt_te_ok[i]]
        vb_ok_i = [i for i in range(len(val_smis_raw)) if src_val_ok[i] and tgt_val_ok[i]]

        Xa_va = np.concatenate([src_val_at[best_src_blk][i] for i in vb_ok_i], axis=0)
        Xb_va = np.concatenate([tgt_val_at[best_tgt_blk][i] for i in vb_ok_i], axis=0)
        Za_va = np.concatenate([
            np.concatenate([atoms_val_r[i], np.broadcast_to(cls_val_r[i], atoms_val_r[i].shape)], axis=1)
            for i in vb_ok_i
        ], axis=0)
        z_te_cat = [
            np.concatenate([atoms_te_r[i], np.broadcast_to(cls_te_r[i], atoms_te_r[i].shape)], axis=1)
            for i in range(len(test_uniq_raw))
        ]

        tgt_out = {"best_tgt_block": best_tgt_blk, "n_test_pairs": len(tp_sub), "draws": {}}

        for draw_i in range(args.n_draws):
            off = draw_i * max_budget
            draw_res = {"anchor_slice": [args.n_distill + off, args.n_distill + off + max_budget], "budgets": {}}
            for nb in budgets:
                anc_ok_i = [i for i in range(off, off + nb) if src_anc_ok[i] and tgt_anc_ok[i]]
                n_atoms_tr = sum(src_anc_at[best_src_blk][i].shape[0] for i in anc_ok_i)

                def eval_pred_list(pred_B_list: List[np.ndarray], compute_wrong: bool = True):
                    pn = [pred_B_list[test_map_r[p["mol_neg"]]] for p in tp_sub]
                    pp = [pred_B_list[test_map_r[p["mol_pos"]]] for p in tp_sub]
                    rt = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, pn, pp, best_tgt_blk, tgt_yes, tgt_no, args.device, 32, swap_donor=False)
                    rsw = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_sub, pn, pp, best_tgt_blk, tgt_yes, tgt_no, args.device, 32, independent_wrong_donor=True) if compute_wrong else {}
                    mol_true = np.stack([tgt_te_at[best_tgt_blk][i].mean(axis=0) for i in te_ok_i], axis=0)
                    mol_pred = np.stack([pred_B_list[i].mean(axis=0) for i in te_ok_i], axis=0)
                    mol_mu = np.stack([tgt_anc_at[best_tgt_blk][i].mean(axis=0) for i in anc_ok_i], axis=0).mean(axis=0, keepdims=True)
                    mol_geo = evaluate_bridge_geometry(mol_true, mol_pred, mol_mu)
                    return {
                        "mol_mean_geometry": mol_geo,
                        "true_donor": {k: v for k, v in rt.items() if not k.startswith("per_pair")},
                        "wrong_donor": {k: v for k, v in rsw.items() if not k.startswith("per_pair")} if rsw else {},
                        "_per_pair": rt["per_pair_flip_ok"],
                    }

                Xa_tr = np.concatenate([src_anc_at[best_src_blk][i] for i in anc_ok_i], axis=0)
                Xb_tr = np.concatenate([tgt_anc_at[best_tgt_blk][i] for i in anc_ok_i], axis=0)

                br_mid, _ = fit_tuned_bridge(Xa_tr, Xb_tr, Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
                r_mg = eval_pred_list(predict_atom_list_fast(br_mid, pred_te_by_var["molgraft_atom_align_only"]), True)
                r_mg_kl = eval_pred_list(predict_atom_list_fast(br_mid, pred_te_by_var["molgraft_atom_full"]), False)

                anc_smis_sub = [unseen_dedup[i] for i in anc_ok_i]
                perm_el = element_stratified_permutation(anc_smis_sub, seed=args.seed + 1000 * draw_i + nb)
                br_el, _ = fit_tuned_bridge(Xa_tr, Xb_tr[perm_el], Xa_va, Xb_va, ranks=(None, 256, 512, 1024))
                r_el = eval_pred_list(predict_atom_list_fast(br_el, pred_te_by_var["molgraft_atom_align_only"]), False)

                Za_tr = np.concatenate([
                    np.concatenate([atoms_anc_r[i], np.broadcast_to(cls_anc_r[i], atoms_anc_r[i].shape)], axis=1)
                    for i in anc_ok_i
                ], axis=0)
                br_dr, _ = fit_tuned_bridge(Za_tr, Xb_tr, Za_va, Xb_va, ranks=(None, 128, 256, 512))
                r_dr = eval_pred_list(predict_atom_list_fast(br_dr, z_te_cat), True)

                draw_res["budgets"][str(nb)] = {
                    "n_anchor_mols": len(anc_ok_i),
                    "n_anchor_atoms": int(n_atoms_tr),
                    "molgraft_transfer": {k: v for k, v in r_mg.items() if k != "_per_pair"},
                    "molgraft_kl_transfer": {k: v for k, v in r_mg_kl.items() if k != "_per_pair"},
                    "direct_z_to_b_ridge": {k: v for k, v in r_dr.items() if k != "_per_pair"},
                    "element_stratified_null": {k: v for k, v in r_el.items() if k != "_per_pair"},
                    "bootstrap_mg_vs_ridge": paired_cluster_bootstrap(r_mg["_per_pair"], r_dr["_per_pair"], tp_clusters),
                    "bootstrap_mg_vs_el_null": paired_cluster_bootstrap(r_mg["_per_pair"], r_el["_per_pair"], tp_clusters),
                }
                print(
                    f"  [Disjoint draw={draw_i} {tgt_key} N={nb:4d}] Align={r_mg['true_donor']['pair_flip_acc']:.3f} "
                    f"KL={r_mg_kl['true_donor']['pair_flip_acc']:.3f} | DirRidge={r_dr['true_donor']['pair_flip_acc']:.3f} "
                    f"| ElNull={r_el['true_donor']['pair_flip_acc']:.3f}",
                    flush=True,
                )
            tgt_out["draws"][f"draw_{draw_i}"] = draw_res

        # Backward-compat alias for draw_0
        tgt_out["budgets"] = tgt_out["draws"]["draw_0"]["budgets"]
        results["cross_model_transfer"][tgt_key] = tgt_out
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)
        del tgt_model, tgt_tok, tgt_anc_at, tgt_val_at, tgt_te_at
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nDISJOINT_ANCHOR_VERIFICATION_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
