"""Programmatically dump every single verified number for the ACL 2027 paper
directly from the unmodified JSON results on disk. Zero hand transcription!
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(rel: str):
    with open(ROOT / rel) as f:
        return json.load(f)


def fmt_ms(vals, scale=1.0, dec=1):
    arr = np.asarray(vals, dtype=float) * scale
    return f"{arr.mean():.{dec}f}±{arr.std(ddof=0):.{dec}f}"


def main():
    print("================ 1. STRICT DISJOINT ANCHORS (2D & 3D) ================")
    for enc_lbl, rel in [
        ("2D MoleculeSTM", "results/phase2/moleculestm_2d/phase2_disjoint_anchors_results.json"),
        ("3D Uni-Mol",     "results/phase2/unimol_3d/phase2_disjoint_anchors_results.json"),
    ]:
        d = load(rel)
        print(f"\n[{enc_lbl}] overlap={d['anchor_distill_overlap']}, inter_draw={d['inter_draw_overlap']}")
        pos_margin = 0
        pos_ci = 0
        tot = 0
        for tgt in ("qwen25_7b", "gemma3_12b", "llama31_8b"):
            td = d["cross_model_transfer"][tgt]
            print(f"  Target={tgt} (L*={td['best_tgt_block']}):")
            for draw in ("draw_0", "draw_1"):
                row_items = []
                for b in ("50", "200", "500", "1000"):
                    r = td["draws"][draw]["budgets"][b]
                    a = r["molgraft_transfer"]["true_donor"]["pair_flip_acc"] * 100
                    k = r["molgraft_kl_transfer"]["true_donor"]["pair_flip_acc"] * 100
                    dr = r["direct_z_to_b_ridge"]["true_donor"]["pair_flip_acc"] * 100
                    el = r["element_stratified_null"]["true_donor"]["pair_flip_acc"] * 100
                    ci_dr = [r["bootstrap_mg_vs_ridge"]["ci_low"] * 100, r["bootstrap_mg_vs_ridge"]["ci_high"] * 100]
                    ci_el = [r["bootstrap_mg_vs_el_null"]["ci_low"] * 100, r["bootstrap_mg_vs_el_null"]["ci_high"] * 100]
                    tot += 2
                    if a > dr: pos_margin += 1
                    if a > el: pos_margin += 1
                    if ci_dr[0] > 0: pos_ci += 1
                    if ci_el[0] > 0: pos_ci += 1
                    row_items.append(
                        f"N={b}: al={a:.1f} kl={k:.1f} dr={dr:.1f}[{ci_dr[0]:+.1f},{ci_dr[1]:+.1f}] el={el:.1f}[{ci_el[0]:+.1f},{ci_el[1]:+.1f}]"
                    )
                print(f"    {draw}: " + " | ".join(row_items))
        print(f"  TOTAL [{enc_lbl}]: positive margins={pos_margin}/{tot}, positive 95% CIs={pos_ci}/{tot}")

    print("\n================ 2. CONTROLLED FIXED-UNI-MOL 3D COORD ABLATION ================")
    ca = load("results/phase2/unimol_3d/unimol_3d_coord_ablation_results.json")
    for k, v in ca["conformer_stats"].items():
        print(f"  Conformer [{k}]: n={v['n_molecules']}, etkdg={v['etkdg_success_count']} ({v['etkdg_success_rate']*100:.2f}%), ff_opt={v['forcefield_opt_success_count']} ({v['forcefield_opt_success_rate']*100:.2f}%), 2d_fb={v['fallback_2d_count']} ({v['fallback_2d_rate']*100:.2f}%)")
    print("  Phase 1C Probes (atom_align_rate=", ca["part_a_phase1c_probes"]["atom_alignment_rate"], "):")
    for t in ("esol", "qm9_mu", "qm9_gap_ev"):
        td = ca["part_a_phase1c_probes"]["tasks"][t]
        llm_lin = td["llm_late_layer_only"]["linear_test_rmse"]
        print(f"    {t:10s} (LLM late lin={llm_lin:.3f}):")
        for vname in ("3d_etkdg_mmff", "2d_flat_z0", "3d_noisy_1.5A"):
            vv = td["views"][vname]
            print(f"      {vname:14s}: rich_lin={vv['rich_encoder_only']['linear_test_rmse']:.3f}, rich_mlp={vv['rich_encoder_only']['mlp_test_rmse']:.3f}, comb_lin={vv['combined_late_plus_rich']['linear_test_rmse']:.3f}")
    pb = ca["part_b_phase2_replacement"]
    print("  Phase 2 Zero-shot saved 3D projector:")
    for vname, res in pb["source_zero_shot_3d_proj_sensitivity"].items():
        print(f"    {vname:14s}: flip={res['pair_flip_acc']*100:.1f}%, ctrl={res['control_acc']*100:.1f}%")
    print("  Phase 2 Matched retrain (Qwen3@L8):")
    for vname, res in pb["source_matched_training"].items():
        print(f"    {vname:14s}: flip={res['pair_flip_acc']*100:.1f}%, ctrl={res['control_acc']*100:.1f}%")
    for bk in ("source_bootstrap_3d_vs_2dflat", "source_bootstrap_3d_vs_noisy"):
        b = pb[bk]
        print(f"    {bk}: diff={b['diff']*100:+.2f}pp, CI=[{b['ci_low']*100:+.2f},{b['ci_high']*100:+.2f}], p={b['perm_p_one_sided']:.4f}")
    print("  Phase 2 Disjoint Llama-3.1@L4 transfer (N=1000):")
    for vname, res in pb["transfer_llama31_disjoint"]["views"].items():
        print(f"    {vname:14s}: flip={res['pair_flip_acc']*100:.1f}%, ctrl={res['control_acc']*100:.1f}%")
    for bk in ("transfer_bootstrap_3d_vs_2dflat", "transfer_bootstrap_3d_vs_noisy"):
        b = pb[bk]
        print(f"    {bk}: diff={b['diff']*100:+.2f}pp, CI=[{b['ci_low']*100:+.2f},{b['ci_high']*100:+.2f}], p={b['perm_p_one_sided']:.4f}")

    print("\n================ 3. PHASE 3 DOWNSTREAM (ALL MODELS & ENCODERS) ================")
    suites = [
        ("Qwen3-8B + 2D MoleculeNet", "results/phase3/qwen3_8b_moleculestm_2d/phase3_moleculenet_results.json"),
        ("Qwen3-8B + 2D QM9",         "results/phase3/qwen3_8b_moleculestm_2d/phase3_qm9_results.json"),
        ("Qwen3-8B + 3D MoleculeNet", "results/phase3/qwen3_8b_unimol_3d/phase3_moleculenet_results.json"),
        ("Qwen3-8B + 3D QM9",         "results/phase3/qwen3_8b_unimol_3d/phase3_qm9_results.json"),
        ("Llama-3.1-8B + 3D All",     "results/phase3/llama31_8b_unimol_3d/phase3_moleculenet_results.json"),
    ]
    for title, rel in suites:
        p = ROOT / rel
        if not p.exists():
            print(f"\n[{title}] MISSING")
            continue
        d = load(rel)
        base = d["general_nlp_base"]
        print(f"\n[{title}] mid_block={d['mid_block']} | Base ARC={base['arc_challenge_acc']*100:.2f}%, MMLU={base['mmlu_stratified_acc']*100:.2f}%")
        for t, rs in d["direct_encoder_mlp"].items():
            if "test_auroc" in rs[0]:
                print(f"  DirectMLP {t:10s}: AUROC={fmt_ms([r['test_auroc'] for r in rs], 100.0, 1)}")
            else:
                print(f"  DirectMLP {t:10s}: RMSE={fmt_ms([r['test_rmse'] for r in rs], 1.0, 3)}")
        for t, methods in d["llm_methods"].items():
            print(f"  Task={t}:")
            for m, runs in methods.items():
                if not runs:
                    continue
                rkey = [k for k in runs[0].keys() if "rand" in k.lower()][0]
                if "auroc" in runs[0]["test_metrics"]:
                    v_str = f"AUROC={fmt_ms([r['test_metrics']['auroc'] for r in runs], 100.0, 1)} LL={np.mean([r['test_metrics']['logloss'] for r in runs]):.3f} Rand={np.mean([r[rkey]['rand_auroc_mean'] for r in runs])*100:.1f}"
                else:
                    v_str = f"RMSE={fmt_ms([r['test_metrics']['rmse_all_imputed'] for r in runs], 1.0, 3)} Rand={np.mean([r[rkey]['rand_rmse_mean'] for r in runs]):.3f} wStd={np.mean([r[rkey]['within_molecule_pred_std'] for r in runs]):.3f}"
                nlps = [r["general_nlp_inactive_graft"] for r in runs if r.get("general_nlp_inactive_graft")]
                nlp_s = ""
                if nlps:
                    arcs = [x["arc_challenge_acc"] * 100 for x in nlps]
                    mmlus = [x["mmlu_stratified_acc"] * 100 for x in nlps]
                    nlp_s = f" | NLP({len(nlps)}s): ARC={fmt_ms(arcs, 1.0, 2)} (d={np.mean(arcs)-base['arc_challenge_acc']*100:+.2f}), MMLU={fmt_ms(mmlus, 1.0, 2)} (d={np.mean(mmlus)-base['mmlu_stratified_acc']*100:+.2f})"
                print(f"    {m:20s} ({len(runs)}s): {v_str}{nlp_s}")

    print("\n================ 4. PHASE 3B ChEBI-20 CAPTIONING (2D & 3D) ================")
    for title, rel in [
        ("ChEBI-20 2D", "results/phase3/chebi_qwen3_8b_moleculestm_2d/phase3b_chebi_captioning_results.json"),
        ("ChEBI-20 3D", "results/phase3/chebi_qwen3_8b_unimol_3d/phase3b_chebi_captioning_results.json"),
    ]:
        d = load(rel)
        print(f"\n[{title}]")
        for m, r in d["methods"].items():
            nlg = r["nlg_metrics"]
            fv = r["graph_verifiable_facts"]
            wd = r["nll_wrong_minus_true"]
            wds = f"{wd:+.5f}" if wd is not None else "None"
            print(f"  {m:16s}: B4={nlg['bleu4']*100:.2f} R1={nlg['rouge1']*100:.1f} RL={nlg['rougeL']*100:.1f} PredP={fv['micro_fact_precision']*100:.1f} PredR={fv['micro_fact_recall']*100:.1f} PredF1={fv['micro_fact_f1']*100:.1f} NLL={r['test_nll']:.3f} dWrong={wds}")

    print("\n================ 5. ROUTING CONTROLS, BRIDGE ABLATION & 5K TARGET UPPER BOUND ================")
    rc_path = ROOT / "results/phase2/reviewer_controls_results.json"
    if rc_path.exists():
        rc = load("results/phase2/reviewer_controls_results.json")
        cc = rc["block_a_causal_controls"]
        cl = cc["real_smiles_mol_ablation"]["clean_real_smiles"]
        print(f"  Clean real SMILES: flip={cl['pair_flip_acc']*100:.1f}% dir={cl['directional_acc']*100:.1f}% dm={cl['mean_margin_shift']:+.2f} AUROC={cl['target_auroc']:.3f}")
        for grp, dmap in [
            ("placeholder_atom_patching", cc["placeholder_atom_patching"]),
            ("real_smiles_mol_ablation", cc["real_smiles_mol_ablation"]["ablation_by_depth"]),
            ("post_mol_readout_patching", cc["post_mol_readout_patching"]),
        ]:
            print(f"  [{grp}]:")
            for L, r in dmap.items():
                print(f"    L={L:2s}: flip={r['pair_flip_acc']*100:5.1f}% dir={r['directional_acc']*100:5.1f}% dm={r['mean_margin_shift']:+5.2f} AUROC={r['target_auroc']:.3f}")
        bb = rc["block_b_bridge_and_budget_controls"]
        ba = bb["bridge_ablation_qwen3_to_llama31_3d"]
        print("  [Bridge Ablation: Qwen3@L8 -> Llama-3.1@L4, 3D]:")
        for b, bd in ba.items():
            parts = []
            for k in ("molgraft_svd_ridge", "full_rank_ridge", "orthogonal_procrustes"):
                r = bd[k]
                parts.append(f"{k}: flip={r['pair_flip_acc']*100:.1f}% dm={r['mean_margin_shift']:+.2f} R2={r['val_r2']:.3f}")
            print(f"    N={b:4s}: " + " | ".join(parts))
        dt = bb["direct_target_5k_upper_bound_llama31_3d"]
        print(f"  [Direct Target 5k Projector (Llama-3.1@L4, 3D)]: flip={dt['pair_flip_acc']*100:.1f}% ctrl={dt['control_acc']*100:.1f}% dir={dt['directional_acc']*100:.1f}% dm={dt['mean_margin_shift']:+.2f} AUROC={dt['target_auroc']:.3f} ({dt['train_seconds']:.1f}s)")

    print("\n================ 6. DEDICATED 6-DEPTH DOWNSTREAM SWEEP (FROZEN QWEN3 + 3D) ================")
    ds_path = ROOT / "results/phase3/qwen3_8b_unimol_3d/phase3_depth_sweep_results.json"
    if ds_path.exists():
        ds = load("results/phase3/qwen3_8b_unimol_3d/phase3_depth_sweep_results.json")
        for L in ("0", "4", "8", "12", "18", "27"):
            bace = [r["test_metrics"]["auroc"] for r in ds["tasks"]["bace"][L]["runs"]]
            bbbp = [r["test_metrics"]["auroc"] for r in ds["tasks"]["bbbp"][L]["runs"]]
            pair = [(a + b) / 2.0 for a, b in zip(bace, bbbp)]
            print(f"  L={L:2s}: BACE={fmt_ms(bace, 100.0, 1)} | BBBP={fmt_ms(bbbp, 100.0, 1)} | 2-Task Mean={fmt_ms(pair, 100.0, 1)}")


if __name__ == "__main__":
    main()
