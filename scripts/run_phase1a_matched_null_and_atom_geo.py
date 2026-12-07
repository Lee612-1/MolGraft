"""Phase 1A Supplement (Codex SAC #2):
1. Exact matched binned-permutation null on the SAME 13-covariate residualized
   canonical AND cross-spelling representations across all 6 cross-model pairs
   (using existing FP32 Phase 1A readout-slot caches, zero re-inference).
2. Atom-mean cross-family geometry at the EXACT causal Reading-Window layers
   (Qwen3-8B@L8, Qwen2.5-7B@L9, Gemma-3-12B@L16, Llama-3.1-8B@L10), directly
   bridging Phase 1A geometry to Phase 1B/2 causal atom-patch sites.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.metrics import (
    debiased_linear_cka,
    mutual_knn_alignment,
    residualize_out_confounds,
    binned_permutation_cka,
)
from molgraft.atom_align import extract_atom_states_batched

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_anatomy import build_confound_matrix, sanitize_json, load_llm_bf16, fingerprint_strings


def build_confound_matrix_for_smiles(recs: List[Dict], smiles_list: List[str], tok_counts: np.ndarray) -> np.ndarray:
    """Build 13-covariate confound matrix matching the exact spelling being residualized."""
    keys = ["heavy_atoms", "mol_wt", "num_rings", "n_C", "n_N", "n_O", "n_S", "n_F", "n_Cl", "n_Br", "n_I"]
    rows = []
    for r, smi, tc in zip(recs, smiles_list, tok_counts):
        d = r["descriptors"]
        rows.append([float(len(smi))] + [float(d[k]) for k in keys] + [float(tc)])
    return np.asarray(rows, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--models", type=str, default="qwen3_8b,qwen25_7b,gemma3_12b,llama31_8b")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--device", type=str, default="cuda:1")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    p1_dir = Path(args.phase1_dir)
    cache_dir = p1_dir / "caches"
    out_file = p1_dir / "phase1a_matched_null_atom_geo.json"

    with open(data_dir / "registry" / "anatomy_splits.json") as f:
        anatomy = json.load(f)
    with open(p1_dir / "phase1a_anatomy_results.json") as f:
        p1a = json.load(f)
    with open(p1_dir / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    train_recs = anatomy["train"][: args.n_train]
    test_recs = anatomy["test"]
    test_elig = np.array([r["cross_spelling_eligible"] for r in test_recs], dtype=bool)
    test_elig_recs = [r for r, ok in zip(test_recs, test_elig) if ok]

    size_bins_canon = [
        f"ha_{int(r['descriptors']['heavy_atoms'] // 3)}_ring_{int(r['descriptors']['num_rings'] > 0)}"
        for r in test_recs
    ]
    size_bins_xspell = [
        f"ha_{int(r['descriptors']['heavy_atoms'] // 3)}_ring_{int(r['descriptors']['num_rings'] > 0)}"
        for r in test_elig_recs
    ]

    # ------------------------------------------------------------------
    # PART A: Matched Residualized-CKA Permutation Null on Existing Caches
    # ------------------------------------------------------------------
    print("=== Part A: Exact Matched Residualized-CKA Permutation Null ===", flush=True)
    val_recs = anatomy["val"]
    splits_for_fp = {
        "train_canon": [r["smiles"] for r in train_recs],
        "val_canon": [r["smiles"] for r in val_recs],
        "val_rand_a": [r["rand_a"] if r["rand_a"] else r["smiles"] for r in val_recs],
        "val_rand_b": [r["rand_b"] if r["rand_b"] else r["smiles"] for r in val_recs],
        "test_canon": [r["smiles"] for r in test_recs],
        "test_rand_a": [r["rand_a"] if r["rand_a"] else r["smiles"] for r in test_recs],
        "test_rand_b": [r["rand_b"] if r["rand_b"] else r["smiles"] for r in test_recs],
    }
    fp_all = fingerprint_strings([f"{k}:{fingerprint_strings(v)}" for k, v in sorted(splits_for_fp.items())])
    loaded = {}
    for m in models:
        exact_cache = cache_dir / f"anatomy_fp32_{m}_k4_{fp_all}.npz"
        if not exact_cache.exists():
            raise FileNotFoundError(f"Exact fingerprint Phase 1A cache missing: {exact_cache}")
        loaded[m] = np.load(exact_cache)

    def get_v(m: str, sp: str, li: int) -> np.ndarray:
        return loaded[m][f"{sp}__L{li}"].astype(np.float64)

    part_a = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            pk_fwd = f"{ma}__vs__{mb}"
            pk_rev = f"{mb}__vs__{ma}"
            if pk_fwd in p1a["cross_model_pairs"]:
                pk = pk_fwd
                peak = p1a["cross_model_pairs"][pk_fwd]["val_selected_peak"]
                la, lb = int(peak["la"]), int(peak["lb"])
            elif pk_rev in p1a["cross_model_pairs"]:
                pk = pk_fwd
                peak = p1a["cross_model_pairs"][pk_rev]["val_selected_peak"]
                la, lb = int(peak["lb"]), int(peak["la"])
            else:
                raise KeyError(f"Neither {pk_fwd} nor {pk_rev} found in phase1a_anatomy_results.json")

            # Canonical 13-covariate residualization + EXACT matched permutation null
            Ca_tr = build_confound_matrix(train_recs, loaded[ma]["train_canon__tok_counts"])
            Ca_te = build_confound_matrix(test_recs, loaded[ma]["test_canon__tok_counts"])
            Cb_tr = build_confound_matrix(train_recs, loaded[mb]["train_canon__tok_counts"])
            Cb_te = build_confound_matrix(test_recs, loaded[mb]["test_canon__tok_counts"])

            _, Xa_te_res = residualize_out_confounds(
                get_v(ma, "train_canon", la), get_v(ma, "test_canon", la), Ca_tr, Ca_te
            )
            _, Xb_te_res = residualize_out_confounds(
                get_v(mb, "train_canon", lb), get_v(mb, "test_canon", lb), Cb_tr, Cb_te
            )
            cka_canon_res = debiased_linear_cka(Xa_te_res, Xb_te_res)
            null_canon_res_mu, null_canon_res_sd = binned_permutation_cka(
                Xa_te_res, Xb_te_res, size_bins_canon, n_perm=args.n_perm, seed=42
            )

            # Cross-spelling 13-covariate residualization + EXACT matched permutation null
            Ca_ra = build_confound_matrix_for_smiles(
                test_elig_recs,
                [r["rand_a"] for r in test_elig_recs],
                loaded[ma]["test_rand_a__tok_counts"][test_elig],
            )
            Cb_rb = build_confound_matrix_for_smiles(
                test_elig_recs,
                [r["rand_b"] for r in test_elig_recs],
                loaded[mb]["test_rand_b__tok_counts"][test_elig],
            )
            _, Xa_ra_res = residualize_out_confounds(
                get_v(ma, "train_canon", la), get_v(ma, "test_rand_a", la)[test_elig], Ca_tr, Ca_ra
            )
            _, Xb_rb_res = residualize_out_confounds(
                get_v(mb, "train_canon", lb), get_v(mb, "test_rand_b", lb)[test_elig], Cb_tr, Cb_rb
            )
            cka_xspell_res = debiased_linear_cka(Xa_ra_res, Xb_rb_res)
            null_xspell_res_mu, null_xspell_res_sd = binned_permutation_cka(
                Xa_ra_res, Xb_rb_res, size_bins_xspell, n_perm=args.n_perm, seed=42
            )

            part_a[pk] = {
                "val_selected_la": la,
                "val_selected_lb": lb,
                "cka_canon_raw": debiased_linear_cka(get_v(ma, "test_canon", la), get_v(mb, "test_canon", lb)),
                "cka_canon_residualized": cka_canon_res,
                "null_canon_residualized_mean": null_canon_res_mu,
                "null_canon_residualized_std": null_canon_res_sd,
                "cka_xspell_raw": debiased_linear_cka(
                    get_v(ma, "test_rand_a", la)[test_elig], get_v(mb, "test_rand_b", lb)[test_elig]
                ),
                "cka_xspell_residualized": cka_xspell_res,
                "null_xspell_residualized_mean": null_xspell_res_mu,
                "null_xspell_residualized_std": null_xspell_res_sd,
            }
            print(
                f"  [{pk} L{la}/L{lb}] CanonRes={cka_canon_res:.4f} (matched null={null_canon_res_mu:.4f}+/-{null_canon_res_sd:.4f}) | "
                f"XSpellRes={cka_xspell_res:.4f} (matched null={null_xspell_res_mu:.4f}+/-{null_xspell_res_sd:.4f})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART B: Atom-Mean Cross-Family Geometry at Exact Causal Layers L*
    # ------------------------------------------------------------------
    print("\n=== Part B: Atom-Mean Geometry at Exact Causal Reading-Window Layers ===", flush=True)
    causal_layers = {p1b["source_model"]: int(p1b["source_best_val_causal_layer"])}
    for tk, tv in p1b["targets"].items():
        causal_layers[tk] = int(tv["best_val_causal_layer"])

    tr_smis = [r["smiles"] for r in train_recs]
    te_smis = [r["smiles"] for r in test_recs]
    ra_smis = [r["rand_a"] if r["rand_a"] else r["smiles"] for r in test_recs]
    rb_smis = [r["rand_b"] if r["rand_b"] else r["smiles"] for r in test_recs]

    atom_means: Dict[str, Dict[str, np.ndarray]] = {}
    atom_oks: Dict[str, Dict[str, np.ndarray]] = {}
    tok_counts_atom: Dict[str, Dict[str, np.ndarray]] = {}

    for m in models:
        blk = causal_layers[m]
        cfg = LLM_REGISTRY[m]
        print(f"  Extracting atom-mean states for {m}@L{blk}...", flush=True)
        model, tok = load_llm_bf16(cfg["path"], args.device)
        d_llm = int(cfg["hidden_size"])
        atom_means[m] = {}
        atom_oks[m] = {}
        tok_counts_atom[m] = {}

        for sp_name, smis in [
            ("train_canon", tr_smis),
            ("test_canon", te_smis),
            ("test_rand_a", ra_smis),
            ("test_rand_b", rb_smis),
        ]:
            at_d, ok_l, _ = extract_atom_states_batched(model, tok, smis, [blk], device=args.device, batch_size=32)
            arr = np.zeros((len(smis), d_llm), dtype=np.float32)
            for idx, ok in enumerate(ok_l):
                if ok and at_d[blk][idx] is not None:
                    arr[idx] = at_d[blk][idx].mean(axis=0).astype(np.float32)
            atom_means[m][sp_name] = arr
            atom_oks[m][sp_name] = np.array(ok_l, dtype=bool)
            tok_counts_atom[m][sp_name] = np.array(
                [len(tok.encode(f"Molecule SMILES: {s}", add_special_tokens=True)) for s in smis],
                dtype=np.float64,
            )

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    part_b_intra = {}
    for m in models:
        ok_x = test_elig & atom_oks[m]["test_rand_a"] & atom_oks[m]["test_rand_b"]
        ha = atom_means[m]["test_rand_a"][ok_x].astype(np.float64)
        hb = atom_means[m]["test_rand_b"][ok_x].astype(np.float64)
        mu = atom_means[m]["train_canon"][atom_oks[m]["train_canon"]].astype(np.float64).mean(axis=0, keepdims=True)
        hac = ha - mu
        hbc = hb - mu
        hac /= np.maximum(np.linalg.norm(hac, axis=1, keepdims=True), 1e-12)
        hbc /= np.maximum(np.linalg.norm(hbc, axis=1, keepdims=True), 1e-12)
        sim = hac @ hbc.T
        part_b_intra[m] = {
            "causal_layer": causal_layers[m],
            "n_valid_xspell": int(ok_x.sum()),
            "atom_mean_xspell_cka": debiased_linear_cka(ha, hb),
            "atom_mean_xspell_r1": float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0]))),
        }
        print(
            f"  [Intra AtomMean {m}@L{causal_layers[m]}] N={int(ok_x.sum())} "
            f"xspell_CKA={part_b_intra[m]['atom_mean_xspell_cka']:.4f} R@1={part_b_intra[m]['atom_mean_xspell_r1']:.3f}",
            flush=True,
        )

    part_b_pairs = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            pk = f"{ma}__vs__{mb}"
            ok_tr = atom_oks[ma]["train_canon"] & atom_oks[mb]["train_canon"]
            ok_te = atom_oks[ma]["test_canon"] & atom_oks[mb]["test_canon"]
            ok_xs = test_elig & atom_oks[ma]["test_rand_a"] & atom_oks[mb]["test_rand_b"]

            Xa_tr = atom_means[ma]["train_canon"][ok_tr].astype(np.float64)
            Xb_tr = atom_means[mb]["train_canon"][ok_tr].astype(np.float64)
            Xa_te = atom_means[ma]["test_canon"][ok_te].astype(np.float64)
            Xb_te = atom_means[mb]["test_canon"][ok_te].astype(np.float64)
            Xa_ra = atom_means[ma]["test_rand_a"][ok_xs].astype(np.float64)
            Xb_rb = atom_means[mb]["test_rand_b"][ok_xs].astype(np.float64)

            tr_sub = [r for r, o in zip(train_recs, ok_tr) if o]
            te_sub = [r for r, o in zip(test_recs, ok_te) if o]
            xs_sub = [r for r, o in zip(test_recs, ok_xs) if o]
            bins_te = [f"ha_{int(r['descriptors']['heavy_atoms'] // 3)}_ring_{int(r['descriptors']['num_rings'] > 0)}" for r in te_sub]
            bins_xs = [f"ha_{int(r['descriptors']['heavy_atoms'] // 3)}_ring_{int(r['descriptors']['num_rings'] > 0)}" for r in xs_sub]

            Ca_tr = build_confound_matrix(tr_sub, tok_counts_atom[ma]["train_canon"][ok_tr])
            Cb_tr = build_confound_matrix(tr_sub, tok_counts_atom[mb]["train_canon"][ok_tr])
            Ca_te = build_confound_matrix(te_sub, tok_counts_atom[ma]["test_canon"][ok_te])
            Cb_te = build_confound_matrix(te_sub, tok_counts_atom[mb]["test_canon"][ok_te])
            Ca_ra = build_confound_matrix_for_smiles(xs_sub, [r["rand_a"] for r in xs_sub], tok_counts_atom[ma]["test_rand_a"][ok_xs])
            Cb_rb = build_confound_matrix_for_smiles(xs_sub, [r["rand_b"] for r in xs_sub], tok_counts_atom[mb]["test_rand_b"][ok_xs])

            _, Xa_te_res = residualize_out_confounds(Xa_tr, Xa_te, Ca_tr, Ca_te)
            _, Xb_te_res = residualize_out_confounds(Xb_tr, Xb_te, Cb_tr, Cb_te)
            _, Xa_ra_res = residualize_out_confounds(Xa_tr, Xa_ra, Ca_tr, Ca_ra)
            _, Xb_rb_res = residualize_out_confounds(Xb_tr, Xb_rb, Cb_tr, Cb_rb)

            cka_c = debiased_linear_cka(Xa_te, Xb_te)
            cka_x = debiased_linear_cka(Xa_ra, Xb_rb)
            cka_cr = debiased_linear_cka(Xa_te_res, Xb_te_res)
            cka_xr = debiased_linear_cka(Xa_ra_res, Xb_rb_res)
            ncr_mu, ncr_sd = binned_permutation_cka(Xa_te_res, Xb_te_res, bins_te, n_perm=args.n_perm, seed=42)
            nxr_mu, nxr_sd = binned_permutation_cka(Xa_ra_res, Xb_rb_res, bins_xs, n_perm=args.n_perm, seed=42)
            mknn_x = mutual_knn_alignment(Xa_ra, Xb_rb, k=10)

            part_b_pairs[pk] = {
                "la": causal_layers[ma],
                "lb": causal_layers[mb],
                "n_valid_canon": int(ok_te.sum()),
                "n_valid_xspell": int(ok_xs.sum()),
                "atom_mean_cka_canon": cka_c,
                "atom_mean_cka_xspell": cka_x,
                "atom_mean_cka_canon_residualized": cka_cr,
                "atom_mean_null_canon_res_mean": ncr_mu,
                "atom_mean_null_canon_res_std": ncr_sd,
                "atom_mean_cka_xspell_residualized": cka_xr,
                "atom_mean_null_xspell_res_mean": nxr_mu,
                "atom_mean_null_xspell_res_std": nxr_sd,
                "atom_mean_mutual_knn_xspell": mknn_x,
            }
            print(
                f"  [AtomMean {pk} L{causal_layers[ma]}/L{causal_layers[mb]}] "
                f"Canon={cka_c:.4f} XSpell={cka_x:.4f} | CanonRes={cka_cr:.4f} (null={ncr_mu:.4f}) | "
                f"XSpellRes={cka_xr:.4f} (null={nxr_mu:.4f}) | mKNN={mknn_x:.3f}",
                flush=True,
            )

    results = {
        "n_perm": args.n_perm,
        "readout_slot_matched_residualized_null": part_a,
        "causal_layer_atom_mean_intra": part_b_intra,
        "causal_layer_atom_mean_cross_family": part_b_pairs,
    }
    with open(out_file, "w") as f:
        json.dump(sanitize_json(results), f, indent=2, allow_nan=False)
    print(f"\nPHASE1A_MATCHED_NULL_AND_ATOM_GEO_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
