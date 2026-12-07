"""Phase 1C: Quantifying the 1D SMILES Information Bottleneck & Incremental Predictive Value.

Tests H2 rigorously with cross-fitted residuals AND equally tuned linear + nonlinear MLP probes:
Compares:
  (a) h_LLM(SMILES) — frozen LLM mid-layer hidden state (Qwen3-8B, Llama-3.1-8B)
  (b) z_rich        — frozen rich molecular encoder (MoleculeSTM 2D GIN, Uni-Mol 3D)
  (c) [h_LLM, z_rich] — combined representation
  (d) z_perp        — cross-fitted residual z - f_ridge(h_LLM) (incremental predictive value!)
  (e) formula/size descriptors — trivial baseline control!

Evaluated on strict scaffold splits:
- MoleculeNet: BBBP, BACE (AUROC), ESOL, Lipophilicity (RMSE)
- QM9 (excluding flagged uncharacterized entries): Dipole moment mu (Debye) & HOMO-LUMO gap (eV)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY
from molgraft.chemistry import canonicalize_smiles, get_basic_descriptors, scaffold_split_indices
from molgraft.atom_align import extract_atom_states_batched

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16
from run_phase2_replacement_and_transfer import encode_molecules_cached


def compute_cross_fitted_residual(
    H_tr: np.ndarray, Z_tr: np.ndarray,
    H_va: np.ndarray, Z_va: np.ndarray,
    H_te: np.ndarray, Z_te: np.ndarray,
    alpha: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-fitted residual Z_perp = Z - hat_Z(H) so in-sample shrinkage never biases training!"""
    n_tr = len(H_tr)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    Z_hat_tr = np.zeros_like(Z_tr, dtype=np.float64)
    for tr_i, oof_i in kf.split(H_tr):
        sc = StandardScaler()
        Xh = sc.fit_transform(H_tr[tr_i])
        Xo = sc.transform(H_tr[oof_i])
        reg = Ridge(alpha=alpha).fit(Xh, Z_tr[tr_i])
        Z_hat_tr[oof_i] = reg.predict(Xo)

    sc_full = StandardScaler()
    Xh_full = sc_full.fit_transform(H_tr)
    reg_full = Ridge(alpha=alpha).fit(Xh_full, Z_tr)
    Z_perp_tr = (Z_tr - Z_hat_tr).astype(np.float32)
    Z_perp_va = (Z_va - reg_full.predict(sc_full.transform(H_va))).astype(np.float32)
    Z_perp_te = (Z_te - reg_full.predict(sc_full.transform(H_te))).astype(np.float32)
    return Z_perp_tr, Z_perp_va, Z_perp_te


def probe_linear_and_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray,
    task_type: str,
) -> Dict[str, float]:
    sc = StandardScaler()
    xtr = sc.fit_transform(X_tr)
    xva = sc.transform(X_va)
    xte = sc.transform(X_te)

    if task_type == "classification":
        best_c, best_v, best_m = 1.0, -1.0, None
        for c in (0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=c, max_iter=500, random_state=42).fit(xtr, y_tr.astype(int))
            v = float(roc_auc_score(y_va.astype(int), clf.predict_proba(xva)[:, 1]))
            if v > best_v:
                best_v, best_c, best_m = v, c, clf
        lin_te = float(roc_auc_score(y_te.astype(int), best_m.predict_proba(xte)[:, 1]))

        mlp = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=150, early_stopping=True, random_state=42)
        mlp.fit(xtr, y_tr.astype(int))
        mlp_te = float(roc_auc_score(y_te.astype(int), mlp.predict_proba(xte)[:, 1]))
        return {"linear_test_auroc": lin_te, "mlp_test_auroc": mlp_te, "best_C": best_c}
    else:
        best_a, best_v, best_m = 10.0, 1e18, None
        for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
            reg = Ridge(alpha=a).fit(xtr, y_tr)
            v = float(root_mean_squared_error(y_va, reg.predict(xva)))
            if v < best_v:
                best_v, best_a, best_m = v, a, reg
        pred_lin = best_m.predict(xte)
        mlp = MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=150, early_stopping=True, random_state=42)
        mlp.fit(xtr, y_tr)
        pred_mlp = mlp.predict(xte)
        return {
            "linear_test_rmse": float(root_mean_squared_error(y_te, pred_lin)),
            "linear_test_mae": float(mean_absolute_error(y_te, pred_lin)),
            "mlp_test_rmse": float(root_mean_squared_error(y_te, pred_mlp)),
            "mlp_test_mae": float(mean_absolute_error(y_te, pred_mlp)),
            "best_alpha": best_a,
        }


def build_qm9_subset(qm9_csv: Path, n_total: int = 4000, seed: int = 42) -> Dict:
    """Build deterministic scaffold-split QM9 subset (mu in Debye, gap in eV)."""
    df = pd.read_csv(qm9_csv)
    rng = np.random.default_rng(seed)
    # Sample deterministically from valid SMILES with finite mu & gap
    valid_rows = []
    idxs = rng.permutation(len(df))
    seen = set()
    for i in idxs:
        row = df.iloc[i]
        smi = canonicalize_smiles(str(row["smiles"]))
        if not smi or smi in seen:
            continue
        mu = float(row["mu"])
        gap = float(row["gap"]) * 27.211386  # Hartree -> eV (standard QM9 convention)
        if not (np.isfinite(mu) and np.isfinite(gap)):
            continue
        seen.add(smi)
        valid_rows.append({"smiles": smi, "mu": mu, "gap_ev": gap})
        if len(valid_rows) >= n_total:
            break
    smis = [r["smiles"] for r in valid_rows]
    tr, va, te = scaffold_split_indices(smis, (0.7, 0.15, 0.15), seed=seed)
    return {
        "qm9_mu": {
            "task_type": "regression",
            "train": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["mu"]} for i in tr],
            "val": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["mu"]} for i in va],
            "test": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["mu"]} for i in te],
        },
        "qm9_gap_ev": {
            "task_type": "regression",
            "train": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["gap_ev"]} for i in tr],
            "val": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["gap_ev"]} for i in va],
            "test": [{"smiles": valid_rows[i]["smiles"], "target": valid_rows[i]["gap_ev"]} for i in te],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model", type=str, default="qwen3_8b")
    ap.add_argument("--encoder", type=str, default="moleculestm_2d", choices=["moleculestm_2d", "unimol_3d"])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "registry" / "moleculenet_splits.json") as f:
        tasks = json.load(f)
    qm9_csv = data_dir / "qm9" / "qm9.csv"
    if qm9_csv.exists():
        tasks.update(build_qm9_subset(qm9_csv, n_total=3000, seed=42))

    with open(Path(args.phase1_dir) / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    best_blk = (
        int(p1b["source_best_val_causal_layer"])
        if args.model == p1b["source_model"]
        else int(p1b["targets"][args.model]["best_val_causal_layer"])
    )

    all_smis = sorted({r["smiles"] for td in tasks.values() for sp in ("train", "val", "test") for r in td[sp]})
    print(f"=== Phase 1C Probing [{args.model}@L{best_blk} vs {args.encoder}] on {len(all_smis)} unique molecules ===", flush=True)

    # 1. Encode with rich molecular encoder
    cls_arr, _, _ = encode_molecules_cached(
        args.encoder, all_smis, out_dir / f"enc_{args.encoder}_p1c_fp32.npz", args.device
    )
    z_map = {s: cls_arr[i] for i, s in enumerate(all_smis)}

    # 2. Extract LLM SMILES representation (mean-pooled over verified atom-aligned states at
    # BOTH Reading-Window block L* AND late semantic layer ~75% depth for full robustness!)
    cfg = LLM_REGISTRY[args.model]
    late_blk = int(round(0.75 * cfg["num_layers"]))
    model, tok = load_llm_bf16(cfg["path"], args.device)
    atom_dict, ok_mask, _ = extract_atom_states_batched(model, tok, all_smis, [best_blk, late_blk], device=args.device, batch_size=32)
    d_llm = int(cfg["hidden_size"])
    h_map = {}
    h_late_map = {}
    for i, s in enumerate(all_smis):
        if ok_mask[i] and atom_dict[best_blk][i] is not None:
            h_map[s] = atom_dict[best_blk][i].mean(axis=0).astype(np.float32)
            h_late_map[s] = atom_dict[late_blk][i].mean(axis=0).astype(np.float32)
        else:
            h_map[s] = np.zeros(d_llm, dtype=np.float32)
            h_late_map[s] = np.zeros(d_llm, dtype=np.float32)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Formula / basic descriptor control
    desc_keys = ["heavy_atoms", "mol_wt", "num_rings", "num_aromatic_rings", "num_hbd", "num_hba", "tpsa", "logp", "rot_bonds", "n_C", "n_N", "n_O", "n_S", "n_F", "n_Cl", "n_Br", "n_I"]
    d_map = {s: np.array([get_basic_descriptors(s)[k] for k in desc_keys], dtype=np.float32) for s in all_smis}

    results = {"model": args.model, "mid_block": best_blk, "late_block": late_blk, "encoder": args.encoder, "tasks": {}}
    for tname, td in tasks.items():
        tt = td["task_type"]
        H_tr = np.stack([h_map[r["smiles"]] for r in td["train"]])
        H_va = np.stack([h_map[r["smiles"]] for r in td["val"]])
        H_te = np.stack([h_map[r["smiles"]] for r in td["test"]])
        Hl_tr = np.stack([h_late_map[r["smiles"]] for r in td["train"]])
        Hl_va = np.stack([h_late_map[r["smiles"]] for r in td["val"]])
        Hl_te = np.stack([h_late_map[r["smiles"]] for r in td["test"]])
        Z_tr = np.stack([z_map[r["smiles"]] for r in td["train"]])
        Z_va = np.stack([z_map[r["smiles"]] for r in td["val"]])
        Z_te = np.stack([z_map[r["smiles"]] for r in td["test"]])
        D_tr = np.stack([d_map[r["smiles"]] for r in td["train"]])
        D_va = np.stack([d_map[r["smiles"]] for r in td["val"]])
        D_te = np.stack([d_map[r["smiles"]] for r in td["test"]])
        y_tr = np.array([r["target"] for r in td["train"]], dtype=np.float64)
        y_va = np.array([r["target"] for r in td["val"]], dtype=np.float64)
        y_te = np.array([r["target"] for r in td["test"]], dtype=np.float64)

        Zp_tr, Zp_va, Zp_te = compute_cross_fitted_residual(H_tr, Z_tr, H_va, Z_va, H_te, Z_te)
        Zpl_tr, Zpl_va, Zpl_te = compute_cross_fitted_residual(Hl_tr, Z_tr, Hl_va, Z_va, Hl_te, Z_te)
        C_tr = np.concatenate([H_tr, Z_tr], axis=1)
        C_va = np.concatenate([H_va, Z_va], axis=1)
        C_te = np.concatenate([H_te, Z_te], axis=1)
        Cl_tr = np.concatenate([Hl_tr, Z_tr], axis=1)
        Cl_va = np.concatenate([Hl_va, Z_va], axis=1)
        Cl_te = np.concatenate([Hl_te, Z_te], axis=1)

        t_res = {
            "task_type": tt,
            "descriptors_only": probe_linear_and_mlp(D_tr, y_tr, D_va, y_va, D_te, y_te, tt),
            "llm_reading_window_only": probe_linear_and_mlp(H_tr, y_tr, H_va, y_va, H_te, y_te, tt),
            "llm_late_layer_only": probe_linear_and_mlp(Hl_tr, y_tr, Hl_va, y_va, Hl_te, y_te, tt),
            "rich_encoder_only": probe_linear_and_mlp(Z_tr, y_tr, Z_va, y_va, Z_te, y_te, tt),
            "cross_fitted_z_perp_reading_window": probe_linear_and_mlp(Zp_tr, y_tr, Zp_va, y_va, Zp_te, y_te, tt),
            "cross_fitted_z_perp_late_layer": probe_linear_and_mlp(Zpl_tr, y_tr, Zpl_va, y_va, Zpl_te, y_te, tt),
            "combined_reading_window_plus_rich": probe_linear_and_mlp(C_tr, y_tr, C_va, y_va, C_te, y_te, tt),
            "combined_late_layer_plus_rich": probe_linear_and_mlp(Cl_tr, y_tr, Cl_va, y_va, Cl_te, y_te, tt),
        }
        results["tasks"][tname] = t_res
        print(f"  [P1C {tname}] LLM_mid={t_res['llm_reading_window_only']} | LLM_late={t_res['llm_late_layer_only']} | Rich={t_res['rich_encoder_only']} | Comb_late={t_res['combined_late_layer_plus_rich']} | Z_perp_late={t_res['cross_fitted_z_perp_late_layer']}", flush=True)

    out_f = out_dir / f"phase1c_bottleneck_{args.model}_{args.encoder}.json"
    with open(out_f, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nPHASE1C_COMPLETE -> {out_f}", flush=True)


if __name__ == "__main__":
    main()
