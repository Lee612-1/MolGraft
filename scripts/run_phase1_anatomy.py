"""Phase 1A: Cross-Model & Cross-Modal Molecular Representation Anatomy (Codex-Audited v2).

Fixes applied:
- Saves full float32 states (prevents Gemma-3 BF16 -> FP16 overflow to inf!).
- Extracts val_rand_a/b so peak cross-spelling layer pair is selected strictly on validation
  and reported unbiased on locked test!
- Stores ordered SMILES fingerprints & metadata in every cache (atomic write) and verifies
  exact match before reuse.
- Detects zero-variance layers (e.g. input-embed layer -1) explicitly and writes standard
  JSON (allow_nan=False, None for undefined metrics).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY, ENCODER_PATHS
from molgraft.llm_hooks import (
    build_donor_prompt_and_slot_indices,
    extract_slot_states_all_layers,
    get_transformer_layers,
)
from molgraft.metrics import (
    debiased_linear_cka,
    mutual_knn_alignment,
    residualize_out_confounds,
    binned_permutation_cka,
    fit_tuned_bridge,
    evaluate_bridge_geometry,
)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def fingerprint_strings(items: Sequence[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(str(s).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def is_model_complete(model_dir: str) -> bool:
    p = Path(model_dir)
    if not (p / "config.json").exists():
        return False
    idx_file = p / "model.safetensors.index.json"
    if idx_file.exists():
        with open(idx_file) as f:
            wm = json.load(f).get("weight_map", {})
        needed = set(wm.values())
        return all((p / fn).exists() and (p / fn).stat().st_size > 1_000_000 for fn in needed)
    return (p / "model.safetensors").exists()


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


def extract_last_slot_all_layers_fp32(
    model,
    tokenizer,
    smiles_list: Sequence[str],
    k_slots: int,
    layer_indices: Sequence[int],
    batch_size: int,
    device: str,
) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Extract final readout slot vector [N, D] in exact float32 (no FP16 overflow!)."""
    pad_id = tokenizer.pad_token_id
    all_ids, all_slots, tok_counts = [], [], []
    for smi in smiles_list:
        ids, slots = build_donor_prompt_and_slot_indices(tokenizer, smi, k_slots=k_slots)
        all_ids.append(ids)
        all_slots.append(slots)
        tok_counts.append(len(ids))

    per_layer_chunks: Dict[int, List[np.ndarray]] = {li: [] for li in layer_indices}
    for start in range(0, len(all_ids), batch_size):
        b_ids = all_ids[start : start + batch_size]
        b_slots = all_slots[start : start + batch_size]
        max_len = max(len(x) for x in b_ids)
        inp = torch.full((len(b_ids), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(b_ids), max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(b_ids):
            inp[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[i, : len(seq)] = 1
        slot_t = torch.tensor(b_slots, dtype=torch.long, device=device)
        captured = extract_slot_states_all_layers(model, inp, mask, slot_t, layer_indices=layer_indices)
        for li in layer_indices:
            arr = captured[li][:, -1, :].numpy().astype(np.float32)
            assert np.isfinite(arr).all(), f"Non-finite activation at layer {li}!"
            per_layer_chunks[li].append(arr)

    out = {li: np.concatenate(per_layer_chunks[li], axis=0) for li in layer_indices}
    return out, np.array(tok_counts, dtype=np.float32)


def sample_layer_grid(num_layers: int, n_points: int = 12) -> List[int]:
    return sorted(
        set([-1, 0, num_layers - 1] + [int(round(i * (num_layers - 1) / (n_points - 1))) for i in range(n_points)])
    )


def extract_and_cache_llm(
    model_key: str,
    anatomy_data: Dict,
    cache_dir: Path,
    k_slots: int,
    n_train: int,
    batch_size: int,
    device: str,
) -> Path:
    train_recs = anatomy_data["train"][:n_train]
    val_recs = anatomy_data["val"]
    test_recs = anatomy_data["test"]

    splits_to_run = {
        "train_canon": [r["smiles"] for r in train_recs],
        "val_canon": [r["smiles"] for r in val_recs],
        "val_rand_a": [r["rand_a"] if r["rand_a"] else r["smiles"] for r in val_recs],
        "val_rand_b": [r["rand_b"] if r["rand_b"] else r["smiles"] for r in val_recs],
        "test_canon": [r["smiles"] for r in test_recs],
        "test_rand_a": [r["rand_a"] if r["rand_a"] else r["smiles"] for r in test_recs],
        "test_rand_b": [r["rand_b"] if r["rand_b"] else r["smiles"] for r in test_recs],
    }
    fp_all = fingerprint_strings([f"{k}:{fingerprint_strings(v)}" for k, v in sorted(splits_to_run.items())])
    out_path = cache_dir / f"anatomy_fp32_{model_key}_k{k_slots}_{fp_all}.npz"
    if out_path.exists():
        print(f"[CACHE HIT] {out_path.name}", flush=True)
        return out_path

    cfg = LLM_REGISTRY[model_key]
    if not is_model_complete(cfg["path"]):
        raise FileNotFoundError(f"Model {model_key} incomplete at {cfg['path']}")

    print(f"\n=== Extracting {model_key} (FP32 last-slot) on {device} ===", flush=True)
    t0 = time.time()
    model, tok = load_llm_bf16(cfg["path"], device=device)
    n_layers = len(get_transformer_layers(model))
    layer_grid = sample_layer_grid(n_layers, n_points=12)
    print(f"  Loaded in {time.time()-t0:.1f}s | layers={n_layers} | grid={layer_grid}", flush=True)

    save_dict = {
        "layer_grid": np.array(layer_grid, dtype=np.int32),
        "num_layers": np.array(n_layers, dtype=np.int32),
        "data_fingerprint": np.array(fp_all),
    }
    for sp_name, smis in splits_to_run.items():
        t1 = time.time()
        feats, tcounts = extract_last_slot_all_layers_fp32(
            model, tok, smis, k_slots=k_slots, layer_indices=layer_grid,
            batch_size=batch_size, device=device,
        )
        save_dict[f"{sp_name}__tok_counts"] = tcounts
        for li, arr in feats.items():
            save_dict[f"{sp_name}__L{li}"] = arr
        print(f"  {sp_name}: N={len(smis)} done in {time.time()-t1:.1f}s", flush=True)

    # Atomic write
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **save_dict)
    os.replace(tmp_path, out_path)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_path


def extract_and_cache_encoders(
    anatomy_data: Dict,
    cache_dir: Path,
    n_train: int,
    device: str,
) -> Dict[str, Path]:
    from molgraft.encoders import MoleculeSTMGINEncoder, MoLFormerEncoder, UniMolEncoder

    train_smis = [r["smiles"] for r in anatomy_data["train"][:n_train]]
    val_smis = [r["smiles"] for r in anatomy_data["val"]]
    test_smis = [r["smiles"] for r in anatomy_data["test"]]
    fp = fingerprint_strings(train_smis + val_smis + test_smis)
    paths: Dict[str, Path] = {}

    gin_ckpt = Path(ENCODER_PATHS["moleculestm_dir"]) / "molecule_model.pth"
    gin_out = cache_dir / f"enc_fp32_moleculestm_2d_{fp}.npz"
    if gin_ckpt.exists() and not gin_out.exists():
        print("=== Extracting MoleculeSTM 2D GIN (FP32) ===", flush=True)
        enc = MoleculeSTMGINEncoder(str(gin_ckpt), device=device)
        tr_c, _ = enc.encode_batch(train_smis)
        va_c, _ = enc.encode_batch(val_smis)
        te_c, _ = enc.encode_batch(test_smis)
        tmp = gin_out.with_suffix(".tmp.npz")
        np.savez(tmp, train=tr_c.astype(np.float32), val=va_c.astype(np.float32), test=te_c.astype(np.float32))
        os.replace(tmp, gin_out)
        del enc
        torch.cuda.empty_cache()
    if gin_out.exists():
        paths["moleculestm_2d"] = gin_out

    mf_path = Path(ENCODER_PATHS["molformer_xl"])
    mf_out = cache_dir / f"enc_fp32_molformer_1d_{fp}.npz"
    if mf_path.exists() and not mf_out.exists():
        print("=== Extracting MoLFormer-XL 1D Control (FP32) ===", flush=True)
        enc = MoLFormerEncoder(str(mf_path), device=device)
        tr_c, tr_ov = enc.encode_batch(train_smis)
        va_c, va_ov = enc.encode_batch(val_smis)
        te_c, te_ov = enc.encode_batch(test_smis)
        tmp = mf_out.with_suffix(".tmp.npz")
        np.savez(
            tmp, train=tr_c.astype(np.float32), val=va_c.astype(np.float32), test=te_c.astype(np.float32),
            over_limit_train=np.array(tr_ov, dtype=bool),
            over_limit_val=np.array(va_ov, dtype=bool),
            over_limit_test=np.array(te_ov, dtype=bool),
        )
        os.replace(tmp, mf_out)
        del enc
        torch.cuda.empty_cache()
    if mf_out.exists():
        paths["molformer_1d"] = mf_out

    um_dir = Path(ENCODER_PATHS["unimol_v1_dir"])
    um_out = cache_dir / f"enc_fp32_unimol_3d_{fp}.npz"
    if (um_dir / "mol_pre_no_h_220816.pt").exists() and (um_dir / "mol_pre_no_h_220816.pt").stat().st_size > 10_000_000:
        if not um_out.exists():
            print("=== Extracting Uni-Mol v1 3D (FP32) ===", flush=True)
            enc = UniMolEncoder(str(um_dir), device=device)
            tr_c, _, tr_e, tr_o = enc.encode_batch_from_smiles(train_smis, return_atomic=False)
            va_c, _, va_e, va_o = enc.encode_batch_from_smiles(val_smis, return_atomic=False)
            te_c, _, te_e, te_o = enc.encode_batch_from_smiles(test_smis, return_atomic=False)
            tmp = um_out.with_suffix(".tmp.npz")
            np.savez(
                tmp, train=tr_c.astype(np.float32), val=va_c.astype(np.float32), test=te_c.astype(np.float32),
                embed_ok_test=np.array(te_e, dtype=bool), opt_ok_test=np.array(te_o, dtype=bool),
            )
            os.replace(tmp, um_out)
            del enc
            torch.cuda.empty_cache()
    if um_out.exists():
        paths["unimol_3d"] = um_out

    return paths


def build_confound_matrix(recs: List[Dict], tok_counts: np.ndarray) -> np.ndarray:
    keys = ["smiles_len", "heavy_atoms", "mol_wt", "num_rings", "n_C", "n_N", "n_O", "n_S", "n_F", "n_Cl", "n_Br", "n_I"]
    mat = np.array([[r["descriptors"][k] for k in keys] for r in recs], dtype=np.float64)
    return np.concatenate([mat, tok_counts[:, None].astype(np.float64)], axis=1)


def has_nonzero_variance(X: np.ndarray, tol: float = 1e-8) -> bool:
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
    return float(np.linalg.norm(Xc, ord="fro")) > tol


def run_analysis(
    available_models: List[str],
    model_cache_paths: Dict[str, Path],
    enc_paths: Dict[str, Path],
    anatomy_data: Dict,
    n_train: int,
    out_json: Path,
):
    print(f"\n=== Phase 1A Analysis (FP32, Val-Selected Peak) on {available_models} ===", flush=True)
    loaded = {m: np.load(model_cache_paths[m]) for m in available_models}
    train_recs = anatomy_data["train"][:n_train]
    val_recs = anatomy_data["val"]
    test_recs = anatomy_data["test"]

    val_elig = np.array([r["cross_spelling_eligible"] for r in val_recs], dtype=bool)
    test_elig = np.array([r["cross_spelling_eligible"] for r in test_recs], dtype=bool)
    size_bins_test = [
        f"ha_{int(r['descriptors']['heavy_atoms'] // 3)}_ring_{int(r['descriptors']['num_rings'] > 0)}"
        for r, ok in zip(test_recs, test_elig) if ok
    ]

    # Character n-gram control on cross-spelling SMILES
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), lowercase=False)
    vec.fit([r["smiles"] for r in train_recs])
    ng_ra = vec.transform([r["rand_a"] for r, ok in zip(test_recs, test_elig) if ok]).toarray()
    ng_rb = vec.transform([r["rand_b"] for r, ok in zip(test_recs, test_elig) if ok]).toarray()
    ngram_xspell_cka = debiased_linear_cka(ng_ra, ng_rb)

    results = {
        "models": available_models,
        "encoders": sorted(enc_paths.keys()),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_test": len(test_recs),
        "n_val_cross_spelling_eligible": int(val_elig.sum()),
        "n_test_cross_spelling_eligible": int(test_elig.sum()),
        "char_ngram_cross_spelling_cka": ngram_xspell_cka,
        "per_model_randomization_invariance": {},
        "cross_model_pairs": {},
        "llm_vs_encoders": {},
    }

    def get_v(m: str, sp: str, li: int) -> np.ndarray:
        return loaded[m][f"{sp}__L{li}"].astype(np.float64)

    # 1. Per-model SMILES Randomization Invariance
    for m in available_models:
        grid = loaded[m]["layer_grid"].tolist()
        nl = int(loaded[m]["num_layers"])
        curve = []
        for li in grid:
            ha = get_v(m, "test_rand_a", li)[test_elig]
            hb = get_v(m, "test_rand_b", li)[test_elig]
            if not (has_nonzero_variance(ha) and has_nonzero_variance(hb)):
                curve.append({"layer": int(li), "rel_depth": 0.0 if li < 0 else float((li + 1) / nl), "degenerate": "zero_variance"})
                continue
            mu = get_v(m, "train_canon", li).mean(axis=0, keepdims=True)
            hac, hbc = ha - mu, hb - mu
            hac_n = hac / np.maximum(np.linalg.norm(hac, axis=1, keepdims=True), 1e-12)
            hbc_n = hbc / np.maximum(np.linalg.norm(hbc, axis=1, keepdims=True), 1e-12)
            sim = hac_n @ hbc_n.T
            curve.append({
                "layer": int(li),
                "rel_depth": 0.0 if li < 0 else float((li + 1) / nl),
                "intra_centered_cos": float(np.mean(np.sum(hac_n * hbc_n, axis=1))),
                "inter_centered_cos": float((sim.sum() - np.trace(sim)) / (sim.shape[0] * (sim.shape[0] - 1))),
                "cross_spelling_r1": float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0]))),
                "cross_spelling_cka": debiased_linear_cka(ha, hb),
            })
        results["per_model_randomization_invariance"][m] = curve

    # 2. Cross-Model Pairs (Val-selected peak reported unbiased on locked test!)
    for i in range(len(available_models)):
        for j in range(i + 1, len(available_models)):
            ma, mb = available_models[i], available_models[j]
            ga, gb = loaded[ma]["layer_grid"].tolist(), loaded[mb]["layer_grid"].tolist()
            nla, nlb = int(loaded[ma]["num_layers"]), int(loaded[mb]["num_layers"])

            Ca_tr = build_confound_matrix(train_recs, loaded[ma]["train_canon__tok_counts"])
            Ca_te = build_confound_matrix(test_recs, loaded[ma]["test_canon__tok_counts"])
            Cb_tr = build_confound_matrix(train_recs, loaded[mb]["train_canon__tok_counts"])
            Cb_te = build_confound_matrix(test_recs, loaded[mb]["test_canon__tok_counts"])

            val_xspell_mat = np.full((len(ga), len(gb)), np.nan, dtype=np.float64)
            test_canon_mat = np.full((len(ga), len(gb)), np.nan, dtype=np.float64)
            test_xspell_mat = np.full((len(ga), len(gb)), np.nan, dtype=np.float64)

            def _norm_gram(X: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
                Xc = X.astype(np.float64) - X.astype(np.float64).mean(axis=0, keepdims=True)
                nx = float(np.linalg.norm(Xc, ord="fro"))
                if nx == 0.0:
                    return None
                Xc /= nx
                K = Xc @ Xc.T
                np.fill_diagonal(K, 0.0)
                n = K.shape[0]
                ones = np.ones(n, dtype=np.float64)
                rs = K @ ones
                tot = float(rs.sum())
                h_xx = (float(np.sum(K * K)) + (tot * tot) / ((n - 1) * (n - 2)) - 2.0 * float(np.sum(rs * rs)) / (n - 2)) / (n * (n - 3))
                if not np.isfinite(h_xx) or h_xx <= 0.0:
                    return None
                return (K, rs, tot, h_xx)

            def _cka_from_grams(ga_t, gb_t) -> float:
                if ga_t is None or gb_t is None:
                    return float("nan")
                K, rK, tK, hxx = ga_t
                L, rL, tL, hyy = gb_t
                n = K.shape[0]
                hxy = (float(np.sum(K * L)) + (tK * tL) / ((n - 1) * (n - 2)) - 2.0 * float(np.sum(rK * rL)) / (n - 2)) / (n * (n - 3))
                return float(hxy / math.sqrt(hxx * hyy))

            # Precompute Gram matrices ONCE per layer (~100x faster, bit-exact Debiased CKA!)
            ga_vr = [_norm_gram(get_v(ma, "val_rand_a", la)[val_elig]) for la in ga]
            ga_tc = [_norm_gram(get_v(ma, "test_canon", la)) for la in ga]
            ga_tr = [_norm_gram(get_v(ma, "test_rand_a", la)[test_elig]) for la in ga]
            gb_vr = [_norm_gram(get_v(mb, "val_rand_b", lb)[val_elig]) for lb in gb]
            gb_tc = [_norm_gram(get_v(mb, "test_canon", lb)) for lb in gb]
            gb_tr = [_norm_gram(get_v(mb, "test_rand_b", lb)[test_elig]) for lb in gb]

            for ia in range(len(ga)):
                if ga_tc[ia] is None:
                    continue
                for ib in range(len(gb)):
                    if gb_tc[ib] is None:
                        continue
                    val_xspell_mat[ia, ib] = _cka_from_grams(ga_vr[ia], gb_vr[ib])
                    test_canon_mat[ia, ib] = _cka_from_grams(ga_tc[ia], gb_tc[ib])
                    test_xspell_mat[ia, ib] = _cka_from_grams(ga_tr[ia], gb_tr[ib])

            # Lock peak strictly on VALIDATION cross-spelling CKA, report unbiased TEST CKA!
            best_val_idx = np.unravel_index(int(np.nanargmax(val_xspell_mat)), val_xspell_mat.shape)
            best_la, best_lb = ga[best_val_idx[0]], gb[best_val_idx[1]]

            depth_profile = []
            for ia, la in enumerate(ga):
                rel_a = 0.0 if la < 0 else (la + 1) / nla
                ib = int(np.argmin([abs((0.0 if lb < 0 else (lb + 1) / nlb) - rel_a) for lb in gb]))
                lb = gb[ib]

                Xa_tr, Xa_va, Xa_te = get_v(ma, "train_canon", la), get_v(ma, "val_canon", la), get_v(ma, "test_canon", la)
                Xb_tr, Xb_va, Xb_te = get_v(mb, "train_canon", lb), get_v(mb, "val_canon", lb), get_v(mb, "test_canon", lb)
                if not (has_nonzero_variance(Xa_tr) and has_nonzero_variance(Xb_tr)):
                    depth_profile.append({"layer_a": int(la), "layer_b": int(lb), "rel_depth_a": float(rel_a), "degenerate": "zero_variance"})
                    continue

                Xa_ra = get_v(ma, "test_rand_a", la)[test_elig]
                Xb_rb = get_v(mb, "test_rand_b", lb)[test_elig]
                _, Xa_te_res = residualize_out_confounds(Xa_tr, Xa_te, Ca_tr, Ca_te)
                _, Xb_te_res = residualize_out_confounds(Xb_tr, Xb_te, Cb_tr, Cb_te)
                cka_res = debiased_linear_cka(Xa_te_res, Xb_te_res)
                null_mu, null_sd = binned_permutation_cka(Xa_ra, Xb_rb, size_bins_test, n_perm=15, seed=42)
                mknn = mutual_knn_alignment(Xa_ra, Xb_rb, k=10)

                bridge, bcfg = fit_tuned_bridge(Xa_tr, Xb_tr, Xa_va, Xb_va)
                mu_b = Xb_tr.mean(axis=0, keepdims=True)
                geo_c = evaluate_bridge_geometry(Xb_te, bridge.predict(Xa_te), mu_b)
                geo_x = evaluate_bridge_geometry(Xb_rb, bridge.predict(Xa_ra), mu_b)

                depth_profile.append({
                    "layer_a": int(la),
                    "layer_b": int(lb),
                    "rel_depth_a": float(rel_a),
                    "rel_depth_b": float(0.0 if lb < 0 else (lb + 1) / nlb),
                    "cka_canon": test_canon_mat[ia, ib],
                    "cka_cross_spelling": test_xspell_mat[ia, ib],
                    "cka_confound_residualized": cka_res,
                    "cka_binned_null_mean": null_mu,
                    "cka_binned_null_std": null_sd,
                    "mutual_knn_cross_spelling": mknn,
                    "bridge_canon_r2": geo_c["r2"],
                    "bridge_canon_r1": geo_c["retrieval_r1"],
                    "bridge_xspell_r2": geo_x["r2"],
                    "bridge_xspell_r1": geo_x["retrieval_r1"],
                    "bridge_cfg": bcfg,
                })

            pair_key = f"{ma}__vs__{mb}"
            results["cross_model_pairs"][pair_key] = {
                "grid_a": ga,
                "grid_b": gb,
                "val_selected_peak": {
                    "la": int(best_la),
                    "lb": int(best_lb),
                    "val_cka_xspell": val_xspell_mat[best_val_idx],
                    "test_cka_xspell_unbiased": test_xspell_mat[best_val_idx],
                    "test_cka_canon_unbiased": test_canon_mat[best_val_idx],
                },
                "test_cka_canon_matrix_descriptive": test_canon_mat.tolist(),
                "test_cka_xspell_matrix_descriptive": test_xspell_mat.tolist(),
                "matched_depth_profile": depth_profile,
            }
            print(
                f"  [{pair_key}] val-selected L_a={best_la}/{nla}, L_b={best_lb}/{nlb} -> "
                f"unbiased TEST cross-spelling CKA={test_xspell_mat[best_val_idx]:.4f} "
                f"(canon={test_canon_mat[best_val_idx]:.4f}, char-ngram={ngram_xspell_cka:.4f})",
                flush=True,
            )

    # 3. LLM layers vs Rich Molecular Encoders
    for enc_name, ep in enc_paths.items():
        ed = np.load(ep)
        Z_tr, Z_va, Z_te = ed["train"].astype(np.float64), ed["val"].astype(np.float64), ed["test"].astype(np.float64)
        # Filter out over-limit MoLFormer rows if present
        ok_te = (~ed["over_limit_test"]) if "over_limit_test" in ed else np.ones(len(Z_te), dtype=bool)
        results["llm_vs_encoders"][enc_name] = {"test_valid_fraction": float(ok_te.mean()), "models": {}}
        for m in available_models:
            grid = loaded[m]["layer_grid"].tolist()
            nl = int(loaded[m]["num_layers"])
            prof = []
            for li in grid:
                X_tr, X_va, X_te = get_v(m, "train_canon", li), get_v(m, "val_canon", li), get_v(m, "test_canon", li)
                if not has_nonzero_variance(X_tr):
                    prof.append({"layer": int(li), "rel_depth": 0.0 if li < 0 else float((li + 1) / nl), "degenerate": "zero_variance"})
                    continue
                cka = debiased_linear_cka(X_te[ok_te], Z_te[ok_te])
                mknn = mutual_knn_alignment(X_te[ok_te], Z_te[ok_te], k=10)
                bridge_z2x, _ = fit_tuned_bridge(Z_tr, X_tr, Z_va, X_va)
                geo = evaluate_bridge_geometry(X_te[ok_te], bridge_z2x.predict(Z_te[ok_te]), X_tr.mean(axis=0, keepdims=True))
                prof.append({
                    "layer": int(li),
                    "rel_depth": 0.0 if li < 0 else float((li + 1) / nl),
                    "cka": cka,
                    "mutual_knn": mknn,
                    "z_to_llm_r2": geo["r2"],
                    "z_to_llm_r1": geo["retrieval_r1"],
                })
            results["llm_vs_encoders"][enc_name]["models"][m] = prof

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(sanitize_json(results), f, indent=2, allow_nan=False)
    print(f"\nPHASE1A_ANALYSIS_COMPLETE -> {out_json}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--models", type=str, default="qwen3_8b,qwen25_7b,gemma3_12b,llama31_8b")
    ap.add_argument("--k-slots", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    reg_dir = Path(args.data_dir) / "registry"
    with open(reg_dir / "anatomy_splits.json") as f:
        anatomy_data = json.load(f)

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "caches"
    cache_dir.mkdir(parents=True, exist_ok=True)

    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    available = []
    model_cache_paths: Dict[str, Path] = {}
    for m in requested:
        if is_model_complete(LLM_REGISTRY[m]["path"]):
            cp = extract_and_cache_llm(
                m, anatomy_data, cache_dir, k_slots=args.k_slots,
                n_train=args.n_train, batch_size=args.batch_size, device=args.device,
            )
            available.append(m)
            model_cache_paths[m] = cp
        else:
            print(f"[SKIP] {m} not yet complete at {LLM_REGISTRY[m]['path']}", flush=True)

    enc_paths = extract_and_cache_encoders(anatomy_data, cache_dir, n_train=args.n_train, device=args.device)
    if len(available) >= 2:
        run_analysis(
            available, model_cache_paths, enc_paths, anatomy_data,
            n_train=args.n_train, out_json=out_dir / "phase1a_anatomy_results.json",
        )


if __name__ == "__main__":
    main()
