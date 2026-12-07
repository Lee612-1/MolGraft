"""Controlled 3D Coordinate Ablation Holding Uni-Mol v1 Fixed (Codex SAC #5).

Isolates true 3D geometric signal from Uni-Mol's architecture/pretraining by
comparing THREE deterministic coordinate inputs into the EXACT same frozen
Uni-Mol v1 checkpoint:
  1. `3d_etkdg_mmff`: standard deterministic RDKit ETKDGv3 + MMFF94 conformers
     (records exact ETKDG embedding rate, MMFF optimization rate, and 2D-fallback rate!)
  2. `2d_flat_z0`: deterministic RDKit 2D planar coordinates (`z = 0`, zero 3D geometry)
  3. `3d_noisy_1.5A`: `3d_etkdg_mmff` + deterministic i.i.d. Gaussian noise N(0, 1.5^2 A^2)

Evaluated on BOTH:
  - Part A (Phase 1C Linear & MLP Probes): ESOL, QM9 dipole moment (mu), QM9 HOMO-LUMO gap (eV),
    quantifying both standalone `rich_encoder_only` and incremental `z_perp` / `combined_late_plus_rich`.
  - Part B (Phase 2 Zero-SMILES Replacement on Frozen Qwen3-8B@L8 & Zero-Backprop Transfer
    to Llama-3.1-8B@L10 with strictly disjoint anchors):
      (i) Zero-shot coordinate sensitivity of the already-trained 3D projector, AND
      (ii) Fair matched-training comparison training fresh AtomContextualProjectors (20 epochs,
           identical architecture/optimizer/distillation molecules) on `2d_flat_z0` and `3d_noisy_1.5A`.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.paths import LLM_REGISTRY, ENCODER_PATHS
from molgraft.encoders import UniMolEncoder, _fallback_2d_conformer, _conformer_worker
from molgraft.chemistry import generate_deterministic_3d_conformer
from molgraft.models import AtomContextualProjector
from molgraft.metrics import evaluate_bridge_geometry, paired_cluster_bootstrap
from molgraft.atom_align import extract_atom_states_batched, eval_atom_patched_pairs_batched

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase1_causal import load_llm_bf16, resolve_yes_no_token_ids, fit_tuned_bridge
from run_phase1c_bottleneck_probing import build_qm9_subset, compute_cross_fitted_residual, probe_linear_and_mlp
from run_phase2_atom_transfer import (
    align_encoder_atoms_to_rdkit,
    train_atom_projector,
    predict_atom_states,
    predict_atom_list_fast,
)


def _bounded_conformer_worker(args: Tuple[str, int]):
    """Deterministic ETKDGv3 + MMFF/UFF with bounded C++ maxAttempts so macrocycles
    never wedge worker slots indefinitely."""
    from rdkit.Chem import AllChem

    smi, seed = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumHeavyAtoms() > 90:
        return _fallback_2d_conformer(smi)
    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useSmallRingTorsions = True
        params.maxIterations = 200
        if hasattr(params, "maxAttempts"):
            params.maxAttempts = 15
        cid = AllChem.EmbedMolecule(mol_h, params)
        embed_ok = (cid >= 0)
        opt_ok = False
        if embed_ok:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    rc = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)
                else:
                    rc = AllChem.UFFOptimizeMolecule(mol_h, maxIters=150)
                opt_ok = (rc == 0)
            except Exception:
                opt_ok = False
        else:
            AllChem.Compute2DCoords(mol_h)
        target_mol = Chem.RemoveHs(mol_h)
        conf = target_mol.GetConformer()
        atoms = [a.GetSymbol() for a in target_mol.GetAtoms()]
        coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
             for i in range(target_mol.GetNumAtoms())],
            dtype=np.float32,
        )
        return atoms, coords, embed_ok, opt_ok
    except Exception:
        return _fallback_2d_conformer(smi)


def build_three_coord_views(
    smiles_list: List[str], seed: int = 2027, noise_std: float = 1.5, per_mol_timeout_sec: float = 5.0
) -> Tuple[List[List[str]], Dict[str, List[np.ndarray]], Dict[str, float]]:
    """Build deterministic 3D ETKDG+MMFF, 2D flat (z=0), and noisy-3D coordinate views
    using spawn-safe parallel workers with bounded ETKDG attempts."""
    from rdkit.Chem import AllChem

    atoms_list: List[List[str]] = []
    coords_3d: List[np.ndarray] = []
    coords_2d: List[np.ndarray] = []
    coords_noisy: List[np.ndarray] = []
    emb_flags: List[bool] = []
    opt_flags: List[bool] = []
    rng = np.random.default_rng(seed)

    workers = min(16, max(1, (os.cpu_count() or 4) // 2))
    raw_3d = []
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
    try:
        futs = [ex.submit(_bounded_conformer_worker, (smi, seed)) for smi in smiles_list]
        for smi, fut in zip(smiles_list, futs):
            try:
                raw_3d.append(fut.result(timeout=per_mol_timeout_sec))
            except (FuturesTimeoutError, Exception):
                raw_3d.append(_fallback_2d_conformer(smi))
    finally:
        ex.shutdown(wait=False, cancel_futures=True)

    for smi, (a3, c3, eok, ook) in zip(smiles_list, raw_3d):
        mol2 = Chem.RemoveHs(Chem.MolFromSmiles(smi))
        AllChem.Compute2DCoords(mol2)
        conf2 = mol2.GetConformer()
        a2 = [a.GetSymbol() for a in mol2.GetAtoms()]
        c2_flat = np.array(
            [[conf2.GetAtomPosition(i).x, conf2.GetAtomPosition(i).y, 0.0] for i in range(mol2.GetNumAtoms())],
            dtype=np.float32,
        )
        assert a2 == a3, f"Atom symbol mismatch between 3D and 2D conformer for {smi}: {a3} vs {a2}"
        cn = (c3 + rng.normal(0.0, noise_std, size=c3.shape)).astype(np.float32)

        atoms_list.append(a3)
        coords_3d.append(c3.astype(np.float32))
        coords_2d.append(c2_flat.astype(np.float32))
        coords_noisy.append(cn)
        emb_flags.append(bool(eok))
        opt_flags.append(bool(ook))

    stats = {
        "n_molecules": len(smiles_list),
        "etkdg_success_count": int(sum(emb_flags)),
        "etkdg_success_rate": float(np.mean(emb_flags)) if emb_flags else 0.0,
        "forcefield_opt_success_count": int(sum(opt_flags)),
        "forcefield_opt_success_rate": float(np.mean(opt_flags)) if opt_flags else 0.0,
        "fallback_2d_count": int(len(emb_flags) - sum(emb_flags)),
        "fallback_2d_rate": float(1.0 - np.mean(emb_flags)) if emb_flags else 0.0,
    }
    return atoms_list, {"3d_etkdg_mmff": coords_3d, "2d_flat_z0": coords_2d, "3d_noisy_1.5A": coords_noisy}, stats


def encode_views(
    unimol: UniMolEncoder,
    atoms_list: List[List[str]],
    coord_views: Dict[str, List[np.ndarray]],
    return_atomic: bool = True,
    strict_atom_order: bool = True,
) -> Dict[str, Tuple[np.ndarray, List[np.ndarray]]]:
    out = {}
    for vname, clist in coord_views.items():
        cls_r, atom_r = unimol.encode_batch_from_coords(
            atoms_list, clist, return_atomic=return_atomic, strict_atom_order=strict_atom_order
        )
        out[vname] = (cls_r.astype(np.float32), atom_r if atom_r is not None else [])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--phase1-dir", type=str, required=True)
    ap.add_argument("--phase2-dir", type=str, required=True)
    ap.add_argument("--out-file", type=str, required=True)
    ap.add_argument("--n-distill", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", type=str, default="cuda:1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    p1_dir = Path(args.phase1_dir)
    p2_dir = Path(args.phase2_dir)
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "registry" / "moleculenet_splits.json") as f:
        mnet = json.load(f)
    with open(data_dir / "registry" / "edit_pairs.json") as f:
        edit_data = json.load(f)
    with open(data_dir / "registry" / "unlabeled_pools.json") as f:
        pools = json.load(f)
    with open(data_dir / "registry" / "anatomy_splits.json") as f:
        anatomy = json.load(f)
    with open(p1_dir / "phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(p2_dir / "unimol_3d" / "phase2_atom_transfer_results.json") as f:
        p2_saved = json.load(f)
    saved_n_distill = int(p2_saved["n_distill"])
    if args.n_distill != saved_n_distill:
        raise ValueError(
            f"--n-distill ({args.n_distill}) must equal saved Phase 2 n_distill ({saved_n_distill}) for clean disjoint anchors!"
        )

    # ------------------------------------------------------------------
    # PART A: Phase 1C Linear & MLP Probes on ESOL, QM9 mu, QM9 gap_ev
    # ------------------------------------------------------------------
    print("=== Part A: Controlled Uni-Mol 3D Coordinate Ablation on Phase 1C ===", flush=True)
    p1c_tasks = {"esol": mnet["esol"]}
    p1c_tasks.update(build_qm9_subset(data_dir / "qm9" / "qm9.csv", n_total=3000, seed=42))
    p1c_smis = sorted({r["smiles"] for td in p1c_tasks.values() for sp in ("train", "val", "test") for r in td[sp]})

    t0 = time.time()
    p1c_atoms, p1c_coord_views, p1c_conf_stats = build_three_coord_views(p1c_smis, seed=2027, noise_std=1.5)
    print(f"  Built 3 coord views for {len(p1c_smis)} Phase 1C molecules in {time.time()-t0:.1f}s | {p1c_conf_stats}", flush=True)

    unimol = UniMolEncoder(ENCODER_PATHS["unimol_v1_dir"], device=args.device)
    p1c_enc = encode_views(unimol, p1c_atoms, p1c_coord_views, return_atomic=False, strict_atom_order=False)

    # Also encode Phase 2 distill + val + disjoint_anchors(1000) + test_uniq while Uni-Mol is loaded!
    def _within_atom_cap(smi: str) -> bool:
        m = Chem.MolFromSmiles(smi)
        return (m is not None) and (m.GetNumAtoms() <= 256) and all(a.GetAtomicNum() > 1 for a in m.GetAtoms())

    eligible_pool = [s for s in pools["distill_pool"] if _within_atom_cap(s)]
    distill_smis = eligible_pool[: args.n_distill]
    distill_set = set(distill_smis)
    disjoint_anc = []
    seen_a = set()
    for s in eligible_pool[args.n_distill :]:
        if s not in distill_set and s not in seen_a:
            seen_a.add(s)
            disjoint_anc.append(s)
            if len(disjoint_anc) >= 1000:
                break
    val_smis = [r["smiles"] for r in anatomy["val"] if _within_atom_cap(r["smiles"])][:300]
    test_pairs = edit_data["test"]
    test_uniq = sorted({p["mol_neg"] for p in test_pairs} | {p["mol_pos"] for p in test_pairs})
    test_map = {s: i for i, s in enumerate(test_uniq)}

    # Deduplicated pool of all Phase 2 molecules so we encode each molecule ONCE per view!
    p2_all_smis = sorted(set(distill_smis) | set(disjoint_anc) | set(val_smis) | set(test_uniq))
    p2_idx_map = {s: i for i, s in enumerate(p2_all_smis)}
    t1 = time.time()
    p2_atoms, p2_coord_views, p2_conf_stats = build_three_coord_views(p2_all_smis, seed=2027, noise_std=1.5)
    print(f"  Built 3 coord views for {len(p2_all_smis)} Phase 2 molecules in {time.time()-t1:.1f}s | {p2_conf_stats}", flush=True)
    p2_enc_all = encode_views(unimol, p2_atoms, p2_coord_views, return_atomic=True, strict_atom_order=True)
    # Also compute exact conformer stats on the 376-pair test molecules separately
    _, _, test_conf_stats = build_three_coord_views(test_uniq, seed=2027, noise_std=1.5)
    del unimol
    gc.collect()
    torch.cuda.empty_cache()

    # Load Qwen3-8B ONCE for both Phase 1C late/mid states AND Phase 2 states/evaluation!
    src_key = "qwen3_8b"
    src_cfg = LLM_REGISTRY[src_key]
    best_src_blk = int(p1b["source_best_val_causal_layer"])
    late_src_blk = int(round(0.75 * src_cfg["num_layers"]))
    d_src = int(src_cfg["hidden_size"])
    src_model, src_tok = load_llm_bf16(src_cfg["path"], args.device)
    src_yes, src_no = resolve_yes_no_token_ids(src_tok)

    # Extract Qwen3-8B late-layer states for Phase 1C (strictly filter to aligned molecules!)
    at_p1c, ok_p1c, _ = extract_atom_states_batched(src_model, src_tok, p1c_smis, [best_src_blk, late_src_blk], args.device, 32)
    ok_p1c_map = {s: bool(ok_p1c[i] and at_p1c[late_src_blk][i] is not None) for i, s in enumerate(p1c_smis)}
    h_late_map = {
        s: at_p1c[late_src_blk][i].mean(axis=0).astype(np.float32)
        for i, s in enumerate(p1c_smis) if ok_p1c_map[s]
    }
    p1c_align_rate = float(np.mean(list(ok_p1c_map.values())))
    print(f"  Phase 1C atom-alignment rate: {p1c_align_rate:.4f} ({sum(ok_p1c_map.values())}/{len(p1c_smis)})", flush=True)

    part_a_res = {"conformer_stats": p1c_conf_stats, "atom_alignment_rate": p1c_align_rate, "tasks": {}}
    for tname, td in p1c_tasks.items():
        tt = td["task_type"]
        tr_rows = [r for r in td["train"] if ok_p1c_map[r["smiles"]]]
        va_rows = [r for r in td["val"] if ok_p1c_map[r["smiles"]]]
        te_rows = [r for r in td["test"] if ok_p1c_map[r["smiles"]]]
        Hl_tr = np.stack([h_late_map[r["smiles"]] for r in tr_rows])
        Hl_va = np.stack([h_late_map[r["smiles"]] for r in va_rows])
        Hl_te = np.stack([h_late_map[r["smiles"]] for r in te_rows])
        y_tr = np.array([r["target"] for r in tr_rows], dtype=np.float64)
        y_va = np.array([r["target"] for r in va_rows], dtype=np.float64)
        y_te = np.array([r["target"] for r in te_rows], dtype=np.float64)

        t_out = {
            "n_aligned": {"train": len(tr_rows), "val": len(va_rows), "test": len(te_rows)},
            "llm_late_layer_only": probe_linear_and_mlp(Hl_tr, y_tr, Hl_va, y_va, Hl_te, y_te, tt),
            "views": {},
        }
        for vname in ["3d_etkdg_mmff", "2d_flat_z0", "3d_noisy_1.5A"]:
            cls_arr = p1c_enc[vname][0]
            z_map = {s: cls_arr[i] for i, s in enumerate(p1c_smis)}
            Z_tr = np.stack([z_map[r["smiles"]] for r in tr_rows])
            Z_va = np.stack([z_map[r["smiles"]] for r in va_rows])
            Z_te = np.stack([z_map[r["smiles"]] for r in te_rows])
            Zp_tr, Zp_va, Zp_te = compute_cross_fitted_residual(Hl_tr, Z_tr, Hl_va, Z_va, Hl_te, Z_te)
            C_tr = np.concatenate([Hl_tr, Z_tr], axis=1)
            C_va = np.concatenate([Hl_va, Z_va], axis=1)
            C_te = np.concatenate([Hl_te, Z_te], axis=1)
            t_out["views"][vname] = {
                "rich_encoder_only": probe_linear_and_mlp(Z_tr, y_tr, Z_va, y_va, Z_te, y_te, tt),
                "cross_fitted_z_perp_late": probe_linear_and_mlp(Zp_tr, y_tr, Zp_va, y_va, Zp_te, y_te, tt),
                "combined_late_plus_rich": probe_linear_and_mlp(C_tr, y_tr, C_va, y_va, C_te, y_te, tt),
            }
            print(
                f"  [P1C {tname} | {vname}] Rich_lin={t_out['views'][vname]['rich_encoder_only']['linear_test_rmse']:.4f} "
                f"Rich_mlp={t_out['views'][vname]['rich_encoder_only']['mlp_test_rmse']:.4f} "
                f"Comb_mlp={t_out['views'][vname]['combined_late_plus_rich']['mlp_test_rmse']:.4f} "
                f"Zperp_mlp={t_out['views'][vname]['cross_fitted_z_perp_late']['mlp_test_rmse']:.4f}",
                flush=True,
            )
        part_a_res["tasks"][tname] = t_out

    # ------------------------------------------------------------------
    # PART B: Phase 2 Replacement & Cross-Family Transfer Coordinate Ablation
    # ------------------------------------------------------------------
    print("\n=== Part B: Controlled Uni-Mol 3D Coordinate Ablation on Phase 2 ===", flush=True)
    src_tr_at, src_tr_ok, _ = extract_atom_states_batched(src_model, src_tok, distill_smis, [best_src_blk], args.device, 32)
    src_va_at, src_va_ok, _ = extract_atom_states_batched(src_model, src_tok, val_smis, [best_src_blk], args.device, 32)
    src_anc_at, src_anc_ok, _ = extract_atom_states_batched(src_model, src_tok, disjoint_anc, [best_src_blk], args.device, 32)
    _, src_te_ok, _ = extract_atom_states_batched(src_model, src_tok, test_uniq, [best_src_blk], args.device, 32)

    tr_keep = [i for i, ok in enumerate(src_tr_ok) if ok]
    va_keep = [i for i, ok in enumerate(src_va_ok) if ok]
    tp_src = [p for p in test_pairs if src_te_ok[test_map[p["mol_neg"]]] and src_te_ok[test_map[p["mol_pos"]]]]
    tp_src_clusters = [p["scaffold_neg"] for p in tp_src]

    tgt_tr_atoms = [src_tr_at[best_src_blk][i] for i in tr_keep]
    tgt_va_atoms = [src_va_at[best_src_blk][i] for i in va_keep]
    d_mol = 512

    def slice_view(vname: str, smis: List[str]) -> Tuple[np.ndarray, List[np.ndarray]]:
        cls_all, atoms_all = p2_enc_all[vname]
        idxs = [p2_idx_map[s] for s in smis]
        cls_sub = cls_all[idxs]
        atoms_sub = align_encoder_atoms_to_rdkit(smis, [atoms_all[i] for i in idxs], "unimol_3d")
        return cls_sub, atoms_sub

    # (i) Zero-shot sensitivity of the ALREADY-TRAINED 3D projector
    ckpt_3d = p2_dir / "unimol_3d" / "atom_proj_qwen3_8b_molgraft_atom_align_only.pt"
    proj_3d_saved = AtomContextualProjector(d_mol=d_mol, d_llm=d_src, d_latent=512, n_heads=8, use_self_attn=True).to(args.device)
    proj_3d_saved.load_state_dict(torch.load(ckpt_3d, map_location=args.device, weights_only=True))
    proj_3d_saved.eval()

    zeroshot_sens = {}
    matched_train_source = {}
    pred_te_matched: Dict[str, List[np.ndarray]] = {}

    for vname in ["3d_etkdg_mmff", "2d_flat_z0", "3d_noisy_1.5A"]:
        cls_te_v, atoms_te_v = slice_view(vname, test_uniq)
        # (i) Feed view into already-trained 3D projector
        pred_zs = predict_atom_states(proj_3d_saved, cls_te_v, atoms_te_v, args.device)
        pn_zs = [pred_zs[test_map[p["mol_neg"]]] for p in tp_src]
        pp_zs = [pred_zs[test_map[p["mol_pos"]]] for p in tp_src]
        rz = eval_atom_patched_pairs_batched(src_model, src_tok, tp_src, pn_zs, pp_zs, best_src_blk, src_yes, src_no, args.device, 32)
        zeroshot_sens[vname] = {k: v for k, v in rz.items() if not k.startswith("per_pair")}

        # (ii) Matched training from scratch for ALL 3 views under identical epochs/seed/n_distill!
        cls_tr_v, atoms_tr_v = slice_view(vname, [distill_smis[i] for i in tr_keep])
        cls_va_v, atoms_va_v = slice_view(vname, [val_smis[i] for i in va_keep])
        proj_v, _ = train_atom_projector(
            model=src_model,
            tokenizer=src_tok,
            cls_train=cls_tr_v,
            atoms_train=atoms_tr_v,
            target_atoms_train=tgt_tr_atoms,
            cls_val=cls_va_v,
            atoms_val=atoms_va_v,
            target_atoms_val=tgt_va_atoms,
            block_idx=best_src_blk,
            d_mol=d_mol,
            d_llm=d_src,
            device=args.device,
            use_self_attn=True,
            use_kl=False,
            epochs=args.epochs,
            seed=args.seed,
        )
        pred_m = predict_atom_states(proj_v, cls_te_v, atoms_te_v, args.device)
        del proj_v
        torch.cuda.empty_cache()
        pn_m = [pred_m[test_map[p["mol_neg"]]] for p in tp_src]
        pp_m = [pred_m[test_map[p["mol_pos"]]] for p in tp_src]
        rm = eval_atom_patched_pairs_batched(src_model, src_tok, tp_src, pn_m, pp_m, best_src_blk, src_yes, src_no, args.device, 32)

        pred_te_matched[vname] = pred_m
        matched_train_source[vname] = {
            "true_donor": {k: v for k, v in rm.items() if not k.startswith("per_pair")},
            "_per_pair": rm["per_pair_flip_ok"],
        }
        print(
            f"  [Phase2 Qwen3@L8 | {vname}] ZeroShot3DProj={zeroshot_sens[vname]['pair_flip_acc']:.3f} | "
            f"MatchedTrain={matched_train_source[vname]['true_donor']['pair_flip_acc']:.3f}",
            flush=True,
        )

    del proj_3d_saved, src_model, src_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Cross-family disjoint-anchor transfer to Llama-3.1-8B@L10 (N=1000 disjoint anchors!)
    tgt_key = "llama31_8b"
    tgt_cfg = LLM_REGISTRY[tgt_key]
    best_tgt_blk = int(p1b["targets"][tgt_key]["best_val_causal_layer"])
    tgt_model, tgt_tok = load_llm_bf16(tgt_cfg["path"], args.device)
    tgt_yes, tgt_no = resolve_yes_no_token_ids(tgt_tok)

    tgt_anc_at, tgt_anc_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, disjoint_anc, [best_tgt_blk], args.device, 32)
    tgt_va_at, tgt_va_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, val_smis, [best_tgt_blk], args.device, 32)
    _, tgt_te_ok, _ = extract_atom_states_batched(tgt_model, tgt_tok, test_uniq, [best_tgt_blk], args.device, 32)

    anc_ok_i = [i for i in range(len(disjoint_anc)) if src_anc_ok[i] and tgt_anc_ok[i]]
    vb_ok_i = [i for i in range(len(val_smis)) if src_va_ok[i] and tgt_va_ok[i]]
    tp_tgt = [
        p for p in test_pairs
        if src_te_ok[test_map[p["mol_neg"]]] and src_te_ok[test_map[p["mol_pos"]]]
        and tgt_te_ok[test_map[p["mol_neg"]]] and tgt_te_ok[test_map[p["mol_pos"]]]
    ]
    tp_tgt_clusters = [p["scaffold_neg"] for p in tp_tgt]

    Xa_tr = np.concatenate([src_anc_at[best_src_blk][i] for i in anc_ok_i], axis=0)
    Xb_tr = np.concatenate([tgt_anc_at[best_tgt_blk][i] for i in anc_ok_i], axis=0)
    Xa_va = np.concatenate([src_va_at[best_src_blk][i] for i in vb_ok_i], axis=0)
    Xb_va = np.concatenate([tgt_va_at[best_tgt_blk][i] for i in vb_ok_i], axis=0)
    br, _ = fit_tuned_bridge(Xa_tr, Xb_tr, Xa_va, Xb_va, ranks=(None, 256, 512, 1024))

    transfer_res = {}
    transfer_pp = {}
    for vname in ["3d_etkdg_mmff", "2d_flat_z0", "3d_noisy_1.5A"]:
        pred_b = predict_atom_list_fast(br, pred_te_matched[vname])
        pn = [pred_b[test_map[p["mol_neg"]]] for p in tp_tgt]
        pp = [pred_b[test_map[p["mol_pos"]]] for p in tp_tgt]
        rt = eval_atom_patched_pairs_batched(tgt_model, tgt_tok, tp_tgt, pn, pp, best_tgt_blk, tgt_yes, tgt_no, args.device, 32)
        transfer_res[vname] = {k: v for k, v in rt.items() if not k.startswith("per_pair")}
        transfer_pp[vname] = rt["per_pair_flip_ok"]
        print(f"  [Phase2 Transfer -> Llama3.1@L10 | {vname}] FlipAcc={transfer_res[vname]['pair_flip_acc']:.3f}", flush=True)

    del tgt_model, tgt_tok
    gc.collect()
    torch.cuda.empty_cache()

    results = {
        "protocol": "unimol_3d_coordinate_ablation_v1",
        "noise_std_angstrom": 1.5,
        "conformer_stats": {
            "phase1c_esol_qm9": p1c_conf_stats,
            "phase2_all_pool": p2_conf_stats,
            "phase2_test_edit_pairs": test_conf_stats,
        },
        "part_a_phase1c_probes": part_a_res,
        "part_b_phase2_replacement": {
            "source_zero_shot_3d_proj_sensitivity": zeroshot_sens,
            "source_matched_training": {
                k: v["true_donor"] for k, v in matched_train_source.items()
            },
            "source_bootstrap_3d_vs_2dflat": paired_cluster_bootstrap(
                matched_train_source["3d_etkdg_mmff"]["_per_pair"],
                matched_train_source["2d_flat_z0"]["_per_pair"],
                tp_src_clusters,
            ),
            "source_bootstrap_3d_vs_noisy": paired_cluster_bootstrap(
                matched_train_source["3d_etkdg_mmff"]["_per_pair"],
                matched_train_source["3d_noisy_1.5A"]["_per_pair"],
                tp_src_clusters,
            ),
            "transfer_llama31_disjoint": {
                "n_anchor_mols_requested": len(disjoint_anc),
                "n_anchor_mols_used": len(anc_ok_i),
                "n_anchor_atoms_used": int(Xa_tr.shape[0]),
                "n_test_pairs": len(tp_tgt),
                "views": transfer_res,
            },
            "transfer_bootstrap_3d_vs_2dflat": paired_cluster_bootstrap(
                transfer_pp["3d_etkdg_mmff"], transfer_pp["2d_flat_z0"], tp_tgt_clusters
            ),
            "transfer_bootstrap_3d_vs_noisy": paired_cluster_bootstrap(
                transfer_pp["3d_etkdg_mmff"], transfer_pp["3d_noisy_1.5A"], tp_tgt_clusters
            ),
        },
    }
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nUNIMOL_3D_COORD_ABLATION_COMPLETE -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
