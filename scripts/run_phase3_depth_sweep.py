"""Phase 3 Downstream Injection-Depth Sweep (Major Reviewer Control).

Evaluates MolGraft-Frozen (SpanCrossAttentionGraft, 100% frozen LLM) across 6 injection
depths L in {0, 4, 8, 12, 18, 27} on Qwen3-8B + 3D Uni-Mol for BACE and BBBP
over 3 seeds {42, 101, 202}, directly testing whether downstream performance
tracks the mechanistically identified early-mid injection window.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from molgraft.paths import LLM_REGISTRY
from run_phase3_downstream import (
    build_fixed_randomized_panel,
    encode_molecules_cached,
    load_llm_bf16,
    train_and_eval_moleculenet_method,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model", type=str, default="qwen3_8b")
    ap.add_argument("--encoder", type=str, default="unimol_3d")
    ap.add_argument("--tasks", type=str, default="bace,bbbp")
    ap.add_argument("--depths", type=str, default="0,4,8,12,18,27")
    ap.add_argument("--seeds", type=str, default="42,101,202")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--skip-rand", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / f"{args.model}_{args.encoder}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "phase3_depth_sweep_results.json"

    with open(data_dir / "registry" / "moleculenet_splits.json") as f:
        mnet = json.load(f)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    depths = [int(d) for d in args.depths.split(",") if d.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    all_smis = sorted({r["smiles"] for t in tasks for sp in ("train", "val", "test") for r in mnet[t][sp]})
    cache_path = Path(args.out_dir) / "enc_caches" / f"{args.encoder}_{args.model}_depthsweep_{len(all_smis)}_fp32.npz"
    cls_arr, atom_list, d_mol = encode_molecules_cached(
        args.encoder, all_smis, cache_path, args.device, strict_atom_order=False
    )
    cls_map = {s: cls_arr[i] for i, s in enumerate(all_smis)}
    atom_map = {s: atom_list[i] for i, s in enumerate(all_smis)}

    cfg = LLM_REGISTRY[args.model]
    base_model, tok = load_llm_bf16(cfg["path"], args.device)
    d_llm = int(cfg["hidden_size"])
    num_layers = int(cfg["num_layers"])

    results = {
        "model": args.model,
        "num_layers": num_layers,
        "encoder": args.encoder,
        "epochs": args.epochs,
        "seeds": seeds,
        "depths": depths,
        "tasks": {},
    }

    for t in tasks:
        if args.skip_rand:
            rand_panel = [[] for _ in mnet[t]["test"]]
            rand_elig = [False] * len(mnet[t]["test"])
        else:
            rand_panel, rand_elig = build_fixed_randomized_panel(mnet[t]["test"], n_spellings=3, seed=2027)
        results["tasks"][t] = {}
        for blk in depths:
            method_name = "layer0_frozen" if blk == 0 else "molgraft_frozen"
            runs = []
            for s in seeds:
                res_s, base_model = train_and_eval_moleculenet_method(
                    base_model, tok, t, mnet[t], rand_panel, rand_elig,
                    cls_map, atom_map, d_mol, d_llm,
                    method=method_name, mid_block=blk, device=args.device,
                    seed=s, epochs=args.epochs, eval_nlp_after=None,
                )
                runs.append(res_s)
                print(
                    f"  [DepthSweep {t} | L={blk:2d} ({100*blk/num_layers:4.1f}%) | s={s}] "
                    f"test={res_s['test_metrics']} gate={res_s['learned_tanh_gate']:.3f}",
                    flush=True,
                )
            metric_key = "auroc" if mnet[t]["task_type"] == "classification" else "rmse_all_imputed"
            vals = [r["test_metrics"][metric_key] for r in runs]
            results["tasks"][t][str(blk)] = {
                "block_idx": blk,
                "rel_depth": blk / float(num_layers),
                "metric_key": metric_key,
                "mean": float(np.mean(vals)),
                "std_ddof0": float(np.std(vals, ddof=0)),
                "runs": runs,
            }
            print(
                f"==> [{t} | L={blk:2d}] {metric_key} = {np.mean(vals):.4f} +- {np.std(vals, ddof=0):.4f}",
                flush=True,
            )
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)

    print(f"Saved complete depth sweep to {out_file}", flush=True)


if __name__ == "__main__":
    main()
