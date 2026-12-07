"""Build a single unified, canonical, leak-free molecule registry and task splits
BEFORE running any anatomy, distillation, bridge, or downstream experiments.

Strict Anti-Leakage Guarantees (Verified by assertions before writing):
1. All MoleculeNet and ChEBI-20 official splits are preserved separately for standard
   benchmark comparability, AND ChEBI-20 emits an explicitly deduplicated, scaffold-audited
   test subset (`test_audited`) with zero SMILES or scaffold overlap against ChEBI train/val.
2. For the shared anatomy / distillation / bridge / minimal-edit benchmark universe,
   scaffolds are partitioned FIRST into pairwise-disjoint ownership buckets:
   - `unlabeled_train_scafs` (for distill_pool, bridge_anchors, anatomy_train)
   - `val_holdout_scafs` (for anatomy_val and edit_pairs_val)
   - `test_holdout_scafs` (for anatomy_test and edit_pairs_test)
   All downstream MoleculeNet val/test and ChEBI val/test SMILES & scaffolds are reserved
   and strictly excluded from the unlabeled distillation/bridge/anatomy pools.
3. For every minimal edit pair (mol_neg, mol_pos), BOTH endpoints and BOTH scaffolds are
   checked against all other folds and downstream reservations; cross-fold endpoint leaks
   (e.g., benzene -> pyridine crossing into another fold) are rejected at construction time.
4. MoleculeNet CSV deduplication handles classification vs regression explicitly.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molgraft.chemistry import (
    canonicalize_smiles,
    is_single_component,
    get_murcko_scaffold,
    get_molecular_formula,
    get_basic_descriptors,
    enumerate_randomized_smiles,
    scaffold_split_indices,
    construct_minimal_edit_pairs,
)


def load_moleculenet_csv(path: Path, smiles_col: str, target_col: str, task_type: str) -> List[Dict]:
    df = pd.read_csv(path)
    seen: Dict[str, List[float]] = {}
    for _, row in df.iterrows():
        smi = canonicalize_smiles(str(row[smiles_col]))
        if not smi:
            continue
        val = row[target_col]
        if pd.isna(val) or not np.isfinite(float(val)):
            continue
        seen.setdefault(smi, []).append(float(val))

    rows = []
    for smi, vals in sorted(seen.items()):
        if task_type == "classification":
            uniq = {int(round(v)) for v in vals}
            if not uniq.issubset({0, 1}) or len(uniq) > 1:
                continue
            target_val = float(next(iter(uniq)))
        else:
            target_val = float(np.mean(vals))
        rows.append({
            "smiles": smi,
            "target": target_val,
            "scaffold": get_murcko_scaffold(smi),
            "formula": get_molecular_formula(smi),
        })
    return rows


def load_chebi20(chebi_dir: Path) -> Dict[str, List[Dict]]:
    """Load ChEBI-20 official splits, deduplicate canonical identities per split,
    and construct an explicitly scaffold-audited test holdout."""
    raw: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    if (chebi_dir / "dataset_dict.json").exists():
        from datasets import load_from_disk
        ds = load_from_disk(str(chebi_dir))
        for sp in ["train", "validation", "test"]:
            if sp not in ds:
                raise ValueError(f"Missing required ChEBI-20 split: {sp}")
            cols = ds[sp].column_names
            s_col = next((c for c in ["SMILES", "smiles", "mol"] if c in cols), None)
            d_col = next((c for c in ["description", "caption", "Description", "desc"] if c in cols), None)
            if s_col is None or d_col is None:
                raise ValueError(f"Unexpected ChEBI-20 columns in {sp}: {cols}")
            for row in ds[sp]:
                smi = canonicalize_smiles(str(row[s_col]))
                desc = str(row[d_col]).strip()
                if smi and desc:
                    raw[sp].append({
                        "smiles": smi,
                        "description": desc,
                        "scaffold": get_murcko_scaffold(smi),
                    })
    else:
        for sp in ["train", "validation", "test"]:
            fp = chebi_dir / f"{sp}.txt"
            if not fp.exists():
                raise FileNotFoundError(f"Missing ChEBI-20 split file: {fp}")
            with open(fp, "r", encoding="utf-8") as f:
                _ = f.readline()
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    smi = canonicalize_smiles(parts[1])
                    desc = parts[2].strip()
                    if smi and desc:
                        raw[sp].append({
                            "smiles": smi,
                            "description": desc,
                            "scaffold": get_murcko_scaffold(smi),
                        })

    # Deduplicate canonical SMILES within each split (keeping first deterministic description)
    deduped: Dict[str, List[Dict]] = {}
    for sp, rows in raw.items():
        seen_s: Set[str] = set()
        out_rows = []
        for r in rows:
            if r["smiles"] not in seen_s:
                seen_s.add(r["smiles"])
                out_rows.append(r)
        deduped[sp] = out_rows

    # Build scaffold-audited test holdout (zero SMILES and zero non-acyclic scaffold overlap with train/val)
    tr_val_smis = {r["smiles"] for r in deduped["train"] + deduped["validation"]}
    tr_val_scafs = {r["scaffold"] for r in deduped["train"] + deduped["validation"]}
    audited_test = [
        r for r in deduped["test"]
        if r["smiles"] not in tr_val_smis and r["scaffold"] not in tr_val_scafs
    ]
    deduped["test_audited"] = audited_test
    return deduped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = data_dir / "registry"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Load MoleculeNet official-style scaffold splits
    mnet_specs = {
        "esol": ("esol.csv", "smiles", "measured log solubility in mols per litre", "regression"),
        "lipo": ("lipo.csv", "smiles", "exp", "regression"),
        "bace": ("bace.csv", "mol", "Class", "classification"),
        "bbbp": ("bbbp.csv", "smiles", "p_np", "classification"),
    }
    mnet_splits = {}
    for name, (fname, scol, tcol, task_type) in mnet_specs.items():
        fp = data_dir / "moleculenet" / fname
        rows = load_moleculenet_csv(fp, scol, tcol, task_type=task_type)
        smis = [r["smiles"] for r in rows]
        tr, va, te = scaffold_split_indices(smis, (0.8, 0.1, 0.1), seed=args.seed, acyclic_policy="single_group")
        mnet_splits[name] = {
            "task_type": task_type,
            "n_total": len(rows),
            "train": [rows[i] for i in tr],
            "val": [rows[i] for i in va],
            "test": [rows[i] for i in te],
        }
        print(f"[MNET] {name}: total={len(rows)} train={len(tr)} val={len(va)} test={len(te)}")

    # 2. Load ChEBI-20
    chebi = load_chebi20(data_dir / "chebi20")
    print(
        f"[ChEBI-20] train={len(chebi['train'])} val={len(chebi['validation'])} "
        f"test={len(chebi['test'])} test_audited={len(chebi['test_audited'])}"
    )

    # 3. Reserve ALL downstream val/test SMILES & scaffolds (MoleculeNet val/test + ChEBI val/test)
    reserved_downstream_smiles: Set[str] = set()
    reserved_downstream_scaffolds: Set[str] = set()
    for sp in mnet_splits.values():
        for r in sp["val"] + sp["test"]:
            reserved_downstream_smiles.add(r["smiles"])
            reserved_downstream_scaffolds.add(r["scaffold"])
    for r in chebi["validation"] + chebi["test"]:
        reserved_downstream_smiles.add(r["smiles"])
        reserved_downstream_scaffolds.add(r["scaffold"])

    # Build clean single-component cyclic candidate pool strictly outside downstream val/test
    pool_mols: Dict[str, str] = {}
    for r in chebi["train"]:
        if is_single_component(r["smiles"]):
            pool_mols[r["smiles"]] = r["scaffold"]
    for sp in mnet_splits.values():
        for r in sp["train"]:
            if is_single_component(r["smiles"]):
                pool_mols[r["smiles"]] = r["scaffold"]

    eligible_smis = sorted(
        s for s, sc in pool_mols.items()
        if s not in reserved_downstream_smiles
        and sc not in reserved_downstream_scaffolds
        and sc != "__ACYCLIC__"
    )

    # Partition eligible scaffolds FIRST into 3 strictly disjoint ownership buckets
    tr_idx, va_idx, te_idx = scaffold_split_indices(eligible_smis, (0.72, 0.12, 0.16), seed=args.seed)
    pool_train_smis = [eligible_smis[i] for i in tr_idx]
    pool_val_smis = [eligible_smis[i] for i in va_idx]
    pool_test_smis = [eligible_smis[i] for i in te_idx]

    train_scafs_raw = {pool_mols[s] for s in pool_train_smis}
    val_scafs_raw = {pool_mols[s] for s in pool_val_smis}
    test_scafs_raw = {pool_mols[s] for s in pool_test_smis}

    # Build edit_pairs_val forbidding test/train/downstream endpoints & scaffolds
    forb_for_val_smi = set(pool_train_smis) | set(pool_test_smis) | reserved_downstream_smiles
    forb_for_val_scaf = train_scafs_raw | test_scafs_raw | reserved_downstream_scaffolds
    edit_pairs_val = construct_minimal_edit_pairs(
        pool_val_smis,
        max_pairs_per_edit=30,
        seed=args.seed,
        min_tanimoto=0.45,
        forbidden_smiles=forb_for_val_smi,
        forbidden_scaffolds=forb_for_val_scaf,
        fold_prefix="val_",
    )

    # Collect realized val-edit endpoints/scaffolds so edit_test NEVER touches them either
    val_edit_smis = {p.mol_neg for p in edit_pairs_val} | {p.mol_pos for p in edit_pairs_val}
    val_edit_scafs = {p.scaffold_neg for p in edit_pairs_val} | {p.scaffold_pos for p in edit_pairs_val}

    forb_for_test_smi = set(pool_train_smis) | set(pool_val_smis) | val_edit_smis | reserved_downstream_smiles
    forb_for_test_scaf = train_scafs_raw | val_scafs_raw | val_edit_scafs | reserved_downstream_scaffolds
    edit_pairs_test = construct_minimal_edit_pairs(
        pool_test_smis,
        max_pairs_per_edit=50,
        seed=args.seed + 1,
        min_tanimoto=0.45,
        forbidden_smiles=forb_for_test_smi,
        forbidden_scaffolds=forb_for_test_scaf,
        fold_prefix="test_",
    )

    test_edit_smis = {p.mol_neg for p in edit_pairs_test} | {p.mol_pos for p in edit_pairs_test}
    test_edit_scafs = {p.scaffold_neg for p in edit_pairs_test} | {p.scaffold_pos for p in edit_pairs_test}

    # Clean unlabeled pool (strictly outside all val/test/edit/downstream endpoints & scaffolds)
    all_holdout_smis = val_edit_smis | test_edit_smis | set(pool_val_smis) | set(pool_test_smis) | reserved_downstream_smiles
    all_holdout_scafs = val_edit_scafs | test_edit_scafs | val_scafs_raw | test_scafs_raw | reserved_downstream_scaffolds

    clean_unlabeled_pool = [
        s for s in pool_train_smis
        if s not in all_holdout_smis and pool_mols[s] not in all_holdout_scafs
    ]
    rng.shuffle(clean_unlabeled_pool)

    # Also build edit-clean copies of MoleculeNet & ChEBI train splits for any cross-task evaluation
    # (while preserving the exact official splits for standard MoleculeNet/ChEBI reporting)
    edit_all_smis = val_edit_smis | test_edit_smis
    edit_all_scafs = val_edit_scafs | test_edit_scafs

    bridge_anchors = clean_unlabeled_pool[: min(5000, len(clean_unlabeled_pool))]
    distill_pool = clean_unlabeled_pool[: min(12000, len(clean_unlabeled_pool))]

    # Anatomy sets: 2000 train, 400 val, 600 test (strictly scaffold disjoint!)
    rng_anat = random.Random(args.seed + 99)
    anat_train = list(clean_unlabeled_pool[:2000])
    anat_val = [s for s in pool_val_smis if s not in test_edit_smis and pool_mols[s] not in test_edit_scafs]
    rng_anat.shuffle(anat_val)
    anat_val = anat_val[:400]
    anat_test = [s for s in pool_test_smis if s not in val_edit_smis and pool_mols[s] not in val_edit_scafs]
    rng_anat.shuffle(anat_test)
    anat_test = anat_test[:600]

    def attach_spellings(smis: List[str], seed_offset: int) -> List[Dict]:
        recs = []
        for idx, s in enumerate(smis):
            rands = enumerate_randomized_smiles(s, n=5, seed=args.seed + seed_offset + idx, include_canonical_fallback=True)
            distinct = list(dict.fromkeys(rands))
            recs.append({
                "smiles": s,
                "rand_a": distinct[0] if len(distinct) >= 1 else None,
                "rand_b": distinct[1] if len(distinct) >= 2 else None,
                "rand_all": distinct,
                "cross_spelling_eligible": len(distinct) >= 2,
                "scaffold": get_murcko_scaffold(s),
                "formula": get_molecular_formula(s),
                "descriptors": get_basic_descriptors(s),
            })
        return recs

    anatomy_data = {
        "train": attach_spellings(anat_train, 1000),
        "val": attach_spellings(anat_val, 2000),
        "test": attach_spellings(anat_test, 3000),
    }

    # --- EXHAUSTIVE ANTI-LEAKAGE ASSERTIONS ---
    u_smis = set(distill_pool) | set(bridge_anchors) | {r["smiles"] for r in anatomy_data["train"]}
    u_scafs = {get_murcko_scaffold(s) for s in u_smis}
    av_scafs = {r["scaffold"] for r in anatomy_data["val"]}
    at_scafs = {r["scaffold"] for r in anatomy_data["test"]}

    assert u_scafs.isdisjoint(av_scafs), "Leak: unlabeled vs anatomy_val"
    assert u_scafs.isdisjoint(at_scafs), "Leak: unlabeled vs anatomy_test"
    assert av_scafs.isdisjoint(at_scafs), "Leak: anatomy_val vs anatomy_test"
    assert u_scafs.isdisjoint(val_edit_scafs), "Leak: unlabeled vs edit_val"
    assert u_scafs.isdisjoint(test_edit_scafs), "Leak: unlabeled vs edit_test"
    assert val_edit_scafs.isdisjoint(test_edit_scafs), "Leak: edit_val vs edit_test"
    assert val_edit_smis.isdisjoint(test_edit_smis), "Leak: edit_val SMILES vs edit_test SMILES"
    assert val_edit_scafs.isdisjoint(reserved_downstream_scaffolds), "Leak: edit_val vs downstream val/test"
    assert test_edit_scafs.isdisjoint(reserved_downstream_scaffolds), "Leak: edit_test vs downstream val/test"
    assert u_scafs.isdisjoint(reserved_downstream_scaffolds), "Leak: unlabeled vs downstream val/test"
    # Verify global uniqueness of pair IDs
    all_pids = [p.pair_id for p in edit_pairs_val + edit_pairs_test]
    assert len(all_pids) == len(set(all_pids)), "Duplicate edit pair_id detected!"

    with open(out_dir / "moleculenet_splits.json", "w") as f:
        json.dump(mnet_splits, f)
    with open(out_dir / "chebi20_splits.json", "w") as f:
        json.dump(chebi, f)
    with open(out_dir / "anatomy_splits.json", "w") as f:
        json.dump(anatomy_data, f)
    with open(out_dir / "edit_pairs.json", "w") as f:
        json.dump(
            {
                "val": [asdict(p) for p in edit_pairs_val],
                "test": [asdict(p) for p in edit_pairs_test],
            },
            f,
            indent=2,
        )
    with open(out_dir / "unlabeled_pools.json", "w") as f:
        json.dump(
            {
                "bridge_anchors_5000": bridge_anchors,
                "distill_pool": distill_pool,
                "edit_excluded_scaffolds": sorted(edit_all_scafs),
                "edit_excluded_smiles": sorted(edit_all_smis),
            },
            f,
        )

    summary = {
        "n_eligible_single_component_cyclic": len(eligible_smis),
        "n_distill_pool": len(distill_pool),
        "n_bridge_anchors": len(bridge_anchors),
        "n_anatomy_train": len(anatomy_data["train"]),
        "n_anatomy_val": len(anatomy_data["val"]),
        "n_anatomy_test": len(anatomy_data["test"]),
        "anatomy_test_cross_spelling_eligible": sum(1 for r in anatomy_data["test"] if r["cross_spelling_eligible"]),
        "n_edit_pairs_val": len(edit_pairs_val),
        "n_edit_pairs_test": len(edit_pairs_test),
        "chebi20_test_official": len(chebi["test"]),
        "chebi20_test_audited": len(chebi["test_audited"]),
        "all_anti_leakage_assertions_passed": True,
    }
    with open(out_dir / "registry_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("REGISTRY_BUILT_SUCCESSFULLY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
