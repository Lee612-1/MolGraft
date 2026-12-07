"""Molecular standardization, scaffold splitting, deterministic 3D conformers,
structured-text baselines, and paired minimal molecular edit benchmarks.

Invariants enforced:
1. Canonical isomeric SMILES standardization via RDKit.
2. Strict Murcko scaffold splitting with explicit acyclic policy.
3. Single-component filter on minimal structural edits (never silently drops fragments).
4. Globally unique deterministic pair IDs, Tanimoto floor, and strict control balance.
5. Distinct-only randomized SMILES enumeration (never pads duplicate spellings).
6. Deterministic RDKit ETKDGv3+MMFF conformer generation reporting embed & opt status separately.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Standardization & Scaffold Splitting
# ---------------------------------------------------------------------------

def canonicalize_smiles(smiles: str, isomeric: bool = True) -> Optional[str]:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def is_single_component(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return len(Chem.GetMolFrags(mol)) == 1


def get_murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "__INVALID__"
    if not include_chirality:
        Chem.RemoveStereochemistry(mol)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        # Fallback for rare RDKit 2026 kekulization/stereo edge cases on non-chiral scaffold
        try:
            mol_clean = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol_clean, includeChirality=False) if mol_clean else ""
        except Exception:
            scaf = ""
    if not scaf:
        return "__ACYCLIC__"
    return scaf


def get_molecular_formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return rdMolDescriptors.CalcMolFormula(mol)


def get_basic_descriptors(smiles: str) -> Dict[str, float]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return {
        "smiles_len": float(len(smiles)),
        "heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "mol_wt": float(Descriptors.MolWt(mol)),
        "num_rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "num_aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "num_hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "num_hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "rot_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "n_C": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)),
        "n_N": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)),
        "n_O": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)),
        "n_S": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 16)),
        "n_F": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)),
        "n_Cl": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 17)),
        "n_Br": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 35)),
        "n_I": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 53)),
    }


def enumerate_randomized_smiles(
    smiles: str,
    n: int = 5,
    seed: int = 42,
    include_canonical_fallback: bool = True,
) -> List[str]:
    """Return up to n genuinely DISTINCT valid SMILES spellings (no silent duplicate padding).

    If fewer than n distinct non-canonical spellings exist (e.g., symmetric benzene),
    returns only genuinely unique strings (optionally including canonical once).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    rng = random.Random(seed ^ int(hashlib.md5(canon.encode()).hexdigest()[:8], 16))
    seen: Set[str] = {canon}
    out: List[str] = []
    n_atoms = mol.GetNumAtoms()
    attempts = 0
    max_attempts = max(60, n * 20)
    while len(out) < n and attempts < max_attempts:
        attempts += 1
        order = list(range(n_atoms))
        rng.shuffle(order)
        rmol = Chem.RenumberAtoms(mol, order)
        s = Chem.MolToSmiles(rmol, canonical=False, isomericSmiles=True)
        if s not in seen:
            seen.add(s)
            out.append(s)
    if include_canonical_fallback and len(out) < n:
        out.append(canon)
    return out


def scaffold_split_indices(
    smiles_list: Sequence[str],
    fracs: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    acyclic_policy: str = "single_group",
) -> Tuple[List[int], List[int], List[int]]:
    """Strict Bemis-Murcko scaffold split with deterministic tie-breaking."""
    assert abs(sum(fracs) - 1.0) < 1e-6
    groups: Dict[str, List[int]] = {}
    keys_per_idx: List[str] = []
    for idx, smi in enumerate(smiles_list):
        scaf = get_murcko_scaffold(smi)
        if scaf == "__ACYCLIC__" and acyclic_policy == "by_formula":
            scaf = f"__ACYCLIC__{get_molecular_formula(smi)}"
        groups.setdefault(scaf, []).append(idx)
        keys_per_idx.append(scaf)

    def group_key(item: Tuple[str, List[int]]):
        scaf, idxs = item
        h = hashlib.sha256(f"{seed}:{scaf}".encode()).hexdigest()
        return (-len(idxs), h)

    ordered_groups = sorted(groups.items(), key=group_key)
    n_total = len(smiles_list)
    n_train = int(round(fracs[0] * n_total))
    n_val = int(round(fracs[1] * n_total))

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for scaf, idxs in ordered_groups:
        if len(train_idx) + len(idxs) <= n_train or len(train_idx) == 0:
            train_idx.extend(idxs)
        elif len(val_idx) + len(idxs) <= n_val:
            val_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    # Assert strict scaffold-key disjointness across all folds
    tr_k = {keys_per_idx[i] for i in train_idx}
    va_k = {keys_per_idx[i] for i in val_idx}
    te_k = {keys_per_idx[i] for i in test_idx}
    assert tr_k.isdisjoint(va_k) and tr_k.isdisjoint(te_k) and va_k.isdisjoint(te_k)
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def compute_morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# ---------------------------------------------------------------------------
# Deterministic RDKit 3D Conformer Generator (Strictly Fixed Protocol)
# ---------------------------------------------------------------------------

def generate_deterministic_3d_conformer(
    canonical_smiles: str,
    seed: int = 2027,
    remove_hydrogens_after: bool = True,
) -> Tuple[List[str], np.ndarray, bool, bool]:
    """Generate a single deterministic 3D conformer from canonical SMILES.

    Returns: (atom_symbols, coords [N_atoms, 3] float32, embed_3d_ok, opt_converged)
    """
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {canonical_smiles}")

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    if hasattr(params, "maxIterations"):
        params.maxIterations = 100

    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid == -1:
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params)

    embed_ok = cid != -1
    opt_converged = False
    if embed_ok:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                rc = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
            else:
                rc = AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
            opt_converged = (rc == 0)
        except Exception:
            opt_converged = False
    else:
        AllChem.Compute2DCoords(mol_h)

    target_mol = Chem.RemoveHs(mol_h) if remove_hydrogens_after else mol_h
    conf = target_mol.GetConformer()
    atoms = [a.GetSymbol() for a in target_mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(target_mol.GetNumAtoms())],
        dtype=np.float32,
    )
    return atoms, coords, embed_ok, opt_converged


# ---------------------------------------------------------------------------
# Structured Text Baselines (Atom/Bond Table & MolJSON — MolRepBench comparator)
# ---------------------------------------------------------------------------

def smiles_to_atom_bond_table(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    atoms = [
        f"{a.GetIdx()}:{a.GetSymbol()}(q={a.GetFormalCharge()},ar={int(a.GetIsAromatic())})"
        for a in mol.GetAtoms()
    ]
    bmap = {
        Chem.BondType.SINGLE: "-",
        Chem.BondType.DOUBLE: "=",
        Chem.BondType.TRIPLE: "#",
        Chem.BondType.AROMATIC: ":",
    }
    bonds = [
        f"{b.GetBeginAtomIdx()}{bmap.get(b.GetBondType(), '~')}{b.GetEndAtomIdx()}"
        for b in mol.GetBonds()
    ]
    return f"Atoms: {' '.join(atoms)} | Bonds: {' '.join(bonds)}"


def smiles_to_moljson(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "{}"
    obj = {
        "atoms": [
            {
                "id": a.GetIdx(),
                "el": a.GetSymbol(),
                "arom": bool(a.GetIsAromatic()),
                "ch": a.GetFormalCharge(),
                "h": a.GetTotalNumHs(),
            }
            for a in mol.GetAtoms()
        ],
        "bonds": [
            [b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()).lower()]
            for b in mol.GetBonds()
        ],
    }
    return json.dumps(obj, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Deterministic 2D Structural Properties & Paired Minimal Molecular Edits
# ---------------------------------------------------------------------------

STRUCTURAL_PATTERNS = {
    "has_nitrogen": ("[N,n]", "Does this molecule contain at least one nitrogen atom?"),
    "has_halogen": ("[F,Cl,Br,I]", "Does this molecule contain at least one halogen atom (F, Cl, Br, or I)?"),
    "has_sulfur": ("[S,s]", "Does this molecule contain at least one sulfur atom?"),
    "has_oxygen": ("[O,o]", "Does this molecule contain at least one oxygen atom?"),
    "has_hydroxyl": ("[OX2H]", "Does this molecule contain a hydroxyl (-OH) group?"),
    "has_carbonyl": ("[CX3]=[OX1]", "Does this molecule contain a carbonyl (C=O) group?"),
    "has_amide": ("[NX3][CX3](=[OX1])", "Does this molecule contain an amide functional group?"),
    "has_carboxyl": ("[CX3](=O)[OX2H1]", "Does this molecule contain a carboxylic acid (-COOH) group?"),
    "has_nitro": ("[$([NX3](=O)=O),$([NX3+](=O)[O-])]", "Does this molecule contain a nitro (-NO2) group?"),
    "has_cyano": ("[CX2]#[NX1]", "Does this molecule contain a nitrile / cyano (-C#N) group?"),
    "has_aromatic_ring": ("a1aaaaa1", "Does this molecule contain a six-membered aromatic ring?"),
    "has_heterocycle": ("[!#6;r]", "Does this molecule contain a heterocyclic ring (a ring with a non-carbon atom)?"),
}

_COMPILED_SMARTS = {k: Chem.MolFromSmarts(v[0]) for k, v in STRUCTURAL_PATTERNS.items()}


def evaluate_structural_properties(smiles: str) -> Dict[str, int]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    out = {}
    for name, pat in _COMPILED_SMARTS.items():
        out[name] = int(mol.HasSubstructMatch(pat))
    out["has_fused_rings"] = int(
        any(
            len(set(r1).intersection(r2)) >= 2
            for i, r1 in enumerate(mol.GetRingInfo().AtomRings())
            for r2 in mol.GetRingInfo().AtomRings()[i + 1 :]
        )
    )
    out["has_chiral_center"] = int(len(Chem.FindMolChiralCenters(mol, includeUnassigned=False)) > 0)
    return out


QUESTION_TEXT = {
    **{k: v[1] for k, v in STRUCTURAL_PATTERNS.items()},
    "has_fused_rings": "Does this molecule contain fused rings (two rings sharing at least two atoms)?",
    "has_chiral_center": "Does this molecule have at least one specified tetrahedral stereocenter (chiral center)?",
}


@dataclass
class MinimalEditPair:
    pair_id: str
    edit_type: str
    target_prop: str
    control_prop: str
    mol_pos: str
    mol_neg: str
    control_val: int
    scaffold_pos: str
    scaffold_neg: str
    tanimoto: float


def _edit_add_or_replace_group(mol: Chem.Mol, smarts_rxn: str) -> Optional[str]:
    # Enforce single-component input so RDKit reaction never silently drops a spectator fragment
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    rxn = AllChem.ReactionFromSmarts(smarts_rxn)
    prods = rxn.RunReactants((mol,))
    for prod_tuple in prods:
        p = prod_tuple[0]
        try:
            Chem.SanitizeMol(p)
            if len(Chem.GetMolFrags(p)) != 1:
                continue
            return Chem.MolToSmiles(p, canonical=True, isomericSmiles=True)
        except Exception:
            continue
    return None


MINIMAL_EDIT_REACTIONS = [
    (
        "add_chlorine_arom",
        "has_halogen",
        "[cH:1]>>[c:1]Cl",
        ["has_nitrogen", "has_oxygen", "has_carbonyl", "has_amide", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_fluorine_arom",
        "has_halogen",
        "[cH:1]>>[c:1]F",
        ["has_nitrogen", "has_oxygen", "has_carbonyl", "has_amide", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_hydroxyl_arom",
        "has_hydroxyl",
        "[cH:1]>>[c:1]O",
        ["has_nitrogen", "has_halogen", "has_carbonyl", "has_amide", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_nitro_arom",
        "has_nitro",
        "[cH:1]>>[c:1][N+](=O)[O-]",
        ["has_halogen", "has_hydroxyl", "has_carbonyl", "has_amide", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_cyano_arom",
        "has_cyano",
        "[cH:1]>>[c:1]C#N",
        ["has_halogen", "has_hydroxyl", "has_oxygen", "has_carbonyl", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_carboxyl_arom",
        "has_carboxyl",
        "[cH:1]>>[c:1]C(=O)O",
        ["has_nitrogen", "has_halogen", "has_amide", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "add_amide_arom",
        "has_amide",
        "[cH:1]>>[c:1]C(=O)N",
        ["has_halogen", "has_hydroxyl", "has_carboxyl", "has_aromatic_ring", "has_sulfur"],
    ),
    (
        "phenyl_to_pyridine",
        "has_heterocycle",
        "[cH:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1>>[n:1]1[cH:2][cH:3][cH:4][cH:5][c:6]1",
        ["has_halogen", "has_oxygen", "has_hydroxyl", "has_carbonyl", "has_sulfur"],
    ),
]


def construct_minimal_edit_pairs(
    candidate_smiles: Sequence[str],
    max_pairs_per_edit: int = 80,
    seed: int = 42,
    min_tanimoto: float = 0.45,
    forbidden_smiles: Optional[Set[str]] = None,
    forbidden_scaffolds: Optional[Set[str]] = None,
    fold_prefix: str = "",
) -> List[MinimalEditPair]:
    """Construct chemically matched single-component minimal edit pairs (mol_neg, mol_pos).

    Enforces:
    - Single-component molecules only (no dropped fragments).
    - Tanimoto >= min_tanimoto.
    - Neither endpoint (SMILES or scaffold) intersects forbidden sets.
    - Globally unique deterministic pair IDs.
    """
    rng = random.Random(seed)
    cands = list(candidate_smiles)
    rng.shuffle(cands)
    forb_smi = forbidden_smiles or set()
    forb_scaf = forbidden_scaffolds or set()

    pairs: List[MinimalEditPair] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    seen_ids: Set[str] = set()

    for edit_type, target_prop, rxn_smarts, ctrl_candidates in MINIMAL_EDIT_REACTIONS:
        count = 0
        for smi in cands:
            if count >= max_pairs_per_edit:
                break
            canon_neg = canonicalize_smiles(smi)
            if not canon_neg or not is_single_component(canon_neg):
                continue
            if canon_neg in forb_smi:
                continue
            scaf_neg = get_murcko_scaffold(canon_neg)
            if scaf_neg in forb_scaf or scaf_neg == "__ACYCLIC__":
                continue
            props_neg = evaluate_structural_properties(canon_neg)
            if props_neg[target_prop] != 0:
                continue
            mol_neg = Chem.MolFromSmiles(canon_neg)
            if mol_neg is None or mol_neg.GetNumHeavyAtoms() < 8 or mol_neg.GetNumHeavyAtoms() > 35:
                continue

            canon_pos = _edit_add_or_replace_group(mol_neg, rxn_smarts)
            if not canon_pos or canon_pos == canon_neg or canon_pos in forb_smi:
                continue
            scaf_pos = get_murcko_scaffold(canon_pos)
            if scaf_pos in forb_scaf or scaf_pos == "__ACYCLIC__":
                continue
            if (canon_neg, canon_pos) in seen_pairs:
                continue

            props_pos = evaluate_structural_properties(canon_pos)
            if props_pos[target_prop] != 1:
                continue

            fp1 = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_neg, 2, nBits=2048)
            fp2 = rdMolDescriptors.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(canon_pos), 2, nBits=2048)
            sim = float(DataStructs.TanimotoSimilarity(fp1, fp2))
            if sim < min_tanimoto:
                continue

            valid_ctrls = [c for c in ctrl_candidates if props_neg[c] == props_pos[c]]
            if not valid_ctrls:
                continue
            desired_ctrl_val = count % 2
            matching = [c for c in valid_ctrls if props_neg[c] == desired_ctrl_val]
            if not matching:
                # Try strict balance first; skip if unbalanced unless no alternative
                continue
            ctrl_prop = rng.choice(matching)

            h = hashlib.sha256(f"{edit_type}|{canon_neg}|{canon_pos}".encode()).hexdigest()[:10]
            pid = f"{fold_prefix}{edit_type}_{h}"
            assert pid not in seen_ids
            seen_ids.add(pid)
            seen_pairs.add((canon_neg, canon_pos))
            pairs.append(
                MinimalEditPair(
                    pair_id=pid,
                    edit_type=edit_type,
                    target_prop=target_prop,
                    control_prop=ctrl_prop,
                    mol_pos=canon_pos,
                    mol_neg=canon_neg,
                    control_val=int(props_neg[ctrl_prop]),
                    scaffold_pos=scaf_pos,
                    scaffold_neg=scaf_neg,
                    tanimoto=sim,
                )
            )
            count += 1
    return pairs
