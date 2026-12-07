"""Unified frozen molecular encoders producing both molecule-level (global)
and atom-level representations, with strict checkpoint & feature validation.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.nn import MessagePassing

from .chemistry import generate_deterministic_3d_conformer


def _conformer_worker(args: Tuple[str, int]):
    smi, seed = args
    mol = Chem.MolFromSmiles(smi)
    if mol is not None and mol.GetNumHeavyAtoms() > 90:
        # Very large macrocycles can stall ETKDG distance geometry; use deterministic 2D fallback directly
        return _fallback_2d_conformer(smi)
    return generate_deterministic_3d_conformer(smi, seed=seed, remove_hydrogens_after=True)


def _is_ordered_subsequence_unimol(sub: Sequence[str], full: Sequence[str]) -> bool:
    """Return True if `sub` is an ordered subsequence of `full` (allowing '[UNK]' to match any atom)."""
    j = 0
    n_full = len(full)
    for s in sub:
        while j < n_full and s != "[UNK]" and full[j] != s:
            j += 1
        if j >= n_full:
            return False
        j += 1
    return True


def _fallback_2d_conformer(smi: str) -> Tuple[List[str], np.ndarray, bool, bool]:
    from rdkit.Chem import AllChem
    mol = Chem.RemoveHs(Chem.MolFromSmiles(smi))
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
         for i in range(mol.GetNumAtoms())],
        dtype=np.float32,
    )
    return atoms, coords, False, False


@dataclass
class MolEncoding:
    cls_repr: np.ndarray
    atom_reprs: np.ndarray
    n_atoms: int


# ---------------------------------------------------------------------------
# 1. Uni-Mol v1 (3D SE(3)-Invariant Molecular Transformer)
# ---------------------------------------------------------------------------

class UniMolEncoder:
    """Wrapper around unimol_tools.UniMolRepr with strict weight-dir and device validation."""

    def __init__(self, weights_dir: str, device: str = "cuda"):
        wdir = Path(weights_dir)
        expected_ckpt = wdir / "mol_pre_no_h_220816.pt"
        expected_dict = wdir / "mol.dict.txt"
        if not expected_ckpt.is_file() or expected_ckpt.stat().st_size < 10_000_000:
            raise FileNotFoundError(f"Valid Uni-Mol checkpoint missing at {expected_ckpt}")
        if not expected_dict.is_file() or expected_dict.stat().st_size < 10:
            raise FileNotFoundError(f"Valid Uni-Mol dictionary missing at {expected_dict}")

        os.environ["UNIMOL_WEIGHT_DIR"] = str(wdir)
        # Also patch unimol_tools.weights.weighthub if already imported
        import unimol_tools.weights.weighthub as wh
        wh.WEIGHT_DIR = str(wdir)
        from unimol_tools import UniMolRepr

        use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        gpu_arg = "all"
        if use_cuda and ":" in device:
            gpu_arg = device.split(":", 1)[1]
        self.model = UniMolRepr(
            data_type="molecule",
            remove_hs=True,
            model_name="unimolv1",
            model_size="84m",
            use_cuda=use_cuda,
            use_gpu=gpu_arg if use_cuda else False,
        )
        self.weights_dir = str(wdir)
        self.dim = 512

    def encode_batch_from_smiles(
        self,
        canonical_smiles_list: Sequence[str],
        seed: int = 2027,
        return_atomic: bool = True,
        num_workers: int = 16,
        per_mol_timeout_sec: float = 3.0,
        strict_atom_order: bool = True,
    ) -> Tuple[np.ndarray, Optional[List[np.ndarray]], List[bool], List[bool]]:
        atoms_list: List[List[str]] = []
        coords_list: List[np.ndarray] = []
        embed_flags: List[bool] = []
        opt_flags: List[bool] = []

        n_mols = len(canonical_smiles_list)
        if n_mols >= 32 and num_workers > 1:
            workers = min(num_workers, max(1, (os.cpu_count() or 4) // 2))
            # CRITICAL: Use 'spawn' context because UniMolRepr has already initialized CUDA!
            ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
            try:
                futs = [ex.submit(_conformer_worker, (smi, seed)) for smi in canonical_smiles_list]
                for smi, fut in zip(canonical_smiles_list, futs):
                    try:
                        atoms, coords, emb_ok, opt_ok = fut.result(timeout=per_mol_timeout_sec)
                    except (FuturesTimeoutError, Exception):
                        atoms, coords, emb_ok, opt_ok = _fallback_2d_conformer(smi)
                    atoms_list.append(atoms)
                    coords_list.append(coords)
                    embed_flags.append(emb_ok)
                    opt_flags.append(opt_ok)
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
        else:
            for smi in canonical_smiles_list:
                atoms, coords, emb_ok, opt_ok = generate_deterministic_3d_conformer(
                    smi, seed=seed, remove_hydrogens_after=True
                )
                atoms_list.append(atoms)
                coords_list.append(coords)
                embed_flags.append(emb_ok)
                opt_flags.append(opt_ok)
        cls_r, atom_r = self.encode_batch_from_coords(
            atoms_list, coords_list, return_atomic=return_atomic, strict_atom_order=strict_atom_order
        )
        return cls_r, atom_r, embed_flags, opt_flags

    def encode_batch_from_coords(
        self,
        atoms_list: Sequence[List[str]],
        coords_list: Sequence[np.ndarray],
        return_atomic: bool = True,
        strict_atom_order: bool = True,
    ) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
        data = {
            "atoms": [list(a) for a in atoms_list],
            "coordinates": [np.asarray(c, dtype=np.float32) for c in coords_list],
        }
        out = self.model.get_repr(data, return_atomic_reprs=return_atomic)
        if isinstance(out, dict):
            cls_repr = np.asarray(out["cls_repr"], dtype=np.float32)
            if cls_repr.shape[0] != len(atoms_list):
                raise ValueError(f"Uni-Mol cls_repr count {cls_repr.shape[0]} != {len(atoms_list)}")
            atomic_reprs = None
            if return_atomic and "atomic_reprs" in out:
                atomic_reprs = []
                raw_ars = out["atomic_reprs"]
                if len(raw_ars) != len(atoms_list):
                    raise ValueError(f"Uni-Mol atomic_reprs count {len(raw_ars)} != {len(atoms_list)}")
                raw_syms = out.get("atomic_symbol", None)
                for idx, (inp_atoms, ar) in enumerate(zip(atoms_list, raw_ars)):
                    arr = np.asarray(ar, dtype=np.float32)
                    expected_syms = [a for a in inp_atoms if a != "H"]
                    if not expected_syms:
                        expected_syms = list(inp_atoms)
                    if raw_syms is not None:
                        syms = list(raw_syms[idx])
                        keep_i = [j for j, s in enumerate(syms) if s not in ("[CLS]", "[SEP]", "[PAD]")]
                        clean_syms = [syms[j] for j in keep_i]
                        if strict_atom_order:
                            if len(expected_syms) > 256 or clean_syms != expected_syms:
                                raise ValueError(
                                    f"Uni-Mol strict atom mismatch (n_exp={len(expected_syms)}): {clean_syms[:12]} != {expected_syms[:12]}"
                                )
                        else:
                            if len(clean_syms) == 0:
                                # Only allow empty atom list when molecule has no organic atoms (e.g. inorganic ion)
                                organic = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si"}
                                if any(s in organic for s in expected_syms):
                                    raise ValueError(f"Uni-Mol returned 0 atoms for organic molecule: {expected_syms[:12]}")
                            elif len(expected_syms) > 256:
                                # unimol_tools randomly crops >256 heavy atoms via np.random.choice without sorting
                                known_cnt = Counter(s for s in clean_syms if s != "[UNK]")
                                exp_cnt = Counter(expected_syms)
                                if len(clean_syms) > 256 or any(v > exp_cnt[k] for k, v in known_cnt.items()):
                                    raise ValueError(
                                        f"Uni-Mol cropped atom multiset mismatch (n_exp={len(expected_syms)}): {clean_syms[:12]} vs {expected_syms[:12]}"
                                    )
                            elif not _is_ordered_subsequence_unimol(clean_syms, expected_syms):
                                raise ValueError(
                                    f"Uni-Mol atom symbols not an ordered subsequence: {clean_syms[:12]} vs {expected_syms[:12]}"
                                )
                        arr = arr[keep_i]
                    if strict_atom_order and arr.shape[0] != len(expected_syms):
                        raise ValueError(f"Uni-Mol atomic_reprs length {arr.shape[0]} != {len(expected_syms)}")
                    if arr.shape[0] == 0:
                        arr = cls_repr[idx : idx + 1].copy()
                    atomic_reprs.append(arr)
            return cls_repr, atomic_reprs
        else:
            cls_repr = np.asarray(out, dtype=np.float32)
            return cls_repr, None


# ---------------------------------------------------------------------------
# 2. MoleculeSTM 2D GIN (Strict OGB-1.3.5 Feature Lookup & Strict Weights)
# ---------------------------------------------------------------------------

_OGB135_ATOM_DIMS = [119, 4, 12, 12, 10, 6, 6, 2, 2]
_OGB135_BOND_DIMS = [5, 6, 2]

_ALLOWABLE_ATOM_FEATURES = {
    "atomic_num": list(range(1, 119)) + ["misc"],
    "chirality": [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER,
    ],
    "degree": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    "formal_charge": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    "num_h": [0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    "num_rad": [0, 1, 2, 3, 4, "misc"],
    "hybridization": [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        "misc",
    ],
    "is_aromatic": [False, True],
    "is_in_ring": [False, True],
}

_ALLOWABLE_BOND_FEATURES = {
    "bond_type": [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
        "misc",
    ],
    "bond_stereo": [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
        Chem.rdchem.BondStereo.STEREOCIS,
        Chem.rdchem.BondStereo.STEREOTRANS,
        Chem.rdchem.BondStereo.STEREOANY,
    ],
    "is_conjugated": [False, True],
}


def _safe_idx(lst, val):
    try:
        return lst.index(val)
    except ValueError:
        return len(lst) - 1


def _exact_idx(lst, val, field_name: str) -> int:
    try:
        return lst.index(val)
    except ValueError as e:
        raise ValueError(f"Unsupported OGB-1.3.5 {field_name} value: {val}") from e


def _mol_to_ogb135_graph(smiles: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    atom_feats = []
    for a in mol.GetAtoms():
        ch_idx = _exact_idx(_ALLOWABLE_ATOM_FEATURES["chirality"], a.GetChiralTag(), "chirality")
        atom_feats.append([
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["atomic_num"], a.GetAtomicNum()),
            ch_idx,
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["degree"], a.GetTotalDegree()),
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["formal_charge"], a.GetFormalCharge()),
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["num_h"], a.GetTotalNumHs()),
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["num_rad"], a.GetNumRadicalElectrons()),
            _safe_idx(_ALLOWABLE_ATOM_FEATURES["hybridization"], a.GetHybridization()),
            _exact_idx(_ALLOWABLE_ATOM_FEATURES["is_aromatic"], a.GetIsAromatic(), "is_aromatic"),
            _exact_idx(_ALLOWABLE_ATOM_FEATURES["is_in_ring"], a.IsInRing(), "is_in_ring"),
        ])
    x = torch.tensor(atom_feats, dtype=torch.long)

    edges, edge_attrs = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ef = [
            _safe_idx(_ALLOWABLE_BOND_FEATURES["bond_type"], b.GetBondType()),
            _exact_idx(_ALLOWABLE_BOND_FEATURES["bond_stereo"], b.GetStereo(), "bond_stereo"),
            _exact_idx(_ALLOWABLE_BOND_FEATURES["is_conjugated"], b.GetIsConjugated(), "is_conjugated"),
        ]
        edges.extend([[i, j], [j, i]])
        edge_attrs.extend([ef, ef])
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.long)
    return x, edge_index, edge_attr


class _AtomEncoder135(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.atom_embedding_list = nn.ModuleList([nn.Embedding(d, emb_dim) for d in _OGB135_ATOM_DIMS])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = 0
        for i, emb in enumerate(self.atom_embedding_list):
            out = out + emb(x[:, i])
        return out


class _BondEncoder135(nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.bond_embedding_list = nn.ModuleList([nn.Embedding(d, emb_dim) for d in _OGB135_BOND_DIMS])

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        out = 0
        for i, emb in enumerate(self.bond_embedding_list):
            out = out + emb(edge_attr[:, i])
        return out


class _MoleculeSTMGINConv(MessagePassing):
    def __init__(self, emb_dim: int):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = nn.Parameter(torch.Tensor([0.0]))
        self.bond_encoder = _BondEncoder135(emb_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        edge_emb = (
            self.bond_encoder(edge_attr)
            if edge_attr.numel() > 0
            else torch.zeros((0, x.size(-1)), device=x.device, dtype=x.dtype)
        )
        return self.mlp((1.0 + self.eps) * x + self.propagate(edge_index, x=x, edge_attr=edge_emb))

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.relu(x_j + edge_attr)


class _MoleculeSTMGIN(nn.Module):
    def __init__(self, num_layer: int = 5, emb_dim: int = 300):
        super().__init__()
        self.num_layer = num_layer
        self.atom_encoder = _AtomEncoder135(emb_dim)
        self.gnns = nn.ModuleList([_MoleculeSTMGINConv(emb_dim) for _ in range(num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(num_layer)])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.atom_encoder(x)
        for layer in range(self.num_layer):
            h = self.gnns[layer](h, edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer < self.num_layer - 1:
                h = F.relu(h)
        return h


class MoleculeSTMGINEncoder:
    """Strictly verified 2D MoleculeSTM 5-layer GIN (300-dim graph + 300-dim per-atom)."""

    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = _MoleculeSTMGIN(num_layer=5, emb_dim=300)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        expected_keys = set(self.model.state_dict().keys())

        if set(state.keys()) == expected_keys:
            loaded = state
        else:
            prefix = "molecule_node_model."
            excluded = sorted(k for k in state if not k.startswith(prefix))
            if excluded not in ([], ["graph_pred_linear.bias", "graph_pred_linear.weight"]):
                raise ValueError(f"Unexpected MoleculeSTM checkpoint keys: {excluded}")
            loaded = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

        self.model.load_state_dict(loaded, strict=True)
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = 300

    @torch.inference_mode()
    def encode_batch(self, smiles_list: Sequence[str]) -> Tuple[np.ndarray, List[np.ndarray]]:
        cls_list = []
        atom_list = []
        for smi in smiles_list:
            x, ei, ea = _mol_to_ogb135_graph(smi)
            nodes = self.model(x.to(self.device), ei.to(self.device), ea.to(self.device))
            nodes_np = nodes.cpu().numpy().astype(np.float32)
            cls_list.append(nodes_np.mean(axis=0))
            atom_list.append(nodes_np)
        return np.stack(cls_list, axis=0), atom_list


# ---------------------------------------------------------------------------
# 3. MoLFormer-XL (1D Chemical Control Encoder, Strict Length Guard)
# ---------------------------------------------------------------------------

class MoLFormerEncoder:
    """1D SMILES chemical transformer control (ibm/MoLFormer-XL-both-10pct, 768-dim)."""

    def __init__(self, model_path: str, device: str = "cuda", max_tokens: int = 202):
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path, deterministic_eval=True, trust_remote_code=True
        ).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)
        self.max_tokens = int(max_tokens)

    @torch.inference_mode()
    def encode_batch(
        self,
        smiles_list: Sequence[str],
        batch_size: int = 64,
        reject_over_limit: bool = False,
    ) -> Tuple[np.ndarray, List[bool]]:
        """Returns (embeddings [N, 768], over_limit_flags [N]). Never silently truncates."""
        over_limit: List[bool] = []
        for smi in smiles_list:
            ids = self.tokenizer.encode(smi, add_special_tokens=True, truncation=False)
            too_long = len(ids) > self.max_tokens
            if too_long and reject_over_limit:
                raise ValueError(f"SMILES exceeds MoLFormer {self.max_tokens}-token limit ({len(ids)}): {smi}")
            over_limit.append(too_long)

        out_all = []
        for i in range(0, len(smiles_list), batch_size):
            chunk = list(smiles_list[i : i + batch_size])
            enc = self.tokenizer(
                chunk, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt"
            ).to(self.device)
            res = self.model(**enc)
            if hasattr(res, "pooler_output") and res.pooler_output is not None:
                vec = res.pooler_output
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (res.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            out_all.append(vec.float().cpu().numpy())
        return np.concatenate(out_all, axis=0), over_limit
