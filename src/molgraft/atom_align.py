"""Exact RDKit heavy-atom-to-SMILES-token alignment and batched atom-level
extraction / causal patching for the Contextual Atom Reading Window (`MolGraft`).

Design invariants:
1. Strict 1-to-1 element verification: every parsed SMILES atom token must match
   `mol.GetAtomWithIdx(i).GetSymbol()` in exact left-to-right order (zero silent misalignments).
2. Batched extraction & batched causal patching (`batch_size=32`) using `BlockIntervention`
   with `valid_mask` (variable heavy-atom counts handled cleanly in one GPU forward).
3. Supports both single-molecule and symmetric two-molecule span-routed evaluation.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import roc_auc_score

from .chemistry import QUESTION_TEXT
from .llm_hooks import BlockIntervention, get_transformer_layers


# OpenSMILES-exact atom token regex: outside square brackets [...], ONLY the organic subset
# (Br, Cl, B, C, N, O, P, S, F, I and aromatic b, c, n, o, p, s) can appear unbracketed.
# All other elements (Sc, Fe, Co, Os, In, Na, ...) MUST be bracketed per OpenSMILES, so
# matching only legal organic tokens prevents false merges like `Sc1ccccc1` -> `Sc`!
_ATOM_TOKEN_RE = re.compile(
    r"\[[^\]]+\]|Br|Cl|B|C|N|O|P|S|F|I|b|c|n|o|p|s"
)

_BRACKET_ELEM_RE = re.compile(r"^\[(?:\d*)([A-Za-z][a-z]?)")


def _extract_symbol_and_local_span(tok: str) -> Tuple[str, int, int]:
    """Return (element_symbol, local_start, local_end) pointing specifically to the element
    letters (so bracketed atoms like `[13C@@H]` map to the `C` token, never the closing `]`)."""
    if tok.startswith("["):
        m = _BRACKET_ELEM_RE.match(tok)
        if not m:
            return "", 0, len(tok)
        return m.group(1), m.start(1), m.end(1)
    return tok, 0, len(tok)


def locate_atom_token_indices(
    tokenizer,
    prefix: str,
    smiles: str,
) -> Tuple[Optional[List[int]], Optional[List[int]], float]:
    """Map each RDKit heavy atom i=0..N_a-1 in `smiles` to the token index covering its
    element symbol inside `prefix + smiles`.

    Returns:
      (input_ids, atom_tok_indices, shared_bpe_frac)
      or (None, None, 0.0) if strict 1-to-1 element verification fails.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, 0.0
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return None, None, 0.0

    matches = list(_ATOM_TOKEN_RE.finditer(smiles))
    if len(matches) != n_atoms:
        return None, None, 0.0

    elem_spans: List[Tuple[int, int]] = []
    for idx, m in enumerate(matches):
        sym_tok, ls, le = _extract_symbol_and_local_span(m.group(0))
        sym_rd = mol.GetAtomWithIdx(idx).GetSymbol()
        if sym_tok.lower() != sym_rd.lower():
            return None, None, 0.0
        elem_spans.append((m.start() + ls, m.start() + le))

    full_text = prefix + smiles
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    ids = list(enc["input_ids"])
    offsets = enc["offset_mapping"]
    pref_len = len(prefix)

    atom_tok_idxs: List[int] = []
    for es, ee in elem_spans:
        c_start = pref_len + es
        c_end = pref_len + ee
        best_ti = None
        for ti, (ts, te) in enumerate(offsets):
            if te > c_start and ts < c_end:
                best_ti = ti
        if best_ti is None:
            return None, None, 0.0
        atom_tok_idxs.append(int(best_ti))

    n_unique = len(set(atom_tok_idxs))
    shared_frac = 1.0 - (n_unique / float(n_atoms))
    return ids, atom_tok_idxs, float(shared_frac)


def resolve_atom_placeholder_token_id(tokenizer) -> int:
    """Resolve a clean single-token neutral atom placeholder (' *')."""
    for s in (" *", "*", " _", " X"):
        toks = tokenizer.encode(s, add_special_tokens=False)
        if len(toks) == 1:
            return int(toks[0])
    raise ValueError("Could not find a single-token placeholder for atom slots.")


@torch.no_grad()
def extract_atom_states_batched(
    model,
    tokenizer,
    smiles_list: Sequence[str],
    block_indices: Sequence[int],
    device: str = "cuda:0",
    batch_size: int = 32,
    prefix: str = "Molecule SMILES: ",
) -> Tuple[Dict[int, List[Optional[np.ndarray]]], List[bool], Dict[str, float]]:
    """Extract contextual atom-aligned residual stream states [N_atoms_i, D] (float32)
    at the INPUT boundary of each Transformer block in `block_indices`.
    """
    layers = get_transformer_layers(model)
    pad_id = tokenizer.pad_token_id
    block_indices = [int(b) for b in block_indices]
    per_blk: Dict[int, List[Optional[np.ndarray]]] = {b: [None] * len(smiles_list) for b in block_indices}
    valid_mask = [False] * len(smiles_list)

    valid_items: List[Tuple[int, List[int], List[int]]] = []
    shared_fracs: List[float] = []
    for idx, smi in enumerate(smiles_list):
        ids, a_pos, sh_frac = locate_atom_token_indices(tokenizer, prefix, smi)
        if ids is not None and a_pos is not None:
            valid_mask[idx] = True
            valid_items.append((idx, ids, a_pos))
            shared_fracs.append(sh_frac)

    for start in range(0, len(valid_items), batch_size):
        chunk = valid_items[start : start + batch_size]
        max_len = max(len(x[1]) for x in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for bi, (_, ids, _) in enumerate(chunk):
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[bi, : len(ids)] = 1

        cap: Dict[int, torch.Tensor] = {}
        handles = []
        for blk in block_indices:
            def make_pre(b: int):
                def pre_hook(_m, args):
                    cap[b] = args[0].detach().float().cpu()
                return pre_hook
            handles.append(layers[blk].register_forward_pre_hook(make_pre(blk)))

        try:
            model(input_ids=inp, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for blk in block_indices:
            h_cpu = cap[blk]
            for bi, (orig_idx, _, a_pos) in enumerate(chunk):
                per_blk[blk][orig_idx] = h_cpu[bi, a_pos, :].numpy().astype(np.float32)

    stats = {
        "n_total": len(smiles_list),
        "n_valid": len(valid_items),
        "valid_rate": float(len(valid_items) / max(len(smiles_list), 1)),
        "mean_shared_bpe_atom_frac": float(np.mean(shared_fracs)) if shared_fracs else 0.0,
    }
    return per_blk, valid_mask, stats


@torch.no_grad()
def score_atom_patched_queries_batched(
    model,
    tokenizer,
    atom_states_list: Sequence[np.ndarray],
    questions: Sequence[str],
    block_idx: int,
    yes_id: int,
    no_id: int,
    device: str = "cuda:0",
    batch_size: int = 32,
    head_text: str = "Molecule SMILES: ",
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched Yes/No scoring when injecting variable-length atom states [N_a, D] into
    molecule-free placeholder tokens `* * ... *` at `block_idx` input boundary.
    """
    assert len(atom_states_list) == len(questions)
    if len(atom_states_list) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ph_tok = resolve_atom_placeholder_token_id(tokenizer)
    head_ids = tokenizer.encode(head_text, add_special_tokens=True)
    pad_id = tokenizer.pad_token_id
    d_llm = int(atom_states_list[0].shape[1])

    q_cache: Dict[str, List[int]] = {}
    seqs: List[List[int]] = []
    pos_lists: List[List[int]] = []
    for vec, q in zip(atom_states_list, questions):
        n_a = int(vec.shape[0])
        if q not in q_cache:
            q_cache[q] = tokenizer.encode(f"\nQuestion: {q}\nAnswer (Yes or No):", add_special_tokens=False)
        pos = list(range(len(head_ids), len(head_ids) + n_a))
        seqs.append(head_ids + [ph_tok] * n_a + q_cache[q])
        pos_lists.append(pos)

    margins = np.empty(len(seqs), dtype=np.float64)
    probs = np.empty(len(seqs), dtype=np.float64)

    for start in range(0, len(seqs), batch_size):
        end = min(len(seqs), start + batch_size)
        chunk_seqs = seqs[start:end]
        chunk_pos = pos_lists[start:end]
        chunk_vecs = atom_states_list[start:end]
        B = len(chunk_seqs)
        max_len = max(len(s) for s in chunk_seqs)
        max_k = max(len(p) for p in chunk_pos)

        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        pos_t = torch.zeros((B, max_k), dtype=torch.long, device=device)
        vmask = torch.zeros((B, max_k), dtype=torch.bool, device=device)
        vals_t = torch.zeros((B, max_k, d_llm), dtype=torch.float32, device=device)
        last_idx = torch.empty(B, dtype=torch.long, device=device)

        for bi in range(B):
            L = len(chunk_seqs[bi])
            K = len(chunk_pos[bi])
            inp[bi, :L] = torch.tensor(chunk_seqs[bi], dtype=torch.long, device=device)
            attn_mask[bi, :L] = 1
            last_idx[bi] = L - 1
            pos_t[bi, :K] = torch.tensor(chunk_pos[bi], dtype=torch.long, device=device)
            vmask[bi, :K] = True
            vals_t[bi, :K] = torch.tensor(chunk_vecs[bi], dtype=torch.float32, device=device)

        with BlockIntervention(
            model=model,
            block_idx=block_idx,
            boundary="input",
            mode="replace",
            positions=pos_t,
            values=vals_t,
            valid_mask=vmask,
        ):
            out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False)
            logits = out.logits[torch.arange(B, device=device), last_idx, :].float()
            del out

        m = (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
        p = torch.sigmoid(logits[:, yes_id] - logits[:, no_id]).cpu().numpy()
        margins[start:end] = m
        probs[start:end] = p

    return margins, probs


def get_atom_elements_concat(smiles_list: Sequence[str]) -> List[str]:
    """Return flat list of RDKit heavy-atom element symbols in exact molecule+atom concatenation order."""
    elems: List[str] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        elems.extend(a.GetSymbol() for a in mol.GetAtoms())
    return elems


def element_stratified_permutation(smiles_list: Sequence[str], seed: int = 42) -> np.ndarray:
    """Permute atom indices strictly WITHIN identical element classes (e.g., C<->C, N<->N, O<->O).
    Preserves exact element identity while destroying contextual/structural/molecule alignment!"""
    elems = get_atom_elements_concat(smiles_list)
    by_el: Dict[str, List[int]] = {}
    for i, el in enumerate(elems):
        by_el.setdefault(el, []).append(i)
    rng = np.random.default_rng(seed)
    perm = np.arange(len(elems), dtype=np.int64)
    for idxs in by_el.values():
        if len(idxs) > 1:
            perm[idxs] = rng.permutation(idxs)
    return perm


def eval_atom_patched_pairs_batched(
    model,
    tokenizer,
    pairs: Sequence[Dict],
    neg_states: Sequence[np.ndarray],
    pos_states: Sequence[np.ndarray],
    block_idx: int,
    yes_id: int,
    no_id: int,
    device: str = "cuda:0",
    batch_size: int = 32,
    swap_donor: bool = False,
    independent_wrong_donor: bool = False,
) -> Dict:
    """Evaluate minimal structural edit pairs (target + control) with batched atom patching.

    - swap_donor=True: swaps mol_neg <-> mol_pos within each pair (sign-inversion check).
    - independent_wrong_donor=True: replaces each pair's donor states with an unrelated
      molecule's states from a cyclic shift across the dataset (non-redundant specificity check!).
    """
    if independent_wrong_donor:
        n = len(pairs)
        shift = max(1, n // 2)
        vn = [neg_states[(i + shift) % n] for i in range(n)]
        vp = [pos_states[(i + shift) % n] for i in range(n)]
    elif swap_donor:
        vn = pos_states
        vp = neg_states
    else:
        vn = neg_states
        vp = pos_states
    q_tgt = [QUESTION_TEXT[p["target_prop"]] for p in pairs]
    q_ctrl = [QUESTION_TEXT[p["control_prop"]] for p in pairs]

    mn, _ = score_atom_patched_queries_batched(model, tokenizer, vn, q_tgt, block_idx, yes_id, no_id, device, batch_size)
    mp, _ = score_atom_patched_queries_batched(model, tokenizer, vp, q_tgt, block_idx, yes_id, no_id, device, batch_size)
    cn, _ = score_atom_patched_queries_batched(model, tokenizer, vn, q_ctrl, block_idx, yes_id, no_id, device, batch_size)
    cp, _ = score_atom_patched_queries_batched(model, tokenizer, vp, q_ctrl, block_idx, yes_id, no_id, device, batch_size)

    cgold = np.array([int(p["control_val"]) for p in pairs], dtype=int)
    pair_flip_ok = ((mn <= 0.0) & (mp > 0.0)).astype(np.float64)
    bacc = 0.5 * (float(np.mean(mn <= 0.0)) + float(np.mean(mp > 0.0)))
    auroc = float(roc_auc_score(np.concatenate([np.zeros(len(pairs)), np.ones(len(pairs))]), np.concatenate([mn, mp])))
    ctrl_acc = 0.5 * (float(np.mean((cn > 0.0).astype(int) == cgold)) + float(np.mean((cp > 0.0).astype(int) == cgold)))
    ctrl_pres = float(np.mean(((cn > 0.0) == (cgold == 1)) & ((cp > 0.0) == (cgold == 1))))

    by_edit: Dict[str, Dict[str, float]] = {}
    for et in sorted({p["edit_type"] for p in pairs}):
        idxs = [i for i, p in enumerate(pairs) if p["edit_type"] == et]
        by_edit[et] = {
            "n": len(idxs),
            "pair_flip_acc": float(np.mean(pair_flip_ok[idxs])),
            "target_bacc": 0.5 * (float(np.mean(mn[idxs] <= 0.0)) + float(np.mean(mp[idxs] > 0.0))),
            "mean_margin_shift": float(np.mean(mp[idxs] - mn[idxs])),
        }

    return {
        "n_pairs": len(pairs),
        "pair_flip_acc": float(np.mean(pair_flip_ok)),
        "target_bacc": bacc,
        "target_auroc": auroc,
        "control_acc": ctrl_acc,
        "control_pair_preserved": ctrl_pres,
        "mean_margin_shift": float(np.mean(mp - mn)),
        "per_edit_type": by_edit,
        "per_pair_flip_ok": pair_flip_ok.tolist(),
        "per_pair_margin_shift": (mp - mn).tolist(),
    }
