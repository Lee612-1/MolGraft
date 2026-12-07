"""Architecture-agnostic Transformer hook engine for:
1. Homologous K-slot readout state extraction across layers (Qwen3, Qwen2.5, Llama-3.1, Gemma-3).
2. Causal activation patching (B-native -> B, A-native -> T -> B, Z -> P -> B) at exact block boundaries.
3. Span-restricted mid-layer grafting (prefill-safe & KV-cache verified via absolute cache positions).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# Ordinary vocabulary readout markers (NO vocab resizing -> exact softmax preservation!)
READOUT_DELIMITER = "\n[MOL_SUMMARY]"
SLOT_TOKENS_8 = [" S1", " S2", " S3", " S4", " S5", " S6", " S7", " S8"]


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve decoder Transformer block ModuleList across Qwen2/3, Llama-3, Gemma-3, and PEFT wrappers."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "language_model"):
        m = m.language_model
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "layers"):
        return m.layers
    raise AttributeError(f"Cannot locate decoder layers on model type {type(model)}")


def get_input_embeddings(model: nn.Module) -> nn.Embedding:
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "language_model"):
        m = m.language_model
    return m.get_input_embeddings()


def build_readout_suffix(k_slots: int) -> str:
    assert 1 <= k_slots <= 8
    return READOUT_DELIMITER + "".join(SLOT_TOKENS_8[:k_slots])


def build_donor_prompt_and_slot_indices(
    tokenizer,
    smiles: str,
    k_slots: int = 4,
    question: Optional[str] = None,
    use_chat_template: bool = False,
) -> Tuple[List[int], List[int]]:
    """Construct donor prompt token IDs and exact k_slots token indices."""
    if use_chat_template:
        raise NotImplementedError("use_chat_template=True is not yet enabled; use raw standardized prompt format.")
    prefix_text = f"Molecule SMILES: {smiles}{READOUT_DELIMITER}"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)

    slot_indices: List[int] = []
    cur_ids = list(prefix_ids)
    for s_idx in range(k_slots):
        toks = tokenizer.encode(SLOT_TOKENS_8[s_idx], add_special_tokens=False)
        assert len(toks) >= 1
        cur_ids.extend(toks)
        slot_indices.append(len(cur_ids) - 1)

    if question is not None:
        q_text = f"\nQuestion: {question}\nAnswer (Yes or No):"
        cur_ids.extend(tokenizer.encode(q_text, add_special_tokens=False))

    return cur_ids, slot_indices


def build_recipient_prompt_and_slot_indices(
    tokenizer,
    k_slots: int = 4,
    question: Optional[str] = None,
    placeholder_text: str = "Molecule SMILES: <UNKNOWN>",
) -> Tuple[List[int], List[int]]:
    """Construct molecule-free recipient prompt with homologous k_slots readout indices."""
    prefix_text = f"{placeholder_text}{READOUT_DELIMITER}"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)

    slot_indices: List[int] = []
    cur_ids = list(prefix_ids)
    for s_idx in range(k_slots):
        toks = tokenizer.encode(SLOT_TOKENS_8[s_idx], add_special_tokens=False)
        assert len(toks) >= 1
        cur_ids.extend(toks)
        slot_indices.append(len(cur_ids) - 1)

    if question is not None:
        q_text = f"\nQuestion: {question}\nAnswer (Yes or No):"
        cur_ids.extend(tokenizer.encode(q_text, add_special_tokens=False))

    return cur_ids, slot_indices


# ---------------------------------------------------------------------------
# Layer-wise Readout State Extraction (Sharded-Device Safe)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_slot_states_all_layers(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    slot_positions: torch.Tensor,
    layer_indices: Optional[Sequence[int]] = None,
) -> Dict[int, torch.Tensor]:
    """Extract residual stream states at the OUTPUT of each requested Transformer block
    (and block -1 = input embedding output before block 0)."""
    layers = get_transformer_layers(model)
    num_layers = len(layers)
    if layer_indices is None:
        layer_indices = list(range(-1, num_layers))
    wanted = set(layer_indices)

    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def _gather(hidden: torch.Tensor) -> torch.Tensor:
        dev = hidden.device
        b_idx = torch.arange(hidden.size(0), device=dev)[:, None]
        pos = slot_positions.to(dev)
        return hidden[b_idx, pos].detach().to(torch.float32).cpu()

    if -1 in wanted:
        def pre_hook_0(_module, args):
            captured[-1] = _gather(args[0])
        handles.append(layers[0].register_forward_pre_hook(pre_hook_0))

    for l_idx in range(num_layers):
        if l_idx in wanted:
            def make_hook(li: int):
                def hook(_module, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[li] = _gather(h)
                return hook
            handles.append(layers[l_idx].register_forward_hook(make_hook(l_idx)))

    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    return captured


# ---------------------------------------------------------------------------
# Causal Patching & Span-Restricted Grafting (Absolute Cache-Position Safe)
# ---------------------------------------------------------------------------

def _get_past_seq_len(past_key_values) -> int:
    """Inspect past_key_values BEFORE any decoder layer mutates it."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first = past_key_values[0]
        if isinstance(first, (tuple, list)) and len(first) > 0 and isinstance(first[0], torch.Tensor):
            # Support both [B, H, T, D] (HF legacy) and [B, T, D] (tiny test LM)
            t = first[0]
            return int(t.size(-2))
    return 0


class BlockIntervention:
    """Context manager applying replacement patching or residual grafting at an explicit
    Transformer block boundary ("input", block_idx) or ("output", block_idx).

    Absolute-position KV-cache safety:
    - Registers a model-entry pre-hook that records the incoming `past_len` (or explicit
      `cache_position`) BEFORE any layer mutates `past_key_values`.
    - During block execution, intersects each row's validated prompt slot indices with the
      current query chunk's absolute positions `[past_len, past_len + T)`, translating any
      matched slots to local indices `pos - past_len`.
    - Handles: 1-token prompts, multi-token cached continuations, 1-token cached decoding,
      and growing-prefix uncached generation identically with zero leakage to generated tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        block_idx: int,
        boundary: str,  # "input" or "output"
        mode: str,      # "replace" or "add" or "callable"
        positions: torch.Tensor,  # [B, K] non-negative unique integer indices per row
        values: Optional[torch.Tensor] = None,  # [B, K, D]
        transform_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        valid_mask: Optional[torch.Tensor] = None,  # [B, K] bool
    ):
        assert boundary in ("input", "output")
        assert mode in ("replace", "add", "callable")
        if positions.ndim != 2 or positions.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"positions must be 2D integer tensor [B, K], got {positions.shape}, {positions.dtype}")

        B, K = positions.shape
        if valid_mask is None:
            valid_mask = torch.ones((B, K), dtype=torch.bool, device=positions.device)
        else:
            if valid_mask.shape != positions.shape:
                raise ValueError(f"valid_mask shape {valid_mask.shape} != positions shape {positions.shape}")
            valid_mask = valid_mask.bool()

        # Strict validation: non-negative and unique per row among valid slots
        pos_cpu = positions.detach().cpu()
        mask_cpu = valid_mask.detach().cpu()
        for b in range(B):
            row_valid = pos_cpu[b][mask_cpu[b]].tolist()
            if any(p < 0 for p in row_valid):
                raise ValueError(f"Negative slot position in batch row {b}: {row_valid}")
            if len(set(row_valid)) != len(row_valid):
                raise ValueError(f"Duplicate slot positions in batch row {b}: {row_valid}")

        self.model = model
        self.block_idx = int(block_idx)
        self.boundary = boundary
        self.mode = mode
        self.positions = positions
        self.valid_mask = valid_mask
        self.values = values
        self.transform_fn = transform_fn
        self._block_handle = None
        self._entry_handle = None
        self._cur_abs_positions: Optional[torch.Tensor] = None
        self._cur_past_len: int = 0
        self.applied_count = 0

    def _entry_pre_hook(self, _module, args, kwargs):
        cache_pos = kwargs.get("cache_position", None)
        if isinstance(cache_pos, torch.Tensor):
            self._cur_abs_positions = cache_pos.detach()
        else:
            self._cur_abs_positions = None
        self._cur_past_len = _get_past_seq_len(kwargs.get("past_key_values", None))

    def _apply_to_hidden(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, D]
        B, T, D = h.shape
        dev = h.device
        pos = self.positions.to(dev)
        vmask = self.valid_mask.to(dev)

        if self._cur_abs_positions is not None and self._cur_abs_positions.numel() == T:
            abs_pos = self._cur_abs_positions.to(dev).long()  # [T]
        else:
            abs_pos = torch.arange(self._cur_past_len, self._cur_past_len + T, device=dev, dtype=torch.long)

        # Match prompt slots [B, K] against abs_pos [T]
        # eq: [B, K, T]
        eq = (pos.unsqueeze(-1) == abs_pos[None, None, :]) & vmask.unsqueeze(-1)
        has_match = eq.any(dim=-1)  # [B, K]
        if not has_match.any().item():
            return h

        local_idx = eq.long().argmax(dim=-1)  # [B, K], valid where has_match is True
        self.applied_count += 1
        h_new = h.clone()

        if self.mode == "callable":
            assert self.transform_fn is not None
            # Always gather a padded [B, K, D] tensor and invoke transform_fn ONCE with full
            # batch size B so closures capturing batch-sized molecular memories never mismatch.
            # Cross-attention attends independently per query, so padded queries do not affect valid ones.
            b_idx = torch.arange(B, device=dev)[:, None]
            safe_local = torch.where(has_match, local_idx, torch.zeros_like(local_idx))
            span_h = h[b_idx, safe_local]  # [B, K, D]
            updated = self.transform_fn(span_h).to(dtype=h.dtype)  # [B, K, D]
            b_coords, k_coords = torch.nonzero(has_match, as_tuple=True)
            t_coords = local_idx[b_coords, k_coords]
            h_new[b_coords, t_coords] = updated[b_coords, k_coords]
            return h_new

        assert self.values is not None
        v = self.values.to(device=dev, dtype=h.dtype)
        # Apply only on matched (b, k) entries
        b_coords, k_coords = torch.nonzero(has_match, as_tuple=True)
        t_coords = local_idx[b_coords, k_coords]
        if self.mode == "replace":
            h_new[b_coords, t_coords] = v[b_coords, k_coords]
        elif self.mode == "add":
            h_new[b_coords, t_coords] = h_new[b_coords, t_coords] + v[b_coords, k_coords]
        return h_new

    def __enter__(self) -> "BlockIntervention":
        layers = get_transformer_layers(self.model)
        layer = layers[self.block_idx]
        self._entry_handle = self.model.register_forward_pre_hook(self._entry_pre_hook, with_kwargs=True)

        if self.boundary == "input":
            def pre_hook(_module, args):
                h_mod = self._apply_to_hidden(args[0])
                if len(args) == 1:
                    return (h_mod,)
                return (h_mod,) + args[1:]
            self._block_handle = layer.register_forward_pre_hook(pre_hook)
        else:
            def fwd_hook(_module, _inp, out):
                if isinstance(out, tuple):
                    h_mod = self._apply_to_hidden(out[0])
                    return (h_mod,) + out[1:]
                return self._apply_to_hidden(out)
            self._block_handle = layer.register_forward_hook(fwd_hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._block_handle is not None:
            self._block_handle.remove()
            self._block_handle = None
        if self._entry_handle is not None:
            self._entry_handle.remove()
            self._entry_handle = None
        return False


# ---------------------------------------------------------------------------
# Mandatory Acceptance Tests (Non-Mutating Gradient Flow & KV-Cache Parity)
# ---------------------------------------------------------------------------

def verify_gradient_flow(
    model: nn.Module,
    input_ids: torch.Tensor,
    slot_positions: torch.Tensor,
    block_idx: int,
    boundary: str = "input",
) -> float:
    """Verify strictly positive, finite gradient from final-token logits to injected slots
    WITHOUT mutating .grad on any model parameter (uses torch.autograd.grad)."""
    hidden_size = get_input_embeddings(model).embedding_dim
    B, K = slot_positions.shape
    v = torch.randn(B, K, hidden_size, device=input_ids.device, dtype=torch.float32, requires_grad=True)
    with BlockIntervention(
        model=model,
        block_idx=block_idx,
        boundary=boundary,
        mode="replace",
        positions=slot_positions,
        values=v,
    ):
        out = model(input_ids=input_ids, use_cache=False)
        loss = out.logits[:, -1, :].float().pow(2).mean()
        (grad_v,) = torch.autograd.grad(loss, v, retain_graph=False, create_graph=False)
    gnorm = float(grad_v.norm().item())
    assert torch.isfinite(grad_v).all().item(), "Non-finite gradient detected!"
    assert gnorm > 0.0, f"Zero gradient detected at ({boundary}, {block_idx})!"
    return gnorm


@torch.no_grad()
def verify_kv_cache_parity(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    slot_positions: torch.Tensor,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    block_idx: int,
    boundary: str = "input",
) -> Dict[str, float]:
    """Compare uncached full-prefix recomputation vs prefill+KV-cached decoding (both 1-token
    steps and multi-token continuation) for two distinct molecular interventions."""
    full_ids = torch.cat([prompt_ids, suffix_ids], dim=1)
    P = prompt_ids.size(1)
    S = suffix_ids.size(1)

    def run_uncached(vals: torch.Tensor) -> torch.Tensor:
        with BlockIntervention(
            model=model, block_idx=block_idx, boundary=boundary, mode="add",
            positions=slot_positions, values=vals,
        ):
            out = model(input_ids=full_ids, use_cache=False)
        return out.logits[:, P - 1 : P + S, :].float()

    def run_cached_step_by_step(vals: torch.Tensor) -> Tuple[torch.Tensor, int]:
        logits_steps = []
        with BlockIntervention(
            model=model, block_idx=block_idx, boundary=boundary, mode="add",
            positions=slot_positions, values=vals,
        ) as iv:
            out = model(input_ids=prompt_ids, use_cache=True)
            past = out.past_key_values
            logits_steps.append(out.logits[:, -1:, :].float())
            for t in range(S):
                tok = suffix_ids[:, t : t + 1]
                out = model(input_ids=tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits_steps.append(out.logits[:, -1:, :].float())
            apps = iv.applied_count
        return torch.cat(logits_steps, dim=1), apps

    def run_cached_chunk(vals: torch.Tensor) -> Tuple[torch.Tensor, int]:
        with BlockIntervention(
            model=model, block_idx=block_idx, boundary=boundary, mode="add",
            positions=slot_positions, values=vals,
        ) as iv:
            out1 = model(input_ids=prompt_ids, use_cache=True)
            out2 = model(input_ids=suffix_ids, past_key_values=out1.past_key_values, use_cache=True)
            apps = iv.applied_count
        return torch.cat([out1.logits[:, -1:, :].float(), out2.logits.float()], dim=1), apps

    unc_a = run_uncached(values_a)
    cac_a, apps_a = run_cached_step_by_step(values_a)
    chk_a, apps_chk = run_cached_chunk(values_a)
    unc_b = run_uncached(values_b)
    cac_b, _ = run_cached_step_by_step(values_b)

    return {
        "max_err_a": float((unc_a - cac_a).abs().max().item()),
        "max_err_b": float((unc_b - cac_b).abs().max().item()),
        "max_err_chunk_a": float((unc_a - chk_a).abs().max().item()),
        "delta_max_err": float(((unc_a - unc_b) - (cac_a - cac_b)).abs().max().item()),
        "mol_sensitivity": float((unc_a - unc_b).abs().max().item()),
        "cached_step_applications": int(apps_a),
        "cached_chunk_applications": int(apps_chk),
    }
