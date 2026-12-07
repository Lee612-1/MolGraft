"""PyTorch modules for MolGraft and matched Layer-0 / encoder-only baselines."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SlotResamplerProjector(nn.Module):
    """Perceiver-lite K-slot cross-attention resampler mapping molecular representations
    (global + atom-level tokens) to K ordered slots of width d_llm.

    Used with IDENTICAL architecture & parameter count at Layer 0 vs Mid-Layer l* so
    depth comparisons eliminate architecture confounds.
    """

    def __init__(
        self,
        d_mol: int,
        d_llm: int,
        k_slots: int = 4,
        d_latent: int = 512,
        n_heads: int = 8,
        dropout: float = 0.05,
        use_atoms: bool = True,
    ):
        super().__init__()
        self.d_mol = d_mol
        self.d_llm = d_llm
        self.k_slots = k_slots
        self.d_latent = d_latent
        self.use_atoms = use_atoms

        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_mol),
            nn.Linear(d_mol, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, k_slots, d_latent) * (d_latent ** -0.5))
        if use_atoms:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_latent, num_heads=n_heads, dropout=dropout, batch_first=True
            )
            self.norm1 = nn.LayerNorm(d_latent)
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_latent),
                nn.Linear(d_latent, d_latent * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_latent * 2, d_latent),
            )
        else:
            self.slot_expand = nn.Sequential(
                nn.LayerNorm(d_latent),
                nn.Linear(d_latent, d_latent * 2),
                nn.GELU(),
                nn.Linear(d_latent * 2, k_slots * d_latent),
            )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_latent),
            nn.Linear(d_latent, d_llm),
        )

    def forward(
        self,
        z_cls: torch.Tensor,                        # [B, d_mol]
        z_atoms: Optional[torch.Tensor] = None,     # [B, N_a, d_mol]
        atom_mask: Optional[torch.Tensor] = None,   # [B, N_a] bool (True = valid)
    ) -> torch.Tensor:
        """Returns [B, K, d_llm]."""
        B = z_cls.size(0)
        param_dtype = self.slot_queries.dtype
        z_cls = z_cls.to(dtype=param_dtype)

        if self.use_atoms:
            if z_atoms is not None:
                mem = torch.cat([z_cls.unsqueeze(1), z_atoms.to(dtype=param_dtype)], dim=1)
                key_padding_mask = None
                if atom_mask is not None:
                    cls_valid = torch.ones(B, 1, dtype=torch.bool, device=atom_mask.device)
                    key_padding_mask = ~torch.cat([cls_valid, atom_mask.bool()], dim=1)
            else:
                # Single-element attention memory when atom tokens are omitted
                mem = z_cls.unsqueeze(1)
                key_padding_mask = None
            mem = self.in_proj(mem)
            q = self.slot_queries.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(q, mem, mem, key_padding_mask=key_padding_mask, need_weights=False)
            h = self.norm1(q + attn_out)
            h = h + self.ffn(h)
        else:
            g = self.in_proj(z_cls)
            h = self.slot_expand(g).view(B, self.k_slots, self.d_latent) + self.slot_queries
        return self.out_proj(h)


class SpanCrossAttentionGraft(nn.Module):
    """Span-restricted residual cross-attention fusion over molecule spans.

    Updates ONLY the molecule-span hidden states H_S [B, L_S, d_llm]:
        H'_S = H_S + tanh(alpha) * OutProj(CrossAttn(LN(H_S), K(Z), V(Z)))
    with alpha initialized at 0.0 (Flamingo-style zero-init tanh gating) so at step 0
    the model is bit-identical to the base LLM; applied here strictly to molecule spans
    with atom+global memory on frozen backbones.
    """

    def __init__(
        self,
        d_mol: int,
        d_llm: int,
        d_attn: int = 512,
        n_heads: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_mol = d_mol
        self.d_llm = d_llm
        self.d_attn = d_attn

        self.q_norm = nn.LayerNorm(d_llm)
        self.q_proj = nn.Linear(d_llm, d_attn)
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(d_mol),
            nn.Linear(d_mol, d_attn),
            nn.GELU(),
            nn.Linear(d_attn, d_attn),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_attn, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_attn),
            nn.Linear(d_attn, d_llm),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        h_span: torch.Tensor,                       # [B, L_S, d_llm]
        z_cls: torch.Tensor,                        # [B, d_mol]
        z_atoms: Optional[torch.Tensor] = None,     # [B, N_a, d_mol]
        atom_mask: Optional[torch.Tensor] = None,   # [B, N_a] bool (True = valid)
    ) -> torch.Tensor:
        B = h_span.size(0)
        q_dtype = self.q_norm.weight.dtype
        kv_dtype = self.kv_proj[0].weight.dtype

        h_q = h_span.to(dtype=q_dtype)
        q = self.q_proj(self.q_norm(h_q))

        if z_atoms is not None:
            mem = torch.cat([z_cls.unsqueeze(1), z_atoms], dim=1).to(dtype=kv_dtype)
            key_padding_mask = None
            if atom_mask is not None:
                cls_valid = torch.ones(B, 1, dtype=torch.bool, device=atom_mask.device)
                key_padding_mask = ~torch.cat([cls_valid, atom_mask.bool()], dim=1)
        else:
            mem = z_cls.unsqueeze(1).to(dtype=kv_dtype)
            key_padding_mask = None

        kv = self.kv_proj(mem).to(dtype=q.dtype)
        attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        delta = self.out_proj(attn_out)
        out = h_q + torch.tanh(self.gate).to(dtype=delta.dtype) * delta
        return out.to(dtype=h_span.dtype)


class DirectSupervisedMLP(nn.Module):
    """Strong direct supervised reference head on frozen molecular representations."""

    def __init__(self, d_in: int, d_out: int = 1, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AtomContextualProjector(nn.Module):
    """Permutation-equivariant atom-aligned projector mapping per-atom 2D/3D embeddings
    Z_atoms [B, N_a, d_mol] (conditioned on Z_cls [B, d_mol]) directly into an LLM's
    Early-Mid Contextual Atom Subspace H^{(L*)} [B, N_a, d_llm].

    Eliminates the K-slot pooling bottleneck while remaining tiny (~4.5M params) and
    leaving the LLM 100% frozen.
    """

    def __init__(
        self,
        d_mol: int,
        d_llm: int,
        d_latent: int = 512,
        n_heads: int = 8,
        dropout: float = 0.05,
        use_self_attn: bool = True,
    ):
        super().__init__()
        self.d_mol = d_mol
        self.d_llm = d_llm
        self.d_latent = d_latent
        self.use_self_attn = use_self_attn

        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_mol * 2),
            nn.Linear(d_mol * 2, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
        )
        if use_self_attn:
            self.norm1 = nn.LayerNorm(d_latent)
            self.self_attn = nn.MultiheadAttention(
                embed_dim=d_latent, num_heads=n_heads, dropout=dropout, batch_first=True
            )
            self.norm2 = nn.LayerNorm(d_latent)
            self.ffn = nn.Sequential(
                nn.Linear(d_latent, d_latent * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_latent * 2, d_latent),
            )
        else:
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_latent),
                nn.Linear(d_latent, d_latent * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_latent * 2, d_latent),
            )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_latent),
            nn.Linear(d_latent, d_llm),
        )

    def forward(
        self,
        z_cls: torch.Tensor,                        # [B, d_mol]
        z_atoms: torch.Tensor,                      # [B, N_a, d_mol]
        atom_mask: Optional[torch.Tensor] = None,   # [B, N_a] bool (True = valid)
    ) -> torch.Tensor:
        """Returns [B, N_a, d_llm]."""
        B, Na, _ = z_atoms.shape
        param_dtype = self.out_proj[1].weight.dtype
        za = z_atoms.to(dtype=param_dtype)
        zc = z_cls.to(dtype=param_dtype).unsqueeze(1).expand(B, Na, -1)
        h = self.in_proj(torch.cat([za, zc], dim=-1))

        if self.use_self_attn:
            kpm = (~atom_mask.bool()) if atom_mask is not None else None
            hn = self.norm1(h)
            attn_out, _ = self.self_attn(hn, hn, hn, key_padding_mask=kpm, need_weights=False)
            h = h + attn_out
            h = h + self.ffn(self.norm2(h))
        else:
            h = h + self.ffn(h)

        out = self.out_proj(h)
        if atom_mask is not None:
            out = out * atom_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out
