"""Comprehensive unit tests for MolGraft core invariants (covering all Codex P1/P2 checks)."""
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from molgraft.chemistry import (
    canonicalize_smiles,
    get_murcko_scaffold,
    scaffold_split_indices,
    enumerate_randomized_smiles,
    construct_minimal_edit_pairs,
    evaluate_structural_properties,
    generate_deterministic_3d_conformer,
    smiles_to_atom_bond_table,
    smiles_to_moljson,
)
from molgraft.metrics import (
    debiased_linear_cka,
    mutual_knn_alignment,
    heldout_r2_vs_mean,
    AffineCrossModelBridge,
    fit_tuned_bridge,
    evaluate_bridge_geometry,
    paired_cluster_bootstrap,
)
from molgraft.models import SlotResamplerProjector, SpanCrossAttentionGraft
from molgraft.llm_hooks import BlockIntervention, verify_gradient_flow, verify_kv_cache_parity


class _TinyCausalBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, past_kv=None, use_cache: bool = False):
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=1)
            v = torch.cat([pv, v], dim=1)
        new_kv = (k, v) if use_cache else None
        Tq, Tk = q.size(1), k.size(1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
        mask = torch.triu(torch.ones(Tq, Tk, device=x.device, dtype=torch.bool), diagonal=Tk - Tq + 1)
        scores = scores.masked_fill(mask[None, :, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = x + self.o_proj(torch.matmul(attn, v))
        out = out + self.mlp(self.norm2(out))
        return (out, new_kv) if use_cache else (out,)


class _TinyOutput:
    def __init__(self, logits, past_key_values=None):
        self.logits = logits
        self.past_key_values = past_key_values


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 4):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyCausalBlock(d) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache: bool = False):
        h = self.embed(input_ids)
        new_past = [] if use_cache else None
        for idx, layer in enumerate(self.model.layers):
            pkv = past_key_values[idx] if past_key_values is not None else None
            out = layer(h, past_kv=pkv, use_cache=use_cache)
            h = out[0]
            if use_cache:
                new_past.append(out[1])
        return _TinyOutput(self.lm_head(h), tuple(new_past) if use_cache else None)


def test_chemistry_and_minimal_edits():
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "c1ccc2ccccc2c1CC",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "COc1ccc2nc(S)sc2c1", "Cc1ccc(C(=O)O)cc1",
        "c1ccccc1.CC", "CCO", "CCCC",
    ]
    tr, va, te = scaffold_split_indices(smis, (0.6, 0.2, 0.2), seed=42)
    tr_s = {get_murcko_scaffold(smis[i]) for i in tr}
    va_s = {get_murcko_scaffold(smis[i]) for i in va}
    te_s = {get_murcko_scaffold(smis[i]) for i in te}
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    # Distinct spellings only (benzene must NOT duplicate)
    r_benz = enumerate_randomized_smiles("c1ccccc1", n=5, seed=7)
    assert len(r_benz) == len(set(r_benz))
    r_asp = enumerate_randomized_smiles("CC(=O)Oc1ccccc1C(=O)O", n=5, seed=7)
    assert len(r_asp) == 5 and len(set(r_asp)) == 5

    # Multicomponent c1ccccc1.CC must be rejected cleanly (no dropped ethane!)
    pairs_multi = construct_minimal_edit_pairs(["c1ccccc1.CC"], max_pairs_per_edit=5, seed=42)
    assert len(pairs_multi) == 0

    pairs = construct_minimal_edit_pairs(smis, max_pairs_per_edit=3, seed=42, min_tanimoto=0.45)
    assert len(pairs) > 0
    for p in pairs:
        p_pos = evaluate_structural_properties(p.mol_pos)
        p_neg = evaluate_structural_properties(p.mol_neg)
        assert p_pos[p.target_prop] == 1 and p_neg[p.target_prop] == 0
        assert p_pos[p.control_prop] == p_neg[p.control_prop] == p.control_val
        assert p.tanimoto >= 0.45

    atoms, coords, emb_ok, opt_ok = generate_deterministic_3d_conformer("CCO")
    assert emb_ok and coords.shape == (len(atoms), 3)
    assert "Atoms:" in smiles_to_atom_bond_table("c1ccccc1")
    assert '"atoms":' in smiles_to_moljson("c1ccccc1")


def test_metrics_and_bridge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 32))
    Q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    Y_iso = X @ Q
    # Scale invariance of Debiased CKA
    c1 = debiased_linear_cka(X, Y_iso)
    c2 = debiased_linear_cka(X * 1e-6, Y_iso * 1e4)
    assert abs(c1 - 1.0) < 1e-6 and abs(c2 - 1.0) < 1e-6
    assert mutual_knn_alignment(X, Y_iso, k=5) > 0.99
    assert math.isnan(debiased_linear_cka(X[:3], Y_iso[:3]))

    # Exact R^2 without epsilon distortion & negative R^2 test
    Y_tiny = np.arange(8, dtype=np.float64)[:, None] * 1e-9
    r2_zero = heldout_r2_vs_mean(Y_tiny, np.zeros_like(Y_tiny), np.zeros((1, 1)))
    assert abs(r2_zero) < 1e-12, f"Expected 0.0, got {r2_zero}"
    r2_neg = heldout_r2_vs_mean(np.array([[1.0], [2.0], [3.0]]), np.array([[10.0], [10.0], [10.0]]), np.array([[2.0]]))
    assert r2_neg < 0.0

    # Rectangular noisy bridge & zero-alpha stability
    Qr, _ = np.linalg.qr(rng.normal(size=(32, 24)))
    Y_noisy = X @ Qr + 0.05 * rng.normal(size=(80, 24))
    bridge, cfg = fit_tuned_bridge(X[:50], Y_noisy[:50], X[50:65], Y_noisy[50:65], ranks=(None, 16, 64))
    stats = evaluate_bridge_geometry(Y_noisy[65:], bridge.predict(X[65:]), Y_noisy[:50].mean(axis=0, keepdims=True))
    assert stats["r2"] > 0.85 and stats["retrieval_r1"] > 0.8
    # Unregularized constant matrix must not produce NaN
    b0 = AffineCrossModelBridge(alpha=0.0).fit(np.ones((10, 5)), rng.normal(size=(10, 4)))
    assert np.isfinite(b0.predict(np.ones((3, 5)))).all()

    ci = paired_cluster_bootstrap([1, 1, 1, 0], [0, 0, 1, 0], ["a", "a", "b", "c"], n_boot=200)
    assert "bootstrap_frac_nonpositive" in ci and "perm_p_one_sided" in ci


def test_zero_init_graft_and_kv_parity():
    torch.manual_seed(0)
    lm = _TinyCausalLM(vocab=64, d=32, n_layers=4).eval()
    prompt = torch.randint(0, 64, (2, 10))
    suffix = torch.randint(0, 64, (2, 5))
    slots = torch.tensor([[5, 6], [5, 6]], dtype=torch.long)

    # 1. Zero-init graft bit-identical + BF16 dtype test
    graft = SpanCrossAttentionGraft(d_mol=16, d_llm=32, d_attn=16, n_heads=4).eval()
    z_cls = torch.randn(2, 16)
    z_atoms = torch.randn(2, 6, 16)
    mask = torch.ones(2, 6, dtype=torch.bool)
    with torch.no_grad():
        base_logits = lm(prompt).logits
        with BlockIntervention(
            lm, block_idx=1, boundary="input", mode="callable", positions=slots,
            transform_fn=lambda h: graft(h, z_cls, z_atoms, mask)
        ):
            graft_logits = lm(prompt).logits
    assert torch.equal(base_logits, graft_logits)
    graft_bf16 = SpanCrossAttentionGraft(d_mol=16, d_llm=32, d_attn=16, n_heads=4).to(torch.bfloat16)
    out_bf16 = graft_bf16(torch.randn(2, 2, 32, dtype=torch.bfloat16), z_cls.to(torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16

    # 1b. Mixed-length padded span batch MUST match separate 1-row forwards (Codex P1 regression test!)
    graft_nz = SpanCrossAttentionGraft(d_mol=16, d_llm=32, d_attn=16, n_heads=4).eval()
    with torch.no_grad():
        graft_nz.gate.fill_(0.7)
        pos_mix = torch.tensor([[2, 4, 6], [3, 5, 0]], dtype=torch.long)
        vm_mix = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)
        with BlockIntervention(
            lm, block_idx=1, boundary="input", mode="callable", positions=pos_mix, valid_mask=vm_mix,
            transform_fn=lambda h: graft_nz(h, z_cls, z_atoms, mask),
        ):
            batched_logits = lm(prompt).logits
        # Separate 1-row forwards
        with BlockIntervention(
            lm, block_idx=1, boundary="input", mode="callable", positions=pos_mix[0:1, :3],
            transform_fn=lambda h: graft_nz(h, z_cls[0:1], z_atoms[0:1], mask[0:1]),
        ):
            row0_logits = lm(prompt[0:1]).logits
        with BlockIntervention(
            lm, block_idx=1, boundary="input", mode="callable", positions=pos_mix[1:2, :2],
            transform_fn=lambda h: graft_nz(h, z_cls[1:2], z_atoms[1:2], mask[1:2]),
        ):
            row1_logits = lm(prompt[1:2]).logits
    assert (batched_logits[0:1] - row0_logits).abs().max().item() < 1e-5
    assert (batched_logits[1:2] - row1_logits).abs().max().item() < 1e-5

    # 2. Gradient flow check must NOT mutate model param .grad
    for p in lm.parameters():
        p.grad = None
    g1 = verify_gradient_flow(lm, prompt, slots, block_idx=1, boundary="input")
    g2 = verify_gradient_flow(lm, prompt, slots, block_idx=1, boundary="output")
    assert g1 > 0 and g2 > 0
    assert all(p.grad is None for p in lm.parameters()), "verify_gradient_flow mutated model .grad!"

    # 3. KV-cache behavioral parity: BOTH boundaries AND 1-token prompt edge case!
    va = torch.randn(2, 2, 32) * 0.5
    vb = torch.randn(2, 2, 32) * 0.5
    for boundary in ("input", "output"):
        parity = verify_kv_cache_parity(lm, prompt, suffix, slots, va, vb, block_idx=1, boundary=boundary)
        assert parity["max_err_a"] < 1e-4, f"{boundary} err A: {parity}"
        assert parity["max_err_chunk_a"] < 1e-4, f"{boundary} chunk err A: {parity}"
        assert parity["delta_max_err"] < 1e-4, f"{boundary} delta err: {parity}"
        assert parity["mol_sensitivity"] > 1e-2
        assert parity["cached_step_applications"] == 1
        assert parity["cached_chunk_applications"] == 1

    # 1-token prompt edge case (Codex repro!)
    p1 = torch.tensor([[2]])
    s1 = torch.tensor([[3, 4]])
    pos1 = torch.tensor([[0]])
    v1a = torch.ones(1, 1, 32) * 0.3
    v1b = -torch.ones(1, 1, 32) * 0.3
    par1 = verify_kv_cache_parity(lm, p1, s1, pos1, v1a, v1b, block_idx=0, boundary="input")
    assert par1["cached_step_applications"] == 1, f"1-token prompt re-applied hook: {par1}"
    assert par1["max_err_a"] < 1e-4

    # 4. SlotResamplerProjector shapes (including atom-mode with z_atoms=None)
    proj_atom = SlotResamplerProjector(16, 32, k_slots=4, d_latent=16, n_heads=4, use_atoms=True)
    proj_glob = SlotResamplerProjector(16, 32, k_slots=4, d_latent=16, n_heads=4, use_atoms=False)
    assert proj_atom(z_cls, z_atoms, mask).shape == (2, 4, 32)
    assert proj_atom(z_cls).shape == (2, 4, 32)
    assert proj_glob(z_cls).shape == (2, 4, 32)


if __name__ == "__main__":
    test_chemistry_and_minimal_edits()
    test_metrics_and_bridge()
    test_zero_init_graft_and_kv_parity()
    print("ALL_UNIT_TESTS_PASSED_STRICT")
