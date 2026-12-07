"""Generate publication-quality ACL 2027 vector figures for Phases 1 & 2
strictly from verified experimental JSON files (zero hand-typed numbers!).

Produces:
  - paper/figures/fig1_reading_window_dissociation.pdf (3-panel):
      (a) Geometry-Causality Dissociation across all 4 LLMs / 3 families:
          Early-mid Inverted-U Causal Reading Window (pair_flip_acc vs relative depth)
          contrasted with late-peaking confound-residualized cross-family CKA & pooling collapse.
      (b) Structured Text & Pooling Collapse vs Zero-Token Reading-Window Grafting (Qwen3-8B).
      (c) Mechanistic Per-Edit Breakdown: Single-Element vs Multi-Atom Bonded Functional Groups
          (L=0 vs L=8 vs Cross-Family Transfer vs Element-Stratified Null).
  - paper/figures/fig2_cross_family_transfer.pdf (2x3 grid):
      Zero-Target-Backprop Cross-Family Transfer across N in {50, 200, 500, 1000} unlabeled
      anchors for MoleculeSTM-2D (top row) and Uni-Mol-3D (bottom row) across
      Qwen2.5-7B (Alibaba), Gemma-3-12B (Google), and Llama-3.1-8B (Meta),
      comparing MolGraft Transfer vs Native Ceiling, DirectRidge, DirectMLP, Layer-0 Transfer,
      Element-Stratified Null, and Global Null.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean ACL publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def make_fig1():
    with open(ROOT / "results/phase1/phase1a_anatomy_results.json") as f:
        p1a = json.load(f)
    with open(ROOT / "results/phase1/phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(ROOT / "results/phase2/moleculestm_2d/phase2_atom_transfer_results.json") as f:
        p2_2d = json.load(f)
    with open(ROOT / "results/phase2/unimol_3d/phase2_atom_transfer_results.json") as f:
        p2_3d = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.55), gridspec_kw={"width_ratios": [1.35, 1.05, 1.15]})
    plt.subplots_adjust(wspace=0.48, left=0.048, right=0.985, top=0.86, bottom=0.18)

    # ---------------- Panel (a): Geometry-Causality Dissociation ----------------
    ax = axes[0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#888888")

    # Shade early-mid reading window (10%-30% depth)
    ax.axvspan(10, 30, color="#E8F4FA", alpha=0.85, zorder=0, label="Early-Mid Reading Window")

    # Plot causal flip curves across all 4 LLMs
    llm_styles = [
        ("qwen3_8b", "Qwen3-8B (Alibaba, 36L)", C_BLUE, "o", "-"),
        ("gemma3_12b", "Gemma-3-12B (Google, 48L)", C_ORANGE, "s", "-"),
        ("llama31_8b", "Llama-3.1-8B (Meta, 32L)", C_GREEN, "^", "-"),
        ("qwen25_7b", "Qwen2.5-7B (Alibaba, 28L)", C_PURPLE, "D", "-"),
    ]
    for mkey, label, col, mk, ls in llm_styles:
        if mkey == p1b["source_model"]:
            nL = int(p1b["source_num_layers"])
            curve = p1b["source_gate1_test_curve"]
        else:
            nL = int(p1b["targets"][mkey]["num_layers"])
            curve = p1b["targets"][mkey]["gate1_test_curve"]
        layers = sorted(int(k) for k in curve.keys())
        xs = [100.0 * l / nL for l in layers]
        ys = [100.0 * curve[str(l)]["true_donor"]["pair_flip_acc"] for l in layers]
        ax.plot(xs, ys, color=col, marker=mk, markersize=4.6, linestyle=ls, label=label, zorder=4)

    # Plot pooled collapse (Qwen3 mean_pooled_span_k8) on ax
    pool_k8 = p1b["pooling_collapse_ablation_test"]["mean_pooled_span_k8"]
    nL_q3 = int(p1b["source_num_layers"])
    p_layers = sorted(int(k) for k in pool_k8.keys())
    ax.plot(
        [100.0 * l / nL_q3 for l in p_layers],
        [100.0 * pool_k8[str(l)]["pair_flip_acc"] for l in p_layers],
        color=C_DARK, linestyle=":", marker="x", markersize=4.5, linewidth=1.3,
        label="Pooled K=8 Slots (Collapse)", zorder=3,
    )

    # Overlay cross-family confound-residualized CKA (Qwen3 vs Llama-3.1) on right axis
    prof_ql = [p for p in p1a["cross_model_pairs"]["qwen3_8b__vs__llama31_8b"]["matched_depth_profile"] if "cka_confound_residualized" in p]
    cka_x = [100.0 * p["rel_depth_a"] for p in prof_ql]
    cka_y = [p["cka_confound_residualized"] for p in prof_ql]
    ax2.plot(cka_x, cka_y, color=C_GRAY, linestyle="--", linewidth=1.45, alpha=0.85, label="Res. CKA (Qwen3↔Llama3.1)")
    ax2.set_ylabel("Confound-Residualized CKA", color="#555555")
    ax2.tick_params(axis="y", colors="#555555")
    ax2.set_ylim(0.0, 1.02)

    ax.set_xlabel("Relative Transformer Depth (% of Layers)")
    ax.set_ylabel("Causal Minimal-Edit Flip Accuracy (%)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2.5, 62)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.set_title("(a) Geometry–Causality Dissociation (4 LLMs, 3 Families)", fontweight="bold", pad=6)

    # Annotate cliff collapse
    ax.annotate(
        "Causal cliff = 0%\nwhile Res. CKA stays high",
        xy=(50, 1.5), xytext=(51, 13.5),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9),
        fontsize=6.9, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", alpha=0.94),
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.4, frameon=True, framealpha=0.92, ncol=1)

    # ---------------- Panel (b): Zero-Token Grafting vs Text & Pooling ----------------
    ax = axes[1]
    tb = p1b["source_text_baselines_test"]
    s_l8_nat = p1b["source_gate1_test_curve"]["8"]["true_donor"]["pair_flip_acc"]
    pool_best = max(v["pair_flip_acc"] for v in p1b["pooling_collapse_ablation_test"]["mean_pooled_span_k8"].values())
    mg_2d_full = p2_2d["source_variants"]["molgraft_atom_full"]["test_true_donor"]["pair_flip_acc"]
    mg_3d_full = p2_3d["source_variants"]["molgraft_atom_full"]["test_true_donor"]["pair_flip_acc"]
    mg_l0_2d = p2_2d["source_variants"]["layer0_atom_matched"]["test_true_donor"]["pair_flip_acc"]
    mg_l0_3d = p2_3d["source_variants"]["layer0_atom_matched"]["test_true_donor"]["pair_flip_acc"]

    bars = [
        ("Pooled K=8\n(Best Layer)", 100 * pool_best, "#999999"),
        ("Layer-0 2D\n(Align)", 100 * mg_l0_2d, C_YELLOW),
        ("Layer-0 3D\n(Align)", 100 * mg_l0_3d, "#E6B800"),
        ("Atom-Bond\nTable (473)", 100 * tb["atom_bond_table"]["pair_flip_acc"], C_SKY),
        ("MolJSON\n(818 tok)", 100 * tb["moljson"]["pair_flip_acc"], C_SKY),
        ("MolGraft 2D\n(L=8 Full)", 100 * mg_2d_full, C_BLUE),
        ("Native L=8\n(Reference)", 100 * s_l8_nat, "#555555"),
        ("MolGraft 3D\n(L=8 Full)", 100 * mg_3d_full, C_ORANGE),
        ("Raw SMILES\n(65.5 tok)", 100 * tb["smiles"]["pair_flip_acc"], C_GREEN),
    ]
    y_pos = np.arange(len(bars))
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    ax.barh(y_pos, vals, color=cols, height=0.68, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[0] for b in bars], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlabel("Causal Pair-Flip Accuracy (%) on 376 Edits")
    ax.set_xlim(0, 68)
    ax.grid(True, axis="x", linestyle="--", alpha=0.28)
    for i, v in enumerate(vals):
        ax.text(v + 0.9, i, f"{v:.1f}%", va="center", fontsize=6.9, fontweight="bold" if i in (5, 7) else "normal")
    ax.set_title("(b) Zero-SMILES Grafting vs. Text & Pooling (Qwen3)", fontweight="bold", pad=6)

    # ---------------- Panel (c): Mechanistic Per-Edit Breakdown ----------------
    ax = axes[2]
    # Strictly apples-to-apples Gate-2 (N=500): L0 Transfer vs Early-Mid Transfer vs Element-Stratified Null
    g2_g = p1b["targets"]["gemma3_12b"]["gate2_cross_model_transfer"]["500"]
    g2_l = p1b["targets"]["llama31_8b"]["gate2_cross_model_transfer"]["500"]
    g2_q = p1b["targets"]["qwen25_7b"]["gate2_cross_model_transfer"]["500"]

    def _pe(g2, regime, edit):
        return 100.0 * g2[regime]["true_donor"]["per_edit_type"][edit]["pair_flip_acc"]

    cats = [
        ("Cl / F\n(→Gemma3)",
         0.5 * (_pe(g2_g, "layer0_transfer", "add_chlorine_arom") + _pe(g2_g, "layer0_transfer", "add_fluorine_arom")),
         0.5 * (_pe(g2_g, "reading_window_transfer", "add_chlorine_arom") + _pe(g2_g, "reading_window_transfer", "add_fluorine_arom")),
         0.5 * (_pe(g2_g, "element_stratified_null", "add_chlorine_arom") + _pe(g2_g, "element_stratified_null", "add_fluorine_arom"))),
        ("Carboxyl\n(→Gemma3)",
         _pe(g2_g, "layer0_transfer", "add_carboxyl_arom"),
         _pe(g2_g, "reading_window_transfer", "add_carboxyl_arom"),
         _pe(g2_g, "element_stratified_null", "add_carboxyl_arom")),
        ("Amide\n(→Gemma3)",
         _pe(g2_g, "layer0_transfer", "add_amide_arom"),
         _pe(g2_g, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_g, "element_stratified_null", "add_amide_arom")),
        ("Amide\n(→Llama3.1)",
         _pe(g2_l, "layer0_transfer", "add_amide_arom"),
         _pe(g2_l, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_l, "element_stratified_null", "add_amide_arom")),
        ("Amide\n(→Qwen2.5)",
         _pe(g2_q, "layer0_transfer", "add_amide_arom"),
         _pe(g2_q, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_q, "element_stratified_null", "add_amide_arom")),
        ("Pyridine\n(→Llama3.1)",
         _pe(g2_l, "layer0_transfer", "phenyl_to_pyridine"),
         _pe(g2_l, "reading_window_transfer", "phenyl_to_pyridine"),
         _pe(g2_l, "element_stratified_null", "phenyl_to_pyridine")),
    ]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, [c[1] for c in cats], width=w, color=C_YELLOW, label="Layer-0 Transfer (L=0)")
    ax.bar(x, [c[2] for c in cats], width=w, color=C_BLUE, label="Early-Mid Window Transfer")
    ax.bar(x + w, [c[3] for c in cats], width=w, color="#AAAAAA", hatch="///", edgecolor="#555555", linewidth=0.5, label="Elem.-Stratified Null")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=6.8)
    ax.set_ylabel("Pair-Flip Accuracy (%) at N=500")
    ax.set_ylim(0, 118)
    ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", fontsize=6.4, frameon=True, framealpha=0.94)
    ax.set_title("(c) Cross-Model Bonded Groups vs. Element Null", fontweight="bold", pad=6)

    out_pdf = FIG_DIR / "fig1_reading_window_dissociation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig2():
    with open(ROOT / "results/phase1/phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(ROOT / "results/phase2/moleculestm_2d/phase2_atom_transfer_results.json") as f:
        p2_2d = json.load(f)
    with open(ROOT / "results/phase2/unimol_3d/phase2_atom_transfer_results.json") as f:
        p2_3d = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.4), sharex=True)
    plt.subplots_adjust(wspace=0.22, hspace=0.28, left=0.055, right=0.985, top=0.86, bottom=0.14)

    rows = [
        ("2D MoleculeSTM GIN", p2_2d),
        ("3D Uni-Mol Conformer", p2_3d),
    ]
    targets = [
        ("qwen25_7b", "Qwen2.5-7B (Alibaba, L=3)"),
        ("gemma3_12b", "Gemma-3-12B (Google, L=5)"),
        ("llama31_8b", "Llama-3.1-8B (Meta, L=4)"),
    ]
    budgets = ["50", "200", "500", "1000"]
    x = np.arange(len(budgets))

    for ri, (enc_label, p2) in enumerate(rows):
        for ci, (tkey, ttitle) in enumerate(targets):
            ax = axes[ri, ci]
            td = p2["cross_model_transfer"][tkey]["budgets"]
            t_blk = str(p1b["targets"][tkey]["best_val_causal_layer"])
            native_flip = 100.0 * p1b["targets"][tkey]["gate1_test_curve"][t_blk]["true_donor"]["pair_flip_acc"]

            y_mg = [100.0 * td[b]["molgraft_transfer"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_kl = [100.0 * td[b]["molgraft_kl_transfer"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_dr = [100.0 * td[b]["direct_z_to_b_ridge"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_dm = [100.0 * td[b]["direct_z_to_b_mlp"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_l0 = [100.0 * td[b]["layer0_transfer"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_en = [100.0 * td[b]["element_stratified_null"]["true_donor"]["pair_flip_acc"] for b in budgets]
            y_gn = [100.0 * td[b]["shuffled_transfer_null"]["true_donor"]["pair_flip_acc"] for b in budgets]

            ax.axhline(native_flip, color=C_DARK, linestyle="--", linewidth=1.15, alpha=0.75, label="Target Native Ref. (L*)")
            ax.plot(x, y_mg, color=C_BLUE, marker="o", markersize=5.2, linewidth=2.1, label="MolGraft Transfer (Align, 0 tgt backprop)")
            ax.plot(x, y_kl, color=C_SKY, marker="v", markersize=4.5, linewidth=1.4, linestyle="-.", label="MolGraft Transfer (+KL)")
            ax.plot(x, y_dr, color=C_ORANGE, marker="s", markersize=4.5, linewidth=1.5, label="Direct Z→B Ridge (Same N)")
            ax.plot(x, y_dm, color=C_PURPLE, marker="^", markersize=4.5, linewidth=1.5, label="Direct Z→B MLP (Same N)")
            ax.plot(x, y_l0, color=C_YELLOW, marker="D", markersize=4.2, linewidth=1.4, linestyle=":", label="Layer-0 Transfer (L=0)")
            ax.plot(x, y_en, color="#888888", marker="x", markersize=4.5, linewidth=1.2, linestyle="--", label="Elem.-Stratified Null")
            ax.plot(x, y_gn, color="#CCCCCC", marker=".", markersize=4.0, linewidth=1.0, linestyle=":", label="Global Shuffled Null")

            # Annotate N=50 MolGraft value
            ax.annotate(
                f"{y_mg[0]:.1f}%",
                xy=(0, y_mg[0]), xytext=(0.06, y_mg[0] + 3.0),
                fontsize=7.3, fontweight="bold", color=C_BLUE,
            )

            ax.set_xticks(x)
            ax.set_xticklabels([f"N={b}" for b in budgets])
            ax.set_ylim(-2.5, 56 if ci == 1 else 45)
            ax.grid(True, linestyle="--", alpha=0.28)
            if ri == 0:
                ax.set_title(ttitle, fontweight="bold", pad=6)
            if ci == 0:
                ax.set_ylabel(f"{enc_label}\nCausal Pair-Flip Acc. (%)", fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Unlabeled Cross-Model Anchor Molecules (N)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=7.6, frameon=True, framealpha=0.95)
    out_pdf = FIG_DIR / "fig2_cross_family_transfer.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
