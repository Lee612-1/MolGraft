"""Generate publication-quality ACL vector figures for Mechanistic Analysis (Fig. 2)
and Cross-Model Transfer (Fig. 3) strictly from archived JSON results on disk.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.95,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_DARK = "#222222"


def make_fig2():
    with open(ROOT / "results/phase1/phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(ROOT / "results/phase2/reviewer_controls_results.json") as f:
        rc = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.65), gridspec_kw={"width_ratios": [1.18, 1.18, 1.12]})
    plt.subplots_adjust(wspace=0.28, left=0.048, right=0.985, top=0.86, bottom=0.18)

    # ---------------- Panel (a): 4-LLM Injection Window (Clean Single Axis!) ----------------
    ax = axes[0]
    ax.axvspan(0, 23, color="#E4F3FA", alpha=0.88, zorder=0, label="Peak Window (0–23%)")

    llm_styles = [
        ("qwen3_8b", "Qwen3-8B (36L)", C_BLUE, "o", "-"),
        ("gemma3_12b", "Gemma-3-12B (48L)", C_ORANGE, "s", "-"),
        ("llama31_8b", "Llama-3.1-8B (32L)", C_GREEN, "^", "-"),
        ("qwen25_7b", "Qwen2.5-7B (28L)", C_PURPLE, "D", "-"),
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
        ax.plot(xs, ys, color=col, marker=mk, markersize=5.0, linestyle=ls, label=label, zorder=4)

    pool_k8 = p1b["pooling_collapse_ablation_test"]["mean_pooled_span_k8"]
    nL_q3 = int(p1b["source_num_layers"])
    p_layers = sorted(int(k) for k in pool_k8.keys())
    ax.plot(
        [100.0 * l / nL_q3 for l in p_layers],
        [100.0 * pool_k8[str(l)]["pair_flip_acc"] for l in p_layers],
        color=C_DARK, linestyle=":", marker="x", markersize=5.0, linewidth=1.4,
        label="Qwen3 Pooled K=8 (≤2.7%)", zorder=3,
    )

    ax.set_xlabel("Relative Transformer Depth (% of Layers)")
    ax.set_ylabel("Causal Pair-Flip Accuracy (%)")
    ax.set_xlim(-3, 73)
    ax.set_ylim(-2.5, 60)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.set_title("(a) Early-Mid Injection Window (4 LLMs)", fontweight="bold", pad=7)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94)

    # ---------------- Panel (b): X-Shaped Cross-Token Routing Transition (Qwen3-8B) ----------------
    ax = axes[1]
    ca = rc["block_a_causal_controls"]
    nL = 36
    d6 = [0, 4, 8, 12, 18, 24]
    x6 = [100.0 * l / nL for l in d6]
    y_inj = [100.0 * ca["placeholder_atom_patching"][str(l)]["pair_flip_acc"] for l in d6]
    y_abl = [100.0 * ca["real_smiles_mol_ablation"]["ablation_by_depth"][str(l)]["pair_flip_acc"] for l in d6]
    d4 = [8, 12, 18, 24]
    x4 = [100.0 * l / nL for l in d4]
    y_post = [100.0 * ca["post_mol_readout_patching"][str(l)]["pair_flip_acc"] for l in d4]
    clean_ref = 100.0 * ca["real_smiles_mol_ablation"]["clean_real_smiles"]["pair_flip_acc"]

    ax.axvspan(33.3, 50.0, color="#FFF3E0", alpha=0.88, zorder=0)
    ax.axhline(clean_ref, color="#777777", linestyle=":", linewidth=1.15, label=f"Clean Real SMILES ({clean_ref:.1f}%)")
    ax.plot(x6, y_inj, color=C_BLUE, marker="o", markersize=5.4, linewidth=2.2, label="Mol-Span Injection (Sufficiency)", zorder=5)
    ax.plot(x6, y_abl, color=C_ORANGE, marker="s", markersize=5.2, linewidth=2.1, linestyle="--", label="Real-SMILES Ablation (Necessity)", zorder=4)
    ax.plot(x4, y_post, color=C_GREEN, marker="^", markersize=5.6, linewidth=1.9, linestyle="-.", label="Post-Mol Readout Patch", zorder=5)

    ax.text(41.7, 59.8, "Routing Transition", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#A05200")
    ax.set_xlabel("Relative Transformer Depth (% of Layers)")
    ax.set_ylabel("Pair-Flip Accuracy (%) on Qwen3-8B")
    ax.set_xlim(-3, 72)
    ax.set_ylim(-3.0, 62)
    ax.grid(True, linestyle="--", alpha=0.28)
    ax.set_title("(b) Cross-Token Routing Phase Transition", fontweight="bold", pad=7)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.42), fontsize=7.0, frameon=True, framealpha=0.94)

    # ---------------- Panel (c): Cross-Model Bonded Functional Groups vs Element Null ----------------
    ax = axes[2]
    g2_g = p1b["targets"]["gemma3_12b"]["gate2_cross_model_transfer"]["500"]
    g2_l = p1b["targets"]["llama31_8b"]["gate2_cross_model_transfer"]["500"]
    g2_q = p1b["targets"]["qwen25_7b"]["gate2_cross_model_transfer"]["500"]

    def _pe(g2, regime, edit):
        return 100.0 * g2[regime]["true_donor"]["per_edit_type"][edit]["pair_flip_acc"]

    cats = [
        ("Cl / F\n(→Gem3)",
         0.5 * (_pe(g2_g, "layer0_transfer", "add_chlorine_arom") + _pe(g2_g, "layer0_transfer", "add_fluorine_arom")),
         0.5 * (_pe(g2_g, "reading_window_transfer", "add_chlorine_arom") + _pe(g2_g, "reading_window_transfer", "add_fluorine_arom")),
         0.5 * (_pe(g2_g, "element_stratified_null", "add_chlorine_arom") + _pe(g2_g, "element_stratified_null", "add_fluorine_arom"))),
        ("Carboxyl\n(→Gem3)",
         _pe(g2_g, "layer0_transfer", "add_carboxyl_arom"),
         _pe(g2_g, "reading_window_transfer", "add_carboxyl_arom"),
         _pe(g2_g, "element_stratified_null", "add_carboxyl_arom")),
        ("Amide\n(→Gem3)",
         _pe(g2_g, "layer0_transfer", "add_amide_arom"),
         _pe(g2_g, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_g, "element_stratified_null", "add_amide_arom")),
        ("Amide\n(→Lla3)",
         _pe(g2_l, "layer0_transfer", "add_amide_arom"),
         _pe(g2_l, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_l, "element_stratified_null", "add_amide_arom")),
        ("Amide\n(→Qw2.5)",
         _pe(g2_q, "layer0_transfer", "add_amide_arom"),
         _pe(g2_q, "reading_window_transfer", "add_amide_arom"),
         _pe(g2_q, "element_stratified_null", "add_amide_arom")),
        ("Pyridine\n(→Lla3)",
         _pe(g2_l, "layer0_transfer", "phenyl_to_pyridine"),
         _pe(g2_l, "reading_window_transfer", "phenyl_to_pyridine"),
         _pe(g2_l, "element_stratified_null", "phenyl_to_pyridine")),
    ]
    x = np.arange(len(cats))
    w = 0.26
    ax.bar(x - w, [c[1] for c in cats], width=w, color=C_YELLOW, label="Layer-0 Transfer (L=0)")
    ax.bar(x, [c[2] for c in cats], width=w, color=C_BLUE, label="Injection-Window Transfer (L*)")
    ax.bar(x + w, [c[3] for c in cats], width=w, color="#B0B0B0", hatch="///", edgecolor="#555555", linewidth=0.5, label="Elem.-Stratified Null")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.6)
    ax.set_ylabel("Pair-Flip Acc. (%) at N=500")
    ax.set_ylim(0, 118)
    ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.94)
    ax.set_title("(c) Cross-Model Bonded Groups vs. Null", fontweight="bold", pad=7)

    out_pdf = FIG_DIR / "fig1_reading_window_dissociation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_fig3():
    with open(ROOT / "results/phase1/phase1b_causal_gates_results.json") as f:
        p1b = json.load(f)
    with open(ROOT / "results/phase2/moleculestm_2d/phase2_atom_transfer_results.json") as f:
        p2_2d = json.load(f)
    with open(ROOT / "results/phase2/unimol_3d/phase2_atom_transfer_results.json") as f:
        p2_3d = json.load(f)
    with open(ROOT / "results/phase2/reviewer_controls_results.json") as f:
        rc = json.load(f)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.65), sharex=True)
    plt.subplots_adjust(wspace=0.20, hspace=0.24, left=0.060, right=0.985, top=0.85, bottom=0.12)

    rows = [
        ("2D MoleculeSTM", p2_2d),
        ("3D Uni-Mol", p2_3d),
    ]
    targets = [
        ("qwen25_7b", "Qwen2.5-7B (L*=3)"),
        ("gemma3_12b", "Gemma-3-12B (L*=5)"),
        ("llama31_8b", "Llama-3.1-8B (L*=4)"),
    ]
    budgets = ["50", "200", "500", "1000"]
    x = np.arange(len(budgets))
    direct_5k_llama = 100.0 * rc["block_b_bridge_and_budget_controls"]["direct_target_5k_upper_bound_llama31_3d"]["pair_flip_acc"]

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

            ax.axhline(native_flip, color=C_DARK, linestyle="--", linewidth=1.25, alpha=0.78, label="Native Target (L*)")
            ax.plot(x, y_mg, color=C_BLUE, marker="o", markersize=5.8, linewidth=2.3, label="MolGraft (Align, 0 tgt backprop)")
            ax.plot(x, y_kl, color=C_SKY, marker="v", markersize=4.8, linewidth=1.5, linestyle="-.", label="MolGraft (+KL)")
            ax.plot(x, y_dr, color=C_ORANGE, marker="s", markersize=4.8, linewidth=1.6, label="Direct Ridge (Same N)")
            ax.plot(x, y_dm, color=C_PURPLE, marker="^", markersize=4.8, linewidth=1.6, label="Direct MLP (Same N)")
            ax.plot(x, y_l0, color=C_YELLOW, marker="D", markersize=4.5, linewidth=1.5, linestyle=":", label="Layer-0 Transfer")
            ax.plot(x, y_en, color="#888888", marker="x", markersize=5.0, linewidth=1.3, linestyle="--", label="Elem.-Stratified Null")

            if ri == 1 and ci == 2:
                ax.axhline(direct_5k_llama, color=C_GREEN, linestyle="-.", linewidth=1.45, alpha=0.92)
                ax.annotate(
                    f"Direct Target 5k ({direct_5k_llama:.1f}%)",
                    xy=(2.25, direct_5k_llama), xytext=(2.98, 20.8),
                    ha="right", va="center", fontsize=7.5, fontweight="bold", color="#006B4D",
                    arrowprops=dict(arrowstyle="->", color="#006B4D", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85),
                )

            ax.annotate(
                f"{y_mg[0]:.1f}%",
                xy=(0, y_mg[0]), xytext=(0.08, y_mg[0] + 2.8),
                fontsize=8.2, fontweight="bold", color=C_BLUE,
            )

            ax.set_xticks(x)
            ax.set_xticklabels([f"N={b}" for b in budgets], fontsize=8.8)
            ax.set_ylim(-2.5, 56 if ci == 1 else 45)
            ax.grid(True, linestyle="--", alpha=0.28)
            if ri == 0:
                ax.set_title(ttitle, fontweight="bold", fontsize=10.5, pad=7)
            if ci == 0:
                ax.set_ylabel(f"{enc_label}\nPair-Flip Acc. (%)", fontweight="bold", fontsize=9.5)
            if ri == 1:
                ax.set_xlabel("Anchor Fit Budget (N)", fontsize=9.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, fontsize=8.4, frameon=True, framealpha=0.95)
    out_pdf = FIG_DIR / "fig2_cross_family_transfer.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
