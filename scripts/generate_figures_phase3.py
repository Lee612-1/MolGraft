"""Generate publication-quality ACL Figure 4 (6-Depth Downstream Sweep,
3D Regression RMSE, and 3-Seed General-NLP Retention) unified in Times New Roman
with large readable fonts, round axis ticks, and non-overlapping annotations.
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
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": "#111111",
    "axes.edgecolor": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "font.size": 10.8,
    "axes.titlesize": 11.8,
    "axes.labelsize": 10.8,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1B76D2"
C_ORANGE = "#D55E00"
C_GREEN = "#1F8A70"
C_PURPLE = "#483E8C"
C_SKY = "#56B4E9"
C_YELLOW = "#DC8969"
C_GRAY = "#6B7280"


def load(rel: str):
    with open(ROOT / rel) as f:
        return json.load(f)


def make_fig4():
    q3d = load("results/phase3/qwen3_8b_unimol_3d/phase3_moleculenet_results.json")
    q3d_qm9 = load("results/phase3/qwen3_8b_unimol_3d/phase3_qm9_results.json")
    l3d = load("results/phase3/llama31_8b_unimol_3d/phase3_moleculenet_results.json")
    dsweep = load("results/phase3/qwen3_8b_unimol_3d/phase3_depth_sweep_results.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.62), gridspec_kw={"width_ratios": [1.04, 1.00, 1.44]})
    plt.subplots_adjust(wspace=0.29, left=0.058, right=0.988, top=0.86, bottom=0.19)

    # ------------------------------------------------------------------
    # Panel (a): 6-Depth Downstream Sweep on Frozen Qwen3-8B + 3D Uni-Mol
    # ------------------------------------------------------------------
    ax = axes[0]
    depths = [0, 4, 8, 12, 18, 27]
    rel_d = [100.0 * d / 36.0 for d in depths]
    bace_m = [100.0 * dsweep["tasks"]["bace"][str(d)]["mean"] for d in depths]
    bace_s = [100.0 * dsweep["tasks"]["bace"][str(d)]["std_ddof0"] for d in depths]
    bbbp_m = [100.0 * dsweep["tasks"]["bbbp"][str(d)]["mean"] for d in depths]
    bbbp_s = [100.0 * dsweep["tasks"]["bbbp"][str(d)]["std_ddof0"] for d in depths]
    avg_m = [0.5 * (a + b) for a, b in zip(bace_m, bbbp_m)]

    ax.axvspan(10, 28, color="#E4F2FB", alpha=0.90, zorder=0)
    ax.axvline(100.0 * 8 / 36.0, color=C_BLUE, ls="--", lw=1.15, alpha=0.80, zorder=1)
    ax.errorbar(rel_d, bbbp_m, yerr=bbbp_s, color=C_GREEN, marker="s", markersize=5.2, lw=1.9, capsize=2.8, label="BBBP (frozen)")
    ax.errorbar(rel_d, bace_m, yerr=bace_s, color=C_ORANGE, marker="o", markersize=5.2, lw=1.95, capsize=2.8, label="BACE (frozen)")
    ax.plot(rel_d, avg_m, color=C_BLUE, marker="D", markersize=5.4, lw=2.15, ls="-.", label="Two-task mean")
    ax.annotate(
        "$L^*{=}8$ peak\n(87.1% mean)",
        xy=(100.0 * 8 / 36.0, avg_m[2]), xytext=(11.0, 76.2),
        ha="left", va="center",
        fontsize=8.6, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#111111", lw=0.6, alpha=0.95),
    )
    ax.set_xticks(rel_d)
    ax.set_xticklabels([f"L{d}" for d in depths], fontsize=9.6)
    ax.set_xlabel("Graft injection depth (Qwen3-8B, 36L)")
    ax.set_ylabel("Test AUROC (%, 3 seeds)")
    ax.set_xlim(-4, 79)
    ax.set_ylim(73.8, 93.2)
    ax.set_yticks([75, 80, 85, 90])
    ax.grid(True, ls="--", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handlelength=1.25, handletextpad=0.4, labelspacing=0.24, borderpad=0.30)
    ax.set_title("(a) Six-depth sweep (Qwen3 + 3D)", pad=7)

    # ------------------------------------------------------------------
    # Panel (b): Qwen3-8B + 3D Uni-Mol Physicochemical & Quantum RMSE (↓)
    # ------------------------------------------------------------------
    ax = axes[1]
    reg_tasks = [
        ("ESOL\n(logS)", q3d["llm_methods"]["esol"]),
        ("QM9-$\\mu$\n(Debye)", q3d_qm9["llm_methods"]["qm9_mu"]),
        ("QM9-gap\n(eV)", q3d_qm9["llm_methods"]["qm9_gap_ev"]),
    ]
    reg_methods = [
        ("layer0_frozen", "Layer-0 Frozen", C_YELLOW),
        ("molgraft_frozen", "MolGraft-Frozen", C_SKY),
        ("layer0_lora", "Layer-0+LoRA", C_ORANGE),
        ("smiles_lora", "SMILES-LoRA", C_GRAY),
        ("molgraft_lora", "MolGraft-LoRA", C_BLUE),
    ]
    w = 0.155
    x2 = np.arange(len(reg_tasks))
    n_r = len(reg_methods)
    for idx, (mk, lbl, col) in enumerate(reg_methods):
        means, stds = [], []
        for _, tdict in reg_tasks:
            vals = [r["test_metrics"]["rmse_all_imputed"] for r in tdict[mk]]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=0))
        offset = (idx - (n_r - 1) / 2.0) * w
        ax.bar(
            x2 + offset, means, width=w * 0.94, yerr=stds, capsize=2.2,
            color=col, alpha=0.94, label=lbl, edgecolor="#111111", linewidth=0.45,
            error_kw={"elinewidth": 0.85, "ecolor": "#111111"},
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([t[0] for t in reg_tasks], fontsize=9.6)
    ax.set_ylabel("Test RMSE ($\\downarrow$ better, 3 seeds)")
    ax.set_ylim(0.45, 2.28)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.grid(True, axis="y", ls="--", alpha=0.28)
    ax.legend(loc="upper right", ncol=2, fontsize=8.1, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", columnspacing=0.55, handlelength=1.15, handletextpad=0.35, labelspacing=0.24, borderpad=0.32)
    ax.set_title("(b) Qwen3-8B + 3D regression", pad=7)

    # ------------------------------------------------------------------
    # Panel (c): 3-Seed General-NLP Retention vs. BACE AUROC (2 Families)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.axvline(0.0, color="#111111", ls="--", lw=0.9, alpha=0.55)

    def plot_family(ds, marker_map, label_specs, edge_col):
        base_arc = 100.0 * ds["general_nlp_base"]["arc_challenge_acc"]
        base_mmlu = 100.0 * ds["general_nlp_base"]["mmlu_stratified_acc"]
        for mk, lbl, col, xytext, ha, bold in label_specs:
            runs = ds["llm_methods"]["bace"][mk]
            aurocs = [100.0 * r["test_metrics"]["auroc"] for r in runs]
            nlps = [r["general_nlp_inactive_graft"] for r in runs if r.get("general_nlp_inactive_graft")]
            avg_ds = [
                0.5 * ((100.0 * n["arc_challenge_acc"] - base_arc) + (100.0 * n["mmlu_stratified_acc"] - base_mmlu))
                for n in nlps
            ]
            mx, sx = float(np.mean(avg_ds)), float(np.std(avg_ds, ddof=0))
            my, sy = float(np.mean(aurocs)), float(np.std(aurocs, ddof=0))
            mshape = marker_map[mk]
            ms = 118 if mk == "molgraft_lora" else 68
            ax.errorbar(
                [mx], [my], xerr=[sx] if sx > 0 else None, yerr=[sy],
                fmt="none", ecolor=col, elinewidth=0.95, capsize=2.2, alpha=0.60, zorder=3
            )
            ax.scatter(
                [mx], [my], color=col, marker=mshape, s=ms, zorder=5,
                edgecolor=edge_col, linewidth=1.0
            )
            ax.annotate(
                lbl, xy=(mx, my), xytext=xytext, textcoords="data", ha=ha, va="center",
                fontsize=9.2, fontweight="bold" if bold else "normal",
                color=col if bold else "#111111",
                bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.88},
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.70, "shrinkA": 2, "shrinkB": 4},
                zorder=6,
            )

    q_markers = {
        "layer0_frozen": "D", "molgraft_frozen": "o", "layer0_lora": "s",
        "molgraft_lora": "*", "smiles_lora": "^",
    }
    q_specs = [
        ("layer0_frozen", "Q: L0-Frozen", C_YELLOW, (0.42, 72.2), "left", False),
        ("molgraft_frozen", "Q: MG-Frozen (0.0 pp)", C_SKY, (0.42, 84.2), "left", True),
        ("layer0_lora", "Q: L0+LoRA", C_ORANGE, (-1.85, 65.2), "center", False),
        ("molgraft_lora", "Q: MG-LoRA (0.0 MMLU)", C_BLUE, (0.42, 91.5), "left", True),
        ("smiles_lora", "Q: SMILES-LoRA\n(-2.3 MMLU)", C_GRAY, (-6.65, 90.0), "left", False),
    ]
    plot_family(q3d, q_markers, q_specs, "white")

    l_markers = {
        "molgraft_frozen": "o", "layer0_lora": "s",
        "molgraft_lora": "*", "smiles_lora": "^",
    }
    l_specs = [
        ("molgraft_frozen", "L: MG-Frozen", C_SKY, (0.42, 77.6), "left", False),
        ("layer0_lora", "L: L0+LoRA\n(-6.8 MMLU)", C_ORANGE, (-6.65, 66.2), "left", False),
        ("molgraft_lora", "L: MG-LoRA", C_BLUE, (-6.65, 81.2), "left", True),
        ("smiles_lora", "L: SMILES-LoRA", C_GRAY, (-1.85, 94.8), "center", False),
    ]
    plot_family(l3d, l_markers, l_specs, "#111111")

    h_q = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="white", markersize=6.8, label="Q: Qwen3-8B + 3D")
    h_l = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#111111", markeredgewidth=1.0, markersize=6.8, label="L: Llama-3.1-8B + 3D")
    ax.legend(handles=[h_q, h_l], loc="lower right", fontsize=8.3, frameon=True, framealpha=0.95, edgecolor="#CCCCCC", handletextpad=0.35, labelspacing=0.22, borderpad=0.30)

    ax.set_xlabel("Mean NLP retention $\\Delta$ (ARC + MMLU, pp)")
    ax.set_ylabel("BACE test AUROC (%, 3 seeds)")
    ax.set_xlim(-6.85, 4.35)
    ax.set_ylim(62.2, 97.6)
    ax.set_xticks([-6, -4, -2, 0])
    ax.set_yticks([65, 75, 85, 95])
    ax.grid(True, ls="--", alpha=0.28)
    ax.set_title("(c) NLP retention vs. BACE gain (2 families)", pad=7)

    out_pdf = FIG_DIR / "fig3_downstream_pareto.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig4()
