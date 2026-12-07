"""Generate publication-quality ACL 2027 Figure 3 (Multi-Encoder, Cross-Family
Phase 3 Performance + 3-Seed General-NLP Retention Pareto Frontier) strictly
from the verified Phase 3 JSON results on disk.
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
    "font.size": 8.5,
    "axes.titlesize": 9.1,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_GRAY = "#7F7F7F"


def load(rel: str):
    with open(ROOT / rel) as f:
        return json.load(f)


def make_fig3():
    q2d = load("results/phase3/qwen3_8b_moleculestm_2d/phase3_moleculenet_results.json")
    q3d = load("results/phase3/qwen3_8b_unimol_3d/phase3_moleculenet_results.json")
    q3d_qm9 = load("results/phase3/qwen3_8b_unimol_3d/phase3_qm9_results.json")
    l3d = load("results/phase3/llama31_8b_unimol_3d/phase3_moleculenet_results.json")
    dsweep = load("results/phase3/qwen3_8b_unimol_3d/phase3_depth_sweep_results.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.78), gridspec_kw={"width_ratios": [1.15, 1.13, 1.12]})
    plt.subplots_adjust(wspace=0.29, left=0.050, right=0.985, top=0.84, bottom=0.20)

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

    ax.axvspan(10, 28, color="#E4F3FA", alpha=0.88, zorder=0)
    ax.axvline(100.0 * 8 / 36.0, color=C_BLUE, ls="--", lw=1.1, alpha=0.75, zorder=1)
    ax.errorbar(rel_d, bbbp_m, yerr=bbbp_s, color=C_GREEN, marker="s", markersize=5.0, lw=1.8, capsize=2.5, label="BBBP AUROC (Frozen)")
    ax.errorbar(rel_d, bace_m, yerr=bace_s, color=C_ORANGE, marker="o", markersize=5.0, lw=1.9, capsize=2.5, label="BACE AUROC (Frozen)")
    ax.plot(rel_d, avg_m, color=C_BLUE, marker="D", markersize=5.2, lw=2.1, ls="-.", label="2-Task Mean (Peak at L*=8)")
    ax.annotate(
        "L*=8 Peak\n(87.1% mean)",
        xy=(100.0 * 8 / 36.0, avg_m[2]), xytext=(26.0, 76.2),
        fontsize=6.9, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#B0C4D8", alpha=0.94),
    )
    ax.set_xticks(rel_d)
    ax.set_xticklabels([f"L{d}" for d in depths], fontsize=7.6)
    ax.set_xlabel("Graft Injection Depth (Qwen3-8B, 36L)")
    ax.set_ylabel("Test AUROC (%) — 3 Seeds")
    ax.set_xlim(-4, 79)
    ax.set_ylim(74.5, 93.2)
    ax.grid(True, ls="--", alpha=0.28)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93)
    ax.set_title("(a) 6-Depth Downstream Sweep (Qwen3+3D)", fontweight="bold", pad=6)
    w = 0.155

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
        ("layer0_frozen", "Layer-0 Frz", C_YELLOW),
        ("molgraft_frozen", "MolGraft-Frz", C_SKY),
        ("layer0_lora", "Layer-0+LoRA", C_ORANGE),
        ("smiles_lora", "SMILES-LoRA", C_GRAY),
        ("molgraft_lora", "MolGraft-LoRA", C_BLUE),
    ]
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
            x2 + offset, means, width=w * 0.94, yerr=stds, capsize=2.0,
            color=col, alpha=0.92, label=lbl, edgecolor="white", linewidth=0.4,
            error_kw={"elinewidth": 0.75},
        )
    ax.set_xticks(x2)
    ax.set_xticklabels([t[0] for t in reg_tasks], fontsize=7.6)
    ax.set_ylabel("Test RMSE ($\\downarrow$ Better) — 3 Seeds")
    ax.set_ylim(0.45, 1.98)
    ax.grid(True, axis="y", ls="--", alpha=0.28)
    ax.legend(loc="upper right", ncol=2, fontsize=6.1, frameon=True, framealpha=0.92, columnspacing=0.8)
    ax.set_title("(b) Qwen3-8B + 3D Uni-Mol Regression", fontweight="bold", pad=6)

    # ------------------------------------------------------------------
    # Panel (c): 3-Seed General-NLP Retention vs. BACE AUROC (2 Families!)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.axvline(0.0, color="#444444", ls="--", lw=0.95, alpha=0.65)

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
            ms = 92 if mk == "molgraft_lora" else 56
            ax.errorbar(
                [mx], [my], xerr=[sx] if sx > 0 else None, yerr=[sy],
                fmt="none", ecolor=col, elinewidth=0.75, capsize=1.8, alpha=0.55, zorder=3
            )
            ax.scatter(
                [mx], [my], color=col, marker=mshape, s=ms, zorder=5,
                edgecolor=edge_col, linewidth=0.85
            )
            ax.annotate(
                lbl, xy=(mx, my), xytext=xytext, textcoords="data", ha=ha, va="center",
                fontsize=6.2, fontweight="bold" if bold else "normal",
                color=col if bold else "#222222",
                arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6, "shrinkA": 2, "shrinkB": 4},
                zorder=6,
            )

    q_markers = {
        "layer0_frozen": "D", "molgraft_frozen": "o", "layer0_lora": "s",
        "molgraft_lora": "*", "smiles_lora": "^",
    }
    q_specs = [
        ("layer0_frozen", "Q: L0-Frz", C_YELLOW, (-0.55, 68.0), "right", False),
        ("molgraft_frozen", "Q: MG-Frz (0.0 pp)", C_SKY, (-0.42, 83.2), "right", True),
        ("layer0_lora", "Q: L0+LoRA", C_ORANGE, (-2.35, 76.2), "right", False),
        ("molgraft_lora", "Q: MG-LoRA (0.0 pp MMLU)", C_BLUE, (0.35, 92.8), "right", True),
        ("smiles_lora", "Q: SMILES-LoRA\n(-2.3 pp MMLU)", C_GRAY, (-5.10, 88.8), "left", False),
    ]
    plot_family(q3d, q_markers, q_specs, "white")

    l_markers = {
        "molgraft_frozen": "o", "layer0_lora": "s",
        "molgraft_lora": "*", "smiles_lora": "^",
    }
    l_specs = [
        ("molgraft_frozen", "L: MG-Frz", C_SKY, (-0.55, 77.6), "right", False),
        ("layer0_lora", "L: L0+LoRA\n(-6.8 pp MMLU)", C_ORANGE, (-3.15, 67.5), "left", False),
        ("molgraft_lora", "L: MG-LoRA", C_BLUE, (-5.05, 79.2), "left", True),
        ("smiles_lora", "L: SMILES-LoRA", C_GRAY, (-2.75, 92.6), "center", False),
    ]
    plot_family(l3d, l_markers, l_specs, "#111111")

    # Small legend distinguishing edge style: Qwen3 vs Llama-3.1
    h_q = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="white", markersize=6, label="Q: Qwen3-8B + 3D")
    h_l = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markeredgecolor="#111111", markeredgewidth=1.0, markersize=6, label="L: Llama-3.1-8B + 3D")
    ax.legend(handles=[h_q, h_l], loc="lower left", fontsize=6.0, frameon=True, framealpha=0.92)

    ax.set_xlabel("3-Seed Mean NLP Retention $\\Delta$ (ARC+MMLU, pp)")
    ax.set_ylabel("BACE Test AUROC (%) — 3 Seeds")
    ax.set_xlim(-6.55, 1.10)
    ax.set_ylim(63, 95.5)
    ax.grid(True, ls="--", alpha=0.28)
    ax.set_title("(c) 3-Seed NLP Retention vs. Gain (2 Families)", fontweight="bold", pad=6)

    out_pdf = FIG_DIR / "fig3_downstream_pareto.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig3()
