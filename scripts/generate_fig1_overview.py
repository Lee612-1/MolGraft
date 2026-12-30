"""Generate publication-quality lossless vector Figure 1 (MolGraft Overview)
keeping the 3-panel structure with unified Times New Roman typography and
clean academic styling (crisp pure-black ink, thin borders, balanced padding).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": "#111111",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rbox(ax, x, y, w, h, fc, ec="#111111", lw=0.95, r=0.10, zorder=2, alpha=1.0, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#111111", lw=1.25, rad=0.0, ms=10, zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.35}",
        color=color, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_snowflake(ax, cx, cy, size=0.15, color="#1B76D2", zorder=8):
    ax.add_patch(Circle((cx, cy), size * 1.15, fc="white", ec="#111111", lw=0.75, zorder=zorder))
    for k in range(3):
        ang = np.deg2rad(k * 60 + 30)
        dx, dy = np.cos(ang) * size * 0.78, np.sin(ang) * size * 0.78
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=1.05, solid_capstyle="round", zorder=zorder + 1)


def draw_molecule(ax, cx, cy, scale=0.40, zorder=5):
    angles = np.deg2rad([30, 90, 150, 210, 270, 330])
    pts = [(cx + scale * np.cos(a), cy + scale * np.sin(a)) for a in angles]
    for i in range(6):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 6]
        ax.plot([x0, x1], [y0, y1], color="#111111", lw=1.6, zorder=zorder)
    ax.add_patch(Circle((cx, cy), scale * 0.50, fc="none", ec="#444444", lw=0.9, ls="--", zorder=zorder))
    p0 = pts[0]
    c_carb = (p0[0] + scale * 0.85, p0[1] + scale * 0.34)
    o_top = (c_carb[0] + scale * 0.04, c_carb[1] + scale * 0.78)
    o_right = (c_carb[0] + scale * 0.75, c_carb[1] - scale * 0.32)
    ax.plot([p0[0], c_carb[0]], [p0[1], c_carb[1]], color="#111111", lw=1.6, zorder=zorder)
    ax.plot([c_carb[0] - 0.035, o_top[0] - 0.035], [c_carb[1], o_top[1]], color="#111111", lw=1.2, zorder=zorder)
    ax.plot([c_carb[0] + 0.035, o_top[0] + 0.035], [c_carb[1], o_top[1]], color="#111111", lw=1.2, zorder=zorder)
    ax.plot([c_carb[0], o_right[0]], [c_carb[1], o_right[1]], color="#111111", lw=1.6, zorder=zorder)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.105, fc="#99D8CE", ec="#111111", lw=0.85, zorder=zorder + 1))
    ax.add_patch(Circle(c_carb, 0.11, fc="#9ECAE1", ec="#111111", lw=0.85, zorder=zorder + 1))
    for ox, oy in (o_top, o_right):
        ax.add_patch(Circle((ox, oy), 0.115, fc="#F4A582", ec="#111111", lw=0.85, zorder=zorder + 1))


def draw_shield_check(ax, cx, cy, size=0.31, zorder=6):
    s = size
    pts = [
        (cx, cy + s * 1.05),
        (cx + s * 0.88, cy + s * 0.65),
        (cx + s * 0.78, cy - s * 0.35),
        (cx, cy - s * 1.05),
        (cx - s * 0.78, cy - s * 0.35),
        (cx - s * 0.88, cy + s * 0.65),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="#2B8A6E", ec="#111111", lw=1.0, zorder=zorder))
    ax.plot(
        [cx - s * 0.35, cx - s * 0.06, cx + s * 0.42],
        [cy - s * 0.02, cy - s * 0.32, cy + s * 0.30],
        color="white", lw=2.2, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 1,
    )


def make_fig1():
    fig, ax = plt.subplots(figsize=(12.2, 4.52))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 5.25)
    ax.axis("off")

    # Refined academic palette (pure black text/borders/arrows + soft tinted fills)
    BG_PANEL = "#F8F9FB"
    BD_PANEL = "#3A424A"
    INK = "#111111"
    INK_SEC = "#333333"
    C_TEAL = "#1F8A70"
    C_TEAL_BG = "#D4F0E8"
    C_BLUE = "#1B76D2"
    C_BLUE_BG = "#DCEBF9"
    C_CORAL = "#C8522E"
    C_CORAL_BG = "#F8D5C7"
    C_AMBER = "#B8770D"
    C_AMBER_BG = "#FDE8B2"
    C_LAYER = "#E2E8F0"

    # ==================================================================
    # Three Outer Panels (exact 3-panel structure preserved)
    # ==================================================================
    rbox(ax, 0.12, 0.16, 4.18, 4.92, BG_PANEL, BD_PANEL, lw=1.0, r=0.16, zorder=1)
    rbox(ax, 4.52, 0.16, 6.24, 4.92, BG_PANEL, BD_PANEL, lw=1.0, r=0.16, zorder=1)
    rbox(ax, 10.98, 0.16, 3.30, 4.92, BG_PANEL, BD_PANEL, lw=1.0, r=0.16, zorder=1)

    # Crisp black panel-to-panel connectors filling the gap cleanly
    arrow(ax, 4.30, 2.60, 4.52, 2.60, color=INK, lw=1.5, ms=10)
    arrow(ax, 10.76, 2.60, 10.98, 2.60, color=INK, lw=1.5, ms=10)

    # Panel Titles (Times New Roman, clean hierarchy — comfortably inside panel borders)
    ax.text(2.21, 4.74, "1. Discovery: Early Injection Window", ha="center", va="center",
            fontsize=10.8, fontweight="bold", color=INK)
    ax.text(7.64, 4.74, "2. MolGraft: Frozen Replacement & Cross-Family Bridge", ha="center", va="center",
            fontsize=10.8, fontweight="bold", color=INK)
    ax.text(12.63, 4.70, "3. Non-Destructive\nDownstream Graft", ha="center", va="center",
            fontsize=10.8, fontweight="bold", color=INK, linespacing=1.08)

    # ==================================================================
    # PANEL 1: Early Injection Window & Geometry-Causality Dissociation
    # ==================================================================
    sx, sw = 0.96, 1.48
    # Layer 0 (mismatch)
    rbox(ax, sx, 0.68, sw, 0.38, C_CORAL_BG, INK, lw=0.95, r=0.06)
    ax.text(sx + sw / 2, 0.87, "Layer 0", ha="center", va="center", fontsize=10.5, color=INK)
    ax.add_patch(Circle((sx + sw - 0.03, 0.71), 0.125, fc=C_CORAL, ec=INK, lw=0.75, zorder=6))
    ax.text(sx + sw - 0.03, 0.705, "×", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white", zorder=7)
    ax.text(sx + sw / 2, 0.42, "Layer-0 mismatch", ha="center", va="center", fontsize=9.8, color=C_CORAL)

    # Layer 1
    rbox(ax, sx, 1.15, sw, 0.34, C_LAYER, INK, lw=0.85, r=0.06)
    ax.text(sx + sw / 2, 1.32, "Layer 1", ha="center", va="center", fontsize=10.2, color=INK)

    # Injection Window L* (highlighted)
    rbox(ax, sx - 0.05, 1.56, sw + 0.10, 0.66, C_TEAL_BG, C_TEAL, lw=0.0, r=0.11, alpha=0.50, zorder=2)
    rbox(ax, sx, 1.60, sw, 0.58, C_TEAL_BG, INK, lw=1.35, r=0.08, zorder=3)
    ax.text(sx + sw / 2, 1.89, "Injection\nWindow $L^*$", ha="center", va="center",
            fontsize=10.6, fontweight="bold", color=INK, linespacing=1.06, zorder=4)
    ax.text(0.54, 1.89, "Peaks\n0–23%", ha="center", va="center", fontsize=9.6, color=C_TEAL, linespacing=1.06)

    # Mid layers
    rbox(ax, sx, 2.28, sw, 0.34, C_LAYER, INK, lw=0.85, r=0.06)
    ax.text(sx + sw / 2, 2.45, "Mid layers", ha="center", va="center", fontsize=10.2, color=INK)

    # Late drop zone (0% by 50-68%)
    rbox(ax, sx, 2.71, sw, 0.96, "white", INK, lw=0.85, r=0.06, ls="--")
    ax.text(sx + sw / 2, 3.19, "Mid-late drop:\n0% pair-flip", ha="center", va="center",
            fontsize=9.8, color=INK_SEC, linespacing=1.12)
    ax.text(0.54, 3.24, "0% by\n50–68%", ha="center", va="center", fontsize=9.5, color=INK_SEC, linespacing=1.06)

    # Top layer L
    rbox(ax, sx, 3.77, sw, 0.36, C_LAYER, INK, lw=0.85, r=0.06)
    ax.text(sx + sw / 2, 3.95, "Layer $L$", ha="center", va="center", fontsize=10.2, color=INK)

    # Mini conceptual inset chart (right half of Panel 1)
    cx0, cy0, cw, ch = 2.76, 2.42, 1.32, 1.44
    ax.plot([cx0, cx0], [cy0, cy0 + ch], color=INK, lw=1.1, zorder=4)
    ax.plot([cx0, cx0 + cw], [cy0, cy0], color=INK, lw=1.1, zorder=4)
    xs = np.linspace(0, 1, 60)
    y_cka = 0.85 - 0.05 * xs
    ax.plot(cx0 + xs * cw, cy0 + y_cka * ch, color=C_AMBER, lw=1.9, ls="--", zorder=5)
    y_flip = 0.78 * np.exp(-((xs - 0.23) / 0.24) ** 2) * (xs < 0.62)
    y_flip = np.where(xs >= 0.56, 0.015, y_flip)
    ax.plot(cx0 + xs * cw, cy0 + y_flip * ch, color=C_TEAL, lw=2.2, zorder=6)
    ax.fill_between(cx0 + xs * cw, cy0, cy0 + y_flip * ch, color=C_TEAL, alpha=0.14, zorder=4)
    ax.text(cx0 + cw * 0.50, cy0 + ch + 0.16, "Pair-flip acc.", ha="center", va="center", fontsize=10.0, color=C_TEAL)
    ax.text(cx0 + cw * 0.80, cy0 + ch * 0.69, "CKA", ha="center", va="center", fontsize=9.8, color=C_AMBER)
    ax.text(cx0 - 0.07, cy0 + 0.02, "0", ha="right", va="center", fontsize=9.4, color=INK)
    ax.text(cx0 + 0.04, cy0 - 0.18, "L0", ha="center", va="center", fontsize=9.4, color=INK)
    ax.text(cx0 + cw * 0.27, cy0 - 0.18, "$L^*$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_TEAL)
    ax.text(cx0 + cw * 0.96, cy0 - 0.18, "$L$", ha="center", va="center", fontsize=9.6, color=INK)

    # Bottom mini callout box in Panel 1 right side: Granularity
    rbox(ax, 2.62, 0.68, 1.54, 1.28, "white", INK, lw=0.85, r=0.08)
    ax.text(3.39, 1.76, "Granularity", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK)
    ax.barh([1.34], [1.02], left=2.74, height=0.17, color=C_TEAL, edgecolor=INK, lw=0.5, zorder=5)
    ax.text(2.74, 1.53, "Per-atom (46%)", ha="left", va="center", fontsize=9.1, color=INK)
    ax.barh([0.88], [0.09], left=2.74, height=0.17, color=C_CORAL, edgecolor=INK, lw=0.5, zorder=5)
    ax.text(2.74, 1.07, "Pooled ($\\leq\\!2.7\\%$)", ha="left", va="center", fontsize=9.1, color=C_CORAL)

    # ==================================================================
    # PANEL 2: MolGraft Frozen Replacement & Cross-Family Bridge
    # ==================================================================
    draw_molecule(ax, 5.25, 3.74, scale=0.37)
    arrow(ax, 5.36, 3.22, 5.36, 2.91, color=INK, lw=1.3, ms=9)

    rbox(ax, 4.66, 2.26, 1.40, 0.64, C_BLUE_BG, INK, lw=0.95, r=0.08)
    ax.text(5.36, 2.58, "Frozen 2D/3D\nEncoder", ha="center", va="center", fontsize=10.0, color=INK, linespacing=1.08)
    draw_snowflake(ax, 6.04, 2.86, size=0.125)

    arrow(ax, 5.36, 2.25, 5.36, 1.98, color=INK, lw=1.25, ms=8.5)
    chip_cols = [C_TEAL, C_CORAL, C_BLUE, "#E0A82E"]
    for i, cc in enumerate(chip_cols):
        rbox(ax, 4.80 + i * 0.29, 1.78, 0.23, 0.16, cc, INK, lw=0.65, r=0.03, zorder=5)
    ax.text(5.36, 1.56, "Per-atom vectors", ha="center", va="center", fontsize=9.5, color=INK)

    arrow(ax, 5.36, 1.43, 5.36, 1.20, color=INK, lw=1.25, ms=8.5)
    rbox(ax, 4.66, 0.62, 1.40, 0.56, C_AMBER_BG, INK, lw=0.95, r=0.08)
    ax.text(5.36, 0.90, "Atom\nProjector $P_A$", ha="center", va="center", fontsize=10.0, color=INK, linespacing=1.06)

    # Middle column of Panel 2: Frozen Source LLM (Qwen3-8B)
    qx, qw = 6.56, 1.58
    rbox(ax, qx - 0.10, 1.18, qw + 0.20, 2.54, "#EDF1F6", INK, lw=0.85, r=0.10, zorder=2)
    ax.text(qx + qw / 2, 4.04, "Frozen Source LLM\n(Qwen3-8B)", ha="center", va="center",
            fontsize=10.2, color=INK, linespacing=1.08)
    draw_snowflake(ax, qx + qw + 0.08, 3.66, size=0.135)

    rbox(ax, qx, 3.26, qw, 0.36, C_LAYER, INK, lw=0.85, r=0.06, zorder=3)
    ax.text(qx + qw / 2, 3.44, "Upper layers", ha="center", va="center", fontsize=9.8, color=INK, zorder=4)
    rbox(ax, qx, 2.79, qw, 0.37, "white", INK, lw=0.75, r=0.06, zorder=3)
    ax.text(qx + qw / 2, 2.97, "···", ha="center", va="center", fontsize=12, color=INK_SEC, zorder=4)

    rbox(ax, qx, 2.06, qw, 0.62, C_TEAL_BG, INK, lw=1.35, r=0.08, zorder=3)
    ax.text(qx + qw / 2, 2.37, "Window $L^*$", ha="center", va="center", fontsize=10.8, fontweight="bold", color=INK, zorder=4)

    rbox(ax, qx, 1.28, qw, 0.68, "white", INK, lw=0.75, r=0.06, zorder=3)
    ax.text(qx + qw / 2, 1.62, "Early layers\n(0 to $L^*\\!-\\!1$)", ha="center", va="center", fontsize=9.5, color=INK_SEC, linespacing=1.08, zorder=4)

    # Neutral placeholders below Source LLM
    for i in range(4):
        rbox(ax, qx + 0.14 + i * 0.35, 0.80, 0.24, 0.22, "#C8D2DE", INK, lw=0.75, r=0.03, zorder=4)
    ax.text(qx + qw / 2, 0.48, "Neutral placeholders\n(no SMILES)", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.06)

    # Arrow from Atom Projector P_A into Source L*
    ax.plot([6.06, 6.28, 6.28], [0.90, 0.90, 2.37], color=INK, lw=1.45, zorder=5)
    arrow(ax, 6.26, 2.37, qx - 0.01, 2.37, color=INK, lw=1.45, ms=10, zorder=6)

    # Right column of Panel 2: Closed-Form Bridge T_{A->B} -> Frozen Target LLMs
    tx, tw = 8.94, 1.60
    arrow(ax, qx + qw + 0.02, 2.44, tx + tw * 0.45, 2.78, color=C_CORAL, lw=2.3, rad=-0.46, ms=12, zorder=6)
    ax.text(9.62, 3.80, "Closed-Form Bridge\n$T_{A\\to B}$ (no target backprop)", ha="center", va="center",
            fontsize=9.1, fontweight="bold", color=C_CORAL, linespacing=1.10)
    ax.text(9.62, 3.28, "50–1,000 anchors, 0.6–2.2s", ha="center", va="center", fontsize=8.8, color=INK_SEC)

    rbox(ax, tx - 0.08, 0.76, tw + 0.16, 2.04, "#EDF1F6", INK, lw=0.85, r=0.10, zorder=2)
    rbox(ax, tx, 2.12, tw, 0.58, C_BLUE_BG, INK, lw=1.35, r=0.08, zorder=3)
    ax.text(tx + tw / 2, 2.41, "Target $L^*$", ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK, zorder=4)

    for idx, tname in enumerate(["Gemma-3-12B", "Llama-3.1-8B", "Qwen2.5-7B"]):
        yy = 1.62 - idx * 0.40
        rbox(ax, tx, yy, tw, 0.34, "white", INK, lw=0.8, r=0.06, zorder=3)
        ax.text(tx + tw / 2 - 0.09, yy + 0.17, tname, ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
        draw_snowflake(ax, tx + tw - 0.01, yy + 0.17, size=0.105)

    ax.text(tx + tw / 2, 0.48, "Frozen Target LLMs\n(3 families)", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.06)

    # ==================================================================
    # PANEL 3: Non-Destructive Downstream Graft
    # ==================================================================
    gx, gy, gw, gh = 11.10, 2.08, 1.18, 0.96
    rbox(ax, gx, gy, gw, gh, "white", INK, lw=1.15, r=0.09, zorder=3)
    ax.text(gx + gw / 2, gy + gh - 0.22, "Zero-Gate", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK, zorder=4)
    ax.text(gx + gw / 2, gy + 0.36, "Cross-Attn\nat $L^*$", ha="center", va="center", fontsize=9.8, color=C_BLUE, linespacing=1.06, zorder=4)
    ax.text(gx + gw / 2, gy - 0.34, "$\\gamma = 0$ init\n(exact base)", ha="center", va="center", fontsize=9.2, color=INK_SEC, linespacing=1.08)

    # Top branch: Molecular tasks (+Gain)
    ax.plot([gx + gw / 2, gx + gw / 2], [gy + gh, 3.58], color=INK, lw=1.4, zorder=4)
    arrow(ax, gx + gw / 2, 3.58, 12.28, 3.58, color=INK, lw=1.4, ms=9.5, zorder=5)
    ax.text(13.22, 4.06, "Molecular Tasks", ha="center", va="center", fontsize=10.1, fontweight="bold", color=INK)
    rbox(ax, 12.30, 3.26, 1.86, 0.64, C_TEAL_BG, INK, lw=0.95, r=0.08, zorder=3)
    ax.text(13.23, 3.58, "MoleculeNet / QM9\nChEBI-20", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.10, zorder=4)

    arrow(ax, 12.66, 2.72, 12.66, 3.18, color=C_TEAL, lw=2.6, ms=11, zorder=5)
    ax.text(13.48, 2.96, "+Gain\nvs. Layer 0", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL, linespacing=1.06)

    # Bottom branch: General NLP (gate bypassed -> 0.0% Drift)
    ax.plot([gx + gw, 12.64, 12.64], [2.42, 2.42, 1.90], color=INK, lw=1.4, zorder=4)
    arrow(ax, 12.64, 2.15, 12.64, 1.86, color=INK, lw=1.4, ms=9.5, zorder=5)
    rbox(ax, 12.30, 1.20, 1.86, 0.66, C_BLUE_BG, INK, lw=0.95, r=0.08, zorder=3)
    ax.text(13.23, 1.65, "General NLP", ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK, zorder=4)
    ax.text(13.23, 1.38, "ARC / MMLU (bypassed)", ha="center", va="center", fontsize=7.9, color=INK_SEC, zorder=4)

    draw_shield_check(ax, 12.66, 0.68, size=0.29, zorder=5)
    ax.text(13.54, 0.68, "0.0 pp drift\n(frozen)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#1D6F56", linespacing=1.06)

    out_pdf = FIG_DIR / "fig1_overview.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig1()
