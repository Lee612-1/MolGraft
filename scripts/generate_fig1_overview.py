"""Generate publication-quality lossless vector Figure 1 (MolGraft Overview)
tracing the editorial 3-panel layout of our visual concept into crisp vector PDF.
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
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.14, zorder=2, alpha=1.0, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#5A6B7C", lw=1.6, rad=0.0, ms=11, zorder=5):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.36}",
        color=color, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_snowflake(ax, cx, cy, size=0.16, color="#5BA4CF", zorder=8):
    # Clean crisp 6-spoke vector snowflake badge
    ax.add_patch(Circle((cx, cy), size * 1.15, fc="white", ec=color, lw=0.9, zorder=zorder))
    for k in range(3):
        ang = np.deg2rad(k * 60 + 30)
        dx, dy = np.cos(ang) * size * 0.78, np.sin(ang) * size * 0.78
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=1.1, solid_capstyle="round", zorder=zorder + 1)


def draw_molecule(ax, cx, cy, scale=0.45, zorder=5):
    # Benzene ring + carboxyl substituent (-COOH) cleanly drawn in vector
    angles = np.deg2rad([30, 90, 150, 210, 270, 330])
    pts = [(cx + scale * np.cos(a), cy + scale * np.sin(a)) for a in angles]
    # Ring bonds
    for i in range(6):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 6]
        ax.plot([x0, x1], [y0, y1], color="#4A5568", lw=2.0, zorder=zorder)
    # Inner aromatic circle (dashed)
    ax.add_patch(Circle((cx, cy), scale * 0.52, fc="none", ec="#718096", lw=1.0, ls="--", zorder=zorder))
    # Substituent -C(=O)OH off top-right vertex pts[0]
    p0 = pts[0]
    c_carb = (p0[0] + scale * 0.85, p0[1] + scale * 0.35)
    o_top = (c_carb[0] + scale * 0.05, c_carb[1] + scale * 0.78)
    o_right = (c_carb[0] + scale * 0.75, c_carb[1] - scale * 0.32)
    ax.plot([p0[0], c_carb[0]], [p0[1], c_carb[1]], color="#4A5568", lw=2.0, zorder=zorder)
    ax.plot([c_carb[0] - 0.04, o_top[0] - 0.04], [c_carb[1], o_top[1]], color="#4A5568", lw=1.4, zorder=zorder)
    ax.plot([c_carb[0] + 0.04, o_top[0] + 0.04], [c_carb[1], o_top[1]], color="#4A5568", lw=1.4, zorder=zorder)
    ax.plot([c_carb[0], o_right[0]], [c_carb[1], o_right[1]], color="#4A5568", lw=2.0, zorder=zorder)
    # Atoms (pastel spheres with crisp borders)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.105, fc="#80CBC4", ec="#2C5E5A", lw=1.0, zorder=zorder + 1))
    ax.add_patch(Circle(c_carb, 0.11, fc="#90CAF9", ec="#2B5B84", lw=1.0, zorder=zorder + 1))
    for ox, oy in (o_top, o_right):
        ax.add_patch(Circle((ox, oy), 0.115, fc="#EF9A9A", ec="#9B2C2C", lw=1.0, zorder=zorder + 1))


def draw_shield_check(ax, cx, cy, size=0.38, zorder=6):
    # Clean emerald vector shield with white checkmark
    s = size
    pts = [
        (cx, cy + s * 1.05),
        (cx + s * 0.88, cy + s * 0.65),
        (cx + s * 0.78, cy - s * 0.35),
        (cx, cy - s * 1.05),
        (cx - s * 0.78, cy - s * 0.35),
        (cx - s * 0.88, cy + s * 0.65),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="#2E9F7C", ec="#1D6F56", lw=1.4, zorder=zorder))
    ax.plot(
        [cx - s * 0.35, cx - s * 0.06, cx + s * 0.42],
        [cy - s * 0.02, cy - s * 0.32, cy + s * 0.30],
        color="white", lw=2.4, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 1,
    )


def make_fig1():
    fig, ax = plt.subplots(figsize=(14.4, 5.2))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Palette
    BG_PANEL = "#F5F7FA"
    BD_PANEL = "#C5D0DC"
    C_DARK = "#1A2530"
    C_MUTED = "#5A6776"
    C_TEAL = "#269B8A"
    C_TEAL_BG = "#CBEFE8"
    C_BLUE = "#2B6CB0"
    C_BLUE_BG = "#D6E8F8"
    C_CORAL = "#C8522E"
    C_CORAL_BG = "#F6C9B7"
    C_AMBER = "#C68B1C"
    C_AMBER_BG = "#FCE29A"
    C_LAYER = "#CFD9E4"

    # ==================================================================
    # Three Outer Panels
    # ==================================================================
    rbox(ax, 0.15, 0.18, 4.10, 4.84, BG_PANEL, BD_PANEL, lw=1.4, r=0.22, zorder=1)
    rbox(ax, 4.50, 0.18, 6.25, 4.84, BG_PANEL, BD_PANEL, lw=1.4, r=0.22, zorder=1)
    rbox(ax, 11.00, 0.18, 3.25, 4.84, BG_PANEL, BD_PANEL, lw=1.4, r=0.22, zorder=1)

    # Connectors between main panels
    arrow(ax, 4.25, 2.55, 4.50, 2.55, color="#9AA8B8", lw=2.0, ms=12)
    arrow(ax, 10.75, 2.55, 11.00, 2.55, color="#9AA8B8", lw=2.0, ms=12)

    # Panel Titles
    ax.text(2.20, 4.66, "1. Discovery: Early Injection Window", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=C_DARK)
    ax.text(7.62, 4.66, "2. MolGraft: Frozen Replacement & Cross-Family Bridge", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=C_DARK)
    ax.text(12.62, 4.66, "3. Non-Destructive\nDownstream Graft", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=C_DARK, linespacing=1.15)

    # ==================================================================
    # PANEL 1: Early Reading Window & Geometry-Causality Dissociation
    # ==================================================================
    sx, sw = 0.92, 1.50
    # Layer 0 (mismatch)
    rbox(ax, sx, 0.65, sw, 0.36, C_CORAL_BG, C_CORAL, lw=1.3, r=0.08)
    ax.text(sx + sw / 2, 0.83, "Layer 0", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#6E2412")
    # Small red X badge
    ax.add_patch(Circle((sx + sw - 0.04, 0.68), 0.125, fc="#D6453A", ec="white", lw=1.0, zorder=6))
    ax.text(sx + sw - 0.04, 0.675, "×", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=7)
    ax.text(sx + sw / 2, 0.41, "Layer-0 mismatch", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_CORAL)

    # Layer 1
    rbox(ax, sx, 1.09, sw, 0.32, C_LAYER, "#7D8FA3", lw=1.0, r=0.07)
    ax.text(sx + sw / 2, 1.25, "Layer 1", ha="center", va="center", fontsize=8.4, color=C_DARK)

    # Reading Window L* (glowing highlight)
    rbox(ax, sx - 0.06, 1.49, sw + 0.12, 0.64, "#A7EFE4", "#36B8A6", lw=0.0, r=0.14, alpha=0.45, zorder=2)
    rbox(ax, sx, 1.53, sw, 0.56, C_TEAL_BG, C_TEAL, lw=1.8, r=0.10, zorder=3)
    ax.text(sx + sw / 2, 1.81, "Injection\nWindow $L^*$", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="#0F4D44", linespacing=1.1, zorder=4)
    ax.text(0.54, 1.81, "Peaks\n0–23%", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL, linespacing=1.05)

    # Upper early layer
    rbox(ax, sx, 2.21, sw, 0.32, C_LAYER, "#7D8FA3", lw=1.0, r=0.07)
    ax.text(sx + sw / 2, 2.37, "Mid Layers", ha="center", va="center", fontsize=8.2, color=C_DARK)

    # Late collapse zone (0% by 50-68%)
    rbox(ax, sx, 2.63, sw, 0.98, "#E7ECF2", "#B2BECB", lw=1.0, r=0.08, ls="--")
    ax.text(sx + sw / 2, 3.12, "Mid-late drop:\n0% pair-flip", ha="center", va="center",
            fontsize=8.2, color=C_MUTED, linespacing=1.2)
    ax.text(0.54, 3.30, "0% by\n50–68%", ha="center", va="center", fontsize=7.8, color=C_MUTED, linespacing=1.05)

    # Top layer L
    rbox(ax, sx, 3.71, sw, 0.34, C_LAYER, "#7D8FA3", lw=1.0, r=0.07)
    ax.text(sx + sw / 2, 3.88, "Layer $L$", ha="center", va="center", fontsize=8.4, color=C_DARK)

    # Mini conceptual inset chart (right half of Panel 1)
    cx0, cy0, cw, ch = 2.75, 2.35, 1.28, 1.48
    # Axes
    ax.plot([cx0, cx0], [cy0, cy0 + ch], color=C_DARK, lw=1.2, zorder=4)
    ax.plot([cx0, cx0 + cw], [cy0, cy0], color=C_DARK, lw=1.2, zorder=4)
    # CKA dashed line (stays high!)
    xs = np.linspace(0, 1, 60)
    y_cka = 0.86 - 0.05 * xs
    ax.plot(cx0 + xs * cw, cy0 + y_cka * ch, color="#D48C17", lw=2.0, ls="--", zorder=5)
    # Pair-flip schematic curve (moderate at L0, peaks at L*~0.24, drops to 0 by 0.62)
    y_flip = 0.78 * np.exp(-((xs - 0.23) / 0.24) ** 2) * (xs < 0.62)
    y_flip = np.where(xs >= 0.56, 0.015, y_flip)
    ax.plot(cx0 + xs * cw, cy0 + y_flip * ch, color=C_TEAL, lw=2.3, zorder=6)
    ax.fill_between(cx0 + xs * cw, cy0, cy0 + y_flip * ch, color=C_TEAL, alpha=0.14, zorder=4)
    # Labels on inset
    ax.text(cx0 + cw * 0.52, cy0 + ch + 0.14, "Pair-Flip Acc.", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax.text(cx0 + cw * 0.78, cy0 + ch * 0.72, "CKA", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#B8770D")
    ax.text(cx0 - 0.08, cy0 + 0.02, "0", ha="right", va="center", fontsize=7.6, color=C_DARK)
    ax.text(cx0 + 0.04, cy0 - 0.16, "L0", ha="center", va="center", fontsize=7.6, color=C_DARK)
    ax.text(cx0 + cw * 0.27, cy0 - 0.16, "$L^*$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_TEAL)
    ax.text(cx0 + cw * 0.96, cy0 - 0.16, "$L$", ha="center", va="center", fontsize=7.6, color=C_DARK)

    # Bottom mini callout box in Panel 1 right side: Pooling Collapse
    rbox(ax, 2.66, 0.65, 1.42, 1.22, "white", "#CBD5E1", lw=1.0, r=0.10)
    ax.text(3.37, 1.65, "Granularity", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DARK)
    # Mini bars inside callout
    ax.barh([1.32], [0.95], left=2.78, height=0.17, color=C_TEAL, zorder=5)
    ax.text(2.78, 1.47, "Per-atom (46%)", ha="left", va="center", fontsize=7.0, color="#0F4D44", fontweight="bold")
    ax.barh([0.92], [0.08], left=2.78, height=0.17, color=C_CORAL, zorder=5)
    ax.text(2.78, 1.08, "Pooled slots ($\\leq$2.7%)", ha="left", va="center", fontsize=6.9, color=C_CORAL)

    # ==================================================================
    # PANEL 2: MolGraft Frozen Replacement & Cross-Family Bridge
    # ==================================================================
    # Left column of Panel 2: Molecule -> Frozen 2D/3D Encoder -> Per-Atom Vectors -> Atom Projector
    draw_molecule(ax, 5.26, 3.68, scale=0.38)
    arrow(ax, 5.36, 3.16, 5.36, 2.86, color="#5A6B7C", lw=1.6, ms=10)

    rbox(ax, 4.72, 2.22, 1.28, 0.62, C_BLUE_BG, C_BLUE, lw=1.3, r=0.10)
    ax.text(5.36, 2.53, "Frozen 2D/3D\nEncoder", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1A3A5C", linespacing=1.12)
    draw_snowflake(ax, 5.98, 2.80, size=0.13)

    arrow(ax, 5.36, 2.20, 5.36, 1.94, color="#5A6B7C", lw=1.5, ms=9)
    # Per-atom colored vector chips
    chip_cols = ["#269B8A", "#D97757", "#3B82C4", "#E6AB02"]
    for i, cc in enumerate(chip_cols):
        rbox(ax, 4.82 + i * 0.28, 1.72, 0.22, 0.16, cc, "white", lw=0.7, r=0.04, zorder=5)
    ax.text(5.36, 1.54, "Per-atom vectors", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_DARK)

    arrow(ax, 5.36, 1.41, 5.36, 1.18, color="#5A6B7C", lw=1.5, ms=9)
    rbox(ax, 4.72, 0.62, 1.28, 0.54, C_AMBER_BG, C_AMBER, lw=1.3, r=0.10)
    ax.text(5.36, 0.89, "Atom\nProjector $P_A$", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#5C3D00", linespacing=1.12)

    # Middle column of Panel 2: Frozen Source LLM (Qwen3)
    qx, qw = 6.54, 1.56
    rbox(ax, qx - 0.10, 1.14, qw + 0.20, 2.54, "#E9EEF4", "#B6C4D4", lw=1.1, r=0.14, zorder=2)
    ax.text(qx + qw / 2, 3.96, "Frozen Source LLM\n(Qwen3-8B)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C_DARK, linespacing=1.12)
    draw_snowflake(ax, qx + qw + 0.06, 3.62, size=0.14)

    rbox(ax, qx, 3.22, qw, 0.34, C_LAYER, "#7D8FA3", lw=1.0, r=0.07, zorder=3)
    ax.text(qx + qw / 2, 3.39, "Upper Layers", ha="center", va="center", fontsize=8.1, color=C_DARK, zorder=4)
    rbox(ax, qx, 2.74, qw, 0.38, "#DCE4EE", "#9AAAB9", lw=0.9, r=0.07, zorder=3)
    ax.text(qx + qw / 2, 2.93, "···", ha="center", va="center", fontsize=11, color=C_MUTED, zorder=4)

    # Glowing L* inside Source LLM
    rbox(ax, qx, 2.02, qw, 0.60, C_TEAL_BG, C_TEAL, lw=1.8, r=0.10, zorder=3)
    ax.text(qx + qw / 2, 2.32, "Window $L^*$", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F4D44", zorder=4)

    rbox(ax, qx, 1.24, qw, 0.66, "#DCE4EE", "#9AAAB9", lw=0.9, r=0.07, zorder=3)
    ax.text(qx + qw / 2, 1.57, "Early Layers\n(0 to $L^*\\!-\\!1$)", ha="center", va="center", fontsize=7.6, color=C_MUTED, linespacing=1.1, zorder=4)

    # Neutral placeholders below Source LLM
    for i in range(4):
        rbox(ax, qx + 0.14 + i * 0.34, 0.78, 0.24, 0.22, "#B0BCC9", "#69798A", lw=0.9, r=0.04, zorder=4)
    ax.text(qx + qw / 2, 0.48, "Neutral placeholders\n(no SMILES)", ha="center", va="center", fontsize=7.8, color=C_DARK, linespacing=1.1)

    # Arrow from Atom Projector P_A into Qwen3 L*
    ax.plot([6.00, 6.26, 6.26], [0.89, 0.89, 2.32], color=C_AMBER, lw=2.2, zorder=5)
    arrow(ax, 6.24, 2.32, qx - 0.01, 2.32, color=C_AMBER, lw=2.2, ms=11, zorder=6)

    # Right column of Panel 2: Closed-Form Bridge T_{A->B} -> Frozen Target LLMs
    tx, tw = 8.95, 1.52
    # Curved bold orange bridge arrow from Source L* to Target L*
    arrow(ax, qx + qw + 0.02, 2.40, tx + tw * 0.45, 2.74, color=C_CORAL, lw=2.8, rad=-0.48, ms=13, zorder=6)
    ax.text(9.35, 3.68, "Closed-Form Bridge\n$T_{A\\to B}$ (0 target grads)", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=C_CORAL, linespacing=1.15)
    ax.text(9.35, 3.22, "50–1,000 anchors, 0.6–2.21s", ha="center", va="center", fontsize=7.3, color=C_MUTED)

    # Target LLM stack box
    rbox(ax, tx - 0.08, 0.72, tw + 0.16, 2.02, "#E9EEF4", "#B6C4D4", lw=1.1, r=0.14, zorder=2)
    rbox(ax, tx, 2.06, tw, 0.58, C_BLUE_BG, C_BLUE, lw=1.8, r=0.10, zorder=3)
    ax.text(tx + tw / 2, 2.35, "Target $L^*$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1A3A5C", zorder=4)

    for idx, tname in enumerate(["Gemma-3-12B", "Llama-3.1-8B", "Qwen2.5-7B"]):
        yy = 1.56 - idx * 0.39
        rbox(ax, tx, yy, tw, 0.33, "white", "#7D8FA3", lw=1.0, r=0.07, zorder=3)
        ax.text(tx + tw / 2 - 0.12, yy + 0.165, tname, ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_DARK, zorder=4)
        draw_snowflake(ax, tx + tw - 0.02, yy + 0.165, size=0.11)

    ax.text(tx + tw / 2, 0.48, "Frozen Target LLMs\n(3 families)", ha="center", va="center", fontsize=7.8, color=C_DARK, linespacing=1.1)

    # ==================================================================
    # PANEL 3: Non-Destructive Downstream Graft
    # ==================================================================
    # Zero-Gate Cross-Attn block at L*
    gx, gy, gw, gh = 11.16, 2.08, 1.18, 0.94
    rbox(ax, gx, gy, gw, gh, "white", C_DARK, lw=1.4, r=0.12, zorder=3)
    ax.text(gx + gw / 2, gy + gh - 0.22, "Zero-Gate", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(gx + gw / 2, gy + 0.40, "Cross-Attn\nat $L^*$", ha="center", va="center", fontsize=8.1, color=C_BLUE, fontweight="bold", linespacing=1.08, zorder=4)
    ax.text(gx + gw / 2, gy - 0.28, "$\\alpha = 0$ init\n(exact base)", ha="center", va="center", fontsize=7.5, color=C_MUTED, linespacing=1.12)

    # Top branch: Molecular tasks (+Gain)
    ax.plot([gx + gw / 2, gx + gw / 2], [gy + gh, 3.55], color=C_TEAL, lw=2.0, zorder=4)
    arrow(ax, gx + gw / 2, 3.55, 12.26, 3.55, color=C_TEAL, lw=2.0, ms=10, zorder=5)
    ax.text(13.20, 4.02, "Molecular Tasks", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_DARK)
    rbox(ax, 12.28, 3.24, 1.82, 0.62, C_TEAL_BG, C_TEAL, lw=1.4, r=0.11, zorder=3)
    ax.text(13.19, 3.55, "MoleculeNet / QM9\nChEBI-20", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0F4D44", linespacing=1.15, zorder=4)
    # Upward green gain arrow
    arrow(ax, 12.78, 2.74, 12.78, 3.16, color=C_TEAL, lw=3.2, ms=13, zorder=5)
    ax.text(13.42, 2.96, "+Gain\nvs. Layer 0", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_TEAL, linespacing=1.08)

    # Bottom branch: General NLP (gate bypassed -> 0.0% Drift)
    ax.plot([gx + gw, 12.64, 12.64], [2.42, 2.42, 1.88], color="#5A6B7C", lw=1.9, zorder=4)
    arrow(ax, 12.64, 2.15, 12.64, 1.82, color="#5A6B7C", lw=1.9, ms=10, zorder=5)
    rbox(ax, 12.28, 1.18, 1.82, 0.64, "#DCE6F1", "#526880", lw=1.3, r=0.11, zorder=3)
    ax.text(13.19, 1.62, "General NLP", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_DARK, zorder=4)
    ax.text(13.19, 1.36, "ARC / MMLU (bypassed)", ha="center", va="center", fontsize=7.1, color=C_MUTED, zorder=4)

    # Shield + 0.0% Drift
    draw_shield_check(ax, 12.74, 0.68, size=0.30, zorder=5)
    ax.text(13.54, 0.68, "0.0% Drift\n(frozen)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1D6F56", linespacing=1.08)

    out_pdf = FIG_DIR / "fig1_overview.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_fig1()
