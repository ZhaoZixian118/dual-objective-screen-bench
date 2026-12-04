#!/usr/bin/env python3
"""Figure 9: mechanistic summary and first-round decision framework (vector).

Recreates the external review schematic with verified numbers and corrected typography
(C-alpha, x10^-7 / x10^-4 superscripts, multiplication sign).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch,
                                Rectangle, Wedge)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
GREY = "#4D4D4D"

TINT = {"blue": "#E3EFF7", "yellow": "#FDF4DC", "orange": "#FBE6DA", "green": "#E2F2EC"}


def box(fig, x, y, w, h, edge, face, lw=0.9, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        transform=fig.transFigure, facecolor=face, edgecolor=edge,
        linewidth=lw, linestyle=ls, zorder=2,
    )
    fig.patches.append(p)
    return p


def txt(fig, x, y, s, size=6.3, weight="normal", color="black", ha="left", va="center", style="normal"):
    fig.text(x, y, s, fontsize=size, fontweight=weight, color=color,
             ha=ha, va=va, style=style, zorder=5)


def arrow(fig, x1, y1, x2, y2, color=GREY, lw=1.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), transform=fig.transFigure,
                        arrowstyle="-|>", mutation_scale=8, linewidth=lw,
                        color=color, zorder=4, shrinkA=1, shrinkB=1)
    fig.patches.append(a)


def icon_curves(fig, x, y, w, h):
    ax = fig.add_axes([x, y, w, h], facecolor="none", zorder=6)
    ax.patch.set_alpha(0)
    t = np.linspace(-3, 3, 200)
    ax.plot(t, np.exp(-0.5 * ((t + 0.7) / 0.7) ** 2), color=BLUE, lw=1.0)
    ax.plot(t, np.exp(-0.5 * ((t - 0.7) / 0.7) ** 2), color=ORANGE, lw=1.0)
    ax.axhline(0, color="0.4", lw=0.5)
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 1.15)
    ax.axis("off")


def icon_bars(fig, x, y, w, h):
    ax = fig.add_axes([x, y, w, h], facecolor="none", zorder=6)
    ax.patch.set_alpha(0)
    ax.bar([0], [0.084], width=0.5, color=BLUE)
    ax.bar([1], [0.066], width=0.5, color=ORANGE)
    ax.axhline(0.034, color="0.45", lw=0.6, ls=(0, (3, 2)))
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 0.10)
    ax.axis("off")


def icon_core(fig, x, y, w, h):
    ax = fig.add_axes([x, y, w, h], facecolor="none", zorder=6)
    ax.patch.set_alpha(0)
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 0.95, facecolor="#F7D9C9", edgecolor=VERM, lw=0.8))
    ax.add_patch(Circle((0, 0), 0.52, facecolor="#D9A38B", edgecolor="#8C4A2F", lw=0.5))
    ax.annotate("", xy=(0.30, 0.30), xytext=(0.82, 0.82),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")


def icon_arrows(fig, x, y, w, h):
    ax = fig.add_axes([x, y, w, h], facecolor="none", zorder=6)
    ax.patch.set_alpha(0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.annotate("", xy=(0.85, 0.55), xytext=(0.15, 0.55),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=GREY))
    ax.annotate("", xy=(0.85, 0.35), xytext=(0.35, 0.15),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#6C8FA8"))
    ax.axis("off")


def main() -> None:
    fig = plt.figure(figsize=(7.0, 3.9), facecolor="white")

    # ---------------- Panel A ----------------
    txt(fig, 0.012, 0.975, "A", 10, "bold", va="top")
    txt(fig, 0.035, 0.975, "Empirical breakdown of the training-free fusion plateau",
        8.6, "bold", va="top")

    xs = [0.015, 0.262, 0.509, 0.756]
    w, y0, h = 0.229, 0.640, 0.290
    titles = ["1. Disjoint top-ranked sets", "2. Modest hit enrichment",
              "3. Shift to buried residues", "Outcome: no practical gain"]
    colors = [BLUE, ORANGE, VERM, VERM]
    faces = [TINT["blue"], TINT["yellow"], TINT["orange"], TINT["orange"]]
    bullets = [
        [("21/24: zero top-12 overlap", 5.8)],
        [("ESM-2 0.084 vs. ThermoMPNN 0.066", 5.5),
         ("≈2× over 0.034 base", 5.5)],
        [("52% of ESM-2 variants replaced", 5.7),
         (r"+4.5 C$\alpha$ neighbors ($p = 4.5 \times 10^{-4}$)", 5.6),
         ("ΔDP-P: −2.8 pp ($p$ = 0.12, n.s.)", 5.7)],
        [("RRF vs. ESM-2: −1.5 pp ($p$ = 0.106)", 5.7),
         ("In-sample max: +5.8 pp (uncorrected)", 5.4),
         ("Cross-fit: +0.3 pp; LOCO: +1.2 pp", 5.5)],
    ]
    icons = [icon_curves, icon_bars, icon_core, icon_arrows]

    for i, (x, ttl, col, fc) in enumerate(zip(xs, titles, colors, faces)):
        box(fig, x, y0, w, h, col, fc)
        icons[i](fig, x + 0.050, y0 + h - 0.100, w - 0.10, 0.075)
        txt(fig, x + 0.010, y0 + h - 0.130, ttl, 7.0 if i < 3 else 6.6, "bold")
        for j, (line, size) in enumerate(bullets[i]):
            txt(fig, x + 0.010, y0 + 0.112 - 0.045 * j, "• " + line, size)
        if i < 3:
            arrow(fig, x + w + 0.002, y0 + h / 2, xs[i + 1] - 0.002, y0 + h / 2)

    # ---------------- Panel B ----------------
    txt(fig, 0.012, 0.565, "B", 10, "bold", va="top")
    txt(fig, 0.035, 0.565, "First-round screening decision framework (B = 12 to 96)",
        8.6, "bold", va="top")

    # central selector
    box(fig, 0.315, 0.445, 0.37, 0.065, "#444444", "#444444", lw=0.6)
    txt(fig, 0.5, 0.4775, "Select primary first-round screening goal", 7.6,
        "bold", "white", ha="center")

    heads = ["Maximize dual-positive yield", "Minimize empty-plate risk",
             "Exceed single-model ceiling (> +5 pp)"]
    hcols = [BLUE, ORANGE, GREEN]
    # (text, fontsize, weight) stacked lines for each card body
    bodies = [
        [("Single sequence model (ESM-2)", 6.4, "bold"),
         ("DP-P@24 = 0.132 (2.6× base)", 6.4, "normal")],
        [("ThermoMPNN or ESM-2 (ZHR)", 6.3, "bold"),
         ("ZHR = 0.238 | 0.280 (−5.9 pp)", 6.2, "normal"),
         ("1 variant/site; 0.0 pp at 24-protein unweighted", 5.6, "normal")],
        [("Exploratory Round-1 design or\nrepresentation fine-tuning", 6.2, "bold"),
         ("Naive top-B 5-feature linear\nre-ranking did not surpass ESM-2 (Table S12)", 5.7, "normal")],
    ]
    bx = [0.015, 0.35, 0.685]
    bw, by, bh = 0.30, 0.105, 0.245
    hh = 0.060
    for i, (x, head, col, body) in enumerate(zip(bx, heads, hcols, bodies)):
        # Body is solid for the default (left) card and dashed for the two
        # exploratory branches.
        ls = "-" if i == 0 else (0, (3, 2))
        box(fig, x, by, bw, bh, col, "white", lw=0.8, ls=ls)
        fig.patches.append(FancyBboxPatch(
            (x, by + bh - hh), bw, hh,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            transform=fig.transFigure, facecolor=col, edgecolor=col,
            linewidth=0.8, zorder=3))
        txt(fig, x + bw / 2, by + bh - hh / 2, head, 6.6, "bold", "white", ha="center")
        if i == 0:
            positions = [by + 0.135, by + 0.085]
            for (line, size, weight), yy in zip(body, positions):
                txt(fig, x + 0.008, yy, line, size, weight)
        elif i == 1:
            positions = [by + 0.145, by + 0.095, by + 0.045]
            for (line, size, weight), yy in zip(body, positions):
                txt(fig, x + 0.008, yy, line, size, weight)
        else:
            txt(fig, x + bw / 2, by + 0.140, body[0][0], body[0][1],
                body[0][2], ha="center")
            txt(fig, x + 0.008, by + 0.055, body[1][0], body[1][1],
                body[1][2])
        arrow(fig, 0.5, 0.442, x + bw / 2, by + bh + 0.003, GREY, 0.9)

    # warning strip
    box(fig, 0.015, 0.010, 0.97, 0.072, VERM, "#FDF0E8", lw=0.9, ls=(0, (3, 2)))
    txt(fig, 0.5, 0.060,
        "Not recommended without labels:  reciprocal-rank fusion (−1.5 pp)   |   "
        "extended & four-paradigm fusions (Tables S11, S13)",
        6.3, "bold", "#7A2E00", ha="center")
    txt(fig, 0.5, 0.032,
        "stability-first filter C4 (not robust; fails WT anchoring)",
        6.3, "bold", "#7A2E00", ha="center")

    out = Path(__file__).resolve().parents[1] / "figures" / "fig_framework.pdf"
    fig.savefig(out, facecolor="white")
    fig.savefig(out.with_suffix(".png"), dpi=300, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
