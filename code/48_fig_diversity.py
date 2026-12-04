#!/usr/bin/env python3
"""
Generate Fig 5 for Dual-Objective Screen Bench (ACS JCIM):
Candidate-set separation, unique-hit depth, and 1-mutation-per-site trade-off.

Outputs (saved alongside this script):
  - fig5_diversity_and_onesite.png (600 DPI)
  - fig5_diversity_and_onesite.pdf (vector PDF with editable TrueType fonts)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation


def configure_style() -> None:
    """Configure Nature / ACS JCIM publication typography and styling."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.7,
    })


def draw_panel_a(ax: plt.Axes, colors: dict) -> None:
    """Panel A: Zero-overlap rate (Observed vs. Gaussian copula null, N = 24)."""
    budgets = ["B = 12", "B = 24"]
    x = np.arange(len(budgets))
    width = 0.32
    offset = 0.20  # Clean gap between paired bars prevents label-edge contact

    obs_pct = [87.5, 62.5]
    obs_frac = ["21/24", "15/24"]
    null_pct = [37.8, 10.6]
    null_frac = ["9.08/24", "2.54/24"]
    p_labels = [r"$p = 1.6 \times 10^{-7}$", r"$p = 1.7 \times 10^{-11}$"]

    # Grouped bars
    ax.bar(
        x - offset, obs_pct, width=width,
        color=colors["esm2"], edgecolor="#004C7A", linewidth=0.7,
        label="Observed", zorder=3,
    )
    ax.bar(
        x + offset, null_pct, width=width,
        color="#CCCCCC", edgecolor="#555555", linewidth=0.7,
        hatch="///", label="Copula null", zorder=3,
    )

    # Bar value annotations (percentage + exact fraction)
    for i in range(len(budgets)):
        ax.text(
            x[i] - offset, obs_pct[i] + 2.2,
            f"{obs_pct[i]:.1f}%\n({obs_frac[i]})",
            ha="center", va="bottom", fontsize=6.6, color="#111111",
            linespacing=1.12,
        )
        ax.text(
            x[i] + offset + 0.06, null_pct[i] + 2.2,
            f"{null_pct[i]:.1f}%\n({null_frac[i]})",
            ha="center", va="bottom", fontsize=6.5, color="#444444",
            linespacing=1.12,
        )

    # Significance brackets
    bracket_heights = [109.5, 84.5]
    tick_h = 2.8
    for i, bh in enumerate(bracket_heights):
        x1 = x[i] - offset
        x2 = x[i] + offset
        ax.plot(
            [x1, x1, x2, x2],
            [bh - tick_h, bh, bh, bh - tick_h],
            color=colors["highlight"], linewidth=0.9, zorder=4,
        )
        ax.text(
            (x1 + x2) / 2, bh + 1.8, p_labels[i],
            ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            color=colors["highlight"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(budgets, fontsize=7.5)
    ax.set_xlabel("Screening budget", fontsize=8.5, labelpad=4)
    ax.set_ylabel("Zero-overlap rate (%)", fontsize=8.5, labelpad=4)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.55, 1.65)
    ax.grid(axis="y", color="#EAEAEA", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("ESM-2 vs. ThermoMPNN (N = 24)", fontsize=7.5, color="#333333", pad=7)

    # Compact legend in open top-right area
    obs_patch = Patch(facecolor=colors["esm2"], edgecolor="#004C7A", linewidth=0.7, label="Observed")
    null_patch = Patch(facecolor="#CCCCCC", edgecolor="#555555", linewidth=0.7, hatch="///", label="Copula null")
    ax.legend(
        handles=[obs_patch, null_patch],
        loc="upper right", bbox_to_anchor=(1.03, 1.01),
        frameon=False, handlelength=1.2, handletextpad=0.45,
        borderaxespad=0.2, labelspacing=0.3,
    )


def draw_panel_b(ax: plt.Axes, colors: dict) -> None:
    """Panel B: Top-12 double-positive rate (unweighted) & 14-cluster weighted Δ."""
    # Left section: 24-protein unweighted mean bars
    x_bars = np.array([0.0, 0.87, 1.74])
    vals = [0.034, 0.066, 0.084]
    bar_colors = ["#CCCCCC", colors["thermo"], colors["esm2"]]
    edge_colors = ["#555555", "#A67100", "#004C7A"]
    hatches = ["///", "", ""]
    fold_labels = ["", "~1.9×", "~2.5×"]

    for xi, vi, fc, ec, ht, fl in zip(x_bars, vals, bar_colors, edge_colors, hatches, fold_labels):
        ax.bar(
            xi, vi, width=0.60,
            facecolor=fc, edgecolor=ec, linewidth=0.7,
            hatch=ht, zorder=3,
        )
        txt = f"{vi:.3f}\n({fl})" if fl else f"{vi:.3f}"
        ax.text(
            xi, vi + 0.003, txt,
            ha="center", va="bottom", fontsize=6.6,
            fontweight="bold" if xi == x_bars[-1] else "normal",
            color="#111111", linespacing=1.12,
        )

    # Baseline at y = 0 (solid under bars, dashed across Δ window)
    divider_x = 2.45
    ax.plot([-0.48, divider_x - 0.10], [0.0, 0.0], color="#333333", linewidth=0.7, zorder=2)
    ax.plot([divider_x + 0.10, 4.25], [0.0, 0.0], color="#666666", linewidth=0.75, linestyle="--", zorder=2)

    # Vertical dashed divider separating unweighted mean from 14-cluster weighted Δ
    ax.axvline(divider_x, color="#888888", linestyle="--", linewidth=0.8, zorder=2)

    # Right section: 14-cluster weighted Δ (ESM-2 - ThermoMPNN)
    x_delta = 3.25
    delta_est = 0.027
    ci_low = -0.029
    ci_high = 0.087
    yerr = [[delta_est - ci_low], [ci_high - delta_est]]

    ax.errorbar(
        x_delta, delta_est, yerr=yerr,
        fmt="o", color=colors["highlight"],
        markersize=5.2, markerfacecolor=colors["highlight"],
        markeredgecolor="white", markeredgewidth=0.6,
        ecolor=colors["highlight"], elinewidth=1.3, capsize=3.2, capthick=1.1,
        zorder=4,
    )

    # Annotations for Δ estimate, 95% CI, and n.s.
    # Placed just above the upper CI cap, clear of the dashed divider and Panel C labels
    ax.text(
        divider_x + 0.17, 0.0932, "+0.027 (n.s.)\n[−0.029, +0.087]",
        ha="left", va="bottom", fontsize=6.1, color=colors["highlight"],
        linespacing=1.12,
    )

    # Clear top sub-headers with ample clearance above bars and error bar
    ax.text(
        0.87, 0.135, "24-protein\nunweighted mean",
        ha="center", va="top", fontsize=6.7, color="#333333",
        linespacing=1.12,
    )
    ax.text(
        divider_x + 0.98, 0.135, "14-cluster\nweighted Δ",
        ha="center", va="top", fontsize=6.7, fontweight="bold",
        color="#222222", linespacing=1.12,
    )

    ax.set_xticks([0.0, 0.87, 1.74, x_delta])
    ax.set_xticklabels(["Base", "Thermo-\nMPNN", "ESM-2", "ESM-2 −\nThermoMPNN"], fontsize=6.2)
    # Sub-millimetre horizontal nudges keep the three bar labels from touching
    for lbl, dx_pt in zip(ax.get_xticklabels(), (-0.4, -0.8, 0.8, 0.0)):
        lbl.set_transform(
            lbl.get_transform()
            + ScaledTranslation(dx_pt / 72.0, 0.0, ax.figure.dpi_scale_trans)
        )
    ax.set_ylabel("Top-12 dual-positive hit rate / Δ", fontsize=8.5, labelpad=3)
    ax.set_ylim(-0.060, 0.140)
    ax.set_yticks([-0.04, 0.00, 0.04, 0.08, 0.12])
    ax.set_xlim(-0.6, 4.35)
    ax.grid(axis="y", color="#EAEAEA", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Top-12 dual-positive hit rate", fontsize=7.5, color="#333333", pad=7)


def draw_dumbbell_row(
    ax: plt.Axes,
    y: float,
    x_start: float,
    x_end: float,
    delta_txt: str,
    accent_color: str,
    primary: bool,
    text_offset_y: float,
    no_change: bool = False,
) -> None:
    """Draw one horizontal paired Default -> 1/site arrow dumbbell."""
    if primary:
        ls = "-"
        lw = 1.4
        fc_start = "#0072B2"
        ec_start = "white"
        fc_end = accent_color
        ec_end = "white"
        txt_color = accent_color
        fontweight = "bold"
    else:
        ls = "--"
        lw = 1.05
        fc_start = "white"
        ec_start = "#0072B2"
        fc_end = "white"
        ec_end = "#666666" if no_change else accent_color
        txt_color = "#555555"
        fontweight = "normal"

    if not no_change:
        ax.annotate(
            "",
            xy=(x_end, y),
            xytext=(x_start, y),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.22",
                color=accent_color if primary else "#666666",
                lw=lw,
                ls=ls,
                shrinkA=3.5,
                shrinkB=4.2,
            ),
            zorder=3,
        )
        ax.scatter(
            [x_start], [y], s=25, marker="o",
            facecolor=fc_start, edgecolor=ec_start, linewidth=0.9, zorder=4,
        )
        ax.scatter(
            [x_end], [y], s=25, marker="D",
            facecolor=fc_end, edgecolor=ec_end, linewidth=0.9, zorder=4,
        )
        mid_x = 0.5 * (x_start + x_end)
        ax.text(
            mid_x, y + text_offset_y, delta_txt,
            ha="center", va="bottom" if text_offset_y > 0 else "top",
            fontsize=6.7, fontweight=fontweight, color=txt_color,
        )
    else:
        # No change (0.375 -> 0.375): concentric hollow marker + label
        ax.scatter(
            [x_start], [y], s=30, marker="o",
            facecolor="white", edgecolor="#666666", linewidth=1.0, zorder=4,
        )
        ax.scatter(
            [x_end], [y], s=10, marker="D",
            facecolor="white", edgecolor="#666666", linewidth=0.8, zorder=5,
        )
        ax.text(
            x_end - 0.008, y, delta_txt,
            ha="right", va="center",
            fontsize=6.5, color="#555555",
        )


def draw_panel_c(ax_top: plt.Axes, ax_bot: plt.Axes, colors: dict) -> None:
    """Panel C: 1/site strategy trade-off (ESM-2, B = 24), stacked DP-P and ZHR dumbbells."""
    # --- Top sub-panel: DP-P (higher is better; 1/site reduces DP-P -> vermilion) ---
    draw_dumbbell_row(
        ax_top, y=1.0, x_start=0.1317, x_end=0.1109,
        delta_txt="−2.1 pp", accent_color=colors["highlight"],
        primary=True, text_offset_y=0.22,
    )
    draw_dumbbell_row(
        ax_top, y=0.0, x_start=0.0990, x_end=0.0816,
        delta_txt="−1.7 pp", accent_color=colors["highlight"],
        primary=False, text_offset_y=-0.24,
    )

    # Exact 4-decimal endpoint annotations for DP-P
    ax_top.text(0.1342, 1.0, "0.1317", ha="left", va="center", fontsize=6.1, color="#0072B2")
    ax_top.text(0.1082, 1.0, "0.1109", ha="right", va="center", fontsize=6.1, color=colors["highlight"])
    ax_top.text(0.1016, 0.0, "0.0990", ha="left", va="center", fontsize=6.1, color="#555555")
    ax_top.text(0.0790, 0.0, "0.0816", ha="right", va="center", fontsize=6.1, color="#555555")

    ax_top.set_xlim(0.055, 0.160)
    ax_top.set_ylim(-0.62, 1.68)
    ax_top.set_yticks([0.0, 1.0])
    ax_top.set_yticklabels(["24 proteins", "14 clusters"], fontsize=6.4)
    ax_top.set_xticks([0.06, 0.09, 0.12, 0.15])
    ax_top.set_xlabel("DP-P (higher is better)", fontsize=7.3, labelpad=2)
    ax_top.grid(axis="x", color="#EAEAEA", linewidth=0.5, zorder=0)
    ax_top.set_axisbelow(True)
    ax_top.set_title(
        "One-per-site (ESM-2, B = 24)\nDefault ESM-2: 65.1% unique sites",
        fontsize=7.2, color="#333333", pad=5, linespacing=1.22,
    )

    # --- Bottom sub-panel: ZHR (lower is better; 1/site reduces ZHR -> bluish green) ---
    draw_dumbbell_row(
        ax_bot, y=1.0, x_start=0.339, x_end=0.280,
        delta_txt="−5.9 pp", accent_color=colors["improve"],
        primary=True, text_offset_y=0.22,
    )
    draw_dumbbell_row(
        ax_bot, y=0.0, x_start=0.375, x_end=0.375,
        delta_txt="0.0 pp (0.375)", accent_color="#666666",
        primary=False, text_offset_y=-0.24, no_change=True,
    )

    # Exact endpoint annotations for ZHR primary
    ax_bot.text(0.344, 1.0, "0.339", ha="left", va="center", fontsize=6.2, color="#0072B2")
    ax_bot.text(0.275, 1.0, "0.280", ha="right", va="center", fontsize=6.2, color=colors["improve"])

    ax_bot.set_xlim(0.238, 0.402)
    ax_bot.set_ylim(-0.55, 1.68)
    ax_bot.set_yticks([0.0, 1.0])
    ax_bot.set_yticklabels(["24 proteins", "14 clusters"], fontsize=6.4)
    ax_bot.set_xticks([0.25, 0.30, 0.35, 0.40])
    ax_bot.set_xlabel("ZHR / empty-plate rate (lower is better)", fontsize=7.2, labelpad=2)
    ax_bot.grid(axis="x", color="#EAEAEA", linewidth=0.5, zorder=0)
    ax_bot.set_axisbelow(True)


def build_figure(output_dir: Path) -> tuple[Path, Path]:
    """Assemble and save Fig 5 as 600 DPI PNG and vector PDF."""
    configure_style()

    colors = {
        "esm2": "#0072B2",      # Steel blue
        "thermo": "#E69F00",    # Amber
        "highlight": "#D55E00", # Vermilion (significance / unfavorable drop)
        "improve": "#009E73",   # Bluish green (favorable 1/site improvement)
        "null": "#999999",      # Neutral gray
    }

    fig = plt.figure(figsize=(7.2, 3.1), dpi=300)

    # Three-column horizontal layout with width ratios 1.05 : 1.15 : 1.10
    gs_main = gridspec.GridSpec(
        1, 3,
        figure=fig,
        width_ratios=[1.05, 1.15, 1.10],
        wspace=0.40,
        left=0.075,
        right=0.975,
        top=0.82,
        bottom=0.21,
    )

    ax_a = fig.add_subplot(gs_main[0])
    ax_b = fig.add_subplot(gs_main[1])

    # Panel C split vertically into two stacked dumbbell sub-axes (DP-P top, ZHR bottom)
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs_main[2],
        hspace=0.72,
    )
    ax_c_top = fig.add_subplot(gs_c[0])
    ax_c_bot = fig.add_subplot(gs_c[1])

    draw_panel_a(ax_a, colors)
    draw_panel_b(ax_b, colors)
    draw_panel_c(ax_c_top, ax_c_bot, colors)

    # Align bold 11pt panel labels (A, B, C) along one exact horizontal baseline
    panel_y = 0.905
    fig.text(0.012, panel_y, "A", fontsize=11, fontweight="bold", va="bottom", ha="left", color="#111111")
    fig.text(0.338, panel_y, "B", fontsize=11, fontweight="bold", va="bottom", ha="left", color="#111111")
    fig.text(0.675, panel_y, "C", fontsize=11, fontweight="bold", va="bottom", ha="left", color="#111111")

    # Compact 2x2 legend strictly scoped under Panel C (zero overlap with Panel B)
    c_legend_handles = [
        Line2D([0], [0], marker="o", color="#0072B2", linestyle="None", markersize=4.0, label="Default"),
        Line2D([0], [0], color="#333333", lw=1.25, ls="-", label="14 clusters"),
        Line2D([0], [0], marker="D", color="#333333", linestyle="None", markersize=3.8, label="1 variant/site"),
        Line2D([0], [0], color="#666666", lw=1.0, ls="--", label="24 proteins"),
    ]
    fig.legend(
        handles=c_legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.848, 0.005),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.9,
        labelspacing=0.22,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "fig5_diversity_and_onesite.png"
    pdf_path = output_dir / "fig5_diversity_and_onesite.pdf"

    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)

    return png_path, pdf_path


if __name__ == "__main__":
    out_dir = Path(str(Path(__file__).resolve().parent.parent / "figures"))
    png_out, pdf_out = build_figure(out_dir)
    print(f"Saved PNG: {png_out}")
    print(f"Saved PDF: {pdf_out}")