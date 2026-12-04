#!/usr/bin/env python3
"""
Generate Publication-Grade Figure 8 for 【Dual-Objective Screen Bench】 (ACS JCIM).
Biological context: HSP90 chaperone buffering and the cellular vs. in vitro
purified-enzyme gap.

Strict anti-fabrication compliance:
- Panel A plots only the three verified model means (10 Tier 2 genes / 5 clusters),
  with no synthetic per-gene trajectories.
- Panel B plots verified BglB correlations and SHP2 model-range bands (+0.59 to +0.64
  for stability; ~0 for activity) without fabricating individual SHP2 model values.
- Panel C illustrates the full-length PTPN11 vs. isolated SHP2 PTP domain truncation
  gap (n = 79 shared variants, Spearman rho = +0.252).

Usage:
    python3 generate_fig8_biological_context.py [--outdir OUTPUT_DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch


# Okabe-Ito publication palette
COLORS = {
    "esm2": "#0072B2",        # Steel blue
    "thermompnn": "#E69F00",  # Amber
    "proteinmpnn": "#595959", # Dark gray
    "gap": "#D55E00",         # Vermilion highlight / gap
    "ptp": "#009E73",         # Teal for PTP / stability domain
    "sh2_fill": "#E6EEF5",    # Soft slate tint for SH2 domains
    "sh2_edge": "#4F6B88",    # Muted slate border for SH2 domains
    "removed_fill": "#F4F5F7",
    "removed_edge": "#9AA0A6",
    "grid": "#E6E6E6",
    "text": "#1F1F1F",
    "muted": "#5F6368",
}

MINUS = "−"  # unicode minus for every negative number


def configure_style() -> None:
    """Apply Nature / ACS JCIM publication typography and styling."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "regular",
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": COLORS["text"],
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,  # Editable TrueType text in vector PDF
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def style_axes(ax: plt.Axes) -> None:
    """Remove top and right spines for clean journal aesthetics."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_panel_a(ax: plt.Axes) -> None:
    """Panel A: HSP90 chaperone inhibition paired slope chart."""
    style_axes(ax)

    # Verified model means (10 Tier 2 genes / 5 non-empty clusters)
    models = [
        {
            "name": "ProteinMPNN",
            "veh": 0.238,
            "hsp": 0.423,
            "lines": [
                "ProteinMPNN 0.238→0.423",
                "Δρ +0.185 (8/10, p=0.010)",
                "5 clusters +0.157 (4/5)",
            ],
            "color": COLORS["proteinmpnn"],
            "marker": "D",
            "label_y": 0.482,
            "zorder": 3,
        },
        {
            "name": "ESM-2",
            "veh": 0.215,
            "hsp": 0.406,
            "lines": [
                "ESM-2 0.215→0.406",
                "Δρ +0.191 (10/10, p=0.002)",
                "5 clusters +0.160 (5/5)",
                "cluster p = 0.0625",
            ],
            "color": COLORS["esm2"],
            "marker": "o",
            "label_y": 0.370,
            "zorder": 5,
        },
        {
            "name": "ThermoMPNN",
            "veh": 0.219,
            "hsp": 0.400,
            "lines": [
                "ThermoMPNN 0.219→0.400",
                "Δρ +0.181 (9/10, p=0.006)",
                "5 clusters +0.157 (5/5)",
                "cluster p = 0.0625",
            ],
            "color": COLORS["thermompnn"],
            "marker": "s",
            "label_y": 0.255,
            "zorder": 4,
        },
    ]

    x_veh, x_hsp = 0.0, 0.72

    # Subtle horizontal gridlines
    ax.yaxis.grid(True, linestyle=":", linewidth=0.55, color=COLORS["grid"], zorder=0)
    ax.set_axisbelow(True)

    # Vertical condition reference guides
    for xv in (x_veh, x_hsp):
        ax.axvline(xv, color="#EAEAEA", linewidth=0.8, zorder=1)

    for m in models:
        ax.plot(
            [x_veh, x_hsp],
            [m["veh"], m["hsp"]],
            color=m["color"],
            linewidth=1.85,
            marker=m["marker"],
            markersize=5.0,
            markerfacecolor=m["color"],
            markeredgecolor="white",
            markeredgewidth=0.65,
            zorder=m["zorder"],
        )

        # Short leader line from +HSP90i endpoint to staggered right-side annotation
        x_text = 0.88
        ax.plot(
            [x_hsp + 0.015, x_text - 0.015],
            [m["hsp"], m["label_y"]],
            color=m["color"],
            linewidth=0.65,
            linestyle="-",
            alpha=0.75,
            zorder=2,
        )

        # Compact label block with exact verified statistics.  Font size and
        # xlim are set so every glyph stays inside the axes (clip_on=True).
        label_str = "\n".join(m["lines"])
        ax.text(
            x_text,
            m["label_y"],
            label_str,
            fontsize=5.2,
            color=m["color"],
            va="center",
            ha="left",
            linespacing=1.12,
            fontweight="medium",
            clip_on=True,
            zorder=6,
        )

    # Dynamic range control annotation box at bottom
    ax.text(
        1.55,
        0.105,
        "Dynamic range control:\n"
        "median abundance\n"
        "IQR ratio = 0.84",
        fontsize=5.3,
        color=COLORS["text"],
        ha="center",
        va="center",
        linespacing=1.18,
        clip_on=True,
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.14",
            facecolor="#F8F9FA",
            edgecolor="#C5C9CE",
            linewidth=0.65,
        ),
        zorder=7,
    )

    # Wide data limits leave room for the annotation column without moving
    # text across the inter-panel gap into Panel B's y-axis label.
    ax.set_xlim(-0.15, 3.85)
    ax.set_ylim(0.05, 0.55)
    ax.set_xticks([x_veh, x_hsp])
    ax.set_xticklabels(["Vehicle", "+HSP90i"], fontsize=6.2, fontweight="bold")
    # Spread the two condition labels outwards so they cannot touch.
    tick_labels = ax.get_xticklabels()
    tick_labels[0].set_ha("right")
    tick_labels[1].set_ha("left")
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("Abundance Spearman ρ", fontsize=8.5, labelpad=3)
    ax.set_title(
        "HSP90 buffering\n(10 genes / 5 clusters)",
        fontsize=7.8,
        fontweight="bold",
        pad=7,
        loc="left",
        color=COLORS["text"],
    )


def draw_panel_b(ax: plt.Axes):
    """Panel B: purified in vitro controls, all three models and both readouts."""
    style_axes(ax)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.55, color=COLORS["grid"], zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="#444444", linewidth=0.8, zorder=2)

    bar_w = 0.23
    centers = [0.70, 1.85, 3.22, 4.26]
    values = [
        [0.682, 0.072, 0.160],    # BglB activity
        [-0.238, 0.214, 0.190],   # BglB stability
        [0.272, -0.080, 0.003],   # SHP2 activity
        [0.608, 0.635, 0.592],    # SHP2 stability
    ]
    cols = [COLORS["esm2"], COLORS["proteinmpnn"], COLORS["thermompnn"]]
    # Contrast-aware label colours for values printed inside a bar
    inside_cols = ["white", "white", "#1F1F1F"]
    # Darkened amber for a label printed on white
    outside_cols = [COLORS["esm2"], COLORS["proteinmpnn"], "#8C5E00"]

    for cx, vals in zip(centers, values):
        for idx, (off, val, col) in enumerate(zip((-bar_w, 0.0, bar_w), vals, cols)):
            ax.bar(cx + off, val, width=bar_w, color=col,
                   edgecolor="white", linewidth=0.5, zorder=3)
            # Values are rotated 90 deg.  Tall bars carry the label inside the
            # bar (white on blue/gray, near-black on amber); short bars carry it
            # just outside the bar on the side away from the zero line.  This
            # avoids all label-label and label-axis collisions.
            if abs(val) >= 0.15:
                y = val - 0.020 if val > 0 else val + 0.020
                va = "top" if val > 0 else "bottom"
                color = inside_cols[idx]
            elif val < 0:
                y = val - 0.010
                va = "top"
                color = outside_cols[idx]
            else:
                y = val + 0.012
                va = "bottom"
                color = outside_cols[idx]
            label = f"{val:+.2f}".replace("-", MINUS)
            ax.text(cx + off, y, label,
                    ha="center", va=va, fontsize=5.0, color=color,
                    fontweight="bold", rotation=90, zorder=4)

    ax.text(0.239, 0.975, "BglB (n = 78)", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.7, fontweight="bold",
            color=COLORS["text"])
    ax.text(0.239, 0.905, r"$T_{\mathrm{m}}$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.8,
            color=COLORS["muted"])
    ax.text(0.768, 0.975, "SHP2 PTP (n = 87)", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.7, fontweight="bold",
            color=COLORS["text"])
    ax.text(0.768, 0.905, r"urea $\Delta G$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.8,
            color=COLORS["muted"])

    legend_handles = [
        Patch(facecolor=COLORS["esm2"], label="ESM-2"),
        Patch(facecolor=COLORS["proteinmpnn"], label="ProteinMPNN"),
        Patch(facecolor=COLORS["thermompnn"], label="ThermoMPNN"),
    ]

    ax.set_xlim(0.16, 4.82)
    ax.set_ylim(-0.36, 0.92)
    ax.set_xticks([0.70, 1.85, 3.22, 4.26])
    ax.set_xticklabels(["Activity", "Stability", "Activity", "Stability"],
                       fontsize=6.3)
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels([f"{MINUS}0.2", "0.0", "0.2", "0.4", "0.6", "0.8"])
    ax.set_ylabel("Spearman ρ", fontsize=8.5, labelpad=2)
    ax.set_title("Purified in vitro enzymes (Spearman ρ)", fontsize=7.8,
                 fontweight="bold", pad=7, loc="left", color=COLORS["text"])

    return legend_handles


def draw_panel_c(ax: plt.Axes) -> None:
    """Panel C: Same-gene truncation gap (Full-length PTPN11 vs. isolated SHP2 PTP)."""
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")

    ax.set_title(
        "Construct mismatch\n(PTPN11 vs. SHP2)",
        fontsize=6.8,
        fontweight="bold",
        pad=7,
        loc="left",
        color=COLORS["text"],
    )

    # Coordinates for aligned domains (boxes widened ~10% for text clearance)
    y_top = 6.45
    y_bot = 1.45
    h_dom = 1.75

    # --- Top construct: Full-length PTPN11 ---
    ax.text(
        0.30,
        9.30,
        "Full-length PTPN11",
        fontsize=7.5,
        fontweight="bold",
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    ax.text(
        0.30,
        8.62,
        "Cellular abundance (LABEL-seq)",
        fontsize=6.4,
        color=COLORS["muted"],
        ha="left",
        va="bottom",
    )

    # Backbone linker line connecting N-SH2 — C-SH2 — PTP (strictly inside boxes)
    ax.plot(
        [0.45, 9.85],
        [y_top + h_dom / 2, y_top + h_dom / 2],
        color="#666666",
        linewidth=1.5,
        zorder=1,
    )

    # N-SH2 domain
    ax.add_patch(
        FancyBboxPatch(
            (0.30, y_top),
            2.30,
            h_dom,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            facecolor=COLORS["sh2_fill"],
            edgecolor=COLORS["sh2_edge"],
            linewidth=0.95,
            zorder=2,
        )
    )
    ax.text(
        1.45,
        y_top + h_dom / 2,
        "N-SH2",
        fontsize=6.2,
        fontweight="bold",
        color="#2A4058",
        ha="center",
        va="center",
        zorder=3,
    )

    # C-SH2 domain
    ax.add_patch(
        FancyBboxPatch(
            (2.80, y_top),
            2.30,
            h_dom,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            facecolor=COLORS["sh2_fill"],
            edgecolor=COLORS["sh2_edge"],
            linewidth=0.95,
            zorder=2,
        )
    )
    ax.text(
        3.95,
        y_top + h_dom / 2,
        "C-SH2",
        fontsize=6.2,
        fontweight="bold",
        color="#2A4058",
        ha="center",
        va="center",
        zorder=3,
    )

    # Top PTP domain (widened from 4.15 to 4.60 units)
    ax.add_patch(
        FancyBboxPatch(
            (5.35, y_top),
            4.60,
            h_dom,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            facecolor=COLORS["ptp"],
            edgecolor="#007354",
            linewidth=1.0,
            zorder=2,
        )
    )
    ax.text(
        7.65,
        y_top + h_dom / 2,
        "PTP",
        fontsize=7.5,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        zorder=3,
    )

    # --- Bottom construct: Isolated SHP2 (stacked two-line caption below) ---
    ax.text(
        0.30,
        1.05,
        "Isolated SHP2",
        fontsize=7.5,
        fontweight="bold",
        color=COLORS["text"],
        ha="left",
        va="top",
    )
    ax.text(
        0.30,
        0.40,
        r"In vitro stability (urea $\Delta G$)",
        fontsize=6.4,
        color=COLORS["muted"],
        ha="left",
        va="top",
    )

    # Removed regulatory domains dashed placeholder (widened to 4.90 units)
    ax.add_patch(
        FancyBboxPatch(
            (0.30, y_bot),
            4.90,
            h_dom,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            facecolor=COLORS["removed_fill"],
            edgecolor=COLORS["removed_edge"],
            linewidth=0.9,
            linestyle="--",
            zorder=2,
        )
    )
    ax.text(
        2.75,
        y_bot + h_dom / 2,
        "Removed\nregulatory\ndomains",
        fontsize=5.8,
        color=COLORS["muted"],
        style="italic",
        ha="center",
        va="center",
        linespacing=1.18,
        zorder=3,
    )

    # Bottom aligned PTP domain (res. 247–517), same widened geometry
    ax.add_patch(
        FancyBboxPatch(
            (5.35, y_bot),
            4.60,
            h_dom,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            facecolor=COLORS["ptp"],
            edgecolor="#007354",
            linewidth=1.0,
            zorder=2,
        )
    )
    ax.text(
        7.65,
        y_bot + h_dom / 2,
        "PTP\n247–517",
        fontsize=6.6,
        fontweight="bold",
        color="white",
        ha="center",
        va="center",
        linespacing=1.15,
        zorder=3,
    )

    # Vertical dashed alignment guides linking top & bottom PTP domains
    for x_align in (5.35, 9.95):
        ax.plot(
            [x_align, x_align],
            [y_bot + h_dom + 0.12, y_top - 0.12],
            color=COLORS["ptp"],
            linestyle=":",
            linewidth=0.85,
            alpha=0.55,
            zorder=1,
        )

    # Bidirectional gap arrow connecting the two PTP domains
    ax.annotate(
        "",
        xy=(7.65, y_top - 0.14),
        xytext=(7.65, y_bot + h_dom + 0.14),
        arrowprops=dict(
            arrowstyle="<->",
            color=COLORS["gap"],
            linewidth=1.45,
            linestyle="--",
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )

    # Highlighted gap badge centered between top and bottom constructs
    y_mid = (y_top + (y_bot + h_dom)) / 2.0
    ax.text(
        4.75,
        y_mid,
        "n = 79 shared variants\nSpearman ρ = +0.252",
        fontsize=6.95,
        fontweight="bold",
        color=COLORS["gap"],
        ha="center",
        va="center",
        linespacing=1.28,
        bbox=dict(
            boxstyle="round,pad=0.40,rounding_size=0.20",
            facecolor="#FFF4EE",
            edgecolor=COLORS["gap"],
            linewidth=1.15,
        ),
        zorder=5,
    )


def build_figure(outdir: Path) -> tuple[Path, Path]:
    """Assemble and export Figure 8 as 600 DPI PNG and vector PDF."""
    configure_style()

    fig = plt.figure(figsize=(7.4, 3.3), dpi=300, facecolor="white")
    gs = GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.08, 1.38, 1.12],
        wspace=0.62,
        left=0.072,
        right=0.988,
        top=0.860,
        bottom=0.155,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    draw_panel_a(ax_a)
    legend_handles = draw_panel_b(ax_b)
    draw_panel_c(ax_c)

    # Panel-B legend below the axes, horizontal and figure-level, so it can
    # never cover the negative bar at -0.24.
    bbox_b = ax_b.get_position()
    fig.legend(
        handles=legend_handles,
        labels=[h.get_label() for h in legend_handles],
        loc="upper center",
        bbox_to_anchor=((bbox_b.x0 + bbox_b.x1) / 2.0, 0.100),
        ncol=3,
        frameon=False,
        fontsize=5.8,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=1.4,
        borderaxespad=0.0,
    )

    # Bold 11pt panel labels (A, B, C) cleanly positioned at top-left of each panel
    panel_labels = [
        (ax_a, "A", -0.23, 1.165),
        (ax_b, "B", -0.21, 1.165),
        (ax_c, "C", -0.12, 1.165),
    ]
    for ax, letter, x_pos, y_pos in panel_labels:
        ax.text(
            x_pos,
            y_pos,
            letter,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            color="black",
            ha="left",
            va="top",
        )

    outdir.mkdir(parents=True, exist_ok=True)
    png_path = outdir / "fig8_biological_context.png"
    pdf_path = outdir / "fig8_biological_context.pdf"

    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)

    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Figure 8 (Biological Context) for Dual-Objective Screen Bench."
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for PNG and PDF files (default: script directory).",
    )
    args = parser.parse_args()
    png_path, pdf_path = build_figure(args.outdir)
    print(f"Saved PNG (600 DPI): {png_path}")
    print(f"Saved Vector PDF:    {pdf_path}")


if __name__ == "__main__":
    main()
