#!/usr/bin/env python3
"""
Fig 3: Model–Phenotype Correlation Landscape & Inter-Model Collinearity
Project: 【Dual-Objective Screen Bench】 (Target: ACS JCIM)
Outputs: fig3_correlation_landscape.png (600 DPI) & fig3_correlation_landscape.pdf (vector)
"""

import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.colors import TwoSlopeNorm

# ==============================================================================
# 1. Exact Verified Data (Extracted from SI Table S3, Table S2 & Manuscript P10–11)
# ==============================================================================
COLUMNS = [
    "ESM-2 Abun.",
    "ESM-2 Act.",
    "ProteinMPNN Abun.",
    "ProteinMPNN Act.",
    "ThermoMPNN Abun.",
    "ThermoMPNN Act.",
]

TIER1_PROTEINS = [
    "CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN"
]

TIER2_PROTEINS = [
    "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
    "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"
]

SCAFFOLD_PROTEINS = {"GRB2", "KSR1", "KSR2", "SOS1", "SOS2"}

# Exact per-protein Spearman rho from SI Table S3 (p. S-5)
# Order: [ESM-2 Abun., ESM-2 Act., ProteinMPNN Abun., ProteinMPNN Act., ThermoMPNN Abun., ThermoMPNN Act.]
TABLE_S3_DATA = {
    # Tier 1 (n = 7)
    "CYP2C9": [0.62,  0.69,  0.59,  0.60,  0.59,  0.56],
    "VKORC1": [0.53,  0.41,  0.58,  0.21,  0.53,  0.22],
    "NUDT15": [0.38,  0.53,  0.51,  0.32,  0.61,  0.32],
    "PTEN":   [0.48,  0.51,  0.49,  0.38,  0.55,  0.42],
    "GCK":    [0.37,  0.52,  0.38,  0.33,  0.41,  0.33],
    "G6PD":   [0.37,  0.75,  0.43,  0.36,  0.43,  0.45],
    "PRKN":   [0.32,  0.33,  0.43,  0.26,  0.32,  0.15],
    # Tier 2 (n = 17)
    "ARAF":   [0.17,  0.01,  0.25,  0.04,  0.13, -0.01],
    "BRAF":   [0.20, -0.04,  0.23, -0.01,  0.18,  0.02],
    "EGFR":   [0.28,  0.48,  0.39,  0.30,  0.38,  0.30],
    "ERBB2":  [0.34,  0.59,  0.41,  0.48,  0.39,  0.53],
    "GRB2":   [0.27, -0.26,  0.33, -0.31,  0.26, -0.34],
    "KRAS":   [0.37,  0.33,  0.38,  0.16,  0.36,  0.21],
    "KSR1":   [0.39, -0.46,  0.33, -0.43,  0.32, -0.41],
    "KSR2":   [0.34, -0.32,  0.37, -0.37,  0.34, -0.32],
    "MAP2K1": [0.15, -0.03,  0.14, -0.08,  0.17, -0.12],
    "MAP2K2": [0.27,  0.05,  0.29, -0.08,  0.33, -0.13],
    "MET":    [-0.08, 0.56, -0.10,  0.45, -0.12,  0.46],
    "MRAS":   [0.46,  0.59,  0.52,  0.41,  0.48,  0.43],
    "PTPN11": [0.19,  0.16,  0.13,  0.13,  0.14,  0.18],
    "RAF1":   [0.54,  0.22,  0.50,  0.16,  0.45,  0.16],
    "RET":    [0.04,  0.24,  0.06,  0.19,  0.05,  0.16],
    "SOS1":   [0.22,  0.13,  0.25,  0.09,  0.29,  0.09],
    "SOS2":   [0.23,  0.06,  0.24, -0.06,  0.27, -0.05],
}

# Exact 3-decimal medians from Manuscript P10–11
MANUSCRIPT_MEDIANS = np.array([0.331, 0.286, 0.373, 0.174, 0.331, 0.172])

# Exact inter-model collinearity medians from Manuscript P11
MODELS = ["ESM-2", "ProteinMPNN", "ThermoMPNN"]
COLLINEARITY_MATRIX = np.array([
    [1.000, np.nan, np.nan],
    [0.587, 1.000,  np.nan],
    [0.544, 0.717,  1.000],
])

# ==============================================================================
# 2. Styling & Okabe–Ito Color Palette (Nature / ACS JCIM Standard)
# ==============================================================================
COLOR_ESM2 = "#0072B2"        # Tier 1 / ESM-2
COLOR_HIGHLIGHT = "#D55E00"   # C2 RRF / Selected fusion highlight
COLOR_THERMO = "#E69F00"      # Tier 2 / ThermoMPNN
COLOR_C4 = "#009E73"          # C4
COLOR_PMPNN = "#595959"       # ProteinMPNN

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.75,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
})


def fmt_num(val, decimals=2):
    """Format number with proper typographic minus sign."""
    s = f"{val:.{decimals}f}"
    return s.replace("-", "\u2212")


def text_color_for_bg(rgba):
    """Return white or near-black text based on perceived luminance of cell RGBA."""
    r, g, b, _ = rgba
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "#FFFFFF" if lum < 0.50 else "#1A1A1A"


def build_figure(output_dir="."):
    all_proteins = TIER1_PROTEINS + TIER2_PROTEINS
    n_t1 = len(TIER1_PROTEINS)
    n_t2 = len(TIER2_PROTEINS)
    data_mat = np.array([TABLE_S3_DATA[p] for p in all_proteins])
    row_labels = [f"{p}*" if p in SCAFFOLD_PROTEINS else p for p in all_proteins]

    # Create figure canvas
    fig = plt.figure(figsize=(7.2, 6.6), facecolor="white")

    # Outer GridSpec: Left (Panel A) vs Right (Panels B & C), width ratio ~ 2.1 : 1
    outer_gs = gridspec.GridSpec(
        1, 2,
        width_ratios=[2.08, 1.0],
        wspace=0.35,
        left=0.142, right=0.975, top=0.905, bottom=0.085,
        figure=fig,
    )

    # Left column sub-GridSpec: Main 24x6 heatmap + Median row + Colorbar
    left_gs = gridspec.GridSpecFromSubplotSpec(
        3, 1,
        subplot_spec=outer_gs[0],
        height_ratios=[24.0, 1.35, 1.15],
        hspace=0.13,
    )
    ax_hm = fig.add_subplot(left_gs[0])
    ax_med = fig.add_subplot(left_gs[1])
    ax_cbar_a = fig.add_subplot(left_gs[2])

    # Right column sub-GridSpec: Panel B (top) + Panel C (bottom) with ample gap
    right_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=outer_gs[1],
        height_ratios=[0.84, 1.46],
        hspace=0.56,
    )
    ax_b = fig.add_subplot(right_gs[0])
    ax_c = fig.add_subplot(right_gs[1])

    # ==========================================================================
    # PANEL A: 24 × 6 Model–Phenotype Correlation Heatmap
    # ==========================================================================
    cmap_a = plt.get_cmap("RdBu_r")
    norm_a = TwoSlopeNorm(vmin=-0.60, vcenter=0.0, vmax=0.75)

    ax_hm.imshow(data_mat, cmap=cmap_a, norm=norm_a, aspect="auto", interpolation="nearest")
    ax_hm.set_xlim(-0.5, 5.5)
    ax_hm.set_ylim(23.5, -0.5)

    # Subtle white cell gridlines
    ax_hm.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, 24, 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax_hm.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

    # Annotate all 24 × 6 cells
    for i in range(data_mat.shape[0]):
        for j in range(data_mat.shape[1]):
            val = data_mat[i, j]
            rgba = cmap_a(norm_a(val))
            ax_hm.text(
                j, i, fmt_num(val, 2),
                ha="center", va="center",
                fontsize=6.9,
                color=text_color_for_bg(rgba),
                fontweight="normal",
            )

    # Tier 1 / Tier 2 horizontal divider
    ax_hm.axhline(n_t1 - 0.5, color="#1A1A1A", linewidth=1.6, zorder=4)

    # Model-pair vertical dividers
    for x_sep in [1.5, 3.5]:
        ax_hm.axvline(x_sep, color="#222222", linewidth=1.0, zorder=4)

    # Y-axis protein ticks
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=7.1)
    ax_hm.tick_params(axis="y", length=0, pad=3.5)

    for idx, tick_lbl in enumerate(ax_hm.get_yticklabels()):
        if all_proteins[idx] in SCAFFOLD_PROTEINS:
            tick_lbl.set_fontstyle("italic")

    # Top X-axis sub-labels (Abun. / Act.) directly above columns
    ax_hm.xaxis.tick_top()
    ax_hm.set_xticks(np.arange(6))
    ax_hm.set_xticklabels(["Abun.", "Act.", "Abun.", "Act.", "Abun.", "Act."], fontsize=7.2)
    ax_hm.tick_params(axis="x", length=0, pad=3.0)

    # Grouped model headers ABOVE Abun./Act. using blended xaxis transform (y in axes fraction)
    trans_top = ax_hm.get_xaxis_transform()
    model_headers = [
        ("ESM-2", 0.5, COLOR_ESM2),
        ("ProteinMPNN", 2.5, COLOR_PMPNN),
        ("ThermoMPNN", 4.5, COLOR_THERMO),
    ]
    for m_name, x_center, m_color in model_headers:
        ax_hm.plot(
            [x_center - 0.88, x_center + 0.88], [1.046, 1.046],
            color=m_color, linewidth=1.7, transform=trans_top, clip_on=False,
        )
        ax_hm.text(
            x_center, 1.058, m_name,
            ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=m_color,
            transform=trans_top, clip_on=False,
        )

    # Clean outer border for main heatmap
    for spine in ax_hm.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.75)

    # Left vertical group brackets and labels (Tier 1 n=7 / Tier 2 n=17)
    trans_hm = ax_hm.get_yaxis_transform()
    x_bar = -0.195
    x_txt = -0.238

    # Tier 1 bar & label
    ax_hm.plot(
        [x_bar, x_bar], [-0.35, n_t1 - 0.65], color=COLOR_ESM2,
        linewidth=2.2, transform=trans_hm, clip_on=False, solid_capstyle="butt",
    )
    ax_hm.text(
        x_txt, (n_t1 - 1) / 2.0, "Tier 1 (n = 7)",
        ha="center", va="center", rotation=90,
        fontsize=8.0, fontweight="bold", color=COLOR_ESM2,
        transform=trans_hm, clip_on=False,
    )

    # Tier 2 bar & label
    ax_hm.plot(
        [x_bar, x_bar], [n_t1 - 0.35, n_t1 + n_t2 - 0.65], color=COLOR_THERMO,
        linewidth=2.2, transform=trans_hm, clip_on=False, solid_capstyle="butt",
    )
    ax_hm.text(
        x_txt, n_t1 + (n_t2 - 1) / 2.0, "Tier 2 (n = 17)",
        ha="center", va="center", rotation=90,
        fontsize=8.0, fontweight="bold", color=COLOR_THERMO,
        transform=trans_hm, clip_on=False,
    )

    # --- Median summary row (separated below main heatmap, bold outer border) ---
    ax_med.imshow(
        MANUSCRIPT_MEDIANS[np.newaxis, :], cmap=cmap_a, norm=norm_a,
        aspect="auto", interpolation="nearest",
    )
    ax_med.set_xlim(-0.5, 5.5)
    ax_med.set_ylim(0.5, -0.5)
    ax_med.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax_med.grid(which="minor", color="white", linestyle="-", linewidth=0.65)
    ax_med.tick_params(which="minor", bottom=False, left=False)
    ax_med.set_xticks([])
    ax_med.set_yticks([0])
    ax_med.set_yticklabels(["Median"], fontsize=7.6, fontweight="bold")
    ax_med.tick_params(axis="y", length=0, pad=3.5)

    for x_sep in [1.5, 3.5]:
        ax_med.axvline(x_sep, color="#222222", linewidth=1.0, zorder=4)

    for j, val in enumerate(MANUSCRIPT_MEDIANS):
        rgba = cmap_a(norm_a(val))
        ax_med.text(
            j, 0, fmt_num(val, 3),
            ha="center", va="center",
            fontsize=7.0, fontweight="bold",
            color=text_color_for_bg(rgba),
        )

    for spine in ax_med.spines.values():
        spine.set_visible(True)
        spine.set_color("#1A1A1A")
        spine.set_linewidth(1.5)

    # --- Horizontal Colorbar for Panel A (compact, centered under Median row) ---
    pos_cb = ax_cbar_a.get_position()
    ax_cbar_a.set_position([
        pos_cb.x0 + 0.035,
        pos_cb.y0 + 0.016,
        pos_cb.width - 0.07,
        0.014,
    ])
    sm_a = mpl.cm.ScalarMappable(cmap=cmap_a, norm=norm_a)
    sm_a.set_array([])
    cb_a = fig.colorbar(sm_a, cax=ax_cbar_a, orientation="horizontal")
    cb_a.set_ticks([-0.60, -0.30, 0.00, 0.30, 0.60, 0.75])
    cb_a.set_ticklabels(["\u22120.60", "\u22120.30", "0.00", "0.30", "0.60", "0.75"])
    cb_a.ax.tick_params(labelsize=6.8, length=2.5, pad=2)
    cb_a.outline.set_linewidth(0.6)
    cb_a.set_label("Within-protein Spearman $\\rho$", fontsize=7.8, labelpad=2.5)

    # Footnote for non-catalytic scaffold proteins (well below colorbar label)
    fig.text(
        0.142, 0.016,
        "* Non-catalytic signaling protein",
        fontsize=7.0, fontstyle="italic", color="#444444",
    )

    # ==========================================================================
    # PANEL B: 3 × 3 Inter-Model Collinearity Lower-Triangular Heatmap
    # ==========================================================================
    cmap_b = plt.get_cmap("YlOrBr")
    norm_b = mpl.colors.Normalize(vmin=0.40, vmax=0.90)

    ax_b.set_xlim(-0.5, 2.5)
    ax_b.set_ylim(2.5, -0.5)
    ax_b.set_aspect("equal")

    for i in range(3):
        for j in range(3):
            if j > i:
                continue  # Leave upper triangle blank for annotation
            elif i == j:
                rect = patches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor="#EFEFEF", edgecolor="white", linewidth=1.2,
                )
                ax_b.add_patch(rect)
                ax_b.text(
                    j, i, "1.00",
                    ha="center", va="center",
                    fontsize=7.0, color="#777777",
                )
            else:
                val = COLLINEARITY_MATRIX[i, j]
                rgba = cmap_b(norm_b(val))
                rect = patches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor=rgba, edgecolor="white", linewidth=1.2,
                )
                ax_b.add_patch(rect)

                txt_col = text_color_for_bg(rgba)
                if (i, j) == (2, 0):
                    # Selected fusion pair: ESM-2 – ThermoMPNN (0.544)
                    ax_b.text(
                        j, i - 0.12, fmt_num(val, 3),
                        ha="center", va="center",
                        fontsize=7.7, fontweight="bold", color="#1A1A1A",
                    )
                    ax_b.text(
                        j, i + 0.22, "used in\nC2",
                        ha="center", va="center",
                        fontsize=6.2, fontweight="bold", color=COLOR_HIGHLIGHT,
                        linespacing=1.0,
                    )
                    # Thick vermilion highlight frame
                    hl_rect = patches.Rectangle(
                        (j - 0.48, i - 0.48), 0.96, 0.96,
                        facecolor="none", edgecolor=COLOR_HIGHLIGHT,
                        linewidth=2.2, zorder=5,
                    )
                    ax_b.add_patch(hl_rect)
                elif (i, j) == (2, 1):
                    # ProteinMPNN – ThermoMPNN = 0.717 (range 0.58–0.79)
                    ax_b.text(
                        j, i - 0.12, fmt_num(val, 3),
                        ha="center", va="center",
                        fontsize=7.5, fontweight="bold", color=txt_col,
                    )
                    ax_b.text(
                        j, i + 0.22, "0.58\u20130.79",
                        ha="center", va="center",
                        fontsize=5.9, color=txt_col,
                    )
                else:
                    # ESM-2 – ProteinMPNN = 0.587
                    ax_b.text(
                        j, i, fmt_num(val, 3),
                        ha="center", va="center",
                        fontsize=7.5, fontweight="bold", color=txt_col,
                    )

    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["ESM-2", "Protein-\nMPNN", "Thermo-\nMPNN"], fontsize=6.9)
    ax_b.set_yticks([0, 1, 2])
    ax_b.set_yticklabels(["ESM-2", "Protein-\nMPNN", "Thermo-\nMPNN"], fontsize=6.9)
    ax_b.tick_params(length=0, pad=3)

    for spine in ax_b.spines.values():
        spine.set_visible(False)

    ax_b.set_title("Inter-model collinearity\n(median $\\rho$)", fontsize=8.4, fontweight="bold", pad=6)

    # Upper-right blank area annotation: Preregistered exclusion rule
    ax_b.text(
        1.56, 0.04,
        "Preregistered\nexclusion:\n$\\rho > 0.85$\n(none excluded)",
        ha="center", va="center",
        fontsize=6.4, color="#333333",
        linespacing=1.22,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#FAF8F5",
            edgecolor="#CCCCCC",
            linewidth=0.7,
        ),
    )

    # Slim horizontal colorbar neatly below Panel B (well above Panel C title)
    pos_b = ax_b.get_position()
    cax_b = fig.add_axes([pos_b.x0 + 0.005, pos_b.y0 - 0.056, pos_b.width - 0.01, 0.011])
    sm_b = mpl.cm.ScalarMappable(cmap=cmap_b, norm=norm_b)
    sm_b.set_array([])
    cb_b = fig.colorbar(sm_b, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0.40, 0.55, 0.70, 0.85])
    cb_b.set_ticklabels(["0.40", "0.55", "0.70", "0.85"])
    cb_b.ax.tick_params(labelsize=6.3, length=2.0, pad=1.5)
    cb_b.outline.set_linewidth(0.6)
    # Mark exclusion threshold 0.85 on Panel B colorbar
    cb_b.ax.axvline(0.85, color=COLOR_HIGHLIGHT, linestyle="--", linewidth=1.1)

    # ==========================================================================
    # PANEL C: Horizontal Boxplots + Jittered 24-Protein Scatter
    # ==========================================================================
    y_positions = np.arange(6)
    short_col_labels = [
        "ESM-2\nAbun.",
        "ESM-2\nAct.",
        "ProteinMPNN\nAbun.",
        "ProteinMPNN\nAct.",
        "ThermoMPNN\nAbun.",
        "ThermoMPNN\nAct.",
    ]

    # Reference line at rho = 0
    ax_c.axvline(0.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)

    # Draw horizontal boxplots (behind scatter points)
    ax_c.boxplot(
        [data_mat[:, j] for j in range(6)],
        positions=y_positions,
        vert=False,
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        zorder=2,
        boxprops=dict(facecolor="#F2F4F7", edgecolor="#555555", linewidth=0.8),
        whiskerprops=dict(color="#555555", linewidth=0.8),
        capprops=dict(color="#555555", linewidth=0.8),
        medianprops=dict(color="#1A1A1A", linewidth=1.4),
    )

    # Deterministic jittered scatter points colored by Tier 1 / Tier 2
    rng = np.random.default_rng(42)
    jitter_offsets = rng.uniform(-0.14, 0.14, size=(len(all_proteins), 6))

    # Zero out jitter on annotated extreme points so callouts land cleanly
    pinned_targets = {
        ("CYP2C9", 0),   # +0.62 on ESM-2 Abun.
        ("G6PD", 1),     # +0.75 on ESM-2 Act.
        ("KSR1", 1),     # -0.46 on ESM-2 Act.
        ("KSR2", 3),     # -0.37 on ProteinMPNN Act.
        ("MET", 4),      # -0.12 on ThermoMPNN Abun.
    }
    for (pname, col_idx) in pinned_targets:
        p_idx = all_proteins.index(pname)
        jitter_offsets[p_idx, col_idx] = 0.0

    for j in range(6):
        # Tier 2 first, then Tier 1 on top
        t2_vals = data_mat[n_t1:, j]
        t2_y = y_positions[j] + jitter_offsets[n_t1:, j]
        ax_c.scatter(
            t2_vals, t2_y,
            s=17, color=COLOR_THERMO, edgecolor="white", linewidth=0.35,
            alpha=0.88, zorder=3, label="Tier 2 (n = 17)" if j == 0 else None,
        )
        t1_vals = data_mat[:n_t1, j]
        t1_y = y_positions[j] + jitter_offsets[:n_t1, j]
        ax_c.scatter(
            t1_vals, t1_y,
            s=19, color=COLOR_ESM2, edgecolor="white", linewidth=0.35,
            alpha=0.95, zorder=4, label="Tier 1 (n = 7)" if j == 0 else None,
        )

    # Direct outlier annotations (non-overlapping positions)
    outlier_specs = [
        # (protein, col_idx, xytext_offset, ha, va)
        ("CYP2C9", 0, (0.04, -0.36), "center", "bottom"),
        ("G6PD",   1, (0.00, -0.36), "center", "bottom"),
        ("KSR1",   1, (0.04, -0.36), "center", "bottom"),
        ("KSR2",   3, (0.01, -0.36), "center", "bottom"),
        ("MET",    4, (-0.17, 0.00), "right", "center"),
    ]
    for pname, col_idx, (dx, dy), ha, va in outlier_specs:
        p_idx = all_proteins.index(pname)
        x_val = data_mat[p_idx, col_idx]
        y_val = y_positions[col_idx] + jitter_offsets[p_idx, col_idx]
        lbl_color = COLOR_ESM2 if p_idx < n_t1 else "#9A5B00"
        ax_c.annotate(
            pname,
            xy=(x_val, y_val),
            xytext=(x_val + dx, y_val + dy),
            ha=ha, va=va,
            fontsize=6.5, fontweight="bold", color=lbl_color,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=2.5),
            zorder=6,
        )

    # Horizontal subtle dividers between models
    for y_sep in [1.5, 3.5]:
        ax_c.axhline(y_sep, color="#E2E2E2", linewidth=0.7, zorder=0)

    ax_c.set_ylim(5.65, -0.80)
    ax_c.set_xlim(-0.62, 0.88)
    ax_c.set_yticks(y_positions)
    ax_c.set_yticklabels(short_col_labels, fontsize=6.7, linespacing=1.05)
    ax_c.tick_params(axis="y", length=0, pad=3)
    ax_c.set_xticks([-0.4, 0.0, 0.4, 0.8])
    ax_c.set_xticklabels(["\u22120.4", "0.0", "0.4", "0.8"], fontsize=6.5)
    ax_c.set_xlabel("Spearman $\\rho$ across 24 proteins", fontsize=8.2, labelpad=4)
    ax_c.set_title("Correlation distribution", fontsize=8.4, fontweight="bold", pad=17)

    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Clean legend placed neatly between Panel C title and plot area
    handles, labels = ax_c.get_legend_handles_labels()
    ax_c.legend(
        handles[::-1], labels[::-1],
        loc="upper center", bbox_to_anchor=(0.48, 1.105),
        ncol=2, frameon=False, fontsize=6.7,
        handletextpad=0.22, columnspacing=0.85, markerscale=0.92,
    )

    # ==========================================================================
    # Panel Labels A, B, C (11pt Bold)
    # ==========================================================================
    fig.text(0.025, 0.968, "A", fontsize=11, fontweight="bold", ha="left", va="top")
    fig.text(0.642, 0.968, "B", fontsize=11, fontweight="bold", ha="left", va="top")
    fig.text(0.642, 0.540, "C", fontsize=11, fontweight="bold", ha="left", va="top")

    # Save outputs
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, "fig_correlation_landscape.png")
    pdf_path = os.path.join(output_dir, "fig_correlation_landscape.pdf")
    fig.savefig(png_path, dpi=600, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"Saved:\n  PNG: {png_path}\n  PDF: {pdf_path}")


if __name__ == "__main__":
    OUT_DIR = str(Path(__file__).resolve().parent.parent / "figures")
    build_figure(OUT_DIR)