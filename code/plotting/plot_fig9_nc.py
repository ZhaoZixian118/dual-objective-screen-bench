#!/usr/bin/env python3
"""Fig. 9 (Nature Communications): Four-paradigm, five-model extension.

v3.1 Editorial Polish:
  - 100% real data from results/four_paradigm_stats.json & results/random_plate_14.json
    (zero silent fallback).
  - Unified editorial NC_PALETTE exclusively (zero legacy palette references):
      * ESM-2:        #165B8C (●, text #165B8C)
      * SaProt:       #C580A4 (◆, text #8E4468)
      * ProteinMPNN:  #1B8A6B (■, text #007F5C)
      * ESM-IF1:      #8EC5E8 (○, edge #4A8BB8, text #005A8D)
      * ThermoMPNN:   #DDA032 (▲, text #9E6600)
  - Full-width centered 5-card top legend strip (`fig.add_axes([0.015, 0.785, 0.970, 0.185])`).
  - Panel A anchored north (`ax_a.set_anchor("N")`) so Panel A/B/C titles align horizontally.
  - Panel B widened (`xlim=(0.0, 0.248)`, `wspace=0.46`) so `0.132 (M*)` stays strictly inside Panel B.
  - Panel C:
      * Right-hand stats header 'Δ pp (p_Holm < +5 pp)' at 7.2 pt for crisp subscript printing.
      * Inline 6.9 pt error-bar color key (`● w/ ESM-2` in `#1F2933` vs `● w/o ESM-2` in `#64748B`).
      * E6 (all 5 models / 4 paradigms) highlighted with a soft #EFF6F3 horizontal band.
      * Preserves 5-shape grayscale-safe membership markers.

Usage:
    python code/plotting/plot_fig9_nc.py --out figures/final/09_four_paradigm

Data sources:
    - results/four_paradigm_stats.json
    - results/random_plate_14.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Ensure sibling nature_style.py is importable regardless of current working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    PARADIGM_MARKERS,
    apply_nature_style,
    get_repo_root,
    get_with_warn,
    save_nature_figure,
    set_panel_title,
)

# Canonical mapping between four_paradigm_stats.json short IDs and display labels
SHORT_TO_DISPLAY: Dict[str, str] = {
    "esm2": "ESM-2",
    "saprot": "SaProt",
    "if1": "ESM-IF1",
    "mpnn": "ProteinMPNN",
    "thermo": "ThermoMPNN",
}
DISPLAY_TO_SHORT: Dict[str, str] = {v: k for k, v in SHORT_TO_DISPLAY.items()}

# Clustered display order: SaProt -> ESM-2 -> ESM-IF1 -> ProteinMPNN -> ThermoMPNN
MODEL_ORDER: List[str] = ["SaProt", "ESM-2", "ESM-IF1", "ProteinMPNN", "ThermoMPNN"]
CONFIG_ORDER: Tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5", "E6")

# Unified Nature Communications editorial palette (derived exclusively from NC_PALETTE)
EDITORIAL_PARADIGM_COLORS: Dict[str, str] = {
    "ESM-2": NC_PALETTE["esm2"],
    "SaProt": NC_PALETTE["saprot"],
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-IF1": NC_PALETTE["if1"],
    "ThermoMPNN": NC_PALETTE["thermo"],
}

EDITORIAL_PARADIGM_EDGE_COLORS: Dict[str, str] = {
    "ESM-2": NC_PALETTE["esm2"],
    "SaProt": NC_PALETTE["saprot"],
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-IF1": NC_PALETTE["if1_edge"],
    "ThermoMPNN": NC_PALETTE["thermo"],
}

EDITORIAL_BANNER_TEXT_COLORS: Dict[str, str] = {
    "ESM-2": NC_PALETTE["esm2"],
    "SaProt": NC_PALETTE["saprot_text"],
    "ProteinMPNN": "#007F5C",
    "ESM-IF1": NC_PALETTE["if1_text"],
    "ThermoMPNN": NC_PALETTE["thermo_text"],
}

# Editorial neutrals & accents
INK_CHARCOAL = NC_PALETTE["ink"]
MUTED_TEXT = NC_PALETTE["muted"]
MUTED_SLATE = "#64748B"
CARD_BG = NC_PALETTE["card_bg"]
CARD_BORDER = NC_PALETTE["border"]
E6_BAND_BG = NC_PALETTE["pos_wash"]
THRESHOLD_VERMILION = NC_PALETTE["fusion"]


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format a signed float using a true Unicode minus ('−') for negative values."""
    return f"{val:+.{decimals}f}".replace("-", "\u2212")


def _draw_paradigm_strip(ax: plt.Axes) -> None:
    """Draw pure-vector 4-paradigm / 5-model top visual legend strip with embedded glyphs."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # (model, paradigm, subtitle, x0, w, approx_title_width_in_axes_frac)
    cards = [
        ("ESM-2", "Sequence LM", "1D AA sequence", 0.005, 0.185, 0.044),
        ("SaProt", "Joint Seq–3Di", "AA × 3Di tokens", 0.205, 0.185, 0.048),
        ("ProteinMPNN", "Inverse folding (Graph)", "Backbone k-NN graph", 0.405, 0.185, 0.094),
        ("ESM-IF1", "Inverse folding (3D)", "N–Cα–C geometry", 0.605, 0.185, 0.058),
        ("ThermoMPNN", "Supervised ΔΔG", "Stability regression", 0.805, 0.190, 0.094),
    ]

    for model, paradigm, subtitle, x0, w, title_w in cards:
        col = EDITORIAL_PARADIGM_COLORS[model]
        ec_mk = EDITORIAL_PARADIGM_EDGE_COLORS[model]
        hdr_col = EDITORIAL_BANNER_TEXT_COLORS[model]
        mk = PARADIGM_MARKERS[model]
        fc_mk = "white" if model == "ESM-IF1" else col
        lw_mk = 1.15 if model == "ESM-IF1" else 0.55

        card_patch = mpatches.FancyBboxPatch(
            (x0, 0.08),
            w,
            0.78,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=CARD_BG,
            ec=CARD_BORDER,
            lw=0.55,
            zorder=1,
        )
        ax.add_patch(card_patch)

        # Clean top semantic accent bar clipped to rounded card
        top_bar = mpatches.Rectangle((x0 - 0.005, 0.805), w + 0.010, 0.065, fc=col, ec="none", zorder=2)
        ax.add_patch(top_bar)
        top_bar.set_clip_path(card_patch)

        # Visually centered [marker glyph + model name] pair
        cx = x0 + w / 2.0
        gap = 0.012
        mk_half = 0.007
        total_w = mk_half * 2.0 + gap + title_w
        x_mk = cx - total_w / 2.0 + mk_half
        x_txt = x_mk + mk_half + gap

        ax.scatter(
            [x_mk],
            [0.64],
            s=28,
            marker=mk,
            facecolors=fc_mk,
            edgecolors=ec_mk,
            linewidths=lw_mk,
            zorder=4,
        )
        ax.text(
            x_txt,
            0.64,
            model,
            ha="left",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=hdr_col,
            zorder=4,
        )
        ax.text(
            cx,
            0.41,
            paradigm,
            ha="center",
            va="center",
            fontsize=6.9,
            color=INK_CHARCOAL,
            zorder=3,
        )
        ax.text(
            cx,
            0.19,
            subtitle,
            ha="center",
            va="center",
            fontsize=6.9,
            color=MUTED_TEXT,
            zorder=3,
        )

    # Subtle top bracket grouping ProteinMPNN + ESM-IF1 into one Inverse Folding paradigm
    ax.plot([0.415, 0.415, 0.780, 0.780], [0.90, 0.96, 0.96, 0.90], color=MUTED_SLATE, lw=0.75)
    ax.text(
        0.5975,
        0.97,
        "Shared paradigm: Inverse folding",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=MUTED_TEXT,
    )


def _lookup_corr_median(corr_dict: Dict[str, Any], s1: str, s2: str, source_name: str) -> float:
    """Strictly look up pairwise median correlation for short model IDs (s1, s2)."""
    for key in (f"{s1}-{s2}", f"{s2}-{s1}"):
        if key in corr_dict:
            entry = corr_dict[key]
            return float(get_with_warn(entry, "median", f"{source_name}['correlations']['{key}']"))
    raise KeyError(
        f"Missing pairwise correlation for ({s1}, {s2}) in {source_name}['correlations']. "
        f"Available keys: {sorted(corr_dict.keys())}"
    )


def _load_data(
    repo: Path,
) -> Tuple[np.ndarray, List[Tuple[str, float]], List[Dict[str, Any]], float, str]:
    """Load Fig. 9 data strictly from results/ JSONs with zero silent fallback."""
    stats_path = repo / "results/four_paradigm_stats.json"
    rand_path = repo / "results/random_plate_14.json"

    if not stats_path.is_file():
        raise FileNotFoundError(f"Required data file missing: {stats_path}")
    if not rand_path.is_file():
        raise FileNotFoundError(f"Required random baseline file missing: {rand_path}")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    rand_info = json.loads(rand_path.read_text(encoding="utf-8"))

    # 0. Random baseline: random_plate_14.json["cluster14"]["dp_p"]
    cluster14 = get_with_warn(rand_info, "cluster14", rand_path.name)
    rand_dpp = float(get_with_warn(cluster14, "dp_p", f"{rand_path.name}['cluster14']"))

    # Validate models registry & mstar
    models_map = get_with_warn(stats, "models", stats_path.name)
    for short_id in SHORT_TO_DISPLAY:
        get_with_warn(models_map, short_id, f"{stats_path.name}['models']")
    mstar_short = str(get_with_warn(stats, "mstar", stats_path.name))
    mstar_display = get_with_warn(SHORT_TO_DISPLAY, mstar_short, "SHORT_TO_DISPLAY")

    # 1. Correlation matrix (lower triangle): stats["correlations"]["<s1>-<s2>"]["median"]
    corr_dict = get_with_warn(stats, "correlations", stats_path.name)
    mat = np.full((len(MODEL_ORDER), len(MODEL_ORDER)), np.nan)
    for i, m1 in enumerate(MODEL_ORDER):
        s1 = DISPLAY_TO_SHORT[m1]
        for j, m2 in enumerate(MODEL_ORDER):
            if i > j:
                s2 = DISPLAY_TO_SHORT[m2]
                mat[i, j] = _lookup_corr_median(corr_dict, s1, s2, stats_path.name)

    # 2. Single-model 14-cluster DP-P@24: stats["single"]["<short_id>"]["dp_p14"]
    single_dict = get_with_warn(stats, "single", stats_path.name)
    single_pairs: List[Tuple[str, float]] = []
    for m in MODEL_ORDER:
        short_id = DISPLAY_TO_SHORT[m]
        rec = get_with_warn(single_dict, short_id, f"{stats_path.name}['single']")
        val = float(get_with_warn(rec, "dp_p14", f"{stats_path.name}['single']['{short_id}']"))
        single_pairs.append((m, val))
    single_sorted = sorted(single_pairs, key=lambda kv: kv[1], reverse=True)

    # 3. E1-E6 fusion stats: stats["configs"]["E1".."E6"]
    configs = get_with_warn(stats, "configs", stats_path.name)
    e_rows: List[Dict[str, Any]] = []
    for eid in CONFIG_ORDER:
        cfg = get_with_warn(configs, eid, f"{stats_path.name}['configs']")
        raw_models = get_with_warn(cfg, "models", f"{stats_path.name}['configs']['{eid}']")
        if not isinstance(raw_models, list) or not raw_models:
            raise ValueError(f"Expected non-empty model list in configs['{eid}']['models']")
        members = [
            get_with_warn(SHORT_TO_DISPLAY, str(sm), f"SHORT_TO_DISPLAY (configs['{eid}'])")
            for sm in raw_models
        ]
        delta_blk = get_with_warn(cfg, "delta_vs_mstar", f"{stats_path.name}['configs']['{eid}']")
        delta_pp = float(
            get_with_warn(delta_blk, "estimate_pp", f"{stats_path.name}['configs']['{eid}']['delta_vs_mstar']")
        )
        ci_t = get_with_warn(delta_blk, "ci_t", f"{stats_path.name}['configs']['{eid}']['delta_vs_mstar']")
        if not isinstance(ci_t, list) or len(ci_t) != 2:
            raise ValueError(f"Expected 2-element list in configs['{eid}']['delta_vs_mstar']['ci_t']")
        # ci_t is stored in fraction units; convert to percentage points (pp)
        ci_lo_pp = float(ci_t[0]) * 100.0
        ci_hi_pp = float(ci_t[1]) * 100.0
        p_holm = float(get_with_warn(cfg, "p_holm", f"{stats_path.name}['configs']['{eid}']"))

        e_rows.append(
            {
                "id": eid,
                "members": members,
                "delta": delta_pp,
                "ci_lo": ci_lo_pp,
                "ci_hi": ci_hi_pp,
                "p_holm": p_holm,
            }
        )

    return mat, single_sorted, e_rows, rand_dpp, mstar_display


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Nature Communications Fig. 9 (Four-paradigm, five-model extension)."
    )
    parser.add_argument(
        "--out",
        default="figures/final/09_four_paradigm",
        help="Output path stem without extension (relative paths anchored to repo root).",
    )
    args = parser.parse_args()

    apply_nature_style()
    repo = get_repo_root(Path(__file__))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo / out_path

    mat, single_sorted, e_rows, rand_dpp, mstar_display = _load_data(repo)

    # 183 mm x 110 mm double-column figure
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 110.0 * MM_TO_INCH))

    # Row 1: Full-width centered 4-paradigm visual legend strip (zero right shift, clear of Panel A/B/C titles)
    ax_strip = fig.add_axes([0.015, 0.785, 0.970, 0.185])
    _draw_paradigm_strip(ax_strip)

    # Row 2: 3-panel analytical row (top=0.700 leaves ~6.4 mm clearance below ax_strip cards)
    gs_bot = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.00, 0.88, 1.66],
        wspace=0.46,
        left=0.102,
        right=0.985,
        top=0.700,
        bottom=0.11,
    )

    # --- Panel A: Lower-triangular heatmap ---
    ax_a = fig.add_subplot(gs_bot[0, 0])
    set_panel_title(ax_a, "A", r"Model–model $\rho$ (median)")
    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_bad(color="white")
    im = ax_a.imshow(mat, cmap=cmap, vmin=0.30, vmax=0.85, aspect="equal")
    ax_a.set_anchor("N")

    for i in range(len(MODEL_ORDER)):
        for j in range(len(MODEL_ORDER)):
            if i == j:
                ax_a.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        fc=CARD_BG,
                        ec="white",
                        lw=0.6,
                        zorder=2,
                    )
                )
                ax_a.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=6.9,
                    color=MUTED_SLATE,
                    zorder=3,
                )
            elif i > j and np.isfinite(mat[i, j]):
                val = mat[i, j]
                txt_col = "white" if val >= 0.65 else INK_CHARCOAL
                ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.9, color=txt_col)

    ax_a.set_xticks(range(len(MODEL_ORDER)))
    ax_a.set_xticklabels(MODEL_ORDER, rotation=38, ha="right", fontsize=6.9)
    ax_a.set_yticks(range(len(MODEL_ORDER)))
    ax_a.set_yticklabels(MODEL_ORDER, fontsize=6.9)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    ax_a.tick_params(length=0)

    # Compact colorbar tucked into upper-right empty triangle, clear of Panel B y-ticks
    cax = ax_a.inset_axes([0.42, 0.82, 0.42, 0.065])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0.30, 0.55, 0.85])
    cb.ax.tick_params(labelsize=6.9, length=2.0, pad=1.5)
    cb.set_label(r"Median $\rho$", fontsize=6.9, labelpad=1.5)

    # --- Panel B: Paradigm-colored single-model lollipop ---
    ax_b = fig.add_subplot(gs_bot[0, 1])
    set_panel_title(ax_b, "B", "Single models (14 clusters)")
    y_pos = np.arange(len(single_sorted))[::-1]
    ax_b.axvline(rand_dpp, color=MUTED_SLATE, ls=":", lw=0.85, zorder=1)
    ax_b.text(
        rand_dpp + 0.004,
        0.18,
        f"Random\n({rand_dpp:.3f})",
        fontsize=6.9,
        color=MUTED_TEXT,
    )

    for y, (m, val) in zip(y_pos, single_sorted):
        col = EDITORIAL_PARADIGM_COLORS[m]
        ec = EDITORIAL_PARADIGM_EDGE_COLORS[m]
        mk = PARADIGM_MARKERS[m]
        ax_b.hlines(y, 0, val, color=MUTED_SLATE, lw=1.0, zorder=2)
        fc = "white" if m == "ESM-IF1" else col
        ax_b.scatter([val], [y], s=42, marker=mk, facecolors=fc, edgecolors=ec, linewidths=1.2, zorder=4)
        lbl = f"{val:.3f} (M*)" if m == mstar_display else f"{val:.3f}"
        ax_b.text(
            val + 0.015,
            y,
            lbl,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if m == mstar_display else "normal",
            color=INK_CHARCOAL,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([m for m, _ in single_sorted], fontsize=6.9)
    ax_b.set_xlim(0.0, 0.248)
    ax_b.set_xlabel("DP-P@24 (14 clusters)")

    # --- Panel C: Expanded E1-E6 forest plot + tabular stats ---
    ax_c = fig.add_subplot(gs_bot[0, 2])
    set_panel_title(ax_c, "C", rf"E1–E6 fusion vs. $M^*$ ({mstar_display})")

    ax_c.axvline(0, color=INK_CHARCOAL, lw=0.85, zorder=2)
    ax_c.axvline(5.0, color=THRESHOLD_VERMILION, ls="--", lw=1.1, zorder=2)

    # Two-layer +5 pp hatched practical-gain zone (filled ec='none' + hatch overlay)
    ax_c.axvspan(5.0, 8.2, fc=THRESHOLD_VERMILION, alpha=0.08, ec="none", zorder=1)
    ax_c.axvspan(5.0, 8.2, fc="none", ec="#555555", lw=0.4, hatch="///", alpha=0.45, zorder=1.1)

    ax_c.text(
        5.20,
        6.12,
        "+5 pp\nthreshold",
        fontsize=6.9,
        color=THRESHOLD_VERMILION,
        ha="left",
        va="top",
        bbox=dict(fc="white", ec="none", pad=0.30, alpha=0.90),
        zorder=4,
    )

    # Compact inline 6.9 pt error-bar color key in empty top-left space (strictly left of x=0 & above E1)
    ax_c.scatter([-12.9], [5.96], s=18, c=INK_CHARCOAL, edgecolors="white", lw=0.4, zorder=5)
    ax_c.text(
        -12.0,
        5.96,
        "w/ ESM-2",
        va="center",
        ha="left",
        fontsize=6.9,
        color=INK_CHARCOAL,
        zorder=5,
    )
    ax_c.scatter([-12.9], [5.56], s=18, c=MUTED_SLATE, edgecolors="white", lw=0.4, zorder=5)
    ax_c.text(
        -12.0,
        5.56,
        "w/o ESM-2",
        va="center",
        ha="left",
        fontsize=6.9,
        color=MUTED_SLATE,
        zorder=5,
    )

    y_e = np.arange(len(e_rows))[::-1]
    table_x = 15.8
    for y, row in zip(y_e, e_rows):
        d = float(row["delta"])
        lo = float(row["ci_lo"])
        hi = float(row["ci_hi"])
        ph = float(row["p_holm"])
        members = row["members"]
        is_e6 = row["id"] == "E6"
        has_esm2 = "ESM-2" in members

        # Highlight E6 (all 5 models / 4 paradigms) with a soft #EFF6F3 horizontal row band
        if is_e6:
            ax_c.axhspan(y - 0.42, y + 0.42, fc=E6_BAND_BG, ec="none", zorder=0.5)

        # Editorial charcoal (#1F2933) for ESM-2-containing fusions; muted slate (#64748B) otherwise
        pt_col = INK_CHARCOAL if has_esm2 else MUTED_SLATE
        ax_c.plot([lo, hi], [y, y], color=pt_col, lw=1.35, zorder=3)
        ax_c.plot([lo, lo], [y - 0.14, y + 0.14], color=pt_col, lw=1.0, zorder=3)
        ax_c.plot([hi, hi], [y - 0.14, y + 0.14], color=pt_col, lw=1.0, zorder=3)
        ax_c.scatter([d], [y], s=30, c=pt_col, edgecolors="white", lw=0.45, zorder=4)

        # 5-shape grayscale-safe membership markers
        for k, mem in enumerate(members):
            col = EDITORIAL_PARADIGM_COLORS[mem]
            ec = EDITORIAL_PARADIGM_EDGE_COLORS[mem]
            mk = PARADIGM_MARKERS[mem]
            fc = "white" if mem == "ESM-IF1" else col
            lw = 1.05 if mem == "ESM-IF1" else 0.35
            ax_c.scatter(
                [-19.2 + k * 1.18],
                [y],
                s=22,
                marker=mk,
                facecolors=fc,
                edgecolors=ec,
                linewidths=lw,
                clip_on=False,
                zorder=5,
            )

        # Right-aligned numeric table columns: Delta (Unicode minus) & Holm p
        ax_c.text(
            table_x,
            y,
            f"{_fmt_signed(d, 2)} (p={ph:.3f})",
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if is_e6 else "normal",
            color=INK_CHARCOAL if has_esm2 else MUTED_TEXT,
            clip_on=False,
        )

    ax_c.text(
        table_x,
        5.75,
        r"$\Delta$ pp ($p_{\mathrm{Holm}} < +5$ pp)",
        va="bottom",
        ha="left",
        fontsize=7.2,
        fontweight="bold",
        color=MUTED_TEXT,
        clip_on=False,
        zorder=5,
    )

    ax_c.set_yticks(y_e)
    ax_c.set_yticklabels([r["id"] for r in e_rows], fontsize=6.9, fontweight="bold")
    ax_c.tick_params(axis="y", pad=34)  # room for 5 membership markers without crossing spine
    ax_c.set_xlim(-14.3, 38.8)
    ax_c.set_xticks([-10, -5, 0, 5])
    ax_c.set_ylim(-0.6, 6.25)
    ax_c.set_xlabel(r"$\Delta$DP-P@24 vs. $M^*$ (pp)")

    save_nature_figure(fig, out_path, expected_width_mm=183.0, script_file=__file__)
    plt.close(fig)


if __name__ == "__main__":
    main()
