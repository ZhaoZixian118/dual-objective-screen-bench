"""Supplementary Fig. 7 (Nature Communications):
Per-protein and biological-stratum heterogeneity, cluster-weighting shift,
and four-paradigm single vs. fusion DP-P@24 comparison.

All quantitative values are loaded dynamically from 05_results/:
  - cascade_results.csv       (per-protein B=24 DP-P@24 for S_act, C2, C4)
  - canonical_results.json    (24p / 14c / 8c estimates and 95% t-CIs)
  - four_paradigm_stats.json  (14-cluster DP-P@24 for 5 single models & 3 fusions)

Usage:
    python3 plot_figS7_heterogeneity_v2.py \
        --results-dir results \
        --out figures/final/figS7_heterogeneity_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np

_HERE = Path(__file__).resolve().parent
for _cand in [
    _HERE,
    Path("code/plotting"),
]:
    if (_cand / "nature_style.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_with_warn,
    save_nature_figure,
    set_panel_title,
)

DEAD_ZONE = {"KSR1", "KSR2", "GRB2", "SOS1", "SOS2"}
MINUS = "\u2212"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format signed value with proper Unicode minus sign."""
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        return f"+{0.0:.{decimals}f}"
    if val > 0:
        return f"+{val:.{decimals}f}"
    return f"{MINUS}{abs(val):.{decimals}f}"


def _wtl_counts(deltas: list[float], tol: float = 1e-9) -> tuple[int, int, int]:
    wins = sum(1 for d in deltas if d > tol)
    ties = sum(1 for d in deltas if abs(d) <= tol)
    losses = sum(1 for d in deltas if d < -tol)
    return wins, ties, losses


def _draw_bracket(
    fig: plt.Figure,
    ax: plt.Axes,
    x_spine: float,
    x_tip: float,
    y0: float,
    y1: float,
    color: str,
    lw: float = 0.95,
) -> None:
    """Draw a crisp square bracket using figure-x and data-y coordinates (Fig. 2 convention)."""
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    xs = [x_tip, x_spine, x_spine, x_tip]
    ys = [y0, y0, y1, y1]
    ax.plot(
        xs,
        ys,
        transform=trans,
        color=color,
        lw=lw,
        clip_on=False,
        solid_capstyle="butt",
    )


def build_figure(results_dir: Path, out_stem: Path) -> None:
    apply_nature_style()
    plt.rcParams["hatch.linewidth"] = 0.55

    cas = _load_csv(results_dir / "cascade_results.csv")
    can = _load_json(results_dir / "canonical_results.json")
    fp = _load_json(results_dir / "four_paradigm_stats.json")

    # -------------------------------------------------------------------------
    # Load Panel A data dynamically from cascade_results.csv (B = 24)
    # -------------------------------------------------------------------------
    b24: dict[str, dict[str, Any]] = {}
    for row in cas:
        if int(row["budget"]) == 24:
            gene = row["gene"].strip()
            b24.setdefault(gene, {"tier": row["tier"].strip()})[row["strategy"].strip()] = (
                float(row["dp_p"]) * 100.0
            )

    if len(b24) != 24:
        raise ValueError(f"Expected 24 proteins at B=24 in cascade_results.csv, got {len(b24)}")

    genes_t1 = sorted(
        [g for g, v in b24.items() if v["tier"] == "T1"],
        key=lambda g: (b24[g]["C4"] - b24[g]["S_act"], b24[g]["C2"] - b24[g]["S_act"], g),
        reverse=True,
    )
    genes_t2cat = sorted(
        [g for g, v in b24.items() if v["tier"] == "T2" and g not in DEAD_ZONE],
        key=lambda g: (b24[g]["C4"] - b24[g]["S_act"], b24[g]["C2"] - b24[g]["S_act"], g),
        reverse=True,
    )
    genes_dead = sorted([g for g in DEAD_ZONE if g in b24])

    # Build top-to-bottom y positions with clean inter-stratum gaps (Fig. 2 convention)
    ordered: list[str] = []
    y_pos: list[float] = []
    y_cursor = 0.0

    t1_y0 = y_cursor
    for i, g in enumerate(genes_t1):
        ordered.append(g)
        y_pos.append(y_cursor)
        if i < len(genes_t1) - 1:
            y_cursor += 1.0
    t1_y1 = y_cursor

    sep_t1_t2 = t1_y1 + 0.85
    y_cursor = t1_y1 + 1.70

    t2_y0 = y_cursor
    for i, g in enumerate(genes_t2cat):
        ordered.append(g)
        y_pos.append(y_cursor)
        if i < len(genes_t2cat) - 1:
            y_cursor += 1.0
    t2_y1 = y_cursor

    sep_t2_dz = t2_y1 + 0.85
    y_cursor = t2_y1 + 1.70

    dz_y0 = y_cursor
    for i, g in enumerate(genes_dead):
        ordered.append(g)
        y_pos.append(y_cursor)
        if i < len(genes_dead) - 1:
            y_cursor += 1.0
    dz_y1 = y_cursor

    y_arr = np.asarray(y_pos, dtype=float)
    d_c2_all = [b24[g]["C2"] - b24[g]["S_act"] for g in ordered]
    d_c4_all = [b24[g]["C4"] - b24[g]["S_act"] for g in ordered]

    d_c2_t1 = [b24[g]["C2"] - b24[g]["S_act"] for g in genes_t1]
    d_c4_t1 = [b24[g]["C4"] - b24[g]["S_act"] for g in genes_t1]
    d_c2_t2 = [b24[g]["C2"] - b24[g]["S_act"] for g in genes_t2cat]
    d_c4_t2 = [b24[g]["C4"] - b24[g]["S_act"] for g in genes_t2cat]

    c2_wtl_all = _wtl_counts(d_c2_all)
    c4_wtl_all = _wtl_counts(d_c4_all)
    c2_wtl_t1 = _wtl_counts(d_c2_t1)
    c4_wtl_t1 = _wtl_counts(d_c4_t1)
    c2_wtl_t2 = _wtl_counts(d_c2_t2)
    c4_wtl_t2 = _wtl_counts(d_c4_t2)

    # -------------------------------------------------------------------------
    # Figure geometry: 183.0 mm x 152.0 mm double-column NC layout
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.16, 1.00],
        height_ratios=[1.05, 1.00],
        left=0.172,
        right=0.985,
        top=0.948,
        bottom=0.112,
        wspace=0.27,
        hspace=0.40,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # PANEL A: Per-protein heterogeneity across 24 proteins (B = 24)
    # =========================================================================
    y_top_lim = -1.05
    y_bot_lim = dz_y1 + 3.45  # Dedicated bottom headroom for legend (zero bar overlap)
    x_a_min, x_a_max = -11.2, 17.6

    # Soft stratum background washes
    ax_a.axhspan(y_top_lim, sep_t1_t2, facecolor="#EEF5F2", edgecolor="none", zorder=0)
    ax_a.axhspan(sep_t1_t2, sep_t2_dz, facecolor="#FAF7F2", edgecolor="none", zorder=0)
    ax_a.axhspan(sep_t2_dz, dz_y1 + 0.72, facecolor="#F2F4F7", edgecolor="none", zorder=0)

    # Dashed stratum dividers
    ax_a.axhline(sep_t1_t2, color=NC_PALETTE["tier1"], lw=0.72, ls="--", alpha=0.75, zorder=1)
    ax_a.axhline(sep_t2_dz, color=NC_PALETTE["muted"], lw=0.72, ls="--", alpha=0.75, zorder=1)

    # Vertical gridlines & crisp zero axis
    for gx in (-10, -5, 5, 10, 15):
        ax_a.axvline(gx, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_a.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=2)

    # Paired horizontal bars with strong BT.709 grayscale luminance contrast
    # C4: deep slate (#2A435C, luma ~63) vs C2: warm vermilion (#D9683A, luma ~125)
    bar_h = 0.37
    c4_fill, c4_edge = "#2A435C", "#182838"
    c2_fill, c2_edge = "#D9683A", "#8F3314"

    ax_a.barh(
        y_arr - bar_h / 2.0,
        d_c4_all,
        height=bar_h,
        color=c4_fill,
        edgecolor=c4_edge,
        linewidth=0.48,
        label=f"C4 (stability-first) {MINUS} ESM-2 ({c4_wtl_all[0]}+/{c4_wtl_all[1]}=/{c4_wtl_all[2]}\u2212)",
        zorder=3,
    )
    ax_a.barh(
        y_arr + bar_h / 2.0,
        d_c2_all,
        height=bar_h,
        color=c2_fill,
        edgecolor=c2_edge,
        linewidth=0.48,
        label=f"C2 RRF {MINUS} ESM-2 ({c2_wtl_all[0]}+/{c2_wtl_all[1]}=/{c2_wtl_all[2]}\u2212)",
        zorder=3,
    )

    # Y-axis gene labels: italic + asterisk for non-catalytic dead zone (Fig. 2 convention)
    ax_a.set_yticks(y_arr)
    y_lbls = [f"{g}*" if g in DEAD_ZONE else g for g in ordered]
    ax_a.set_yticklabels(y_lbls, fontsize=6.9)
    for tick_txt, g in zip(ax_a.get_yticklabels(), ordered):
        if g in DEAD_ZONE:
            tick_txt.set_fontstyle("italic")
            tick_txt.set_color(NC_PALETTE["muted"])
        else:
            tick_txt.set_color(NC_PALETTE["ink"])

    ax_a.set_xlim(x_a_min, x_a_max)
    ax_a.set_xticks([-10, -5, 0, 5, 10, 15])
    ax_a.set_ylim(y_bot_lim, y_top_lim)
    ax_a.tick_params(axis="x", labelsize=6.9)
    ax_a.set_xlabel(r"$\Delta$ DP-P@24 vs ESM-2 at $B=24$ (pp)", fontsize=7.6, labelpad=3.5)
    set_panel_title(ax_a, "A", "Per-protein heterogeneity across 24 proteins", pad=5.0)

    # Clean rounded stat cards placed strictly in open right-hand whitespace (zero bar overlap)
    t1_card = (
        f"C4: {c4_wtl_t1[0]}+/{c4_wtl_t1[1]}=/{c4_wtl_t1[2]}\u2212 "
        f"({_fmt_signed(float(np.mean(d_c4_t1)))} pp)\n"
        f"C2: {c2_wtl_t1[0]}+/{c2_wtl_t1[1]}=/{c2_wtl_t1[2]}\u2212 "
        f"({_fmt_signed(float(np.mean(d_c2_t1)))} pp)"
    )
    ax_a.text(
        16.9,
        t1_y1 - 0.65,
        t1_card,
        ha="right",
        va="center",
        fontsize=6.9,
        linespacing=1.28,
        color="#1F3347",
        bbox=dict(
            boxstyle="round,pad=0.30",
            fc="white",
            ec=NC_PALETTE["tier1"],
            lw=0.65,
            alpha=0.96,
        ),
        zorder=5,
    )

    t2_card = (
        f"C4: {c4_wtl_t2[0]}+/{c4_wtl_t2[1]}=/{c4_wtl_t2[2]}\u2212 "
        f"({_fmt_signed(float(np.mean(d_c4_t2)))} pp)\n"
        f"C2: {c2_wtl_t2[0]}+/{c2_wtl_t2[1]}=/{c2_wtl_t2[2]}\u2212 "
        f"({_fmt_signed(float(np.mean(d_c2_t2)))} pp)"
    )
    ax_a.text(
        16.9,
        t2_y0 + 6.5,
        t2_card,
        ha="right",
        va="center",
        fontsize=6.9,
        linespacing=1.28,
        color="#6B5742",
        bbox=dict(
            boxstyle="round,pad=0.30",
            fc="white",
            ec=NC_PALETTE["tier2_edge"],
            lw=0.65,
            alpha=0.96,
        ),
        zorder=5,
    )

    dz_card = "0% DP-P@24 across all models\n*Italicized: non-catalytic"
    ax_a.text(
        16.9,
        0.5 * (dz_y0 + dz_y1),
        dz_card,
        ha="right",
        va="center",
        fontsize=6.9,
        linespacing=1.28,
        fontstyle="italic",
        color=NC_PALETTE["muted"],
        bbox=dict(
            boxstyle="round,pad=0.28",
            fc="white",
            ec=NC_PALETTE["border"],
            lw=0.65,
            alpha=0.96,
        ),
        zorder=5,
    )

    # Legend in dedicated bottom headroom (zero bar overlap)
    leg_a = ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.97,
        fontsize=6.9,
        handlelength=1.45,
        handleheight=0.85,
        borderpad=0.38,
        labelspacing=0.30,
    )
    leg_a.get_frame().set_linewidth(0.65)

    # Left hierarchical vertical brackets (replicating Fig. 2 / figS5 convention)
    trans_fig_data = blended_transform_factory(fig.transFigure, ax_a.transData)
    x_brk_spine = 0.072
    x_brk_tip = 0.082
    x_brk_txt = 0.040

    bracket_specs = [
        (
            t1_y0 - 0.36,
            t1_y1 + 0.36,
            NC_PALETTE["tier1"],
            "#1F3347",
            f"Tier 1 catalytic\n(n = {len(genes_t1)})",
        ),
        (
            t2_y0 - 0.36,
            t2_y1 + 0.36,
            NC_PALETTE["tier2_edge"],
            "#6B5742",
            f"Tier 2 catalytic\n(n = {len(genes_t2cat)})",
        ),
        (
            dz_y0 - 0.36,
            dz_y1 + 0.36,
            NC_PALETTE["muted"],
            NC_PALETTE["muted"],
            f"Non-catalytic\nsignaling (n = {len(genes_dead)})",
        ),
    ]
    for y0, y1, bcol, tcol, blbl in bracket_specs:
        _draw_bracket(
            fig, ax_a, x_spine=x_brk_spine, x_tip=x_brk_tip, y0=y0, y1=y1, color=bcol, lw=1.0
        )
        ax_a.text(
            x_brk_txt,
            0.5 * (y0 + y1),
            blbl,
            transform=trans_fig_data,
            ha="center",
            va="center",
            rotation=90,
            fontsize=6.9,
            fontweight="semibold",
            color=tcol,
            linespacing=1.06,
            clip_on=False,
        )

    # =========================================================================
    # PANEL B: Cluster-weighting shift inflates C4 (24p -> 14c -> 8c)
    # =========================================================================
    schemes = ["cluster24", "cluster14", "cluster8"]
    s_lbls = [
        "24 proteins\n(29.2% Tier 1)",
        "14 clusters\n(50.0% Tier 1)",
        "8 clusters\n(87.5% Tier 1)",
    ]
    xs_b = np.arange(len(schemes), dtype=float)

    prim = get_with_warn(can, "primary", "canonical_results.json")
    c4_can = get_with_warn(can, "c4", "canonical_results.json")

    c2_est = [float(prim[s]["estimate"]) * 100.0 for s in schemes]
    c2_err = [
        [(float(prim[s]["estimate"]) - float(prim[s]["ci_t"][0])) * 100.0 for s in schemes],
        [(float(prim[s]["ci_t"][1]) - float(prim[s]["estimate"])) * 100.0 for s in schemes],
    ]
    c4_est = [float(c4_can[s]["estimate"]) * 100.0 for s in schemes]
    c4_err = [
        [(float(c4_can[s]["estimate"]) - float(c4_can[s]["ci_t"][0])) * 100.0 for s in schemes],
        [(float(c4_can[s]["ci_t"][1]) - float(c4_can[s]["estimate"])) * 100.0 for s in schemes],
    ]

    y_b_min, y_b_max = -6.8, 7.0
    ax_b.set_xlim(-0.52, 2.74)
    ax_b.set_ylim(y_b_min, y_b_max)

    # Soft positive / negative washes
    ax_b.axhspan(0.0, y_b_max, facecolor=NC_PALETTE["pos_wash"], edgecolor="none", zorder=0)
    ax_b.axhspan(y_b_min, 0.0, facecolor=NC_PALETTE["warn_wash"], edgecolor="none", zorder=0)

    # Subtle gridlines & crisp zero axis
    for gy in (-6, -4, -2, 2, 4, 6):
        ax_b.axhline(gy, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_b.axhline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=2)

    # Warm +5 pp decision bar (matching figS5_multiverse_hv_v2.png)
    bar_col = "#B35C1E"
    ax_b.axhline(5.0, color=bar_col, lw=1.05, ls="--", zorder=2)
    ax_b.text(
        2.70,
        5.18,
        "+5 pp",
        ha="right",
        va="bottom",
        fontsize=6.6,
        fontweight="semibold",
        color="#8C4212",
        zorder=4,
    )

    # Errorbar series with grayscale-distinct markers & linestyles
    x_c4 = xs_b + 0.11
    x_c2 = xs_b - 0.11

    ax_b.errorbar(
        x_c4,
        c4_est,
        yerr=c4_err,
        fmt="-D",
        color=NC_PALETTE["tier1"],
        mfc="white",
        mec=NC_PALETTE["tier1"],
        mew=1.35,
        lw=1.45,
        ms=5.2,
        capsize=2.6,
        capthick=0.95,
        elinewidth=1.1,
        label=f"C4 (stability-first) {MINUS} ESM-2",
        zorder=4,
    )
    ax_b.errorbar(
        x_c2,
        c2_est,
        yerr=c2_err,
        fmt="-o",
        color=NC_PALETTE["fusion"],
        mfc=NC_PALETTE["fusion"],
        mec="white",
        mew=0.55,
        lw=1.45,
        ms=5.4,
        capsize=2.6,
        capthick=0.95,
        elinewidth=1.1,
        label=f"C2 RRF {MINUS} ESM-2",
        zorder=4,
    )

    # Direct exact value labels on all 6 points (zero overlap with bars or each other)
    c4_placements = [
        (0.11, 0.28, "left", "bottom"),
        (0.11, 0.28, "left", "bottom"),
        (-0.12, 0.34, "right", "bottom"),
    ]
    for idx, (xi, yi, (dx, dy, ha, va)) in enumerate(zip(x_c4, c4_est, c4_placements)):
        lbl = f"{_fmt_signed(yi)} pp" if idx == 2 else _fmt_signed(yi)
        ax_b.text(
            xi + dx,
            yi + dy,
            lbl,
            ha=ha,
            va=va,
            fontsize=6.9,
            fontweight="semibold",
            color="#1F3347",
            zorder=5,
        )

    c2_placements = [
        (0.10, -0.32, "left", "top"),     # 24p: below-right
        (-0.10, 0.26, "right", "bottom"), # 14c: above-left (clear of 24p & 8c)
        (0.11, -0.26, "left", "top"),     # 8c:  below-right in open right margin
    ]
    for idx, (xi, yi, (dx, dy, ha, va)) in enumerate(zip(x_c2, c2_est, c2_placements)):
        lbl = f"{_fmt_signed(yi)} pp" if idx == 2 else _fmt_signed(yi)
        ax_b.text(
            xi + dx,
            yi + dy,
            lbl,
            ha=ha,
            va=va,
            fontsize=6.9,
            fontweight="semibold",
            color="#8F3314",
            zorder=5,
        )

    # Compact 2-line rounded annotation card strictly inside lower-left whitespace
    shift_note = (
        "Tier 1 weight: 29.2% \u2192 87.5%\n"
        "Up-weighting Tier 1 lifts C4 only"
    )
    ax_b.text(
        -0.44,
        -6.42,
        shift_note,
        ha="left",
        va="bottom",
        fontsize=6.9,
        linespacing=1.24,
        color=NC_PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.28",
            fc="white",
            ec=NC_PALETTE["border"],
            lw=0.65,
            alpha=0.96,
        ),
        zorder=5,
    )

    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(s_lbls, fontsize=6.9)
    ax_b.set_yticks([-6, -4, -2, 0, 2, 4, 6])
    ax_b.tick_params(axis="y", labelsize=6.9)
    ax_b.set_ylabel(r"$\Delta$ DP-P@24 vs ESM-2 (pp, 95% $t$-CI)", fontsize=7.5, labelpad=3.0)

    leg_b = ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.96,
        fontsize=6.9,
        handlelength=1.45,
        borderpad=0.34,
        labelspacing=0.26,
    )
    leg_b.get_frame().set_linewidth(0.65)
    set_panel_title(ax_b, "B", "Cluster-weighting shift inflates C4", pad=5.0)

    # =========================================================================
    # PANEL C: Four-paradigm single models (5) vs fusions (3)
    # =========================================================================
    single_keys = ["esm2", "if1", "saprot", "thermo", "mpnn"]
    single_lbls = ["ESM-2", "ESM-IF1", "SaProt", "ThermoMPNN", "ProteinMPNN"]
    cfg_keys = ["E1", "E2", "E6"]
    cfg_lbls = ["E1 (+SaProt)", "E2 (+IF1)", "E6 (5 core)"]

    single_vals = [float(fp["single"][k]["dp_p14"]) * 100.0 for k in single_keys]
    cfg_vals = [float(fp["configs"][k]["dp_p14"]) * 100.0 for k in cfg_keys]

    xc_single = np.arange(len(single_keys), dtype=float)
    xc_cfg = np.arange(len(cfg_keys), dtype=float) + len(single_keys) + 0.55
    xc_all = np.concatenate([xc_single, xc_cfg])
    vals_all = single_vals + cfg_vals
    lbls_all = single_lbls + cfg_lbls
    x_div = len(single_keys) - 0.5 + 0.275

    y_c_max = 19.6
    ax_c.set_xlim(-0.62, xc_cfg[-1] + 0.62)
    ax_c.set_ylim(0.0, y_c_max)

    # Subtle group tint bands
    ax_c.axvspan(-0.62, x_div, facecolor="#F7F9FB", edgecolor="none", zorder=0)
    ax_c.axvspan(x_div, xc_cfg[-1] + 0.62, facecolor="#FBF7F4", edgecolor="none", zorder=0)

    # Horizontal gridlines & vertical dashed group separator
    for gy in (4, 8, 12, 16):
        ax_c.axhline(gy, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_c.axvline(x_div, color=NC_PALETTE["muted"], lw=0.80, ls="--", alpha=0.8, zorder=2)

    # ESM-2 reference line
    esm2_ref = single_vals[0]
    ax_c.axhline(esm2_ref, color=NC_PALETTE["esm2"], lw=0.90, ls=":", zorder=2)

    single_cols = [
        (NC_PALETTE["esm2"], "#0E3C5E"),
        (NC_PALETTE["if1"], NC_PALETTE["if1_edge"]),
        (NC_PALETTE["saprot"], NC_PALETTE["saprot_text"]),
        (NC_PALETTE["thermo"], NC_PALETTE["thermo_text"]),
        (NC_PALETTE["mpnn"], "#105944"),
    ]
    cfg_cols = [
        (NC_PALETTE["fusion"], "#7E2E14"),
        (NC_PALETTE["tier1"], "#1F3347"),
        (NC_PALETTE["muted"], "#2D3741"),
    ]

    bar_w = 0.64
    for xi, val, (fc, ec) in zip(xc_single, single_vals, single_cols):
        ax_c.bar(xi, val, width=bar_w, color=fc, edgecolor=ec, linewidth=0.55, alpha=0.94, zorder=3)
    for xi, val, (fc, ec) in zip(xc_cfg, cfg_vals, cfg_cols):
        ax_c.bar(
            xi,
            val,
            width=bar_w,
            color=fc,
            edgecolor=ec,
            linewidth=0.55,
            hatch="///",
            alpha=0.92,
            zorder=3,
        )

    # Exact 1-decimal value labels above bars (subtle halo where dotted ref line crosses)
    for idx, (xi, val) in enumerate(zip(xc_all, vals_all)):
        bg_tint = "#F7F9FB" if idx < len(single_keys) else "#FBF7F4"
        ax_c.text(
            xi,
            val + 0.36,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="semibold" if val == max(vals_all) else "normal",
            color=NC_PALETTE["ink"],
            bbox=dict(boxstyle="square,pad=0.06", fc=bg_tint, ec="none", alpha=0.88),
            zorder=4,
        )

    # Soft top group pills
    ax_c.text(
        float(np.mean(xc_single)),
        18.2,
        "Core models (5)",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#1F3347",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["border"], lw=0.6),
        zorder=5,
    )
    ax_c.text(
        float(np.mean(xc_cfg)),
        18.2,
        "Fusions (3)",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#7E2E14",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E2C7BA", lw=0.6),
        zorder=5,
    )

    ax_c.set_xticks(xc_all)
    ax_c.set_xticklabels(lbls_all, rotation=30, ha="right", rotation_mode="anchor", fontsize=6.9)
    ax_c.set_yticks([0, 4, 8, 12, 16])
    ax_c.tick_params(axis="y", labelsize=6.9)
    ax_c.set_ylabel("14-cluster DP-P@24 (%)", fontsize=7.5, labelpad=3.0)
    set_panel_title(ax_c, "C", "Core 4-paradigm DP-P@24", pad=5.0)

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render refined Nature Communications Supplementary Fig. 7."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "figures/final/figS7_heterogeneity_v2"
        ),
    )
    args = parser.parse_args()
    build_figure(args.results_dir, args.out)


if __name__ == "__main__":
    main()
