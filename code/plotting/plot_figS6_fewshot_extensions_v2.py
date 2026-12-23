"""Supplementary Fig. 6 (v2, Nature Communications editorial polish):
Naive few-shot linear re-ranking failure mechanism & multi-model extension panorama.

Visual DNA matched to `02_benchmark.png`:
  - Exact 183.0 mm double-column width, >= 6.9 pt DejaVu Sans, Type 42 PDF, 300 dpi PNG + graycheck
  - Soft tinted background zones, crisp left-side square grouping brackets, rounded white stat cards
  - Zero hardcoding: all values loaded live from 05_results/ (14-cluster task2_rrf_k_14)
  - Zero text overlap, zero clipping, zero "Supplementary Table" / "Table S" references

Usage:
    python3 plot_figS6_fewshot_extensions_v2.py \
        --results-dir results \
        --out figures/final/figS6_fewshot_extensions_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np

_HERE = Path(__file__).resolve().parent
for cand in [
    _HERE,
    Path("code/plotting"),
]:
    if (cand / "nature_style.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_with_warn,
    save_nature_figure,
    set_panel_title,
)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _wtl(deltas: list[float]) -> tuple[int, int, int]:
    w = sum(1 for d in deltas if d > 1e-9)
    l = sum(1 for d in deltas if d < -1e-9)
    t = len(deltas) - w - l
    return w, t, l


def _draw_bracket(
    fig: plt.Figure,
    ax: plt.Axes,
    x_spine: float,
    x_tip: float,
    y0: float,
    y1: float,
    color: str,
    lw: float = 0.85,
) -> None:
    """Draw a crisp square bracket using figure-x and data-y coordinates (matching 02_benchmark.png)."""
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    xs = [x_tip, x_spine, x_spine, x_tip]
    ys = [y0, y0, y1, y1]
    ax.plot(xs, ys, transform=trans, color=color, lw=lw, clip_on=False, solid_capstyle="butt")


def build_figure(results_dir: Path, out_stem: Path) -> None:
    apply_nature_style()

    fs = _load_json(results_dir / "fewshot_rerank.json")
    cdr = _load_json(results_dir / "cont_dual_ridge.json")
    ep = _load_json(results_dir / "extension_pairs.json")
    ea = _load_json(results_dir / "extra_analyses.json")
    can = _load_json(results_dir / "canonical_results.json")

    # Cross-check canonical B=0 ESM-2 DP-P@24
    esm_b0 = float(get_with_warn(fs["results"]["0"]["esm2_top24"], "cluster_weighted_dp_p24", "fewshot_rerank.json"))
    esm_can = float(get_with_warn(can["strategy_summary_14"]["S_act"], "dp_p", "canonical_results.json"))
    assert abs(esm_b0 - esm_can) < 1e-6, f"ESM-2 B=0 mismatch: {esm_b0} vs {esm_can}"
    c2_b0 = float(get_with_warn(fs["results"]["0"]["c2_top24"], "cluster_weighted_dp_p24", "fewshot_rerank.json"))

    # Exact 183.0 mm double-column figure with generous vertical breathing room
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 168.0 * MM_TO_INCH))

    # Explicit axes coordinates for millimeter-exact gutters & left brackets
    ax_a = fig.add_axes([0.075, 0.455, 0.370, 0.485])
    ax_b = fig.add_axes([0.625, 0.455, 0.358, 0.485])
    ax_c = fig.add_axes([0.242, 0.068, 0.342, 0.295])
    ax_d = fig.add_axes([0.663, 0.068, 0.320, 0.295])

    # High-contrast luminance pair for Panel B (plum vs brighter teal, ~70-level BT.709 separation)
    col_log_b = "#7A2E56"
    col_log_edge = "#4E1B36"
    col_cdr_b = "#2BA884"
    col_cdr_edge = "#13634B"

    # =========================================================================
    # PANEL A: Few-shot re-ranking across Round-1 budgets
    # =========================================================================
    budgets = ["24", "48", "96"]
    x_b0 = 0.0
    x_pos = np.array([1.05, 2.15, 3.25])

    y_esm = [fs["results"][b]["esm2_next24"]["cluster_weighted_dp_p24"] * 100 for b in budgets]
    y_c2 = [fs["results"][b]["c2_next24"]["cluster_weighted_dp_p24"] * 100 for b in budgets]
    y_cdr = [cdr["results"][b]["dp_p24_14cluster"] * 100 for b in budgets]
    y_log = [fs["results"][b]["logistic"]["cluster_weighted_dp_p24"] * 100 for b in budgets]
    y_rid = [fs["results"][b]["ridge"]["cluster_weighted_dp_p24"] * 100 for b in budgets]
    y_pool_r = [fs["pooled_fit_results"][b]["ridge"]["cluster_weighted_dp_p24"] * 100 for b in budgets]
    fallbacks = [int(fs["results"][b]["n_logistic_fallback_one_class"]) for b in budgets]

    x_a_min, x_a_max = -0.40, 3.68
    x_a_div = 0.42
    y_a_min, y_a_max = 5.6, 17.6

    # Soft tinted zone washes (B=0 Round-1 vs Round-2 re-ranking)
    ax_a.axvspan(x_a_min, x_a_div, facecolor="#EEF3F7", edgecolor="none", zorder=0)
    ax_a.axvspan(x_a_div, x_a_max, facecolor="#FAFBFD", edgecolor="none", zorder=0)
    ax_a.axvline(x_a_div, color=NC_PALETTE["muted"], lw=0.75, ls=":", zorder=2)

    ax_a.yaxis.grid(True, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_a.set_axisbelow(True)

    # Zone headers in clean top headroom
    ax_a.text(
        0.5 * (x_a_min + x_a_div), 16.95, "Round-1\n(B = 0)",
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#1F3347", linespacing=1.08, zorder=4,
    )
    ax_a.text(
        0.5 * (x_a_div + x_a_max), 17.05, "Round-2 re-ranking (next-24)",
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color=NC_PALETTE["muted"], zorder=4,
    )

    # B=0 reference points
    ax_a.scatter([x_b0], [esm_b0 * 100], color=NC_PALETTE["esm2"], edgecolors="white",
                 linewidths=0.45, marker="o", s=34, zorder=6)
    ax_a.scatter([x_b0], [c2_b0 * 100], color=NC_PALETTE["fusion"], edgecolors="white",
                 linewidths=0.45, marker="s", s=30, zorder=6)
    ax_a.text(x_b0, esm_b0 * 100 + 0.42, f"{esm_b0 * 100:.1f}%", ha="center", va="bottom",
              fontsize=6.9, fontweight="semibold", color=NC_PALETTE["esm2"], zorder=6)
    ax_a.text(x_b0, c2_b0 * 100 - 0.45, f"{c2_b0 * 100:.1f}%", ha="center", va="top",
              fontsize=6.9, fontweight="semibold", color=NC_PALETTE["fusion"], zorder=6)

    # Round-2 trajectories
    ax_a.plot(x_pos, y_esm, "-o", color=NC_PALETTE["esm2"], lw=1.6, ms=4.6,
              mec="white", mew=0.4, label="ESM-2 next-24", zorder=5)
    ax_a.plot(x_pos, y_c2, "--s", color=NC_PALETTE["fusion"], lw=1.15, ms=3.9,
              mec="white", mew=0.35, label="C2 RRF next-24", zorder=4)
    ax_a.plot(x_pos, y_cdr, "-D", color=NC_PALETTE["mpnn"], lw=1.45, ms=4.1,
              mec="white", mew=0.35, label="Cont. dual Ridge", zorder=5)
    ax_a.plot(x_pos, y_log, "-^", color=NC_PALETTE["saprot_text"], lw=1.25, ms=4.3,
              mec="white", mew=0.35, label="Binary Logistic", zorder=4)
    ax_a.plot(x_pos, y_rid, "-v", color=NC_PALETTE["thermo_text"], lw=1.25, ms=4.3,
              mec="white", mew=0.35, label="Binary Ridge", zorder=4)
    ax_a.plot(x_pos, y_pool_r, ":o", color=NC_PALETTE["muted"], mfc="white",
              mec=NC_PALETTE["muted"], mew=0.95, lw=1.15, ms=4.0,
              label="Pooled Ridge", zorder=3)

    ax_a.set_xticks([x_b0, x_pos[0], x_pos[1], x_pos[2]])
    ax_a.set_xticklabels(
        ["B = 0\n(R1)"] + [f"B = {b}\n({fb}/24 1-cls)" for b, fb in zip(budgets, fallbacks)],
        fontsize=6.9,
    )
    ax_a.set_xlim(x_a_min, x_a_max)
    ax_a.set_ylim(y_a_min, y_a_max)
    ax_a.set_yticks([6, 8, 10, 12, 14, 16])
    ax_a.tick_params(axis="y", labelsize=6.9)
    ax_a.set_ylabel("14-cluster DP-P@24 (%)", fontsize=7.4, labelpad=3.5)

    # Framed compact legend strictly inside Round-2 top headroom (right of x_a_div=0.42)
    leg_a = ax_a.legend(
        loc="upper right",
        bbox_to_anchor=(0.985, 0.912),
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.96,
        columnspacing=0.50,
        handlelength=1.15,
        handletextpad=0.32,
        borderpad=0.30,
        labelspacing=0.28,
    )
    leg_a.get_frame().set_linewidth(0.6)
    set_panel_title(ax_a, "A", "Few-shot re-ranking across Round-1 budgets", pad=5.0, fontsize=8.4)

    # =========================================================================
    # PANEL B: Per-protein Delta DP-P@24 at B = 24 (with left grouping brackets)
    # =========================================================================
    proteins = fs["proteins"]
    r1_pos = fs["results"]["24"]["round1"]["by_protein"]
    esm24_p = fs["results"]["24"]["per_protein_dp_p24"]["esm2_next24"]
    log24_p = fs["results"]["24"]["per_protein_dp_p24"]["logistic"]
    cdr24_p = {p: cdr["results"]["24"]["per_protein"][p]["dp_p24"] for p in proteins}

    fitted = sorted(
        [p for p in proteins if r1_pos[p] > 0],
        key=lambda p: (log24_p[p] - esm24_p[p], cdr24_p[p] - esm24_p[p]),
    )
    fallback = sorted(
        [p for p in proteins if r1_pos[p] == 0],
        key=lambda p: (cdr24_p[p] - esm24_p[p], p),
    )

    # Clean vertical separation gap between Fitted (bottom) and Fallback (top), like 02_benchmark.png
    gap_b = 0.65
    y_fitted = np.arange(len(fitted), dtype=float)
    y_fallback = np.arange(len(fallback), dtype=float) + len(fitted) + gap_b
    sep_y_b = len(fitted) - 0.5 + 0.5 * gap_b

    ordered = fitted + fallback
    y_idx = np.concatenate([y_fitted, y_fallback])

    d_log = np.array([(log24_p[p] - esm24_p[p]) * 100 for p in ordered])
    d_cdr = np.array([(cdr24_p[p] - esm24_p[p]) * 100 for p in ordered])

    lw, lt, ll = _wtl([log24_p[p] - esm24_p[p] for p in fitted])
    cw, ct, cl = _wtl([cdr24_p[p] - esm24_p[p] for p in fitted])

    x_b_min, x_b_max = -33.5, 25.0
    y_b_min = -0.8
    y_b_data_top = float(y_fallback[-1]) + 0.55
    y_b_max = float(y_fallback[-1]) + 2.65  # dedicated top headroom for legend

    # Soft zone washes:
    #   Upper zone (fallback): soft neutral gray
    #   Lower zone (fitted): pale warm negative wash (x < 0) & pale cool positive wash (x > 0)
    ax_b.axhspan(sep_y_b, y_b_max, facecolor="#F3F5F8", edgecolor="none", zorder=0)
    ax_b.add_patch(
        mpatches.Rectangle(
            (x_b_min, y_b_min), 0.0 - x_b_min, sep_y_b - y_b_min,
            facecolor="#FAF4EE", edgecolor="none", zorder=0,
        )
    )
    ax_b.add_patch(
        mpatches.Rectangle(
            (0.0, y_b_min), x_b_max - 0.0, sep_y_b - y_b_min,
            facecolor="#EFF5F2", edgecolor="none", zorder=0,
        )
    )

    # Subtle vertical reference gridlines (stopped cleanly below top legend headroom)
    for gx in (-30, -20, -10, 10, 20):
        ax_b.plot([gx, gx], [y_b_min, y_b_data_top], color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_b.plot([0.0, 0.0], [y_b_min, y_b_data_top], color=NC_PALETTE["ink"], lw=0.80, zorder=3)
    ax_b.axhline(sep_y_b, color=NC_PALETTE["muted"], lw=0.75, ls=":", zorder=3)

    # Grouped horizontal bars with crisp outlines & high grayscale separation
    bar_h = 0.36
    ax_b.barh(
        y_idx - bar_h / 2, d_log, height=bar_h,
        color=col_log_b, edgecolor=col_log_edge, lw=0.40,
        alpha=0.95, label="Binary Logistic (1-cls = 0)", zorder=4,
    )
    ax_b.barh(
        y_idx + bar_h / 2, d_cdr, height=bar_h,
        color=col_cdr_b, edgecolor=col_cdr_edge, lw=0.40,
        alpha=0.95, label="Cont. dual Ridge", zorder=4,
    )

    ax_b.set_yticks(y_idx)
    ax_b.set_yticklabels([f"{p} ({r1_pos[p]})" for p in ordered], fontsize=6.9)
    for tick_txt, p in zip(ax_b.get_yticklabels(), ordered):
        if r1_pos[p] == 0:
            tick_txt.set_color(NC_PALETTE["muted"])
        else:
            tick_txt.set_color(NC_PALETTE["ink"])

    ax_b.set_xlim(x_b_min, x_b_max)
    ax_b.set_ylim(y_b_min, y_b_max)
    ax_b.set_xticks([-30, -20, -10, 0, 10, 20])
    ax_b.tick_params(axis="x", labelsize=6.9)
    ax_b.set_xlabel(r"$\Delta$ DP-P@24 vs ESM-2 next-24 at $B = 24$ (pp)", fontsize=7.4, labelpad=3.5)

    # Compact legend in dedicated top headroom above PRKN (zero bar or axis-line overlap)
    leg_b = ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 0.992),
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.97,
        columnspacing=0.65,
        handlelength=1.10,
        handletextpad=0.35,
        borderpad=0.28,
    )
    leg_b.get_frame().set_linewidth(0.6)

    # Rounded framed stat cards strictly inside open whitespace (never crossing x=0):
    #   Upper-right (open positive whitespace beside KSR1–SOS2 in fallback zone): Cont. Ridge W/T/L
    #   Lower-left (open negative whitespace beside PTEN–NUDT15 in fitted zone): Logistic W/T/L
    ax_b.text(
        23.6, float(y_fallback[4]),
        f"Cont. Ridge:\n{cw}+ / {ct}= / {cl}\u2212",
        ha="right", va="center", fontsize=6.9, fontweight="semibold",
        color=col_cdr_edge, linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col_cdr_b, lw=0.75),
        zorder=6,
    )
    ax_b.text(
        -32.2, float(y_fitted[4]) + 0.35,
        f"Logistic:\n{lw}+ / {lt}= / {ll}\u2212",
        ha="left", va="center", fontsize=6.9, fontweight="semibold",
        color=col_log_edge, linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=col_log_b, lw=0.75),
        zorder=6,
    )

    # Left-side grouping brackets for Panel B (matching 02_benchmark.png)
    trans_b = blended_transform_factory(fig.transFigure, ax_b.transData)
    x_b_spine = 0.514
    x_b_tip = 0.522
    x_b_txt = 0.488

    _draw_bracket(
        fig, ax_b,
        x_spine=x_b_spine, x_tip=x_b_tip,
        y0=float(y_fallback[0]) - 0.35, y1=float(y_fallback[-1]) + 0.35,
        color=NC_PALETTE["muted"], lw=0.95,
    )
    ax_b.text(
        x_b_txt, 0.5 * (float(y_fallback[0]) + float(y_fallback[-1])),
        f"Zero-hit fallback\n(n = {len(fallback)}, 0 R1 hits)",
        transform=trans_b, ha="center", va="center", rotation=90,
        fontsize=6.9, fontweight="semibold", color=NC_PALETTE["muted"],
        linespacing=1.08, clip_on=False,
    )

    _draw_bracket(
        fig, ax_b,
        x_spine=x_b_spine, x_tip=x_b_tip,
        y0=float(y_fitted[0]) - 0.35, y1=float(y_fitted[-1]) + 0.35,
        color=NC_PALETTE["tier1"], lw=0.95,
    )
    ax_b.text(
        x_b_txt, 0.5 * (float(y_fitted[0]) + float(y_fitted[-1])),
        f"Fitted proteins\n(n = {len(fitted)}, ≥1 R1 hit)",
        transform=trans_b, ha="center", va="center", rotation=90,
        fontsize=6.9, fontweight="semibold", color="#1F3347",
        linespacing=1.08, clip_on=False,
    )

    set_panel_title(ax_b, "B", "Per-protein deltas at B = 24 (R1 hits)", pad=5.0, fontsize=8.4)

    # =========================================================================
    # PANEL C: Exploratory 2-/3-model fusions & RRF-k sensitivity (14-cluster)
    # =========================================================================
    rrf_k_14 = ea["task2_rrf_k_14"]["by_k"]
    fusions = ep["fusions"]

    rows_rrf = [
        ("C2 RRF (k=20)", rrf_k_14["20"]["C2_minus_ESM"]["estimate"] * 100,
         [x * 100 for x in rrf_k_14["20"]["C2_minus_ESM"]["ci95_t"]], NC_PALETTE["fusion"], None),
        ("C2 RRF (k=60, primary)", rrf_k_14["60"]["C2_minus_ESM"]["estimate"] * 100,
         [x * 100 for x in rrf_k_14["60"]["C2_minus_ESM"]["ci95_t"]], NC_PALETTE["fusion"], None),
        ("C2 RRF (k=100)", rrf_k_14["100"]["C2_minus_ESM"]["estimate"] * 100,
         [x * 100 for x in rrf_k_14["100"]["C2_minus_ESM"]["ci95_t"]], NC_PALETTE["fusion"], None),
    ]
    rows_fus = [
        ("RRF2 (ESM-2+MPNN)", fusions["rrf2_esm2_mpnn"]["delta_vs_esm2"]["estimate_pp"],
         fusions["rrf2_esm2_mpnn"]["delta_vs_esm2"]["ci_t_pp"], NC_PALETTE["mpnn"], None),
        ("RRF3 (all 3 models)", fusions["rrf3_esm2_mpnn_thermompnn"]["delta_vs_esm2"]["estimate_pp"],
         fusions["rrf3_esm2_mpnn_thermompnn"]["delta_vs_esm2"]["ci_t_pp"], NC_PALETTE["tier1"], None),
        ("LOCO2 (ESM-2+MPNN)", fusions["loco2_esm2_mpnn"]["delta_vs_esm2"]["estimate_pp"],
         fusions["loco2_esm2_mpnn"]["delta_vs_esm2"]["ci_t_pp"], NC_PALETTE["esm2"],
         (fusions["loco2_esm2_mpnn"]["in_sample_oracle_dp_p_14"] - esm_b0) * 100),
        ("LOCO3 (all 3 models)", fusions["loco3_esm2_mpnn_thermompnn"]["delta_vs_esm2"]["estimate_pp"],
         fusions["loco3_esm2_mpnn_thermompnn"]["delta_vs_esm2"]["ci_t_pp"], NC_PALETTE["esm2"],
         (fusions["loco3_esm2_mpnn_thermompnn"]["in_sample_oracle_dp_p_14"] - esm_b0) * 100),
    ]

    # Top-down y-positions with a clean group gap between RRF-k ablation and 2-/3-model fusions
    gap_c = 0.55
    y_fus = np.arange(len(rows_fus), dtype=float)[::-1]
    y_rrf = np.arange(len(rows_rrf), dtype=float)[::-1] + len(rows_fus) + gap_c
    sep_y_c = len(rows_fus) - 0.5 + 0.5 * gap_c

    all_rows_c = rows_rrf + rows_fus
    yc = np.concatenate([y_rrf, y_fus])

    x_c_min, x_c_max = -6.2, 10.4
    y_c_min = -0.65
    y_c_data_top = float(y_rrf[0]) + 0.55
    y_c_max = float(y_rrf[0]) + 1.75  # dedicated top headroom for legend

    # Soft tinted background washes
    ax_c.axvspan(x_c_min, 5.0, facecolor="#FAFBFD", edgecolor="none", zorder=0)
    ax_c.axvspan(5.0, x_c_max, facecolor=NC_PALETTE["warn_wash"], edgecolor="none", zorder=0)

    # Vertical grid & reference lines stopped cleanly below legend headroom
    for gx in (-5.0, -2.5, 2.5, 7.5, 10.0):
        ax_c.plot([gx, gx], [y_c_min, y_c_data_top], color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_c.plot([0.0, 0.0], [y_c_min, y_c_data_top], color=NC_PALETTE["ink"], lw=0.80, zorder=2)
    ax_c.plot([5.0, 5.0], [y_c_min, y_c_data_top], color=NC_PALETTE["mpnn"], lw=0.95, ls="--", zorder=2)
    ax_c.axhline(sep_y_c, color=NC_PALETTE["muted"], lw=0.70, ls=":", zorder=2)

    # Clear +5 pp bar label inside warm zone, cleanly below legend headroom
    ax_c.text(
        5.30, float(y_rrf[0]) + 0.02, "+5 pp threshold",
        ha="left", va="center", fontsize=6.9, fontweight="semibold",
        color=NC_PALETTE["mpnn"], zorder=5,
    )

    for (lbl, est, ci, col, oracle), y in zip(all_rows_c, yc):
        ax_c.plot([ci[0], ci[1]], [y, y], color=col, lw=1.65, solid_capstyle="round", zorder=3)
        ax_c.scatter([est], [y], color=col, edgecolors="white", linewidths=0.4, s=30, zorder=4)
        if oracle is not None:
            ax_c.plot([est, oracle], [y, y], color=NC_PALETTE["thermo_text"], lw=0.9, ls=":", zorder=2)
            ax_c.scatter(
                [oracle], [y], fc="white", ec=NC_PALETTE["thermo_text"],
                lw=1.15, marker="D", s=28, zorder=5,
            )

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r[0] for r in all_rows_c], fontsize=6.9)
    ax_c.set_xlim(x_c_min, x_c_max)
    ax_c.set_ylim(y_c_min, y_c_max)
    ax_c.set_xticks([-5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0])
    ax_c.tick_params(axis="x", labelsize=6.9)
    ax_c.set_xlabel(r"14-cluster $\Delta$ DP-P@24 vs ESM-2 (pp, 95% $t$-CI)", fontsize=7.4, labelpad=3.5)

    # Compact legend strictly inside Panel C top headroom (never overhanging left spine)
    h_oos = mlines.Line2D([], [], color=NC_PALETTE["esm2"], marker="o", ms=4.3, lw=1.35, label="Out-of-sample (95% CI)")
    h_ora = mlines.Line2D([], [], color=NC_PALETTE["thermo_text"], mfc="white", marker="D",
                          ms=4.1, lw=0.95, ls=":", label="In-sample oracle")
    leg_c = ax_c.legend(
        handles=[h_oos, h_ora],
        loc="upper center",
        bbox_to_anchor=(0.505, 0.992),
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.97,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.32,
        borderpad=0.25,
    )
    leg_c.get_frame().set_linewidth(0.6)

    # Left-side grouping brackets for Panel C
    trans_c = blended_transform_factory(fig.transFigure, ax_c.transData)
    x_c_spine = 0.056
    x_c_tip = 0.064
    x_c_txt = 0.030

    _draw_bracket(
        fig, ax_c,
        x_spine=x_c_spine, x_tip=x_c_tip,
        y0=float(y_rrf[-1]) - 0.30, y1=float(y_rrf[0]) + 0.30,
        color=NC_PALETTE["fusion"], lw=0.95,
    )
    ax_c.text(
        x_c_txt, 0.5 * (float(y_rrf[-1]) + float(y_rrf[0])),
        "RRF-k\nsensitivity",
        transform=trans_c, ha="center", va="center", rotation=90,
        fontsize=6.9, fontweight="semibold", color=NC_PALETTE["fusion"],
        linespacing=1.05, clip_on=False,
    )

    _draw_bracket(
        fig, ax_c,
        x_spine=x_c_spine, x_tip=x_c_tip,
        y0=float(y_fus[-1]) - 0.30, y1=float(y_fus[0]) + 0.30,
        color=NC_PALETTE["tier1"], lw=0.95,
    )
    ax_c.text(
        x_c_txt, 0.5 * (float(y_fus[-1]) + float(y_fus[0])),
        "2-/3-model\nfusions",
        transform=trans_c, ha="center", va="center", rotation=90,
        fontsize=6.9, fontweight="semibold", color="#1F3347",
        linespacing=1.05, clip_on=False,
    )

    set_panel_title(ax_c, "C", "Exploratory 2-/3-model fusions & RRF-k", pad=5.0, fontsize=8.4)

    # =========================================================================
    # PANEL D: LOOCV Regularization Shrinkage in Continuous Dual Ridge
    # =========================================================================
    xb = np.arange(len(budgets), dtype=float)
    w_bar = 0.30
    bar_off = 0.205  # clean center gap between Abundance and Activity bars
    ab_ceil, ab_high, act_ceil, act_high = [], [], [], []
    ab_n_tot, act_n_tot = [], []
    n_total_proteins = 24

    for b in budgets:
        pp = cdr["results"][b]["per_protein"]
        n_p = len(pp)
        n_total_proteins = n_p
        ab_alphas = [pp[g]["alpha_ab"] for g in pp]
        act_alphas = [pp[g]["alpha_act"] for g in pp]
        c_ab_ceil = sum(1 for a in ab_alphas if a >= 1e4 - 1e-6)
        c_ab_high = sum(1 for a in ab_alphas if 100.0 <= a < 1e4 - 1e-6)
        c_act_ceil = sum(1 for a in act_alphas if a >= 1e4 - 1e-6)
        c_act_high = sum(1 for a in act_alphas if 100.0 <= a < 1e4 - 1e-6)
        ab_ceil.append(c_ab_ceil / n_p * 100.0)
        ab_high.append(c_ab_high / n_p * 100.0)
        act_ceil.append(c_act_ceil / n_p * 100.0)
        act_high.append(c_act_high / n_p * 100.0)
        ab_n_tot.append(c_ab_ceil + c_ab_high)
        act_n_tot.append(c_act_ceil + c_act_high)

    ax_d.set_facecolor("#FAFBFD")
    ax_d.yaxis.grid(True, color="#D8DEE6", lw=0.45, ls=":", zorder=0)
    ax_d.set_axisbelow(True)

    ax_d.bar(
        xb - bar_off, ab_ceil, width=w_bar,
        color=NC_PALETTE["tier1"], edgecolor="#1F3347", lw=0.45,
        label=r"Abund. ($\alpha=10^4$)", zorder=3,
    )
    ax_d.bar(
        xb - bar_off, ab_high, width=w_bar, bottom=ab_ceil,
        color=NC_PALETTE["if1"], edgecolor=NC_PALETTE["if1_edge"], lw=0.45,
        label=r"Abund. ($10^2\leq\alpha<10^4$)", zorder=3,
    )
    ax_d.bar(
        xb + bar_off, act_ceil, width=w_bar,
        color=NC_PALETTE["fusion"], edgecolor="#7E2E14", lw=0.45,
        label=r"Act. ($\alpha=10^4$)", zorder=3,
    )
    ax_d.bar(
        xb + bar_off, act_high, width=w_bar, bottom=act_ceil,
        color=NC_PALETTE["thermo"], edgecolor=NC_PALETTE["thermo_text"], lw=0.45,
        label=r"Act. ($10^2\leq\alpha<10^4$)", zorder=3,
    )

    for i in range(len(budgets)):
        tot_ab = ab_ceil[i] + ab_high[i]
        tot_act = act_ceil[i] + act_high[i]
        ax_d.text(
            xb[i] - bar_off, tot_ab + 2.2,
            f"{ab_n_tot[i]}/{n_total_proteins}",
            ha="center", va="bottom", fontsize=6.9,
            color="#1F3347", zorder=5,
        )
        ax_d.text(
            xb[i] + bar_off, tot_act + 2.2,
            f"{act_n_tot[i]}/{n_total_proteins}",
            ha="center", va="bottom", fontsize=6.9,
            color="#7E2E14", zorder=5,
        )

    ax_d.set_xticks(xb)
    ax_d.set_xticklabels([f"B = {b}" for b in budgets], fontsize=6.9)
    ax_d.set_xlim(-0.62, len(budgets) - 0.38)
    ax_d.set_ylim(0, 112)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.tick_params(axis="y", labelsize=6.9)
    ax_d.set_ylabel("Proteins with strong shrinkage (%)", fontsize=7.4, labelpad=3.0)

    # Compact 2x2 framed legend strictly inside Panel D top headroom (above 16/24 @ 66.7%)
    leg_d = ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.505, 0.992),
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.97,
        columnspacing=0.45,
        handlelength=0.95,
        handletextpad=0.28,
        borderpad=0.25,
        labelspacing=0.26,
    )
    leg_d.get_frame().set_linewidth(0.6)

    set_panel_title(ax_d, "D", "LOOCV shrinkage (dual Ridge)", pad=5.0, fontsize=8.4)

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Nature Communications polished Supplementary Fig. 6 (v2)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/final/figS6_fewshot_extensions_v2"),
    )
    args = parser.parse_args()
    build_figure(args.results_dir, args.out)


if __name__ == "__main__":
    main()
