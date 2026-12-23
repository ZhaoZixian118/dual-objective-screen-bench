"""Supplementary Fig. 5 (NC) / Figure S5 (ACS):
14-specification multiverse robustness and Pareto hypervolume objective reversal.

Visual DNA aligned with Nature Communications `02_benchmark.png`:
  - 183.0 mm double-column width, >= 6.9 pt DejaVu Sans, Type 42 vector PDF, 300 dpi PNG + graycheck
  - Soft tinted background washes, left hierarchical square brackets, rounded white stat cards
  - Zero hardcoded numbers: all values loaded live from 05_results/*.json (SHP2 aggregate-only)

Usage:
    python3 plot_figS5_multiverse_hv_v2.py \
        --results-dir results \
        --out figures/final/figS5_multiverse_hv_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np

_HERE = Path(__file__).resolve().parent
for cand in [_HERE, Path("code/plotting")]:
    if (cand / "nature_style.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))
        break

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    save_nature_figure,
    set_panel_title,
)


def _load(p: Path) -> dict[str, Any]:
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format signed number with proper Unicode minus sign."""
    if val >= 0:
        return f"+{val:.{decimals}f}"
    return f"\u2212{abs(val):.{decimals}f}"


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

    can = _load(results_dir / "canonical_results.json")
    strict = _load(results_dir / "strict_canonical.json")
    ea = _load(results_dir / "extra_analyses.json")
    hv = _load(results_dir / "hv_full.json")
    mde = _load(results_dir / "mde.json")
    mega = _load(results_dir / "megascale_audit_202612.json")

    # =========================================================================
    # Load 14 multiverse specifications grouped into 4 conceptual families
    # =========================================================================
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []

    # Group 1: Weighting (3)
    p14 = can["primary"]["cluster14"]
    c4_14 = can["c4"]["cluster14"]
    p8 = can["primary"]["cluster8"]
    c4_8 = can["c4"]["cluster8"]
    p24 = can["primary"]["cluster24"]
    c4_24 = can["c4"]["cluster24"]
    groups.append((
        "Weighting\n(3)",
        NC_PALETTE["tier1"],
        [
            {
                "label": "Primary (14c, P80, k=60)",
                "c2": p14["estimate"] * 100.0,
                "c2_ci": [x * 100.0 for x in p14["ci_t"]],
                "c4": c4_14["estimate"] * 100.0,
                "c4_ci": [x * 100.0 for x in c4_14["ci_t"]],
                "is_primary": True,
            },
            {
                "label": "Platform-level (8c, P80)",
                "c2": p8["estimate"] * 100.0,
                "c2_ci": [x * 100.0 for x in p8["ci_t"]],
                "c4": c4_8["estimate"] * 100.0,
                "c4_ci": [x * 100.0 for x in c4_8["ci_t"]],
                "is_primary": False,
            },
            {
                "label": "Equal protein wt (24p)",
                "c2": p24["estimate"] * 100.0,
                "c2_ci": [x * 100.0 for x in p24["ci_t"]],
                "c4": c4_24["estimate"] * 100.0,
                "c4_ci": [x * 100.0 for x in c4_24["ci_t"]],
                "is_primary": False,
            },
        ],
    ))

    # Group 2: Thresholds (4)
    thr_rows: list[dict[str, Any]] = []
    for thr in ("P70", "P90"):
        t2 = can["threshold_sensitivity"][thr]["C2"]["cluster14"]
        t4 = can["threshold_sensitivity"][thr]["C4"]["cluster14"]
        thr_rows.append({
            "label": f"{thr} threshold (14c)",
            "c2": t2["estimate"] * 100.0,
            "c2_ci": [x * 100.0 for x in t2["ci_t"]],
            "c4": t4["estimate"] * 100.0,
            "c4_ci": [x * 100.0 for x in t4["ci_t"]],
            "is_primary": False,
        })
    for s_key, s_lbl in (("WT_anchored", "WT-anchored (14c)"), ("P80_WT", "P80 + WT (14c)")):
        s2 = strict["comparisons"][f"{s_key}|C2_minus_S_act|cluster14"]
        s4 = strict["comparisons"][f"{s_key}|C4_minus_S_act|cluster14"]
        thr_rows.append({
            "label": s_lbl,
            "c2": s2["estimate"] * 100.0,
            "c2_ci": [x * 100.0 for x in s2["ci_t"]],
            "c4": s4["estimate"] * 100.0,
            "c4_ci": [x * 100.0 for x in s4["ci_t"]],
            "is_primary": False,
        })
    groups.append(("Thresholds\n(4)", NC_PALETTE["tier2_edge"], thr_rows))

    # Group 3: RRF-k (2)
    rrf_rows: list[dict[str, Any]] = []
    for k_str in ("20", "100"):
        rk = ea["task2_rrf_k_14"]["by_k"][k_str]["C2_minus_ESM"]
        rrf_rows.append({
            "label": f"RRF damping k = {k_str}",
            "c2": rk["estimate"] * 100.0,
            "c2_ci": [x * 100.0 for x in rk["ci95_t"]],
            "c4": np.nan,
            "c4_ci": [np.nan, np.nan],
            "is_primary": False,
        })
    groups.append(("RRF-k\n(2)", NC_PALETTE["muted"], rrf_rows))

    # Group 4: Subgroups (5) — includes MegaScale audit excl. GRB2 (23p / 14c)
    sub_rows: list[dict[str, Any]] = []
    _cs = ea["task1_subsets"]["coupling_sign"]
    _n_pos, _n_neg = _cs["positive"]["n_genes"], _cs["negative"]["n_genes"]
    for lbl, sub_obj in (
        ("Tier 1 catalytic (n=7)", ea["task1_subsets"]["tier1_only"]),
        ("Excl. non-catalytic (n=19)", ea["task1_subsets"]["exclude_noncatalytic"]),
        (f"Positive \u03c1 only (n={_n_pos})", _cs["positive"]),
        (f"Negative \u03c1 only (n={_n_neg})", _cs["negative"]),
    ):
        d2 = sub_obj["C2_minus_ESM"]
        d4 = sub_obj["C4_minus_ESM"]
        sub_rows.append({
            "label": lbl,
            "c2": d2["estimate"] * 100.0,
            "c2_ci": [x * 100.0 for x in d2["ci95_t"]],
            "c4": d4["estimate"] * 100.0,
            "c4_ci": [x * 100.0 for x in d4["ci95_t"]],
            "is_primary": False,
        })
    mg2 = mega["recomputed_contrast"]["mmseqs_high_confidence"]
    sub_rows.append({
        "label": "Excl. GRB2 (23p / 14c)",
        "c2": mg2["delta_dp_p"] * 100.0,
        "c2_ci": [x * 100.0 for x in mg2["ci_t_95"]],
        "c4": np.nan,
        "c4_ci": [np.nan, np.nan],
        "is_primary": False,
    })
    groups.append(("Subgroups\n(5)", "#486581", sub_rows))

    # Compute grouped top-down y coordinates (matching 02_benchmark.png rhythm)
    flat_rows: list[dict[str, Any]] = []
    y_coords: list[float] = []
    group_spans: list[tuple[str, str, float, float]] = []
    divider_ys: list[float] = []

    y_cur = 0.0
    for gi, (g_name, g_col, g_rows) in enumerate(groups):
        y_start = y_cur
        for ri, rec in enumerate(g_rows):
            flat_rows.append(rec)
            y_coords.append(y_cur)
            if ri < len(g_rows) - 1:
                y_cur += 1.0
        y_end = y_cur
        group_spans.append((g_name, g_col, y_start, y_end))
        if gi < len(groups) - 1:
            divider_ys.append(y_end + 0.72)
            y_cur = y_end + 1.44

    y_arr = np.asarray(y_coords, dtype=float)
    mde_c2 = float(mde["primary_C2_minus_S_act"]["cluster14"]["mde_pp"])
    n_specs = len(flat_rows)
    n_c2_pos = sum(1 for r in flat_rows if r["c2"] > 0.0)
    n_c4_avail = sum(1 for r in flat_rows if np.isfinite(r["c4"]))
    n_c4_sig = sum(1 for r in flat_rows if np.isfinite(r["c4"]) and r["c4_ci"][0] > 0.0)

    # =========================================================================
    # Build 183.0 mm x 154.0 mm Nature Communications figure
    # =========================================================================
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 154.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.26, 1.00],
        height_ratios=[1.08, 0.92],
        left=0.262,
        right=0.985,
        top=0.945,
        bottom=0.068,
        wspace=0.27,
        hspace=0.33,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # =========================================================================
    # PANEL A: 14-specification multiverse forest plot
    # =========================================================================
    x_a_min, x_a_max = -8.6, 8.9
    y_top_lim = -1.45
    y_bot_lim = y_arr[-1] + 4.25  # dedicated bottom headroom for 2-line stat card + legend

    ax_a.set_xlim(x_a_min, x_a_max)
    ax_a.set_ylim(y_bot_lim, y_top_lim)
    ax_a.set_axisbelow(True)

    # Soft background zone washes (inspired by 02_benchmark.png)
    ax_a.axvspan(x_a_min, 0.0, facecolor="#FAF8F5", edgecolor="none", zorder=0)
    ax_a.axvspan(-mde_c2, mde_c2, facecolor="#EDF1F5", edgecolor="none", zorder=0.2)
    ax_a.axvspan(5.0, x_a_max, facecolor=NC_PALETTE["warn_wash"], edgecolor="none", zorder=0.2)

    # Subtle vertical gridlines & reference lines
    for gx in (-8, -6, -4, -2, 2, 4, 6, 8):
        ax_a.axvline(gx, color="#DCE3EB", lw=0.45, ls=":", zorder=0.6)
    ax_a.axvline(-mde_c2, color=NC_PALETTE["muted"], lw=0.65, ls=":", zorder=1.2)
    ax_a.axvline(mde_c2, color=NC_PALETTE["muted"], lw=0.65, ls=":", zorder=1.2)
    ax_a.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=1.5)
    ax_a.axvline(5.0, color="#B86B24", lw=0.95, ls="--", zorder=1.5)

    # Dedicated top headroom zone headers (zero overlap with data rows or vertical lines)
    y_hdr = -0.88
    ax_a.text(
        0.0,
        y_hdr,
        f"\u00b1MDE (\u00b1{mde_c2:.2f} pp)",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["muted"],
        zorder=4,
    )
    ax_a.text(
        7.05,
        y_hdr,
        "+5 pp threshold",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#9E5118",
        zorder=4,
    )

    # Subtle horizontal group dividers
    for dy in divider_ys:
        ax_a.axhline(dy, color="#CBD4DF", lw=0.70, ls=":", zorder=1.0)

    # Primary row highlight band
    ax_a.axhspan(y_arr[0] - 0.46, y_arr[0] + 0.46, facecolor=NC_PALETTE["esm2_tint"], alpha=0.78, zorder=0.5)

    # Forest intervals and markers (100% unobstructed across all 14 rows)
    c2_col = NC_PALETTE["fusion"]
    c4_col = NC_PALETTE["thermo_text"]
    dy_off = 0.16

    for rec, y in zip(flat_rows, y_arr):
        y_c2 = y - dy_off if np.isfinite(rec["c4"]) else y
        ax_a.plot(
            [rec["c2_ci"][0], rec["c2_ci"][1]],
            [y_c2, y_c2],
            color=c2_col,
            lw=1.35,
            solid_capstyle="round",
            zorder=3,
        )
        ax_a.scatter(
            [rec["c2"]],
            [y_c2],
            color=c2_col,
            edgecolor="white",
            linewidths=0.45,
            s=28,
            marker="o",
            zorder=4,
        )
        if np.isfinite(rec["c4"]):
            y_c4 = y + dy_off
            ax_a.plot(
                [rec["c4_ci"][0], rec["c4_ci"][1]],
                [y_c4, y_c4],
                color=c4_col,
                lw=1.10,
                solid_capstyle="round",
                zorder=2.5,
            )
            ax_a.scatter(
                [rec["c4"]],
                [y_c4],
                facecolor="white",
                edgecolor=c4_col,
                linewidths=1.05,
                s=22,
                marker="D",
                zorder=3.8,
            )

    # Y-axis labels (bold Primary row for visual hierarchy)
    ax_a.set_yticks(y_arr)
    ax_a.set_yticklabels([r["label"] for r in flat_rows], fontsize=6.9)
    for tick_txt, rec in zip(ax_a.get_yticklabels(), flat_rows):
        if rec["is_primary"]:
            tick_txt.set_fontweight("semibold")
            tick_txt.set_color("#16324F")
        else:
            tick_txt.set_color(NC_PALETTE["ink"])

    ax_a.set_xticks([-8, -6, -4, -2, 0, 2, 4, 6, 8])
    ax_a.tick_params(axis="x", labelsize=6.9)
    ax_a.set_xlabel(r"$\Delta$ DP-P@24 vs ESM-2 (pp, 95% $t$-CI)", fontsize=7.5, labelpad=3.5)
    set_panel_title(ax_a, "A", "Sensitivity across 14 specifications", pad=5.0)

    # Dedicated bottom headroom: sleek single-line rounded stat pill ABOVE the 2-row legend
    stat_text = (
        f"80%-power MDE = {mde_c2:.2f} pp\n"
        f"C2: {n_c2_pos}/{n_specs} positive  \u00b7  C4: {n_c4_sig}/{n_c4_avail} CI > 0"
    )
    ax_a.text(
        0.50,
        y_arr[-1] + 1.55,
        stat_text,
        transform=blended_transform_factory(ax_a.transAxes, ax_a.transData),
        ha="center",
        va="center",
        fontsize=6.9,
        linespacing=1.20,
        color=NC_PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.75,
        ),
        zorder=6,
    )

    leg_handles_a = [
        Line2D(
            [0], [0],
            color=c2_col, lw=1.35, marker="o", ms=5.0,
            markerfacecolor=c2_col, markeredgecolor="white", markeredgewidth=0.45,
            label="C2 RRF \u2212 ESM-2 (preregistered)",
        ),
        Line2D(
            [0], [0],
            color=c4_col, lw=1.10, marker="D", ms=4.5,
            markerfacecolor="white", markeredgecolor=c4_col, markeredgewidth=1.05,
            label="C4 filter \u2212 ESM-2 (exploratory)",
        ),
    ]
    leg_a = ax_a.legend(
        handles=leg_handles_a,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.010),
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.97,
        fontsize=6.9,
        handlelength=1.6,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.26,
    )
    leg_a.get_frame().set_linewidth(0.65)

    # Left hierarchical grouping brackets (Figure-X x Data-Y, matching 02_benchmark.png)
    trans_fig_data = blended_transform_factory(fig.transFigure, ax_a.transData)
    x_brk_spine = 0.052
    x_brk_tip = 0.060
    x_brk_txt = 0.025

    for g_name, g_col, gy0, gy1 in group_spans:
        _draw_bracket(
            fig,
            ax_a,
            x_spine=x_brk_spine,
            x_tip=x_brk_tip,
            y0=gy0 - 0.32,
            y1=gy1 + 0.32,
            color=g_col,
            lw=0.90,
        )
        ax_a.text(
            x_brk_txt,
            0.5 * (gy0 + gy1),
            g_name,
            transform=trans_fig_data,
            ha="center",
            va="center",
            rotation=90,
            fontsize=6.9,
            fontweight="semibold",
            color=g_col,
            linespacing=1.02,
            clip_on=False,
        )

    # =========================================================================
    # PANEL B: B=24 Objective Reversal (14-cluster DP-P@24 vs Normalized Pareto HV)
    # =========================================================================
    strats = ["S_act", "S_stb", "C1", "C2", "C3", "C4", "C5"]
    s_labels = {
        "S_act": "ESM-2",
        "S_stb": "ThermoMPNN",
        "C1": "C1 z-score",
        "C2": "C2 RRF",
        "C3": "C3 Pareto",
        "C4": "C4 filter",
        "C5": "C5 ESM-2-first",
    }
    s_colors = {
        "S_act": NC_PALETTE["esm2"],
        "S_stb": NC_PALETTE["thermo_text"],
        "C1": NC_PALETTE["muted"],
        "C2": NC_PALETTE["fusion"],
        "C3": NC_PALETTE["saprot_text"],
        "C4": NC_PALETTE["tier1"],
        "C5": NC_PALETTE["mpnn"],
    }
    s_markers = {
        "S_act": "o",
        "S_stb": "^",
        "C1": "v",
        "C2": "s",
        "C3": "P",
        "C4": "D",
        "C5": "o",
    }

    dp_map = {s: can["strategy_summary_14"][s]["dp_p"] * 100.0 for s in strats}
    hv_map = {s: float(hv["aggregate"]["cluster14"]["24"][s]) for s in strats}
    esm_dp, esm_hv = dp_map["S_act"], hv_map["S_act"]
    n_joint_win = sum(
        1 for s in strats if s != "S_act" and dp_map[s] > esm_dp and hv_map[s] > esm_hv
    )

    x_b_min, x_b_max = 5.0, 17.4
    y_b_min, y_b_max = 0.398, 0.478
    ax_b.set_xlim(x_b_min, x_b_max)
    ax_b.set_ylim(y_b_min, y_b_max)
    ax_b.set_axisbelow(True)

    # Soft quadrant background washes anchored on ESM-2
    ax_b.fill_between([esm_dp, x_b_max], esm_hv, y_b_max, facecolor=NC_PALETTE["pos_wash"], zorder=0)
    ax_b.fill_between([x_b_min, esm_dp], esm_hv, y_b_max, facecolor="#F8F5FA", zorder=0)
    ax_b.fill_between([esm_dp, x_b_max], y_b_min, esm_hv, facecolor="#F4F7FA", zorder=0)

    # Subtle grid and ESM-2 crosshair
    ax_b.grid(True, color="#DCE3EB", lw=0.45, ls=":", zorder=0.5)
    ax_b.axvline(esm_dp, color=NC_PALETTE["esm2"], lw=0.80, ls="--", alpha=0.85, zorder=1.2)
    ax_b.axhline(esm_hv, color=NC_PALETTE["esm2"], lw=0.80, ls="--", alpha=0.85, zorder=1.2)

    # Target quadrant label (strictly centered inside open top-right green zone, clear of dashed line)
    ax_b.text(
        17.15,
        0.4735,
        f"Jointly\nsuperior\n({n_joint_win} / {len(strats) - 1})",
        ha="right",
        va="top",
        fontsize=6.9,
        fontweight="semibold",
        color="#1B6B52",
        linespacing=1.12,
        zorder=3,
    )

    # Plot points
    for s in strats:
        fc = "white" if s == "C5" else s_colors[s]
        ec = s_colors[s] if s == "C5" else "white"
        lw_m = 1.2 if s == "C5" else 0.55
        ax_b.scatter(
            [dp_map[s]],
            [hv_map[s]],
            facecolor=fc,
            edgecolor=ec,
            linewidths=lw_m,
            marker=s_markers[s],
            s=42 if s in ("S_act", "C2", "C4") else 36,
            zorder=4,
        )

    # Precision non-overlapping direct labels with crisp thin leader lines
    label_specs_b: dict[str, tuple[float, float, str, str, bool]] = {
        "C2":    (10.80, 0.4665, "right", "center", True),
        "C3":    (10.80, 0.4555, "right", "center", True),
        "S_act": (14.05, 0.4535, "left",  "center", True),
        "S_stb": (7.34,  0.4322, "center", "top",   False),
        "C1":    (11.30, 0.4360, "right", "center", True),
        "C4":    (15.25, 0.4190, "center", "top",   True),
        "C5":    (9.20,  0.4205, "right", "center", True),
    }
    for s, (tx, ty, ha, va, use_arrow) in label_specs_b.items():
        kw_arrow = (
            dict(arrowstyle="-", color=s_colors[s], lw=0.65, shrinkA=1.5, shrinkB=3.5, alpha=0.85)
            if use_arrow
            else None
        )
        ax_b.annotate(
            s_labels[s],
            xy=(dp_map[s], hv_map[s]),
            xytext=(tx, ty),
            ha=ha,
            va=va,
            fontsize=6.9,
            fontweight="semibold" if s in ("S_act", "C2", "C4") else "normal",
            color=s_colors[s],
            arrowprops=kw_arrow,
            zorder=5,
        )

    # Rounded summary card cleanly inside bottom-left quadrant (left of ESM-2 crosshair)
    c2_dhv = hv_map["C2"] - esm_hv
    c2_ddp = dp_map["C2"] - esm_dp
    c4_dhv = hv_map["C4"] - esm_hv
    c4_ddp = dp_map["C4"] - esm_dp
    rev_card = (
        f"C2: HV {_fmt_signed(c2_dhv, 3)}, DP {_fmt_signed(c2_ddp, 2)} pp\n"
        f"C4: DP {_fmt_signed(c4_ddp, 2)} pp, HV {_fmt_signed(c4_dhv, 3)}"
    )
    ax_b.text(
        0.028,
        0.035,
        rev_card,
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.26",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.75,
        ),
        zorder=6,
    )

    ax_b.set_xticks([6, 8, 10, 12, 14, 16])
    ax_b.set_yticks([0.40, 0.42, 0.44, 0.46, 0.48])
    ax_b.tick_params(labelsize=6.9)
    ax_b.set_xlabel("14-cluster DP-P@24 (%)", fontsize=7.5, labelpad=3.0)
    ax_b.set_ylabel("Normalized Pareto HV (14c)", fontsize=7.5, labelpad=3.0)
    set_panel_title(ax_b, "B", "Ranking reversal (B = 24)", pad=5.0)

    # =========================================================================
    # PANEL C: Delta Pareto HV vs ESM-2 across budgets B = 12..96 (log2 spacing)
    # =========================================================================
    b_list = ["12", "24", "48", "96"]
    x_idx = np.arange(len(b_list), dtype=float)  # even log2 spacing: 12, 24, 48, 96

    y_c_min, y_c_max = -0.034, 0.035
    ax_c.set_xlim(-0.22, 4.48)  # generous right margin so direct endpoint labels never clip
    ax_c.set_ylim(y_c_min, y_c_max)
    ax_c.set_axisbelow(True)

    # Soft positive / negative washes around zero (matching 02_benchmark.png)
    ax_c.axhspan(0.0, y_c_max, facecolor=NC_PALETTE["pos_wash"], edgecolor="none", zorder=0)
    ax_c.axhspan(y_c_min, 0.0, facecolor="#FAF6F0", edgecolor="none", zorder=0)
    ax_c.yaxis.grid(True, color="#DCE3EB", lw=0.45, ls=":", zorder=0.5)
    ax_c.axhline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=1.5)

    # Subtle zone tags inside open left/bottom whitespace
    ax_c.text(
        -0.14,
        0.0315,
        "Beats ESM-2 (\u0394HV > 0)",
        ha="left",
        va="top",
        fontsize=6.9,
        color="#1B6B52",
        zorder=3,
    )
    ax_c.text(
        -0.14,
        -0.0310,
        "Trails ESM-2 (\u0394HV < 0)",
        ha="left",
        va="bottom",
        fontsize=6.9,
        color="#7A4F2B",
        zorder=3,
    )

    series_cfg = [
        ("C3", "C3 Pareto", NC_PALETTE["saprot_text"], "--", "^", +0.0014),
        ("C2", "C2 RRF",    NC_PALETTE["fusion"],      "-",  "s", -0.0016),
        ("C4", "C4 filter", NC_PALETTE["tier1"],      "-.", "D",  0.0000),
    ]
    for s, lbl, col, ls, mk, y_end_nudge in series_cfg:
        deltas = [
            float(hv["aggregate"]["cluster14"][b][s]) - float(hv["aggregate"]["cluster14"][b]["S_act"])
            for b in b_list
        ]
        ax_c.plot(
            x_idx,
            deltas,
            ls=ls,
            marker=mk,
            color=col,
            markerfacecolor=col,
            markeredgecolor="white",
            markeredgewidth=0.5,
            lw=1.55,
            ms=5.2,
            zorder=3.5,
        )
        # Direct endpoint label strictly inside axes right margin
        ax_c.text(
            3.12,
            deltas[-1] + y_end_nudge,
            lbl,
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight="semibold",
            color=col,
            zorder=5,
        )

    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([f"B={b}" for b in b_list], fontsize=6.9)
    ax_c.set_yticks([-0.03, -0.02, -0.01, 0.00, 0.01, 0.02, 0.03])
    ax_c.tick_params(labelsize=6.9)
    ax_c.set_xlabel("Screening budget B (doubling scale)", fontsize=7.5, labelpad=3.0)
    ax_c.set_ylabel(r"$\Delta$ Pareto HV vs ESM-2 (14c)", fontsize=7.5, labelpad=3.0)
    set_panel_title(ax_c, "C", "Pareto HV across budgets", pad=5.0)

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render publication-grade Fig. S5 (multiverse sensitivity & Pareto HV reversal)."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/final/figS5_multiverse_hv_v2"),
    )
    args = parser.parse_args()
    build_figure(args.results_dir, args.out)


if __name__ == "__main__":
    main()
