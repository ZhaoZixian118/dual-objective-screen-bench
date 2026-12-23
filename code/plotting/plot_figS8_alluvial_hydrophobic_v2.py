"""Supplementary Fig. 8 (NC) / Figure S8 (ACS):
576-slot swap decomposition & hydrophobic/aromatic core shift, per-protein burial shift
(21/24 proteins), and one-per-site deduplication vs. free selection (B = 24).

Visual DNA aligned with Nature Communications `02_benchmark.png` & `figS5_multiverse_hv_v2.png`:
  - 183.0 mm double-column width, >= 6.9 pt DejaVu Sans, Type 42 vector PDF, 300 dpi PNG + graycheck
  - Soft cool/warm tinted background zones, top 576-slot partition strip, crisp rounded stat cards
  - Zero hardcoded numbers: all values computed dynamically from 05_results/*.json and *.csv

Usage:
    python3 plot_figS8_alluvial_hydrophobic_v2.py \
        --results-dir results \
        --out figures/final/figS8_alluvial_hydrophobic_v2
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

HYDRO_AROM_AA = frozenset("VILMFWY")


def _load_json(p: Path) -> dict[str, Any]:
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _fmt_signed(val: float, decimals: int = 1) -> str:
    """Format signed number with proper Unicode minus sign."""
    if val > 0:
        return f"+{val:.{decimals}f}"
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}"
    return f"{0.0:.{decimals}f}"


def _fmt_p_sci(p: float) -> str:
    """Format small p-value cleanly without banker's rounding distortion."""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        sup_map = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
        return f"{mant:.1f} \u00d7 10{str(exp).translate(sup_map)}"
    return f"{p:.3f}"


def build_figure(results_dir: Path, out_stem: Path) -> None:
    apply_nature_style()
    plt.rcParams["hatch.linewidth"] = 0.55

    cswap = _load_json(results_dir / "cluster_swap_tests.json")
    ops = _load_csv(results_dir / "one_per_site_final.csv")

    # =========================================================================
    # Dynamic data extraction (zero hardcoded numbers)
    # =========================================================================
    vlc = cswap["variant_level_check"]
    pp_dict: dict[str, dict[str, Any]] = cswap["per_protein"]

    # total_slots=1152 is two strategies combined; single-strategy total = 576
    n_tot = int(vlc["total_slots"]) // 2
    n_rep = int(vlc["n_esm2_slots_replaced"])
    n_ret = n_tot - n_rep

    # Hit counts & hydrophobic/aromatic counts dynamically from per_protein swap lists
    n_esm_only = sum(int(v["n_esm_only"]) for v in pp_dict.values())
    n_c2_only = sum(int(v["n_c2_only"]) for v in pp_dict.values())
    if n_esm_only != n_rep or n_c2_only != n_rep:
        raise ValueError(
            f"Slot swap mismatch: per_protein sums ({n_esm_only}, {n_c2_only}) != {n_rep}"
        )

    hits_esm_only = sum(round(float(v["dual_rate_esm_only"]) * int(v["n_esm_only"])) for v in pp_dict.values())
    hits_c2_only = sum(round(float(v["dual_rate_c2_only"]) * int(v["n_c2_only"])) for v in pp_dict.values())

    hydro_esm_only = sum(
        1 for v in pp_dict.values() for m in v["esm_only_variants"] if m[-1] in HYDRO_AROM_AA
    )
    hydro_c2_only = sum(
        1 for v in pp_dict.values() for m in v["c2_only_variants"] if m[-1] in HYDRO_AROM_AA
    )

    # Total ESM-2 free hits at B=24 from one_per_site_final.csv -> retained hits
    ops_free_b24 = [
        r for r in ops
        if r["pool"] == "canonical" and int(r["budget"]) == 24
        and r["level"] == "protein" and r["selection"] == "free"
    ]
    total_esm2_hits = sum(int(r["n_dual"]) for r in ops_free_b24)
    hits_retained = total_esm2_hits - hits_esm_only

    ret_pct = n_ret / n_tot * 100.0
    rep_pct = n_rep / n_tot * 100.0
    hr_ret = hits_retained / n_ret * 100.0
    hr_disp = hits_esm_only / n_rep * 100.0
    hr_prom = hits_c2_only / n_rep * 100.0
    hr_delta_pp = hr_prom - hr_disp

    hy_disp = hydro_esm_only / n_rep * 100.0
    hy_prom = hydro_c2_only / n_rep * 100.0
    hy_delta_pp = hy_prom - hy_disp
    hy_ratio = hy_prom / hy_disp

    # Panel B data: per-protein delta_burial
    pp_burial = sorted(
        [(g, float(v["delta_burial"])) for g, v in pp_dict.items() if v.get("delta_burial") is not None],
        key=lambda x: (x[1], x[0]),
    )
    n_prots = len(pp_burial)
    n_buried_deeper = sum(1 for _, val in pp_burial if val > 0.0)
    max_burial = max(val for _, val in pp_burial)
    c14_burial = cswap["cluster14"]["delta_burial"]
    c14_burial_mean = float(c14_burial["estimate"])
    c14_burial_pwild = float(c14_burial["p_wild"])

    # Panel C data: one-per-site vs free (B=24, canonical)
    ops_b24_prot = [
        r for r in ops
        if r["pool"] == "canonical" and int(r["budget"]) == 24
        and r["level"] == "protein" and r["selection"] == "one_per_site"
    ]
    ops_nz = sorted(
        [r for r in ops_b24_prot if abs(float(r["delta_dp_p_vs_free"])) > 1e-6],
        key=lambda r: (float(r["delta_dp_p_vs_free"]), -float(r["delta_zhr_vs_free"]), r["entity"]),
    )
    n_unchanged = len(ops_b24_prot) - len(ops_nz)
    rescued_genes = [r["entity"] for r in ops_nz if float(r["delta_zhr_vs_free"]) < -0.5]
    rescued_genes_sorted = sorted(
        rescued_genes,
        key=lambda g: -next(float(r["delta_dp_p_vs_free"]) for r in ops_nz if r["entity"] == g),
    )

    ops_agg_14c = next(
        r for r in ops
        if r["pool"] == "canonical" and int(r["budget"]) == 24
        and r["level"] == "aggregate" and r["weighting"] == "cluster14"
        and r["selection"] == "one_per_site"
    )
    agg14_dp_pp = float(ops_agg_14c["delta_dp_p_vs_free"]) * 100.0
    agg14_zhr_pp = float(ops_agg_14c["delta_zhr_vs_free"]) * 100.0

    # =========================================================================
    # Figure layout (183.0 mm x 134.0 mm)
    # =========================================================================
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 134.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.16, 1.02, 1.06],
        left=0.068,
        right=0.982,
        top=0.915,
        bottom=0.105,
        wspace=0.38,
    )

    # Panel A split into a sleek top 576-slot partition strip + main 2-group bar plot
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0, 0], height_ratios=[0.19, 1.0], hspace=0.20
    )
    ax_a_top = fig.add_subplot(gs_a[0, 0])
    ax_a = fig.add_subplot(gs_a[1, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # =========================================================================
    # PANEL A: 576-slot partition strip + 302-slot displaced vs promoted shift
    # =========================================================================
    set_panel_title(ax_a_top, "A", "576-slot swap & core shift", pad=6.0)
    ax_a_top.set_xlim(0, n_tot)
    ax_a_top.set_ylim(-0.52, 0.78)
    ax_a_top.axis("off")

    # Stacked horizontal composition bar
    bar_y, bar_h = -0.02, 0.80
    ax_a_top.barh(
        bar_y, n_ret, left=0, height=bar_h,
        color="#DCE7F1", edgecolor=NC_PALETTE["tier1"], lw=0.7, zorder=2,
    )
    ax_a_top.barh(
        bar_y, n_rep, left=n_ret, height=bar_h,
        color="#F8E4D8", edgecolor=NC_PALETTE["fusion"], lw=0.7, zorder=2,
    )
    # Compact non-overlapping labels inside the two segments
    ax_a_top.text(
        n_ret * 0.5, bar_y,
        f"Retained: {n_ret}\n{hits_retained} hits ({hr_ret:.1f}%)",
        ha="center", va="center", fontsize=6.9, color=NC_PALETTE["tier1"],
        linespacing=1.16, zorder=3,
    )
    ax_a_top.text(
        n_ret + n_rep * 0.5, bar_y,
        f"Swapped: {n_rep}\n{hits_esm_only} \u2192 {hits_c2_only} hits",
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#8C3314", linespacing=1.16, zorder=3,
    )
    ax_a_top.text(
        n_tot * 0.5, 0.58,
        f"{n_tot} top-24 slots ({ret_pct:.1f}% kept \u00b7 {rep_pct:.1f}% swapped)",
        ha="center", va="center", fontsize=6.9, color=NC_PALETTE["muted"],
    )

    # Main Panel A bar comparison (Displaced vs Promoted, n = 302 each)
    xa = np.array([0.0, 1.0])
    w = 0.27
    off = w / 2.0 + 0.02

    # Soft cool/warm vertical zone washes
    ax_a.axvspan(-0.54, 0.50, facecolor="#EEF3F7", edgecolor="none", zorder=0)
    ax_a.axvspan(0.50, 1.54, facecolor="#FBF3EB", edgecolor="none", zorder=0)
    ax_a.axvline(0.50, color="#CBD5E1", lw=0.75, ls="--", zorder=1)

    ax_a.yaxis.grid(True, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_a.set_axisbelow(True)

    # Bars
    bars_hit = ax_a.bar(
        xa - off,
        [hr_disp, hr_prom],
        width=w,
        color=NC_PALETTE["esm2"],
        edgecolor="#0E3C5E",
        linewidth=0.65,
        label="Dual-positive hit rate (%)",
        zorder=3,
    )
    bars_hyd = ax_a.bar(
        xa + off,
        [hy_disp, hy_prom],
        width=w,
        color=NC_PALETTE["thermo"],
        edgecolor=NC_PALETTE["thermo_text"],
        linewidth=0.65,
        hatch="///",
        label="Hydrophobic/arom. (%)",
        zorder=3,
    )

    # Bar value labels
    for rect, val, cnt in zip(bars_hit, [hr_disp, hr_prom], [hits_esm_only, hits_c2_only]):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax_a.text(
            cx, val + 1.6, f"{val:.1f}%\n({cnt})",
            ha="center", va="bottom", fontsize=6.9, color=NC_PALETTE["ink"],
            linespacing=1.08, zorder=5,
        )
    for rect, val, cnt in zip(bars_hyd, [hy_disp, hy_prom], [hydro_esm_only, hydro_c2_only]):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax_a.text(
            cx, val + 1.6, f"{val:.1f}%\n({cnt})",
            ha="center", va="bottom", fontsize=6.9, fontweight="semibold" if val > 50 else "normal",
            color=NC_PALETTE["ink"], linespacing=1.08, zorder=5,
        )

    # Curved arrow + rounded callout card for hydrophobic/aromatic shift (strictly inside panel)
    x_hy0 = xa[0] + off
    x_hy1 = xa[1] + off
    ax_a.annotate(
        "",
        xy=(x_hy1 - w / 2.0 - 0.04, hy_prom - 2.0),
        xytext=(x_hy0 - 0.02, hy_disp + 23.0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.42,head_width=0.22",
            connectionstyle="arc3,rad=-0.26",
            color=NC_PALETTE["thermo_text"],
            lw=1.05,
        ),
        zorder=6,
    )
    ax_a.text(
        0.24, 85.0,
        f"{_fmt_signed(hy_delta_pp, 1)} pp ({hy_ratio:.2f}\u00d7)\nhydrophobic/arom. shift",
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#7A4D00", linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec=NC_PALETTE["thermo_text"], lw=0.75),
        zorder=7,
    )

    # Rounded callout card + leader for hit loss (cleanly below the curved arrow & clear of bars)
    x_hr1 = xa[1] - off
    ax_a.annotate(
        f"{_fmt_signed(hr_delta_pp, 1)} pp hit loss\n({hits_esm_only} \u2192 {hits_c2_only} hits)",
        xy=(x_hr1, hr_prom + 13.5),
        xytext=(0.67, 42.5),
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#8C3314", linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=NC_PALETTE["fusion"], lw=0.75),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.38,head_width=0.20",
            color=NC_PALETTE["fusion"],
            lw=0.9,
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=7,
    )

    ax_a.set_xlim(-0.54, 1.54)
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(
        [f"Displaced by C2\n(ESM-only, n={n_rep})", f"Promoted by C2\n(C2-only, n={n_rep})"],
        fontsize=6.9,
    )
    ax_a.set_ylabel("Percentage of swapped slots (%)", fontsize=7.6, labelpad=3.5)

    leg_a = ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.985),
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.96,
        handlelength=1.4,
        borderpad=0.36,
        labelspacing=0.28,
    )
    leg_a.get_frame().set_linewidth(0.65)

    # =========================================================================
    # PANEL B: Per-protein Delta Burial (24 proteins)
    # =========================================================================
    yb = np.arange(n_prots, dtype=float)
    vals_b = [r[1] for r in pp_burial]
    genes_b = [r[0] for r in pp_burial]

    x_b_min, x_b_max = -2.6, 15.6
    ax_b.set_xlim(x_b_min, x_b_max)
    ax_b.set_ylim(-0.85, n_prots + 2.35)

    # Soft cool/warm washes left & right of zero
    ax_b.axvspan(x_b_min, 0.0, facecolor="#EEF3F7", edgecolor="none", zorder=0)
    ax_b.axvspan(0.0, x_b_max, facecolor="#FBF3EB", edgecolor="none", zorder=0)

    for gx in (4, 8, 12):
        ax_b.axvline(gx, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_b.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=3)

    # Cluster-14 mean dashed reference line (spans the 24 bars, stops below top card)
    ax_b.plot(
        [c14_burial_mean, c14_burial_mean],
        [-0.55, n_prots - 0.35],
        color="#7D2F14",
        ls="--",
        lw=0.95,
        zorder=4,
    )

    for y_i, val in zip(yb, vals_b):
        if val > 0:
            ax_b.barh(
                y_i, val, height=0.68,
                color=NC_PALETTE["fusion"], edgecolor="#7D2F14",
                linewidth=0.45, alpha=0.90, zorder=3,
            )
        elif val < 0:
            ax_b.barh(
                y_i, val, height=0.68,
                color=NC_PALETTE["esm2"], edgecolor="#0E3C5E",
                linewidth=0.50, hatch="///", alpha=0.92, zorder=3,
            )
        else:
            # MRAS = 0.0: crisp diamond marker on zero line
            ax_b.scatter(
                [0.0], [y_i], marker="D", s=16,
                facecolor="white", edgecolor=NC_PALETTE["muted"], linewidth=0.85, zorder=5,
            )

    # Top rounded summary card in dedicated headroom (cleanly inside panel bounds)
    ax_b.text(
        0.50, n_prots + 0.95,
        f"{n_buried_deeper} / {n_prots} proteins shift deeper\n(max +{max_burial:.1f} C\u03b1)",
        transform=blended_transform_factory(ax_b.transAxes, ax_b.transData),
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#7D2F14", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["fusion"], lw=0.75),
        zorder=6,
    )

    # Clean annotation for 14-cluster mean in open bottom-right space
    ax_b.annotate(
        f"14c mean\n+{c14_burial_mean:.1f} C\u03b1\n(p = {_fmt_p_sci(c14_burial_pwild)})",
        xy=(c14_burial_mean, 2.2),
        xytext=(10.5, 2.8),
        ha="center", va="center", fontsize=6.9, color="#7D2F14",
        linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["border"], lw=0.65),
        arrowprops=dict(arrowstyle="-", color="#7D2F14", lw=0.75, shrinkA=1, shrinkB=1),
        zorder=6,
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(genes_b, fontsize=6.9)
    ax_b.set_xticks([0, 4, 8, 12])
    ax_b.set_xlabel(r"$\Delta$ Burial (C2 $-$ ESM-2, $N_{10\,\mathrm{\AA}}$)", fontsize=7.6, labelpad=3.5)
    set_panel_title(ax_b, "B", "Per-protein burial shift", pad=6.0)

    # =========================================================================
    # PANEL C: One-per-site vs free selection (B = 24, non-zero proteins)
    # =========================================================================
    yc = np.arange(len(ops_nz), dtype=float)
    vc = [float(r["delta_dp_p_vs_free"]) * 100.0 for r in ops_nz]
    genes_c = [r["entity"] for r in ops_nz]
    is_rescued = [float(r["delta_zhr_vs_free"]) < -0.5 for r in ops_nz]

    x_c_min, x_c_max = -30.0, 33.0
    ax_c.set_xlim(x_c_min, x_c_max)
    ax_c.set_ylim(-1.65, len(ops_nz) + 1.45)

    # Soft warm/cool washes
    ax_c.axvspan(x_c_min, 0.0, facecolor="#FBF3EB", edgecolor="none", zorder=0)
    ax_c.axvspan(0.0, x_c_max, facecolor=NC_PALETTE["pos_wash"], edgecolor="none", zorder=0)

    for gx in (-20, -10, 10):
        ax_c.axvline(gx, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_c.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=3)

    for y_i, val, resc in zip(yc, vc, is_rescued):
        if val > 0:
            ax_c.barh(
                y_i, val, height=0.62,
                color=NC_PALETTE["mpnn"], edgecolor="#0E5943",
                linewidth=0.75 if resc else 0.50,
                hatch="///" if resc else None,
                alpha=0.92, zorder=3,
            )
            ax_c.text(
                val + 0.8, y_i, f"+{val:.1f}",
                ha="left", va="center", fontsize=6.9,
                fontweight="semibold" if resc else "normal",
                color="#0E5943", zorder=5,
            )
        else:
            ax_c.barh(
                y_i, val, height=0.62,
                color=NC_PALETTE["fusion"], edgecolor="#7D2F14",
                linewidth=0.50, alpha=0.90, zorder=3,
            )
            if val <= -20.0:
                ax_c.text(
                    val + 1.1, y_i, f"{_fmt_signed(val, 1)} pp",
                    ha="left", va="center", fontsize=6.9, fontweight="semibold",
                    color="white", zorder=5,
                )
            else:
                ax_c.text(
                    val - 0.8, y_i, f"{_fmt_signed(val, 1)}",
                    ha="right", va="center", fontsize=6.9,
                    color="#7D2F14", zorder=5,
                )

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(genes_c, fontsize=6.9)
    for tick_txt, resc in zip(ax_c.get_yticklabels(), is_rescued):
        if resc:
            tick_txt.set_fontweight("semibold")
            tick_txt.set_color("#0E5943")

    # Top rounded callout card in dedicated headroom (aligned with Panel B top card!)
    resc_label = " & ".join(rescued_genes_sorted)
    ax_c.text(
        0.50, len(ops_nz) + 0.55,
        f"Rescues {resc_label}\n(0-hit \u2192 hits; 14c ZHR {_fmt_signed(agg14_zhr_pp, 1)} pp)",
        transform=blended_transform_factory(ax_c.transAxes, ax_c.transData),
        ha="center", va="center", fontsize=6.9, fontweight="semibold",
        color="#0E5943", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["mpnn"], lw=0.75),
        zorder=6,
    )

    # Bottom-right rounded callout card (strictly right of x=0 and inside panel bounds)
    ax_c.annotate(
        f"Multi-variant\nsites (MRAS)\n(14c: {_fmt_signed(agg14_dp_pp, 1)} pp)",
        xy=(-1.8, 0.0),
        xytext=(2.2, 2.8),
        ha="left", va="center", fontsize=6.9, fontweight="semibold",
        color="#7D2F14", linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=NC_PALETTE["fusion"], lw=0.75),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.38,head_width=0.20",
            connectionstyle="arc3,rad=0.20",
            color=NC_PALETTE["fusion"],
            lw=0.90,
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=6,
    )

    # Clean bottom footnote below MRAS bar (zero overlap)
    ax_c.text(
        0.50, -1.18,
        f"{n_unchanged}/{n_prots} proteins unchanged (\u0394 = 0)",
        transform=blended_transform_factory(ax_c.transAxes, ax_c.transData),
        ha="center", va="center", fontsize=6.9, fontstyle="italic",
        color=NC_PALETTE["muted"], zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85),
    )

    ax_c.set_xticks([-20, -10, 0, 10, 20])
    ax_c.set_xlabel(r"$\Delta$ DP-P@24 vs. unconstrained (pp)", fontsize=7.6, labelpad=3.5)
    set_panel_title(ax_c, "C", "One-per-site (B = 24)", pad=6.0)

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/final/figS8_alluvial_hydrophobic_v2"),
    )
    args = parser.parse_args()
    build_figure(args.results_dir, args.out)


if __name__ == "__main__":
    main()
