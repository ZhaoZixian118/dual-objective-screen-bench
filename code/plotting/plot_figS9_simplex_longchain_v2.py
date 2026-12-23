"""Supplementary Fig. 9 (Nature Communications):
Four-paradigm 50-split simplex cross-fit vs LOCO collapse & >1,022-aa window-split QC.

All data are loaded dynamically from 06_results/ JSON files (zero hardcoded metrics or gene sets).
Layout: 183.0 mm x 94.0 mm (double-column), DejaVu Sans >= 6.9 pt, Type 42 vector PDF + 300 dpi PNG + BT.709 grayscale QA.

Usage:
    python3 plot_figS9_simplex_longchain_v2.py \
        --results-dir 06_results \
        --out figures/figS9_simplex_longchain_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
if (_HERE / "nature_style.py").exists() and str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    save_nature_figure,
    set_panel_title,
)


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format signed value with proper Unicode minus sign."""
    if val >= 0:
        return f"+{val:.{decimals}f}"
    return f"\u2212{abs(val):.{decimals}f}"


def _beeswarm_offsets(values: np.ndarray, max_half_width: float = 0.062, bin_tol: float = 0.032) -> np.ndarray:
    """Deterministic symmetric horizontal offsets to separate near-overlapping dots cleanly."""
    n = len(values)
    offsets = np.zeros(n, dtype=float)
    order = np.argsort(values)
    placed_y: list[float] = []
    placed_x: list[float] = []

    for idx in order:
        yv = float(values[idx])
        neighbors = [px for py, px in zip(placed_y, placed_x) if abs(yv - py) < bin_tol]
        if not neighbors:
            xv = 0.0
        else:
            step = max_half_width / 3.0
            cands = [0.0]
            for k in range(1, 5):
                cands.extend([-k * step, k * step])
            best_x = 0.0
            best_min_dist = -1.0
            for cx in cands:
                if abs(cx) > max_half_width + 1e-9:
                    continue
                min_d = min(abs(cx - nx) for nx in neighbors)
                if min_d > best_min_dist + 1e-9:
                    best_min_dist = min_d
                    best_x = cx
            xv = best_x
        offsets[idx] = xv
        placed_y.append(yv)
        placed_x.append(xv)
    return offsets


def build_figure(results_dir: Path, out_stem: Path) -> None:
    apply_nature_style()

    cf = _load_json(results_dir / "four_paradigm_crossfit.json")
    fp = _load_json(results_dir / "four_paradigm_stats.json")
    s18 = _load_json(results_dir / "four_paradigm_short18.json")
    qc = _load_json(results_dir / "new_models_qc.json")

    # Dynamically verify the 6 >1,022 aa long chains from short18["genes"] (never hardcoded)
    all_genes = sorted(qc["esmif1"].keys())
    short_set = set(s18["genes"])
    short_genes = sorted(g for g in all_genes if g in short_set)
    long_genes = sorted(g for g in all_genes if g not in short_set)
    if len(short_genes) != 18 or len(long_genes) != 6:
        raise ValueError(
            f"Unexpected short/long split: {len(short_genes)} short, {len(long_genes)} long."
        )
    wqc_path = results_dir / "esmif1_window_qc.json"
    if wqc_path.is_file():
        wqc = _load_json(wqc_path)
        if set(long_genes) != set(wqc.keys()):
            raise ValueError(
                f"Long-chain mismatch: short18 complement={long_genes} vs esmif1_window_qc={sorted(wqc.keys())}"
            )

    # Exact double-column width (183.0 mm) x compact publication height (94.0 mm)
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 94.0 * MM_TO_INCH))

    # Explicit axes boxes for crisp, zero-overlap inter-panel gutters
    ax_a = fig.add_axes([0.068, 0.165, 0.282, 0.725])
    ax_b = fig.add_axes([0.474, 0.165, 0.208, 0.725])
    ax_c = fig.add_axes([0.762, 0.165, 0.224, 0.725])

    # =========================================================================
    # PANEL A: 50-split (100 evals) simplex cross-fit vs 14-cluster LOCO
    # =========================================================================
    gains = np.asarray(cf["gains_pp"], dtype=float)
    n_evals = int(cf.get("evaluations", len(gains)))
    mean_g = float(cf["heldout_gain_pp"])
    sd_g = float(cf["heldout_gain_sd_pp"])
    frac_pos_pct = float(cf["fraction_splits_positive"]) * 100.0
    n_ge5 = int(np.sum(gains >= 5.0))
    loco4_delta = (float(fp["loco4"]["heldout_mean"]) - float(fp["single"]["esm2"]["dp_p14"])) * 100.0

    xa_min, xa_max = -5.4, 6.2
    ax_a.set_xlim(xa_min, xa_max)

    # Soft background washes: subtle cool-neutral wash < 0, warm alert band >= +5 pp
    ax_a.axvspan(xa_min, 0.0, facecolor="#F5F7FA", edgecolor="none", zorder=0)
    ax_a.axvspan(5.0, xa_max, facecolor="#FCECE2", edgecolor="none", zorder=0)

    bins = np.linspace(-5.0, 5.5, 22)
    counts, _, _ = ax_a.hist(
        gains,
        bins=bins,
        color=NC_PALETTE["if1"],
        edgecolor=NC_PALETTE["esm2"],
        linewidth=0.55,
        alpha=0.88,
        zorder=2,
    )
    max_cnt = float(np.max(counts))
    y_a_top = max(max_cnt * 1.72, 24.0)
    if y_a_top <= 12.0:
        y_a_step = 2
    elif y_a_top <= 30.0:
        y_a_step = 5
    elif y_a_top <= 60.0:
        y_a_step = 10
    else:
        y_a_step = 20
    ax_a.set_ylim(0.0, y_a_top)

    # Reference vertical lines
    ax_a.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=3)
    ax_a.axvline(5.0, color="#B85A18", lw=1.05, ls="--", zorder=3)
    ax_a.axvline(mean_g, color=NC_PALETTE["esm2"], lw=1.45, zorder=4)
    ax_a.axvline(loco4_delta, color=NC_PALETTE["fusion"], lw=1.45, ls="-.", zorder=4)

    # Top rounded stat card in generous headroom
    stat_text = (
        f"50/50 split: {_fmt_signed(mean_g)} \u00b1 {sd_g:.2f} pp\n"
        f"({frac_pos_pct:.0f}% > 0; {n_ge5}/{n_evals} \u2265 +5 pp)\n"
        f"14-cl. LOCO: {_fmt_signed(loco4_delta)} pp"
    )
    ax_a.text(
        0.50,
        0.968,
        stat_text,
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        linespacing=1.26,
        color=NC_PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.75,
            alpha=0.96,
        ),
        zorder=6,
    )

    # Clean, collision-free vertical line callouts strictly inside Panel A
    ax_a.annotate(
        f"LOCO\n{_fmt_signed(loco4_delta)} pp",
        xy=(loco4_delta, 17.8),
        xytext=(-0.25, 17.8),
        ha="right",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["fusion"],
        linespacing=1.12,
        bbox=dict(boxstyle="square,pad=0.08", facecolor="#F5F7FA", edgecolor="none", alpha=0.90),
        arrowprops=dict(arrowstyle="-", color=NC_PALETTE["fusion"], lw=0.7, shrinkA=0, shrinkB=1),
        zorder=5,
    )
    ax_a.annotate(
        f"Mean\n{_fmt_signed(mean_g)} pp",
        xy=(mean_g, 17.8),
        xytext=(mean_g + 0.55, 17.8),
        ha="left",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["esm2"],
        arrowprops=dict(arrowstyle="-", color=NC_PALETTE["esm2"], lw=0.7, shrinkA=0, shrinkB=1),
        zorder=5,
    )
    ax_a.annotate(
        "+5 pp\nthreshold",
        xy=(5.0, 14.8),
        xytext=(4.78, 14.8),
        ha="right",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#9E4A10",
        linespacing=1.10,
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="-", color="#B85A18", lw=0.7, shrinkA=0, shrinkB=1),
        zorder=5,
    )

    ax_a.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_a.set_yticks(np.arange(0, int(np.floor(y_a_top)) + 1, y_a_step))
    ax_a.tick_params(labelsize=7.0)
    ax_a.set_xlabel(r"Held-out $\Delta$ DP-P@24 vs ESM-2 (pp)", fontsize=7.4, labelpad=3.5)
    ax_a.set_ylabel(f"Evaluations (n = {n_evals})", fontsize=7.4, labelpad=3.5)
    ax_a.yaxis.grid(True, color=NC_PALETTE["border"], lw=0.45, ls=":", zorder=1)
    ax_a.set_axisbelow(True)
    set_panel_title(ax_a, "A", "50-split simplex vs LOCO", pad=5.0, fontsize=8.4)

    # =========================================================================
    # PANEL B: 14-fold LOCO mean weights (horizontal bars + 14-fold scatter + SD)
    # =========================================================================
    w_arr = np.asarray(
        [v["weights"] for v in fp["loco4"]["per_cluster"].values()], dtype=float
    )
    n_folds = w_arr.shape[0]
    raw_specs = [
        ("ESM-2\n(PLM)", 0, NC_PALETTE["esm2"], "#0E3C5C"),
        ("SaProt\n(Struct-PLM)", 1, NC_PALETTE["saprot"], NC_PALETTE["saprot_text"]),
        ("ESM-IF1\n(Inv. fold)", 2, NC_PALETTE["if1"], NC_PALETTE["if1_edge"]),
        ("ThermoMPNN\n($\\Delta\\Delta G$)", 3, NC_PALETTE["thermo"], NC_PALETTE["thermo_text"]),
    ]
    rows_b = []
    for label, col_idx, fc, ec in raw_specs:
        vals = w_arr[:, col_idx]
        rows_b.append({
            "label": label,
            "vals": vals,
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "fc": fc,
            "ec": ec,
        })
    rows_b.sort(key=lambda r: r["mean"], reverse=True)

    yb = np.arange(len(rows_b), dtype=float)
    ax_b.set_xlim(0.0, 1.04)
    ax_b.set_ylim(len(rows_b) - 0.45, -0.62)
    ax_b.xaxis.grid(True, color=NC_PALETTE["border"], lw=0.45, ls=":", zorder=0)
    ax_b.set_axisbelow(True)

    rng_b = np.random.default_rng(2026)
    bar_h = 0.46
    for yi, rec in zip(yb, rows_b):
        ax_b.barh(
            yi,
            rec["mean"],
            height=bar_h,
            color=rec["fc"],
            edgecolor=rec["ec"],
            linewidth=0.75,
            alpha=0.86,
            zorder=2,
        )
        ax_b.errorbar(
            rec["mean"],
            yi,
            xerr=rec["sd"],
            fmt="none",
            ecolor=NC_PALETTE["ink"],
            elinewidth=0.95,
            capsize=2.2,
            capthick=0.8,
            zorder=4,
        )
        yj = yi + rng_b.uniform(-0.14, 0.14, size=n_folds)
        ax_b.scatter(
            rec["vals"],
            yj,
            s=11,
            facecolor="white",
            edgecolor=rec["ec"],
            linewidth=0.75,
            alpha=0.90,
            zorder=5,
        )
        # Consistent direct mean label placed cleanly above every bar (zero collision with stat card)
        lbl_x = rec["mean"] if rec["mean"] >= 0.20 else 0.03
        lbl_ha = "center" if rec["mean"] >= 0.20 else "left"
        ax_b.text(
            lbl_x,
            yi - 0.29,
            f"{rec['mean']:.3f}",
            ha=lbl_ha,
            va="bottom",
            fontsize=6.9,
            fontweight="semibold",
            color=NC_PALETTE["ink"],
            zorder=6,
        )

    # Rounded stat card in pristine lower-right whitespace
    top3_pct = (float(np.mean(w_arr[:, 0])) + float(np.mean(w_arr[:, 1])) + float(np.mean(w_arr[:, 2]))) * 100.0
    ax_b.text(
        0.97,
        0.055,
        f"SaProt + IF1 + ESM-2\n= {top3_pct:.1f}%",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        fontweight="semibold",
        linespacing=1.22,
        color=NC_PALETTE["esm2"],
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor=NC_PALETTE["esm2_tint"],
            edgecolor=NC_PALETTE["esm2"],
            linewidth=0.75,
            alpha=0.96,
        ),
        zorder=6,
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r["label"] for r in rows_b], fontsize=6.9, linespacing=1.08)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.tick_params(axis="x", labelsize=7.0)
    ax_b.set_xlabel("LOCO simplex weight (mean \u00b1 SD)", fontsize=7.4, labelpad=3.5)
    set_panel_title(ax_b, "B", f"{n_folds}-fold LOCO weights", pad=5.0, fontsize=8.4)

    # =========================================================================
    # PANEL C: <=1,022 aa vs >1,022 aa Long-chain window-split QC
    # =========================================================================
    if1_short = np.asarray([qc["esmif1"][g]["rho_esm2"] for g in short_genes], dtype=float)
    if1_long = np.asarray([qc["esmif1"][g]["rho_esm2"] for g in long_genes], dtype=float)
    sap_short = np.asarray([qc["saprot_650m"][g]["rho_esm2"] for g in short_genes], dtype=float)
    sap_long = np.asarray([qc["saprot_650m"][g]["rho_esm2"] for g in long_genes], dtype=float)

    m_if1_s, m_if1_l = float(np.mean(if1_short)), float(np.mean(if1_long))
    m_sap_s, m_sap_l = float(np.mean(sap_short)), float(np.mean(sap_long))

    xc = np.array([0.0, 1.0])
    w_c = 0.34

    ax_c.set_xlim(-0.52, 1.52)
    ax_c.set_ylim(-0.04, 1.40)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Soft gray wash for >1,022 aa window-split regime + subtle divider
    ax_c.axvspan(0.50, 1.52, facecolor="#F2F4F7", edgecolor="none", zorder=0)
    ax_c.axvline(0.50, color=NC_PALETTE["border"], lw=0.7, ls=":", zorder=1)
    ax_c.axhline(0.0, color=NC_PALETTE["ink"], lw=0.75, zorder=2)

    # Grouped bars
    ax_c.bar(
        xc - w_c / 2,
        [m_if1_s, m_if1_l],
        width=w_c,
        color=NC_PALETTE["if1"],
        edgecolor=NC_PALETTE["if1_edge"],
        linewidth=0.8,
        alpha=0.88,
        zorder=2,
        label="ESM-IF1",
    )
    ax_c.bar(
        xc + w_c / 2,
        [m_sap_s, m_sap_l],
        width=w_c,
        color=NC_PALETTE["saprot"],
        edgecolor=NC_PALETTE["saprot_text"],
        linewidth=0.8,
        alpha=0.88,
        zorder=2,
        label="SaProt-650M",
    )

    # Aligned deterministic swarm-offset protein dots (distinct markers for grayscale)
    dot_groups = [
        (xc[0] - w_c / 2, if1_short, NC_PALETTE["if1_text"], "o"),
        (xc[1] - w_c / 2, if1_long, NC_PALETTE["if1_text"], "o"),
        (xc[0] + w_c / 2, sap_short, NC_PALETTE["saprot_text"], "D"),
        (xc[1] + w_c / 2, sap_long, NC_PALETTE["saprot_text"], "D"),
    ]
    for bx, vals, col, mk in dot_groups:
        dx = _beeswarm_offsets(vals, max_half_width=0.068, bin_tol=0.036)
        ax_c.scatter(
            bx + dx,
            vals,
            s=14 if mk == "o" else 12,
            marker=mk,
            facecolor=col,
            edgecolor="white",
            linewidth=0.45,
            alpha=0.90,
            zorder=4,
        )

    # Direct mean value labels cleanly above each bar/dot stack
    mean_labels = [
        (xc[0] - w_c / 2, float(np.max(if1_short)) + 0.035, f"{m_if1_s:.2f}", NC_PALETTE["if1_text"]),
        (xc[0] + w_c / 2, float(np.max(sap_short)) + 0.035, f"{m_sap_s:.2f}", NC_PALETTE["saprot_text"]),
        (xc[1] - w_c / 2, float(np.max(if1_long)) + 0.035, f"{m_if1_l:.2f}", NC_PALETTE["if1_text"]),
        (xc[1] + w_c / 2, float(np.max(sap_long)) + 0.035, f"{m_sap_l:.2f}", NC_PALETTE["saprot_text"]),
    ]
    for lx, ly, ltxt, lcol in mean_labels:
        ax_c.text(
            lx,
            ly,
            ltxt,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="semibold",
            color=lcol,
            zorder=5,
        )

    # Compact summary callout cleanly below legend and well above 0.56 label
    ax_c.text(
        0.50,
        0.875,
        f"ESM-IF1: {m_if1_s:.2f} \u2192 {m_if1_l:.2f}\nSaProt: {m_sap_s:.2f} \u2192 {m_sap_l:.2f}",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        linespacing=1.20,
        color=NC_PALETTE["ink"],
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.7,
            alpha=0.95,
        ),
        zorder=6,
    )

    # Clean top-placed horizontal legend
    leg_handles = [
        mpatches.Patch(facecolor=NC_PALETTE["if1"], edgecolor=NC_PALETTE["if1_edge"], lw=0.75, label="ESM-IF1"),
        mpatches.Patch(facecolor=NC_PALETTE["saprot"], edgecolor=NC_PALETTE["saprot_text"], lw=0.75, label="SaProt-650M"),
    ]
    leg = ax_c.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.95,
        fontsize=6.9,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=0.80,
        borderpad=0.26,
    )
    leg.get_frame().set_linewidth(0.6)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(
        [f"\u22641,022 aa\n(n = {len(short_genes)})", f">1,022 aa\n(n = {len(long_genes)})"],
        fontsize=7.0,
        linespacing=1.12,
    )
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.tick_params(axis="y", labelsize=7.0)
    ax_c.set_ylabel(r"Spearman $\rho$ with ESM-2", fontsize=7.4, labelpad=3.5)
    ax_c.yaxis.grid(True, color=NC_PALETTE["border"], lw=0.45, ls=":", zorder=1)
    ax_c.set_axisbelow(True)
    set_panel_title(ax_c, "C", "Long-chain (>1,022 aa)", pad=5.0, fontsize=8.4)

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate polished Supplementary Fig. S9 (v2).")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("06_results"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/figS9_simplex_longchain_v2"),
    )
    args = parser.parse_args()
    build_figure(args.results_dir, args.out)


if __name__ == "__main__":
    main()
