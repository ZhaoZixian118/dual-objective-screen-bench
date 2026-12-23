#!/usr/bin/env python3
"""Supplementary Figure S6b — Round-2 leak-free embedding MLDE (analysis specification).

Deterministic layout per taskbook:
  * 183 mm x 88 mm, two panels: A = greedy_topB, B = diverse_one_per_site.
  * Reads results/aggregate/round2_mlde_hsu_gp.csv (layout == 14).
  * X discrete B = 24, 48, 96; shared Y [0.03, 0.17]; six curves:
    zero_shot_saprot (thick solid), five_feat_linear, hsu_ridge_joint,
    hsu_ridge_resid, gp_ehvi, gp_ucb.
  * Panel A B=96 annotation: "GP-EHVI: 12.4% (+2.3 pp, p=0.36)".
  * Panel B B=24 star (p<0.05).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_repo_root,
    save_nature_figure,
)

METHOD_ORDER = [
    "zero_shot_saprot",
    "five_feat_linear",
    "hsu_ridge_joint",
    "hsu_ridge_resid",
    "gp_ehvi",
    "gp_ucb",
]
METHOD_LABEL = {
    "zero_shot_saprot": "Zero-shot SaProt-650M",
    "five_feat_linear": "Five-feature linear",
    "hsu_ridge_joint": "Hsu-Ridge joint",
    "hsu_ridge_resid": "Hsu-Ridge resid.",
    "gp_ehvi": "GP-EHVI",
    "gp_ucb": "GP-UCB",
}
METHOD_STYLE = {
    "zero_shot_saprot": dict(color=NC_PALETTE["saprot_text"], lw=2.3, ls="-", marker="o", ms=4.6, zorder=6),
    "five_feat_linear": dict(color=NC_PALETTE["muted"], lw=1.15, ls=":", marker="s", ms=3.4, zorder=3),
    "hsu_ridge_joint": dict(color=NC_PALETTE["mpnn"], lw=1.15, ls="--", marker="^", ms=3.4, zorder=3),
    "hsu_ridge_resid": dict(color=NC_PALETTE["thermo_text"], lw=1.15, ls="-.", marker="v", ms=3.4, zorder=3),
    "gp_ehvi": dict(color=NC_PALETTE["esm2"], lw=1.35, ls="-", marker="D", ms=3.6, zorder=4),
    "gp_ucb": dict(color=NC_PALETTE["if1_edge"], lw=1.35, ls="--", marker="P", ms=3.8, zorder=4),
}


def load_rows(csv_path: Path) -> dict[tuple[str, str], dict[int, dict]]:
    data: dict[tuple[str, str], dict[int, dict]] = {}
    with csv_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if int(r["layout"]) != 14:
                continue
            data.setdefault((r["start"], r["method"]), {})[int(r["B"])] = {
                "dp_p24": float(r["dp_p24"]),
                "delta_vs_saprot": float(r["delta_vs_saprot"]),
                "p_wild": float(r["p_wild"]),
            }
    return data


def draw_panel(ax, data, start: str, panel: str, title: str) -> None:
    budgets = [24, 48, 96]
    for m in METHOD_ORDER:
        st = METHOD_STYLE[m]
        ys = [data[(start, m)][b]["dp_p24"] for b in budgets]
        ax.plot(
            budgets,
            ys,
            color=st["color"],
            lw=st["lw"],
            ls=st["ls"],
            marker=st["marker"],
            markersize=st["ms"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=METHOD_LABEL[m],
            zorder=st["zorder"],
        )
    ax.set_xlim(19, 101)
    ax.set_xticks(budgets)
    ax.set_ylim(0.03, 0.17)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xlabel("Round-1 budget B", fontsize=7.4, labelpad=2)
    ax.set_ylabel("14-cluster DP-P@24", fontsize=7.4, labelpad=2)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color=NC_PALETTE["border"], zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.0)
    ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=4.0, color=NC_PALETTE["ink"])
    # Panel letter inside top-left corner
    ax.text(
        -0.13,
        1.075,
        panel,
        transform=ax.transAxes,
        fontsize=8.4,
        fontweight="bold",
        va="top",
        ha="left",
        color=NC_PALETTE["ink"],
    )


def build_figure(data, repo_root: Path) -> mpl.figure.Figure:
    apply_nature_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_IN, 88.0 * MM_TO_INCH),
        sharey=True,
        gridspec_kw=dict(left=0.075, right=0.985, bottom=0.265, top=0.865, wspace=0.16),
    )
    draw_panel(axes[0], data, "greedy_topB", "A", "Greedy top-B start")
    draw_panel(axes[1], data, "diverse_one_per_site", "B", "Diverse one-per-site start")

    # Panel A: B=96 GP-EHVI annotation (exact value from CSV)
    p_a = data[("greedy_topB", "gp_ehvi")][96]
    p_a_dp24 = p_a["dp_p24"]
    p_a_delta = p_a["delta_vs_saprot"]
    p_a_p = p_a["p_wild"]
    axes[0].annotate(
        f"GP-EHVI: {100*p_a_dp24:.1f}% ({p_a_delta*100:+.1f} pp, p={p_a_p:.2f})",
        xy=(96, p_a_dp24),
        xytext=(61, 0.154),
        fontsize=6.9,
        color=NC_PALETTE["esm2"],
        arrowprops=dict(arrowstyle="-", color=NC_PALETTE["esm2"], lw=0.7),
        zorder=7,
    )
    # Panel B: B=24 star (zero-shot SaProt significantly beats supervised comparators, p<0.05)
    y_b = data[("diverse_one_per_site", "zero_shot_saprot")][24]["dp_p24"]
    axes[1].text(24, y_b + 0.008, "*", ha="center", va="bottom", fontsize=10.5,
                 fontweight="bold", color=NC_PALETTE["saprot_text"], zorder=7)

    # Shared legend below both panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.015),
        ncol=3,
        frameon=False,
        fontsize=6.9,
        handlelength=1.5,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Supplementary Fig. S6b Round-2 MLDE.")
    ap.add_argument("--csv", default=None, help="Path to round2_mlde_hsu_gp.csv")
    ap.add_argument("--out", default="figures/final/figS6b_round2_mlde")
    ap.add_argument("--repo-root", default=None)
    args = ap.parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else get_repo_root(Path(__file__))
    csv_path = Path(args.csv) if args.csv else (
        root / "results" / "aggregate" / "round2_mlde_hsu_gp.csv"
    )
    if not csv_path.is_file():
        alt = root / "results" / "round2_mlde_hsu_gp.csv"
        if alt.is_file():
            csv_path = alt
        else:
            raise SystemExit(f"Missing Round-2 MLDE CSV: {csv_path}")
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    data = load_rows(csv_path)
    fig = build_figure(data, root)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
