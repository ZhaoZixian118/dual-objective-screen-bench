"""Fig. 1 (Nature Communications): Hero workflow (1A) + G6PD/BRAF selection geometry (1B, 1C)
with 2D Gaussian KDE coupling contours, Top-24 hit scoreboards, and detached P80 × P80 zooms.

Usage:
    python code/plotting/plot_fig1_nc.py \
        --asset-1a figures/assets/fig1a_hero_v4.jpg \
        --out figures/final/01_figure1_combined

Data sources (strictly read from local files, zero invented points):
    - data/processed/paired/T1_G6PD.csv
    - data/processed/paired/T2_BRAF.csv
    - results/scores/esm2_650m_{G6PD,BRAF}.csv
    - results/scores/thermompnn_{G6PD,BRAF}.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde, spearmanr

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    embed_clean_illustration,
    get_repo_root,
    resolve_output_stem,
    save_nature_figure,
    set_panel_title,
)


def _find_col(df: pd.DataFrame, candidates: list[str], fallback_idx: Optional[int] = None) -> str:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    for cand in candidates:
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    if fallback_idx is not None:
        return df.columns[fallback_idx]
    raise KeyError(f"None of {candidates} found in columns {list(df.columns)}")


def _resolve_asset_1a(repo: Path, asset_arg: str) -> Path:
    """Resolve --asset-1a, falling back to v3 and then the legacy artwork."""
    p = Path(asset_arg)
    candidate = p if p.is_absolute() else (repo / p)
    if candidate.exists():
        return candidate

    for name in ("fig1a_hero_v3.jpg", "fig1a_hero.jpg"):
        fallback = repo / "figures/assets" / name
        if fallback.exists():
            print(f"[NOTICE] {candidate} not found; falling back to {fallback}.")
            return fallback
    return candidate


def _load_protein_panel(
    repo: Path,
    paired_rel: str,
    gene: str,
    budget: int = 24,
    rrf_k: int = 60,
) -> Tuple[pd.DataFrame, float]:
    paired = pd.read_csv(repo / paired_rel)
    var_col = _find_col(paired, ["variant", "mutant", "mutation", "hgvs_pro"])
    ab_col = _find_col(paired, ["abundance", "abun", "vamp", "score_abundance"])
    ac_col = _find_col(paired, ["activity", "act", "func", "score_activity"])

    df = paired[[var_col, ab_col, ac_col]].copy()
    df.columns = ["variant", "abundance", "activity"]
    df = df.dropna().drop_duplicates(subset=["variant"])

    # Load ESM-2 and ThermoMPNN scores
    esm_path = repo / f"results/scores/esm2_650m_{gene}.csv"
    thm_path = repo / f"results/scores/thermompnn_{gene}.csv"
    esm = pd.read_csv(esm_path)
    thm = pd.read_csv(thm_path)

    esm_v = _find_col(esm, ["variant", "mutant", "mutation"])
    esm_s = _find_col(esm, ["score", "esm2", "ll", "llr"], fallback_idx=-1)
    thm_v = _find_col(thm, ["variant", "mutant", "mutation"])
    thm_s = _find_col(thm, ["score", "thermompnn", "ddg"], fallback_idx=-1)

    df = df.merge(
        esm[[esm_v, esm_s]].rename(columns={esm_v: "variant", esm_s: "esm2"}),
        on="variant",
        how="inner",
    )
    df = df.merge(
        thm[[thm_v, thm_s]].rename(columns={thm_v: "variant", thm_s: "thermo"}),
        on="variant",
        how="inner",
    )

    # Within-protein empirical percentiles (0 to 1)
    df["ab_pct"] = df["abundance"].rank(pct=True)
    df["ac_pct"] = df["activity"].rank(pct=True)
    df["dual_pos"] = (df["ab_pct"] >= 0.80) & (df["ac_pct"] >= 0.80)

    # Rankings (higher score = better; flip sign automatically if raw ddG correlates negatively with abundance)
    if spearmanr(df["thermo"], df["abundance"]).statistic < 0:
        df["thermo"] = -df["thermo"]

    df["r_esm"] = df["esm2"].rank(ascending=False, method="average")
    df["r_thm"] = df["thermo"].rank(ascending=False, method="average")
    df["c2_rrf"] = 1.0 / (rrf_k + df["r_esm"]) + 1.0 / (rrf_k + df["r_thm"])

    df["pick_esm"] = df["r_esm"] <= budget
    df["pick_thm"] = df["r_thm"] <= budget
    df["pick_c2"] = df["c2_rrf"].rank(ascending=False, method="first") <= budget

    rho = float(spearmanr(df["abundance"], df["activity"]).statistic)
    return df, rho


def _pareto_front(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute upper-right non-dominated Pareto front."""
    order = np.argsort(-x)
    xs, ys = x[order], y[order]
    fx, fy = [], []
    best_y = -np.inf
    for xi, yi in zip(xs, ys):
        if yi >= best_y:
            fx.append(xi)
            fy.append(yi)
            best_y = yi
    return np.asarray(fx), np.asarray(fy)


def _add_kde_contours(ax: plt.Axes, x: np.ndarray, y: np.ndarray) -> None:
    """Overlay 3 subtle 2D Gaussian KDE density contour lines to reveal coupling orientation."""
    if len(x) < 20:
        return
    try:
        kde = gaussian_kde(np.vstack([x, y]))
        gx, gy = np.mgrid[0.0:1.0:64j, 0.0:1.0:64j]
        zz = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        pos = zz[zz > 0]
        if pos.size == 0:
            return
        levels = np.quantile(pos, [0.45, 0.70, 0.88])
        if np.all(np.diff(levels) > 0):
            ax.contour(
                gx,
                gy,
                zz,
                levels=levels,
                colors="#64748B",
                alpha=0.38,
                linewidths=0.65,
                zorder=2,
            )
    except Exception:
        return


def draw_panel_a(ax_a: plt.Axes, asset_path: Path) -> None:
    """Render Panel A hero schematic with vector labels aligned in pure-white margins."""
    ax_a.set_axis_off()
    set_panel_title(ax_a, "A", "Small-budget dual-objective screening", pad=5.0)

    # Embed 21:9 (3061 x 1312) artwork in the middle band, anchored left so it spans
    # ~0.00..0.885 of ax_a width and leaves clean pure-white top, bottom, and right bands.
    ax_img = ax_a.inset_axes([0.0, 0.10, 0.805, 0.80])
    embed_clean_illustration(ax_img, asset_path, white_threshold=248, aspect="equal")
    ax_img.set_anchor("W")

    # Top band (pixel-locked to artwork feature x-centers in fig1a_hero_v3.jpg):
    # enzyme=0.157, lenses=0.380, Pareto plane=0.595, 24-well plates=0.836
    top_headers = [
        (0.100, "Unlabeled library\n(24 proteins, 173,005 scored variants)", False),
        (0.400, "5 models across\n4 paradigms", True),
        (0.600, "Dual-objective\nPareto space", False),
        (0.840, "24-well plates\n(B = 12–96)", False),
    ]
    for hx, label, is_bold in top_headers:
        ax_img.text(
            hx,
            1.01,
            label,
            transform=ax_img.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if is_bold else "normal",
            color=NC_PALETTE["ink"],
            zorder=5,
            clip_on=False,
        )

    # Bottom band (clean pure-white margin below artwork, well separated horizontally)
    ax_img.text(
        0.365,
        -0.025,
        "ESM-2 · SaProt · ProteinMPNN\nESM-IF1 · ThermoMPNN",
        transform=ax_img.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        linespacing=1.15,
        color=NC_PALETTE["muted"],
        zorder=5,
        clip_on=False,
    )
    ax_img.text(
        0.615,
        -0.025,
        "Abundance × Activity",
        transform=ax_img.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["muted"],
        zorder=5,
        clip_on=False,
    )

    # Far-right pure-white margin directly beside the 3 stacked isometric 24-well plates
    # (exact measured right-corner vertical centers in fig1a_hero_v3.jpg: 0.659, 0.486, 0.308)
    plate_labels = [
        (0.659, "Single (ESM-2)\nDP-P: 0.132", NC_PALETTE["esm2"], True),
        (0.486, "Fusion (C2 RRF)\n0.117 (\u22121.5 pp)", NC_PALETTE["fusion"], True),
        (0.308, "Zero-hit plate (14-cl.)\nZHR: 33.9% \u2192 39.9%", "#8B1E1E", True),
    ]
    for py_img, label, color, is_bold in plate_labels:
        ax_img.text(
            0.995,
            py_img,
            label,
            transform=ax_img.transAxes,
            ha="left",
            va="center",
            fontsize=7.0,
            linespacing=1.18,
            fontweight="bold" if is_bold else "normal",
            color=color,
            zorder=5,
            clip_on=False,
        )


def _plot_scatter_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    rho: float,
    letter: str,
    title: str,
    show_ylabel: bool = True,
    zoom: bool = False,
    stats_loc: str = "upper left",
) -> None:
    # Background cloud (rasterized for clean fast PDF)
    if zoom:
        sub = df[(df["ab_pct"] >= 0.78) & (df["ac_pct"] >= 0.78)]
        s_bg, alpha_bg = 5.0, 0.30
    else:
        sub = df
        s_bg, alpha_bg = 2.0, 0.25

    ax.scatter(
        sub["ab_pct"],
        sub["ac_pct"],
        s=s_bg,
        c="#CBD5E1",
        alpha=alpha_bg,
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )

    # Subtle 2D Gaussian KDE density contours on main scatter panels (coupling direction)
    if not zoom:
        _add_kde_contours(ax, df["ab_pct"].to_numpy(), df["ac_pct"].to_numpy())

    # Dual-positive P80 × P80 shaded box
    ax.add_patch(
        Rectangle(
            (0.80, 0.80),
            0.20,
            0.20,
            fc=NC_PALETTE["mpnn"],
            alpha=0.14,
            ec=NC_PALETTE["mpnn"],
            ls="--",
            lw=1.0,
            zorder=2.5,
        )
    )

    # Pareto front
    fx, fy = _pareto_front(df["ab_pct"].to_numpy(), df["ac_pct"].to_numpy())
    ax.step(fx, fy, where="post", color=NC_PALETTE["ink"], lw=1.1, zorder=3)

    # In zoom panels, filter foreground markers strictly to P80 × P80 so exterior points are never sliced on spines.
    fg_df = df[(df["ab_pct"] >= 0.80) & (df["ac_pct"] >= 0.80)] if zoom else df

    # Concentric layered markers (zero jitter)
    # 1. ThermoMPNN: hollow amber triangles (frame concentric C2 X in zoom panels)
    thm_df = fg_df[fg_df["pick_thm"]]
    if zoom:
        thm_non = thm_df[~thm_df["dual_pos"]]
        thm_hit = thm_df[thm_df["dual_pos"]]
        ax.scatter(
            thm_non["ab_pct"],
            thm_non["ac_pct"],
            marker="^",
            s=24,
            facecolors="none",
            edgecolors=NC_PALETTE["thermo"],
            linewidths=1.0,
            zorder=4,
        )
        ax.scatter(
            thm_hit["ab_pct"],
            thm_hit["ac_pct"],
            marker="^",
            s=78,
            facecolors="none",
            edgecolors=NC_PALETTE["thermo_text"],
            linewidths=1.35,
            zorder=9,
        )
    else:
        ax.scatter(
            thm_df["ab_pct"],
            thm_df["ac_pct"],
            marker="^",
            s=18,
            facecolors="none",
            edgecolors=NC_PALETTE["thermo"],
            linewidths=1.0,
            zorder=4,
        )

    # 2. ESM-2: editorial blue filled circles (larger with dark ring if dual-positive)
    esm_df = fg_df[fg_df["pick_esm"]]
    esm_non = esm_df[~esm_df["dual_pos"]]
    esm_hit = esm_df[esm_df["dual_pos"]]
    ax.scatter(
        esm_non["ab_pct"],
        esm_non["ac_pct"],
        marker="o",
        s=26 if zoom else 19,
        c=NC_PALETTE["esm2"],
        edgecolors="white",
        linewidths=0.45,
        zorder=5,
    )
    ax.scatter(
        esm_hit["ab_pct"],
        esm_hit["ac_pct"],
        marker="o",
        s=58 if zoom else 44,
        c=NC_PALETTE["esm2"],
        edgecolors=NC_PALETTE["ink"],
        linewidths=1.25,
        zorder=6,
    )

    # 3. C2 RRF: terracotta X with crisp white halo on top
    c2_df = fg_df[fg_df["pick_c2"]]
    c2_non = c2_df[~c2_df["dual_pos"]]
    c2_hit = c2_df[c2_df["dual_pos"]]
    ax.scatter(
        c2_non["ab_pct"],
        c2_non["ac_pct"],
        marker="X",
        s=24 if zoom else 18,
        c=NC_PALETTE["fusion"],
        edgecolors="white",
        linewidths=0.45,
        zorder=7,
    )
    ax.scatter(
        c2_hit["ab_pct"],
        c2_hit["ac_pct"],
        marker="X",
        s=46 if zoom else 34,
        c=NC_PALETTE["fusion"],
        edgecolors="white",
        linewidths=0.8,
        zorder=8,
    )

    if zoom:
        ax.set_xlim(0.785, 1.015)
        ax.set_ylim(0.785, 1.015)
        ax.set_xticks([0.8, 0.9, 1.0])
        ax.set_yticks([0.8, 0.9, 1.0])
        ax.set_title(
            title,
            loc="left",
            fontsize=7.2,
            fontweight="bold",
            pad=3.0,
            color=NC_PALETTE["muted"],
        )
    else:
        ax.set_xlim(-0.025, 1.025)
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Abundance percentile")
        if show_ylabel:
            ax.set_ylabel("Activity percentile")
        else:
            ax.set_yticklabels([])
        set_panel_title(ax, letter, title)

        # Live Top-24 dual-positive hit scoreboard computed directly from DataFrame
        n_esm = int((df["pick_esm"] & df["dual_pos"]).sum())
        n_c2 = int((df["pick_c2"] & df["dual_pos"]).sum())
        n_thm = int((df["pick_thm"] & df["dual_pos"]).sum())

        rho_str = f"{rho:+.2f}".replace("-", "\u2212")
        if stats_loc == "lower left":
            sx, sy, ha, va = 0.03, 0.04, "left", "bottom"
        elif stats_loc == "lower right":
            sx, sy, ha, va = 0.97, 0.04, "right", "bottom"
        else:
            sx, sy, ha, va = 0.03, 0.96, "left", "top"

        stats_text = (
            f"n = {len(df):,}  |  $\\rho$ = {rho_str}\n"
            f"hits: ESM-2 {n_esm} | C2 {n_c2} | Thm {n_thm}"
        )
        ax.text(
            sx,
            sy,
            stats_text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=6.9,
            color=NC_PALETTE["ink"],
            zorder=10,
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc="white",
                ec=NC_PALETTE["border"],
                lw=0.6,
                alpha=0.94,
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-1a", default="figures/assets/fig1a_hero_v4.jpg")
    parser.add_argument("--out", default="figures/final/01_figure1_combined")
    args = parser.parse_args()

    apply_nature_style()
    repo = get_repo_root(Path(__file__))
    asset_1a = _resolve_asset_1a(repo, args.asset_1a)

    df_g6pd, rho_g6pd = _load_protein_panel(repo, "data/processed/paired/T1_G6PD.csv", "G6PD")
    df_braf, rho_braf = _load_protein_panel(repo, "data/processed/paired/T2_BRAF.csv", "BRAF")

    # 183.0 mm x 186.0 mm double-column figure (well within 225 mm NC limit)
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 186.0 * MM_TO_INCH))
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.16, 1.0],
        hspace=0.14,
        left=0.068,
        right=0.985,
        top=0.958,
        bottom=0.108,
    )

    # Panel A: Full-width container axes keeps title flush-left with Panel B
    ax_a = fig.add_subplot(outer[0])
    draw_panel_a(ax_a, asset_1a)

    # Bottom row: B, C main scatters + detached zoom column
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        2,
        3,
        subplot_spec=outer[1],
        width_ratios=[1.0, 1.0, 0.48],
        height_ratios=[1.0, 1.0],
        wspace=0.28,
        hspace=0.34,
    )

    ax_b = fig.add_subplot(gs_bot[:, 0])
    ax_b.set_box_aspect(1.0)
    _plot_scatter_panel(
        ax_b,
        df_g6pd,
        rho_g6pd,
        "B",
        "G6PD (positive coupling)",
        show_ylabel=True,
        zoom=False,
        stats_loc="upper left",
    )

    ax_c = fig.add_subplot(gs_bot[:, 1])
    ax_c.set_box_aspect(1.0)
    _plot_scatter_panel(
        ax_c,
        df_braf,
        rho_braf,
        "C",
        "BRAF (negative coupling)",
        show_ylabel=False,
        zoom=False,
        stats_loc="lower left",
    )

    ax_zb = fig.add_subplot(gs_bot[0, 2])
    ax_zb.set_box_aspect(1.0)
    _plot_scatter_panel(
        ax_zb, df_g6pd, rho_g6pd, "", "B' G6PD zoom", show_ylabel=False, zoom=True
    )

    ax_zc = fig.add_subplot(gs_bot[1, 2])
    ax_zc.set_box_aspect(1.0)
    _plot_scatter_panel(
        ax_zc, df_braf, rho_braf, "", "C' BRAF zoom", show_ylabel=False, zoom=True
    )

    # Clean unified bottom legend
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=NC_PALETTE["esm2"],
            markeredgecolor="white",
            markersize=5.4,
            label="ESM-2 top-24",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="none",
            markeredgecolor=NC_PALETTE["thermo"],
            markeredgewidth=1.0,
            markersize=5.4,
            label="ThermoMPNN top-24",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor=NC_PALETTE["fusion"],
            markeredgecolor="white",
            markersize=5.4,
            label="C2 RRF top-24 (concentric = shared)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=NC_PALETTE["esm2"],
            markeredgecolor=NC_PALETTE["ink"],
            markeredgewidth=1.2,
            markersize=6.0,
            label="Dark ring: dual-positive hit",
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            fc=NC_PALETTE["mpnn"],
            alpha=0.14,
            ec=NC_PALETTE["mpnn"],
            ls="--",
            lw=1.0,
            label="Dual-positive (P80 × P80)",
        ),
        Line2D([0], [0], color=NC_PALETTE["ink"], lw=1.1, label="Pareto front"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.52, 0.008),
        columnspacing=1.2,
        handletextpad=0.45,
        fontsize=7.0,
    )

    save_nature_figure(
        fig,
        resolve_output_stem(args.out, Path(__file__)),
        expected_width_mm=183.0,
    )


if __name__ == "__main__":
    main()
