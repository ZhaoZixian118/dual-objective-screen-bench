#!/usr/bin/env python3
"""Fig. 4 (Nature Communications): Four-paradigm, five-model extension.

v4 Publication-Grade Polish (aligned with `02_benchmark.png` & `figS5_multiverse_hv_v2.png`):
  - 100% live data loaded from `05_results/four_paradigm_stats.json` &
    `05_results/random_plate_14.json` (zero hardcoded numbers).
  - Compressed top conceptual legend strip (~14.5% figure height) with crisp
    2-line semantic cards and inverse-folding paradigm bracket, returning
    generous vertical space to Panels A, B, and C.
  - Panel A: Lower-triangular median Spearman rho heatmap with inset colorbar.
  - Panel B: Single-model 14-cluster DP-P@24 lollipop plot with soft split
    background wash, M* (SaProt-650M) row highlight, and non-overlapping random line.
  - Panel C: E1–E6 forest plot + aligned non-superiority statistics table:
      * Eliminates p=0.023 false-positive misreading: explicitly labels the
        one-sided non-superiority test (H0: Delta >= +5 pp), formats right-hand
        columns as `Delta pp` and `p_non-sup (<+5pp)`, and adds a rounded white
        callout card stating both non-superiority rejection and two-sided
        `p_wild` vs 0.
      * Eliminates E6 left-side icon collision with the y-axis spine using
        figure-coordinate layout with guaranteed white clearance.
      * Replaces harsh diagonal hatching on the +5 pp zone with a soft warm
        wash and clean white-backed pill label.
      * Adds `02_benchmark.png`-style left grouping brackets (`Pairwise` vs
        `Multi`), subtle group divider, and soft row/zone washes.

Usage:
    python3 plot_fig9_nc_v4.py \
        --results-dir results \
        --out figures/final/09_four_paradigm_v4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
import numpy as np

# Ensure nature_style.py is importable regardless of working directory
_HERE = Path(__file__).resolve().parent
for _cand in [
    _HERE,
    Path("code/plotting"),
]:
    if (_cand / "nature_style.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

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
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-IF1": NC_PALETTE["if1_text"],
    "ThermoMPNN": NC_PALETTE["thermo_text"],
}

# Editorial neutrals & semantic washes
INK_CHARCOAL = NC_PALETTE["ink"]
MUTED_TEXT = NC_PALETTE["muted"]
MUTED_SLATE = NC_PALETTE["muted"]
CARD_BG = NC_PALETTE["card_bg"]
CARD_BORDER = NC_PALETTE["border"]
E6_BAND_BG = NC_PALETTE["pos_wash"]
ESM2_BAND_BG = NC_PALETTE["esm2_tint"]
THRESHOLD_VERMILION = NC_PALETTE["fusion"]
WARM_WASH = NC_PALETTE["fusion_tint"]
COOL_WASH = NC_PALETTE["if1_tint"]
NEUTRAL_WASH = NC_PALETTE["card_bg"]

# Six-paradigm clean-panel display names & NC_PALETTE-derived bar colours
SHORT_TO_DISPLAY6: Dict[str, str] = {
    "esm2": "ESM-2",
    "esmc": "ESM-C",
    "saprot": "SaProt",
    "gemme": "GEMME",
    "vespag": "VespaG",
    "mpnn": "ProteinMPNN",
    "if1": "ESM-IF1",
    "thermo": "ThermoMPNN",
    "foldx5": "FoldX 5.1*",
}
SIX_PALETTE: Dict[str, str] = {
    "ESM-2": NC_PALETTE["esm2"],
    "ESM-C": NC_PALETTE["if1_edge"],
    "SaProt": NC_PALETTE["saprot"],
    "GEMME": NC_PALETTE["tier2_edge"],
    "VespaG": NC_PALETTE["tier2"],
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-IF1": NC_PALETTE["if1"],
    "ThermoMPNN": NC_PALETTE["thermo"],
    "FoldX 5.1*": NC_PALETTE["thermo_text"],
}


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format a signed float using a true Unicode minus ('−') for negative values."""
    return f"{val:+.{decimals}f}".replace("-", "\u2212")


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


def _draw_paradigm_strip(ax: plt.Axes) -> None:
    """Draw compact, refined 4-paradigm / 5-model top visual legend strip (~14.5% height)."""
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    # (model, compact_paradigm_desc, x0, w, approx_title_width_in_axes_frac)
    cards = [
        ("ESM-2", "Seq LM · 1D AA", 0.004, 0.186, 0.044),
        ("SaProt", "Seq–3Di · AA × 3Di", 0.204, 0.186, 0.048),
        ("ProteinMPNN", "Inv. fold · k-NN graph", 0.404, 0.188, 0.094),
        ("ESM-IF1", "Inv. fold · 3D backbone", 0.606, 0.186, 0.058),
        ("ThermoMPNN", "Sup. ΔΔG · Stability", 0.806, 0.190, 0.094),
    ]

    for model, desc, x0, w, title_w in cards:
        col = EDITORIAL_PARADIGM_COLORS[model]
        ec_mk = EDITORIAL_PARADIGM_EDGE_COLORS[model]
        hdr_col = EDITORIAL_BANNER_TEXT_COLORS[model]
        mk = PARADIGM_MARKERS[model]
        fc_mk = "white" if model == "ESM-IF1" else col
        lw_mk = 1.15 if model == "ESM-IF1" else 0.55

        card_patch = mpatches.FancyBboxPatch(
            (x0, 0.06),
            w,
            0.70,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            fc=CARD_BG,
            ec=CARD_BORDER,
            lw=0.55,
            zorder=1,
        )
        ax.add_patch(card_patch)

        # Clean top semantic accent bar clipped to rounded card
        top_bar = mpatches.Rectangle((x0 - 0.005, 0.705), w + 0.010, 0.075, fc=col, ec="none", zorder=2)
        ax.add_patch(top_bar)
        top_bar.set_clip_path(card_patch)

        # Visually centered [marker glyph + model name] pair
        cx = x0 + w / 2.0
        gap = 0.011
        mk_half = 0.0065
        total_w = mk_half * 2.0 + gap + title_w
        x_mk = cx - total_w / 2.0 + mk_half
        x_txt = x_mk + mk_half + gap

        ax.scatter(
            [x_mk],
            [0.52],
            s=26,
            marker=mk,
            facecolors=fc_mk,
            edgecolors=ec_mk,
            linewidths=lw_mk,
            zorder=4,
        )
        ax.text(
            x_txt,
            0.52,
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
            0.22,
            desc,
            ha="center",
            va="center",
            fontsize=6.9,
            color=MUTED_TEXT,
            zorder=3,
        )

    # Subtle top bracket grouping ProteinMPNN + ESM-IF1 into one Inverse Folding paradigm
    ax.plot([0.414, 0.414, 0.782, 0.782], [0.80, 0.87, 0.87, 0.80], color=MUTED_SLATE, lw=0.75)
    ax.text(
        0.598,
        0.89,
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
    results_dir: Path,
) -> Tuple[np.ndarray, List[Tuple[str, float]], List[Dict[str, Any]], float, str, float]:
    """Load Fig. 4 data strictly from 05_results/ JSONs with zero silent fallback."""
    stats_path = results_dir / "four_paradigm_stats.json"
    rand_path = results_dir / "random_plate_14.json"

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
        ci_lo_pp = float(ci_t[0]) * 100.0
        ci_hi_pp = float(ci_t[1]) * 100.0
        p_wild = float(
            get_with_warn(delta_blk, "p_wild", f"{stats_path.name}['configs']['{eid}']['delta_vs_mstar']")
        )
        p_holm = float(get_with_warn(cfg, "p_holm", f"{stats_path.name}['configs']['{eid}']"))

        e_rows.append(
            {
                "id": eid,
                "members": members,
                "delta": delta_pp,
                "ci_lo": ci_lo_pp,
                "ci_hi": ci_hi_pp,
                "p_wild": p_wild,
                "p_holm": p_holm,
            }
        )

    # 4. LOCO 4-paradigm held-out mean for reference verification
    loco4 = get_with_warn(stats, "loco4", stats_path.name)
    loco_mean = float(get_with_warn(loco4, "heldout_mean", f"{stats_path.name}['loco4']"))

    return mat, single_sorted, e_rows, rand_dpp, mstar_display, loco_mean


def _load_clean_stats(stats_path: Path) -> Dict[str, Any]:
    """Load the clean six-paradigm panel (code/81c output) with strict validation."""
    if not stats_path.is_file():
        raise FileNotFoundError(f"Required clean six-paradigm stats missing: {stats_path}")
    data = json.loads(stats_path.read_text(encoding="utf-8"))
    for key in ("full_library_panel", "foldx5_hybrid24_panel"):
        if key not in data or data[key] is None:
            raise ValueError(f"{stats_path}: missing top-level '{key}' (not a clean code/81c output)")
    fl = data["full_library_panel"]
    fx = data["foldx5_hybrid24_panel"]
    singles = get_with_warn(fl, "single_models", f"{stats_path.name}['full_library_panel']")
    full_rows: List[Tuple[str, float]] = []
    for short_id, rec in singles.items():
        if rec.get("is_sensitivity"):
            continue
        if short_id not in SHORT_TO_DISPLAY6:
            continue
        full_rows.append((SHORT_TO_DISPLAY6[short_id], float(rec["dp_p14"])))
    if len(full_rows) != 8:
        raise ValueError(f"Expected 8 full-library single models, found {len(full_rows)}: {full_rows}")
    full_rows.sort(key=lambda kv: kv[1], reverse=True)
    fx_singles = get_with_warn(fx, "single_models", f"{stats_path.name}['foldx5_hybrid24_panel']")
    fx_val = float(get_with_warn(fx_singles, "foldx5", "foldx5_hybrid24_panel.single_models")["dp_p14"])
    mstar_short = str(fl.get("meta", {}).get("mstar", "saprot"))
    mstar_display = SHORT_TO_DISPLAY6.get(mstar_short, "SaProt")
    fusions = fl.get("fusions", {})
    best_name = max(fusions, key=lambda k: float(fusions[k].get("dp_p14", -1.0))) if fusions else ""
    best = fusions.get(best_name, {})
    return {
        "full_rows": full_rows,
        "foldx_val": fx_val,
        "foldx_n": int(fx.get("meta", {}).get("n_variants_total", 0)),
        "n_full_variants": int(fl.get("meta", {}).get("n_variants_total", 0)),
        "mstar_display": mstar_display,
        "best_fusion_name": best_name,
        "best_fusion_delta": float(best.get("delta_vs_mstar_pp", 0.0)),
        "best_fusion_p": float(best.get("p_wild", 1.0)),
        "n_full_fusions": len(fusions),
    }


def build_figure(stats_path: Path, results_dir: Path, out_stem: Path) -> None:
    apply_nature_style()
    mat, _single_sorted_old, e_rows, rand_dpp, _mstar_old, loco_mean = _load_data(results_dir)
    clean = _load_clean_stats(stats_path)
    mstar_display = clean["mstar_display"]

    # 183.0 mm x 132.0 mm double-column Nature Communications six-paradigm figure
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 132.0 * MM_TO_INCH))

    # Row 1: Compact 4-paradigm / 5-model visual legend strip
    ax_strip = fig.add_axes([0.014, 0.858, 0.972, 0.128])
    _draw_paradigm_strip(ax_strip)

    # Row 2: Explicit axes geometry for exact clearance between Panels A, B, and C
    row_bot = 0.088
    row_h = 0.738  # top = 0.826 (~3.2% clean header clearance below strip)

    ax_a = fig.add_axes([0.100, row_bot, 0.214, row_h])
    ax_b = fig.add_axes([0.402, row_bot, 0.156, row_h])
    ax_c = fig.add_axes([0.684, row_bot, 0.300, row_h])

    # =========================================================================
    # PANEL A: Lower-triangular model-model correlation heatmap
    # =========================================================================
    set_panel_title(ax_a, "A", r"Core 5-model $\rho$ (median)", pad=5.0)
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
                        lw=0.8,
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
                ax_a.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        fc="none",
                        ec="white",
                        lw=0.7,
                        zorder=2.5,
                    )
                )
                txt_col = "white" if val >= 0.65 else INK_CHARCOAL
                ax_a.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.9, color=txt_col, zorder=3)

    ax_a.set_xticks(range(len(MODEL_ORDER)))
    ax_a.set_xticklabels(MODEL_ORDER, rotation=36, ha="right", fontsize=6.9)
    ax_a.set_yticks(range(len(MODEL_ORDER)))
    ax_a.set_yticklabels(MODEL_ORDER, fontsize=6.9)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    ax_a.tick_params(length=0)

    # Compact colorbar tucked cleanly into upper-right empty triangle
    cax = ax_a.inset_axes([0.44, 0.81, 0.44, 0.068])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0.30, 0.55, 0.85])
    cb.ax.tick_params(labelsize=6.9, length=2.0, pad=1.5)
    cb.set_label(r"Median $\rho$", fontsize=6.9, labelpad=1.5)

    # =========================================================================
    # PANEL B: Six-paradigm single-model bar chart (8 full-library + FoldX hybrid below divider)
    # =========================================================================
    set_panel_title(ax_b, "B", "6-paradigm singles (14c)", pad=5.0)

    full_rows = clean["full_rows"]  # 8 full-library models sorted descending by DP-P@14
    n_full = len(full_rows)
    y_full = [float(n_full - i) for i in range(n_full)]
    y_foldx = 0.0
    divider_y = 0.5
    x_b_max = 0.285

    ax_b.axvspan(0.0, rand_dpp, fc=NEUTRAL_WASH, ec="none", zorder=0)
    ax_b.axvspan(rand_dpp, x_b_max, fc=COOL_WASH, ec="none", zorder=0)
    for gx in (0.05, 0.10, 0.15, 0.20):
        ax_b.axvline(gx, color=NC_PALETTE["border"], ls=":", lw=0.5, zorder=0.5)
    ax_b.axvline(rand_dpp, color=MUTED_SLATE, ls="--", lw=0.85, zorder=1.2)
    ax_b.text(
        rand_dpp + 0.004,
        n_full + 0.52,
        f"Random ({rand_dpp:.4f})",
        fontsize=6.9,
        color=MUTED_TEXT,
        ha="left",
        va="bottom",
        zorder=3,
    )

    # 8 full-library models: solid bars above the horizontal dashed divider
    for y, (m, val) in zip(y_full, full_rows):
        col = SIX_PALETTE[m]
        is_mstar = m == mstar_display
        if is_mstar:
            ax_b.axhspan(y - 0.42, y + 0.42, fc=NC_PALETTE["saprot_tint"], ec="none", zorder=0.8)
        ax_b.barh(y, val, height=0.62, color=col, edgecolor="white", linewidth=0.4, zorder=2)
        lbl = f"{val:.3f} (M*)" if is_mstar else f"{val:.3f}"
        ax_b.text(
            val + 0.008,
            y,
            lbl,
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if is_mstar else "normal",
            color=INK_CHARCOAL,
            zorder=4,
        )

    # Horizontal dashed divider: FoldX 5.1* hybrid subsample sits strictly below it
    ax_b.axhline(divider_y, color=MUTED_SLATE, ls="--", lw=0.9, zorder=1.5)

    # FoldX 5.1* (hybrid subsample; foldx5_hybrid24_panel): hatched bar below the divider
    fx_val = clean["foldx_val"]
    ax_b.barh(
        y_foldx,
        fx_val,
        height=0.62,
        facecolor="white",
        edgecolor=SIX_PALETTE["FoldX 5.1*"],
        hatch="///",
        linewidth=1.0,
        zorder=2,
    )
    ax_b.text(
        fx_val + 0.008,
        y_foldx,
        f"{fx_val:.3f}*",
        va="center",
        ha="left",
        fontsize=6.9,
        fontweight="bold",
        color=INK_CHARCOAL,
        zorder=4,
    )
    ax_b.text(
        0.006,
        -0.72,
        f"*Hybrid 24-gene panel\n(n = {clean['foldx_n']:,} variants);\nexcl. from full-library\ncomparisons.",
        va="top",
        ha="left",
        fontsize=6.9,
        color=MUTED_TEXT,
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
        zorder=4,
    )

    ax_b.set_yticks(y_full + [y_foldx])
    ax_b.set_yticklabels([m for m, _ in full_rows] + ["FoldX 5.1*"], fontsize=6.9)
    ax_b.set_ylim(-2.35, n_full + 1.05)
    ax_b.set_xlim(0.0, x_b_max)
    ax_b.set_xticks([0.0, 0.1, 0.2])
    ax_b.set_xlabel("DP-P@24 (14 clusters)")

    # =========================================================================
    # PANEL C: E1-E6 Forest Plot + Non-Superiority Statistics Table
    # =========================================================================
    set_panel_title(ax_c, "C", rf"Core E1–E6 vs. $M^*$ ({mstar_display})", pad=5.0)

    # Grouped top-down y coordinates: Pairwise (E1-E4) | divider | Multi-paradigm (E5-E6)
    y_map = {
        "E1": 5.32,
        "E2": 4.32,
        "E3": 3.32,
        "E4": 2.32,
        "E5": 1.12,
        "E6": 0.12,
    }
    divider_y = 1.72
    y_e = [y_map[r["id"]] for r in e_rows]

    x_plot_min = -13.0
    x_plot_max = 9.0   # right boundary of forest plot zone
    x_tbl_end = 30.8   # right boundary of stats table zone
    ax_c.set_xlim(x_plot_min, x_tbl_end)
    ax_c.set_ylim(-1.72, 6.50)

    # Soft zonal background washes (NO diagonal hatching!)
    ax_c.axvspan(x_plot_min, 0.0, fc=NEUTRAL_WASH, ec="none", zorder=0)
    ax_c.axvspan(0.0, 5.0, fc=COOL_WASH, ec="none", zorder=0)
    ax_c.axvspan(5.0, x_plot_max, fc=WARM_WASH, ec="none", zorder=0)

    # Subtle vertical reference gridlines inside forest plot zone
    for gx in (-10.0, -5.0):
        ax_c.axvline(gx, color=NC_PALETTE["border"], ls=":", lw=0.5, zorder=0.5)

    # Zero line and +5 pp practical threshold line
    ax_c.axvline(0.0, color=INK_CHARCOAL, lw=0.9, zorder=2)
    ax_c.axvline(5.0, color=THRESHOLD_VERMILION, ls="--", lw=1.15, zorder=2)
    # Subtle separator between forest plot zone and right-hand numeric table
    ax_c.axvline(x_plot_max, color=CARD_BORDER, lw=0.65, zorder=1.5)

    # Horizontal dotted group divider between Pairwise (E1-E4) and Multi-paradigm (E5-E6)
    ax_c.axhline(divider_y, color=NC_PALETTE["tier2"], ls=":", lw=0.75, zorder=1.5)

    # Clean white-backed pill label for +5 pp threshold, placed in the open
    # E2/E3 row gap inside the warm band (clear of all bars, spine and table)
    ax_c.text(
        5.18,
        3.70,
        "+5 pp",
        fontsize=6.9,
        fontweight="bold",
        color=THRESHOLD_VERMILION,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=THRESHOLD_VERMILION, lw=0.65),
        zorder=5,
    )

    # Compact inline error-bar key in empty top-left space of Panel C (clear of spine & +5 pp badge)
    ax_c.scatter([-11.9], [6.08], s=18, c=INK_CHARCOAL, edgecolors="white", lw=0.4, zorder=5)
    ax_c.text(-11.0, 6.08, "w/ ESM-2", va="center", ha="left", fontsize=6.9, color=INK_CHARCOAL, zorder=5)
    ax_c.scatter([-11.9], [5.68], s=18, c=MUTED_SLATE, edgecolors="white", lw=0.4, zorder=5)
    ax_c.text(-11.0, 5.68, "w/o ESM-2", va="center", ha="left", fontsize=6.9, color=MUTED_SLATE, zorder=5)

    # Right-hand aligned table headers (explicitly marking non-superiority p-value < +5 pp)
    x_col_delta = 17.5
    x_col_pns = 30.2
    ax_c.text(
        x_col_delta,
        5.84,
        r"$\Delta$ pp",
        va="bottom",
        ha="right",
        fontsize=7.0,
        fontweight="bold",
        color=INK_CHARCOAL,
        zorder=5,
    )
    ax_c.text(
        x_col_pns,
        5.84,
        r"$p_{\mathrm{non\text{-}sup}}$" + "\n(<+5 pp)",
        va="bottom",
        ha="right",
        fontsize=6.9,
        fontweight="bold",
        color=MUTED_TEXT,
        linespacing=1.05,
        zorder=5,
    )

    # Draw E1-E6 intervals, aligned stats, and figure-anchored left membership icons + IDs
    trans_fig_y = blended_transform_factory(fig.transFigure, ax_c.transData)
    x_id_fig = 0.606
    x_mk_start_fig = 0.635
    x_mk_step_fig = 0.0091  # 5th marker at 0.635 + 4*0.0091 = 0.6714 -> 2.3 mm clear of spine at 0.684!

    for y, row in zip(y_e, e_rows):
        d = float(row["delta"])
        lo = float(row["ci_lo"])
        hi = float(row["ci_hi"])
        ph = float(row["p_holm"])
        members = row["members"]
        is_e6 = row["id"] == "E6"
        has_esm2 = "ESM-2" in members

        # Highlight E6 (all 5 models / 4 paradigms) with soft #EFF6F3 horizontal row band
        if is_e6:
            ax_c.axhspan(y - 0.36, y + 0.36, fc=E6_BAND_BG, ec="none", zorder=0.6)

        pt_col = INK_CHARCOAL if has_esm2 else MUTED_SLATE
        ax_c.plot([lo, hi], [y, y], color=pt_col, lw=1.4, zorder=3)
        ax_c.plot([lo, lo], [y - 0.13, y + 0.13], color=pt_col, lw=1.0, zorder=3)
        ax_c.plot([hi, hi], [y - 0.13, y + 0.13], color=pt_col, lw=1.0, zorder=3)
        ax_c.scatter([d], [y], s=32, c=pt_col, edgecolors="white", lw=0.45, zorder=4)

        # Left E1-E6 bold label in figure-x coordinates (zero spine or icon collision)
        ax_c.text(
            x_id_fig,
            y,
            row["id"],
            transform=trans_fig_y,
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=INK_CHARCOAL if has_esm2 else MUTED_TEXT,
            clip_on=False,
            zorder=5,
        )

        # 5-shape grayscale-safe membership markers in figure-x coordinates
        for k, mem in enumerate(members):
            col = EDITORIAL_PARADIGM_COLORS[mem]
            ec = EDITORIAL_PARADIGM_EDGE_COLORS[mem]
            mk = PARADIGM_MARKERS[mem]
            fc = "white" if mem == "ESM-IF1" else col
            lw = 1.05 if mem == "ESM-IF1" else 0.35
            ax_c.scatter(
                [x_mk_start_fig + k * x_mk_step_fig],
                [y],
                transform=trans_fig_y,
                s=22,
                marker=mk,
                facecolors=fc,
                edgecolors=ec,
                linewidths=lw,
                clip_on=False,
                zorder=5,
            )

        # Right-aligned numeric columns: Delta pp | p_non-sup
        txt_col = INK_CHARCOAL if has_esm2 else MUTED_TEXT
        fw = "bold" if is_e6 else "normal"
        ax_c.text(
            x_col_delta,
            y,
            _fmt_signed(d, 2),
            va="center",
            ha="right",
            fontsize=6.9,
            fontweight=fw,
            color=txt_col,
            zorder=5,
        )
        ax_c.text(
            x_col_pns,
            y,
            ("<0.001" if ph < 0.001 else f"{ph:.3f}"),
            va="center",
            ha="right",
            fontsize=6.9,
            fontweight=fw,
            color=MUTED_TEXT if not is_e6 else INK_CHARCOAL,
            zorder=5,
        )

    # Left grouping brackets matching 02_benchmark.png & figS5_multiverse_hv_v2.png
    _draw_bracket(fig, ax_c, x_spine=0.597, x_tip=0.602, y0=y_map["E4"] - 0.28, y1=y_map["E1"] + 0.28, color=NC_PALETTE["tier1"])
    ax_c.text(
        0.581,
        0.5 * (y_map["E1"] + y_map["E4"]),
        "Pairwise\n(4)",
        transform=trans_fig_y,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["tier1"],
        clip_on=False,
    )

    _draw_bracket(fig, ax_c, x_spine=0.597, x_tip=0.602, y0=y_map["E6"] - 0.28, y1=y_map["E5"] + 0.28, color=NC_PALETTE["mpnn"])
    ax_c.text(
        0.581,
        0.5 * (y_map["E5"] + y_map["E6"]),
        "Multi\n(2)",
        transform=trans_fig_y,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["mpnn"],
        clip_on=False,
    )

    # Dynamic statistical summary card strictly inside Panel C bounds (zero right-edge clipping)
    n_rej = sum(1 for r in e_rows if r["p_holm"] < 0.05)
    n_tot = len(e_rows)
    max_p_ns = max(r["p_holm"] for r in e_rows)
    min_p_wild_esm2 = min(r["p_wild"] for r in e_rows if "ESM-2" in r["members"])
    mstar_dpp = dict(full_rows)[mstar_display]
    loco_delta_pp = (loco_mean - mstar_dpp) * 100.0

    card_txt = (
        rf"Non-sup. ($H_0$: $\Delta \geq$ +5 pp): {n_rej}/{n_tot}, $p_{{\mathrm{{non\text{{-}}sup}}}} \leq {math.ceil(max_p_ns * 1000) / 1000:.3f}$"
        "\n"
        rf"vs 0: w/ ESM-2 $p_{{\mathrm{{wild}}}} \geq {min_p_wild_esm2:.2f}$ · LOCO {_fmt_signed(loco_delta_pp, 2)} pp"
    )
    ax_c.text(
        0.505,
        0.055,
        card_txt,
        transform=ax_c.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=INK_CHARCOAL,
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CARD_BORDER, lw=0.75, alpha=0.97),
        zorder=6,
    )

    ax_c.set_yticks(y_e)
    ax_c.set_yticklabels([""] * len(e_rows))
    ax_c.tick_params(axis="y", length=2.5)
    ax_c.set_xticks([-10, -5, 0, 5])
    ax_c.set_xlabel(r"$\Delta$DP-P@24 vs. $M^*$ (pp, 95% $t$-CI)")

    save_nature_figure(fig, out_stem, expected_width_mm=183.0, script_file=__file__)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate polished Nature Communications Fig. 4 v4 (Six-paradigm extension)."
    )
    repo = get_repo_root(Path(__file__))
    parser.add_argument(
        "--stats",
        default=None,
        help="Clean six-paradigm stats JSON (default: results/v10_clean_six_paradigm_fusion_stats.json).",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Directory containing four_paradigm_stats.json and random_plate_14.json (default: results/).",
    )
    parser.add_argument(
        "--out",
        default="figures/final/09_four_paradigm",
        help="Output path stem without extension.",
    )
    args = parser.parse_args()
    stats_path = Path(args.stats) if args.stats else repo / "results" / "v10_clean_six_paradigm_fusion_stats.json"
    results_dir = Path(args.results_dir) if args.results_dir else repo / "results"
    build_figure(stats_path, results_dir, Path(args.out))


if __name__ == "__main__":
    main()
