"""Fig. 7 v4 (Nature Communications): Precision–risk trade-off and budget trajectories.

Publication-grade refinement matching 02_benchmark.png & figS5_multiverse_hv_v2.png:
  - Canvas: 183.0 mm x 96.0 mm (double-column NC width), all fonts >= 6.9 pt, Type 42 PDF
  - Zero hardcoding: all metrics dynamically loaded from results directory
    (canonical_results.json, random_plate_14.json, cascade_results.csv).
  - Panel A (Precision–risk trade-off at B = 24):
      * Soft pastel quadrant washes anchored at ESM-2: pale green upper-left
        ("Higher yield, lower risk") and pale warm lower-right ("Dominated by ESM-2")
      * Visual hierarchy: ESM-2 (hero blue double-ring circle) & C2 RRF (hero vermilion
        square) as focal points; C4 (stability-first) demoted to low-key hollow slate diamond
        with "(exploratory; fails P90 & WT)" annotation
      * Clean, straight, collision-free leader lines for C1 z-score, C3 Pareto, C5 ESM-2-first
  - Panel B (2x2 Budget trajectories, B = 12–96):
      * Core 4 strategies: ESM-2 (deep blue solid), C4 (stability-first) (slate dash-dot),
        C2 RRF (vermilion solid), ThermoMPNN (amber thin solid)
      * Secondary/background curves faded to ultra-light #D9E2EC (lw=0.7, alpha=0.65)
        with zero background scatter clutter; subtle ESM-2 dotted reference in C4 & C2 facets
      * Clean rounded summary callout pills anchored in open whitespace per facet

Usage:
    python3 plot_fig7_nc_v4.py \
        --results-dir /working_dir/c_0b5cabd450d74699/workspace_29/05_results \
        --out /working_dir/c_0b5cabd450d74699/artifacts/file_generation/ttl=63d/output/07_risk_return_v4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Ensure nature_style.py is importable whether run from workspace or artifacts output dir
_SCRIPT_DIR = Path(__file__).resolve().parent
_CANDIDATE_STYLE_DIRS = [
    _SCRIPT_DIR,
    Path("/working_dir/c_0b5cabd450d74699/workspace_29/04_code/code/plotting"),
]
for _d in _CANDIDATE_STYLE_DIRS:
    if (_d / "nature_style.py").is_file() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
        break

from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_repo_root,
    get_with_warn,
    save_nature_figure,
    set_panel_title,
)

_REQUIRED_BUDGETS: Tuple[int, ...] = (12, 24, 48, 96)
_RAW_TO_DISPLAY: Dict[str, str] = {
    "S_act": "ESM-2",
    "S_stb": "ThermoMPNN",
    "C1": "C1 z-score",
    "C2": "C2 RRF",
    "C3": "C3 Pareto",
    "C4": "C4 (stability-first)",
    "C5": "C5 ESM-2-first",
}
_REQUIRED_PANEL_A_KEYS: Tuple[str, ...] = tuple(_RAW_TO_DISPLAY.values()) + ("random plate",)
_ALL_PANEL_B_KEYS: Tuple[str, ...] = tuple(_RAW_TO_DISPLAY.values())


def _require_finite_float(val: Any, label: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {label}: {val!r}") from exc
    if not np.isfinite(v):
        raise ValueError(f"Non-finite value for {label}: {val!r}")
    return v


def _fmt_signed_pp(val: float) -> str:
    """Format signed percentage-point delta with proper typographic minus sign."""
    if val < 0:
        return f"\u2212{abs(val):.1f} pp"
    return f"+{val:.1f} pp"


def _resolve_results_dir(repo: Optional[Path], results_dir: Optional[Path]) -> Path:
    """Resolve the results directory containing canonical_results.json et al."""
    if results_dir is not None:
        rdir = results_dir.resolve()
        if not rdir.is_dir():
            raise FileNotFoundError(f"--results-dir does not exist: {rdir}")
        return rdir

    candidates: List[Path] = []
    if repo is not None:
        r = repo.resolve()
        candidates.extend([r / "05_results", r / "results", r])
    else:
        default_root = get_repo_root(Path(__file__))
        candidates.extend([
            default_root / "05_results",
            default_root / "results",
            Path("/working_dir/c_0b5cabd450d74699/workspace_29/05_results"),
        ])

    for cand in candidates:
        if (cand / "canonical_results.json").is_file():
            return cand

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate canonical_results.json in any candidate directory: {searched}"
    )


def load_fig7_data(results_dir: Path) -> Dict[str, Any]:
    """Dynamically load all Panel A & Panel B metrics from results_dir (zero hardcoding)."""
    canon_path = results_dir / "canonical_results.json"
    rand_path = results_dir / "random_plate_14.json"
    casc_path = results_dir / "cascade_results.csv"

    for p in (canon_path, rand_path, casc_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required data file not found: {p}")

    out: Dict[str, Any] = {
        "panel_a": {},
        "panel_b": {"budgets": list(_REQUIRED_BUDGETS), "trajectories": {}},
    }

    # 1. canonical_results.json -> Panel A (B=24) & core trajectories
    canon = json.loads(canon_path.read_text(encoding="utf-8"))
    summary = get_with_warn(canon, "strategy_summary_14", str(canon_path))
    for raw_k, disp_name in _RAW_TO_DISPLAY.items():
        rec = get_with_warn(summary, raw_k, f"{canon_path}['strategy_summary_14']")
        zhr = _require_finite_float(
            get_with_warn(rec, "zhr", f"strategy_summary_14.{raw_k}"),
            f"strategy_summary_14.{raw_k}.zhr",
        )
        dpp = _require_finite_float(
            get_with_warn(rec, "dp_p", f"strategy_summary_14.{raw_k}"),
            f"strategy_summary_14.{raw_k}.dp_p",
        )
        out["panel_a"][disp_name] = {"zhr": zhr, "dpp": dpp}

    curves = get_with_warn(canon, "budget_curves", str(canon_path))
    bc14 = get_with_warn(curves, "cluster14", f"{canon_path}['budget_curves']")
    for raw_k, disp_name in (("S_act", "ESM-2"), ("C4", "C4 (stability-first)"), ("C2", "C2 RRF")):
        zhr_list: List[float] = []
        dpp_list: List[float] = []
        for b in _REQUIRED_BUDGETS:
            b_rec = get_with_warn(bc14, str(b), f"{canon_path}['budget_curves']['cluster14']")
            s_rec = get_with_warn(b_rec, raw_k, f"budget_curves.cluster14.{b}")
            zhr_list.append(
                _require_finite_float(
                    get_with_warn(s_rec, "zhr", f"budget_curves.cluster14.{b}.{raw_k}"),
                    f"budget_curves.cluster14.{b}.{raw_k}.zhr",
                )
            )
            dpp_list.append(
                _require_finite_float(
                    get_with_warn(s_rec, "dp_p", f"budget_curves.cluster14.{b}.{raw_k}"),
                    f"budget_curves.cluster14.{b}.{raw_k}.dp_p",
                )
            )
        out["panel_b"]["trajectories"][disp_name] = {"zhr": zhr_list, "dpp": dpp_list}

    # 2. random_plate_14.json -> random plate + 14-cluster gene membership map
    rand = json.loads(rand_path.read_text(encoding="utf-8"))
    rp14 = get_with_warn(rand, "cluster14", str(rand_path))
    rp_src = f"{rand_path}['cluster14']"
    out["panel_a"]["random plate"] = {
        "zhr": _require_finite_float(get_with_warn(rp14, "zhr", rp_src), f"{rp_src}.zhr"),
        "dpp": _require_finite_float(get_with_warn(rp14, "dp_p", rp_src), f"{rp_src}.dp_p"),
    }

    per_cluster = get_with_warn(rp14, "per_cluster", rp_src)
    if not isinstance(per_cluster, dict) or len(per_cluster) != 14:
        raise RuntimeError(
            f"Expected 14 clusters in {rp_src}['per_cluster'], got "
            f"{len(per_cluster) if isinstance(per_cluster, dict) else type(per_cluster).__name__}"
        )
    gene_to_cluster: Dict[str, str] = {}
    for cluster_name, cinfo in per_cluster.items():
        for gene in get_with_warn(cinfo, "members", f"{rp_src}['per_cluster']['{cluster_name}']"):
            gene_to_cluster[str(gene)] = str(cluster_name)

    # 3. cascade_results.csv -> compute 14-cluster trajectories for ThermoMPNN + C1, C3, C5
    by_sb_cluster: Dict[Tuple[str, int, str], List[Tuple[float, float]]] = defaultdict(list)
    with casc_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"Empty CSV file: {casc_path}")

    for row in rows:
        raw_s = str(get_with_warn(row, "strategy", str(casc_path))).strip()
        b_val = int(round(_require_finite_float(get_with_warn(row, "budget", str(casc_path)), "budget")))
        gene = str(get_with_warn(row, "gene", str(casc_path))).strip()
        zhr = _require_finite_float(get_with_warn(row, "zhr", str(casc_path)), "zhr")
        dpp = _require_finite_float(get_with_warn(row, "dp_p", str(casc_path)), "dp_p")
        if gene in gene_to_cluster:
            by_sb_cluster[(raw_s, b_val, gene_to_cluster[gene])].append((zhr, dpp))

    clusters_sorted = sorted(set(gene_to_cluster.values()))
    for raw_s in ("S_stb", "C1", "C3", "C5"):
        disp_name = _RAW_TO_DISPLAY[raw_s]
        zhr_list = []
        dpp_list = []
        for b in _REQUIRED_BUDGETS:
            c_zhrs = []
            c_dpps = []
            for cname in clusters_sorted:
                pts = by_sb_cluster.get((raw_s, b, cname))
                if not pts:
                    raise KeyError(f"Missing cluster '{cname}' for {raw_s} at B={b} in {casc_path}")
                c_zhrs.append(float(np.mean([p[0] for p in pts])))
                c_dpps.append(float(np.mean([p[1] for p in pts])))
            zhr_list.append(float(np.mean(c_zhrs)))
            dpp_list.append(float(np.mean(c_dpps)))
        out["panel_b"]["trajectories"][disp_name] = {"zhr": zhr_list, "dpp": dpp_list}

    missing_a = [k for k in _REQUIRED_PANEL_A_KEYS if k not in out["panel_a"]]
    missing_b = [k for k in _ALL_PANEL_B_KEYS if k not in out["panel_b"]["trajectories"]]
    if missing_a or missing_b:
        raise KeyError(f"Incomplete data load: panel_a missing={missing_a}, panel_b missing={missing_b}")

    print(f"[INFO] Dynamically loaded Fig. 7 data from {results_dir}")
    return out


def _blend_with_white(hex_color: str, alpha: float) -> Tuple[float, float, float]:
    """Blend hex_color with pure white; alpha=0 -> white, alpha=1 -> full color."""
    rgb = np.array(mcolors.to_rgb(hex_color))
    blended = (1.0 - alpha) * np.ones(3) + alpha * rgb
    return tuple(blended.tolist())


def _plot_panel_a(ax: plt.Axes, data_a: Dict[str, Dict[str, float]]) -> None:
    """Plot Panel A: Precision–risk trade-off at B = 24 with clear visual hierarchy."""
    set_panel_title(ax, "A", r"Precision–risk frontier at $B = 24$", pad=6.5)

    xlim = (0.045, 0.485)
    ylim = (0.022, 0.172)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_yticks([0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16])
    ax.grid(True, color="#E8EEF3", lw=0.45, ls=":", zorder=0)

    esm_x, esm_y = data_a["ESM-2"]["zhr"], data_a["ESM-2"]["dpp"]
    th_x, th_y = data_a["ThermoMPNN"]["zhr"], data_a["ThermoMPNN"]["dpp"]
    c4_x, c4_y = data_a["C4 (stability-first)"]["zhr"], data_a["C4 (stability-first)"]["dpp"]
    c2_x, c2_y = data_a["C2 RRF"]["zhr"], data_a["C2 RRF"]["dpp"]
    c1_x, c1_y = data_a["C1 z-score"]["zhr"], data_a["C1 z-score"]["dpp"]
    c3_x, c3_y = data_a["C3 Pareto"]["zhr"], data_a["C3 Pareto"]["dpp"]
    c5_x, c5_y = data_a["C5 ESM-2-first"]["zhr"], data_a["C5 ESM-2-first"]["dpp"]
    rp_x, rp_y = data_a["random plate"]["zhr"], data_a["random plate"]["dpp"]

    # 1. Soft pastel quadrant washes anchored at ESM-2
    ax.add_patch(
        mpatches.Rectangle(
            (xlim[0], esm_y),
            esm_x - xlim[0],
            ylim[1] - esm_y,
            facecolor="#EAF5F0",
            edgecolor="none",
            alpha=0.78,
            zorder=0.8,
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (esm_x, ylim[0]),
            xlim[1] - esm_x,
            esm_y - ylim[0],
            facecolor=NC_PALETTE["warn_wash"],
            edgecolor="none",
            alpha=0.85,
            zorder=0.8,
        )
    )

    # Subtle ESM-2 reference crosshairs
    ax.axvline(esm_x, color=NC_PALETTE["esm2"], ls="--", lw=0.75, alpha=0.45, zorder=1.4)
    ax.axhline(esm_y, color=NC_PALETTE["esm2"], ls="--", lw=0.75, alpha=0.45, zorder=1.4)

    # Quadrant labels
    ax.annotate(
        "",
        xy=(0.062, 0.165),
        xytext=(0.118, 0.155),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color="#1B7A5E",
            lw=1.15,
        ),
        zorder=4,
    )
    ax.text(
        0.062,
        0.152,
        "Higher yield,\nlower risk",
        fontsize=6.9,
        fontweight="semibold",
        color="#1B7A5E",
        ha="left",
        va="top",
        linespacing=1.12,
        zorder=4,
    )

    ax.text(
        0.474,
        0.062,
        "Dominated by\nESM-2",
        fontsize=6.9,
        fontstyle="italic",
        color=NC_PALETTE["tier2_edge"],
        ha="right",
        va="center",
        linespacing=1.12,
        zorder=2.2,
    )

    # 2. Softened non-dominated frontier dashed line: ThermoMPNN -> C4 (stability-first)
    ax.plot(
        [th_x, c4_x],
        [th_y, c4_y],
        color="#94A3B8",
        ls="--",
        lw=0.85,
        alpha=0.70,
        label="Non-dominated frontier",
        zorder=2.5,
    )

    # 3. Strategy markers — focal hierarchy: ESM-2 & C2 RRF heroes; C4 low-key hollow diamond
    ax.scatter(
        esm_x, esm_y,
        marker="o", s=148,
        facecolors="white", edgecolors=NC_PALETTE["esm2"], linewidths=1.1,
        zorder=6.0,
    )
    ax.scatter(
        c2_x, c2_y,
        marker="s", s=112,
        facecolors="white", edgecolors=NC_PALETTE["fusion"], linewidths=0.95,
        zorder=5.8,
    )

    marker_specs: Dict[str, Dict[str, Any]] = {
        "ESM-2": {
            "marker": "o", "s": 84, "fc": NC_PALETTE["esm2"], "ec": "white", "lw": 1.15, "z": 6.4,
        },
        "C2 RRF": {
            "marker": "s", "s": 66, "fc": NC_PALETTE["fusion"], "ec": "white", "lw": 1.0, "z": 6.2,
        },
        "C4 (stability-first)": {
            "marker": "D", "s": 44, "fc": "#F8FAFC", "ec": NC_PALETTE["tier1"], "lw": 1.15, "z": 5.2,
        },
        "ThermoMPNN": {
            "marker": "^", "s": 58, "fc": NC_PALETTE["thermo"], "ec": "white", "lw": 0.7, "z": 5.0,
        },
        "C1 z-score": {
            "marker": "o", "s": 40, "fc": NC_PALETTE["saprot"], "ec": "white", "lw": 0.65, "z": 4.6,
        },
        "C3 Pareto": {
            "marker": "P", "s": 48, "fc": "#7B3294", "ec": "white", "lw": 0.65, "z": 4.6,
        },
        "C5 ESM-2-first": {
            "marker": "v", "s": 44, "fc": "#64748B", "ec": "white", "lw": 0.6, "z": 4.5,
        },
        "random plate": {
            "marker": "X", "s": 46, "fc": NC_PALETTE["muted"], "ec": "white", "lw": 0.55, "z": 4.5,
        },
    }

    for name, st in marker_specs.items():
        pt = data_a[name]
        ax.scatter(
            pt["zhr"], pt["dpp"],
            marker=st["marker"], s=st["s"],
            facecolors=st["fc"], edgecolors=st["ec"], linewidths=st["lw"],
            zorder=st["z"],
        )

    # 4. Crisp, collision-free labels & straight leader lines (all strictly inside Panel A)
    ax.text(
        esm_x + 0.015,
        esm_y + 0.004,
        "ESM-2",
        fontsize=7.6,
        fontweight="bold",
        color=NC_PALETTE["esm2"],
        ha="left",
        va="bottom",
        zorder=6.8,
    )

    ax.text(
        c2_x + 0.002,
        c2_y + 0.0085,
        "C2 RRF",
        fontsize=7.5,
        fontweight="bold",
        color=NC_PALETTE["fusion"],
        ha="center",
        va="bottom",
        zorder=6.8,
    )

    # C4 (stability-first) wrapped cleanly onto 3 compact lines strictly inside xlim
    ax.text(
        c4_x + 0.020,
        c4_y + 0.006,
        "C4 (stability-first)\n(exploratory;\nfails P90 & WT)",
        fontsize=6.9,
        color=NC_PALETTE["tier1"],
        ha="left",
        va="center",
        linespacing=1.06,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6.2,
    )

    # C1 z-score — short straight leader left into open white space
    ax.annotate(
        "C1 z-score",
        xy=(c1_x - 0.007, c1_y),
        xytext=(0.222, 0.125),
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["saprot_text"],
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=2.0, shrinkB=2.0),
        zorder=5,
    )

    # C3 Pareto — shifted slightly left so label clears the ESM-2 vertical dashed line
    ax.annotate(
        "C3 Pareto",
        xy=(c3_x - 0.001, c3_y - 0.0055),
        xytext=(0.282, 0.097),
        fontsize=6.9,
        fontweight="semibold",
        color="#7B3294",
        ha="center",
        va="top",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=2.0, shrinkB=2.0),
        zorder=5,
    )

    ax.text(
        th_x,
        th_y - 0.0085,
        "ThermoMPNN",
        fontsize=7.0,
        fontweight="semibold",
        color=NC_PALETTE["thermo_text"],
        ha="center",
        va="top",
        zorder=5.5,
    )

    ax.annotate(
        "C5 ESM-2-first",
        xy=(c5_x, c5_y - 0.005),
        xytext=(0.474, 0.083),
        fontsize=6.9,
        color=NC_PALETTE["muted"],
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6, shrinkA=2.0, shrinkB=2.0),
        zorder=5,
    )

    ax.text(
        rp_x,
        rp_y - 0.0075,
        "random plate",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        ha="center",
        va="top",
        zorder=5.5,
    )

    ax.set_xlabel("Zero-hit risk, ZHR@B")
    ax.set_ylabel("Dual-positive precision, DP-P@B")
    ax.legend(
        loc="lower left",
        fontsize=6.9,
        handlelength=1.8,
        borderaxespad=0.35,
        frameon=False,
    )


def _plot_panel_b_small_multiples(
    fig: plt.Figure,
    right_spec: gridspec.SubplotSpec,
    data_b: Dict[str, Any],
) -> None:
    """Plot Panel B as clean 2x2 budget trajectory small multiples (B = 12–96)."""
    budgets: List[int] = data_b["budgets"]
    trajs: Dict[str, Dict[str, List[float]]] = data_b["trajectories"]

    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=right_spec, height_ratios=[0.155, 1.0], hspace=0.14
    )

    ax_hdr = fig.add_subplot(gs_right[0, 0])
    ax_hdr.set_axis_off()
    set_panel_title(ax_hdr, "B", r"Budget trajectories ($B = 12$–$96$)", pad=6.5)

    marker_sizes = [15.0, 27.0, 42.0, 62.0]
    fill_alphas = [0.0, 0.35, 0.72, 1.0]
    legend_ms = [np.sqrt(s) for s in marker_sizes]

    legend_handles = [
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markersize=ms,
            markerfacecolor=_blend_with_white(NC_PALETTE["muted"], a),
            markeredgecolor=NC_PALETTE["muted"],
            markeredgewidth=0.95,
            label=f"$B={b}$",
        )
        for b, ms, a in zip(budgets, legend_ms, fill_alphas)
    ]
    legend_handles.append(
        Line2D([0], [0], color="#8AB4D4", lw=1.0, ls=":", label="ESM-2 ref.")
    )
    legend_handles.append(
        Line2D([0], [0], color="#D9E2EC", lw=0.9, ls="-", label="Other")
    )

    ax_hdr.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(-0.04, 0.38),
        ncol=6,
        fontsize=6.9,
        columnspacing=0.55,
        handletextpad=0.28,
        handlelength=1.1,
        frameon=False,
    )

    gs_grid = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_right[1, 0], hspace=0.35, wspace=0.13
    )

    # Dynamically compute crisp callout card text from loaded trajectories
    esm_dpp96 = trajs["ESM-2"]["dpp"][-1] * 100.0
    esm_zhr96 = trajs["ESM-2"]["zhr"][-1] * 100.0
    c4_diff96 = (trajs["C4 (stability-first)"]["dpp"][-1] - trajs["ESM-2"]["dpp"][-1]) * 100.0
    c2_diff24 = (trajs["C2 RRF"]["dpp"][1] - trajs["ESM-2"]["dpp"][1]) * 100.0
    th_dpp96 = trajs["ThermoMPNN"]["dpp"][-1] * 100.0
    th_zhr96 = trajs["ThermoMPNN"]["zhr"][-1] * 100.0

    facet_specs = [
        (
            "ESM-2",
            "ESM-2 (baseline)",
            NC_PALETTE["esm2"],
            NC_PALETTE["esm2"],
            "-",
            1.75,
            False,
            f"B=96: {esm_dpp96:.1f}% DP-P\nZHR {esm_zhr96:.1f}%",
            (0.96, 0.10, "right", "bottom"),
        ),
        (
            "C4 (stability-first)",
            "C4 (stability-first)",
            NC_PALETTE["tier1"],
            NC_PALETTE["tier1"],
            "-.",
            1.55,
            True,
            f"C4 converges to ESM-2\nat B=96 ({_fmt_signed_pp(c4_diff96)})",
            (0.96, 0.10, "right", "bottom"),
        ),
        (
            "C2 RRF",
            "C2 RRF (preregistered)",
            NC_PALETTE["fusion"],
            NC_PALETTE["fusion"],
            "-",
            1.75,
            True,
            f"C2 lags ESM-2 at B\u226524\n({_fmt_signed_pp(c2_diff24)} at B=24)",
            (0.96, 0.10, "right", "bottom"),
        ),
        (
            "ThermoMPNN",
            "ThermoMPNN",
            NC_PALETTE["thermo"],
            NC_PALETTE["thermo_text"],
            "-",
            1.25,
            False,
            f"Lowest ZHR ({th_zhr96:.1f}%),\nflat DP-P ({th_dpp96:.1f}%)",
            (0.04, 0.93, "left", "top"),
        ),
    ]

    endpoint_offsets: Dict[str, Dict[str, Tuple[float, float, str, str]]] = {
        "ESM-2": {
            "12": (0.025, -0.002, "left", "center"),
            "96": (-0.004, -0.013, "center", "top"),
        },
        "C4 (stability-first)": {
            "12": (0.025, 0.001, "left", "center"),
            "96": (-0.006, -0.013, "center", "top"),
        },
        "C2 RRF": {
            "12": (0.024, 0.002, "left", "center"),
            "96": (-0.006, -0.013, "center", "top"),
        },
        "ThermoMPNN": {
            "12": (-0.002, 0.011, "center", "bottom"),
            "96": (0.003, 0.012, "center", "bottom"),
        },
    }

    arrow_seg_idx = {
        "ESM-2": 1,
        "C4 (stability-first)": 1,
        "C2 RRF": 1,
        "ThermoMPNN": 0,
    }

    axes_2x2: List[plt.Axes] = []
    for idx, (
        strat_key, display_title, color, title_color, ls, lw, show_esm_ref, card_text, card_pos
    ) in enumerate(facet_specs):
        r, c = divmod(idx, 2)
        share_x = axes_2x2[0] if idx > 0 else None
        share_y = axes_2x2[0] if idx > 0 else None
        ax = fig.add_subplot(gs_grid[r, c], sharex=share_x, sharey=share_y)
        axes_2x2.append(ax)

        ax.set_xlim(0.02, 0.64)
        ax.set_ylim(0.042, 0.168)
        ax.set_xticks([0.1, 0.3, 0.5])
        ax.set_yticks([0.06, 0.10, 0.14])
        ax.grid(True, color="#EEF2F6", lw=0.45, ls=":", zorder=0)

        ax.set_title(
            display_title,
            loc="left",
            fontsize=7.2,
            fontweight="semibold",
            color=title_color,
            pad=3.2,
        )

        # Ultra-light faded background trajectories (no dots -> zero spiderweb)
        for other_key, other_pts in trajs.items():
            if other_key == strat_key:
                continue
            if show_esm_ref and other_key == "ESM-2":
                continue
            ax.plot(
                other_pts["zhr"],
                other_pts["dpp"],
                color="#D9E2EC",
                lw=0.70,
                alpha=0.65,
                zorder=1,
            )

        # Subtle ESM-2 dotted reference for direct visual comparison in C4 & C2
        if show_esm_ref:
            esm_pts = trajs["ESM-2"]
            ax.plot(
                esm_pts["zhr"],
                esm_pts["dpp"],
                color="#8AB4D4",
                ls=":",
                lw=1.0,
                alpha=0.90,
                zorder=2.0,
            )
            ax.scatter(
                esm_pts["zhr"][-1],
                esm_pts["dpp"][-1],
                s=22,
                marker="o",
                facecolors="white",
                edgecolors="#5B95C2",
                linewidths=0.9,
                zorder=2.4,
            )

        # Highlighted active strategy trajectory
        xs = trajs[strat_key]["zhr"]
        ys = trajs[strat_key]["dpp"]
        ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=3.2)

        seg = arrow_seg_idx[strat_key]
        x0, y0 = xs[seg], ys[seg]
        x1, y1 = xs[seg + 1], ys[seg + 1]
        ax.annotate(
            "",
            xy=(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)),
            xytext=(x0 + 0.42 * (x1 - x0), y0 + 0.42 * (y1 - y0)),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.40,head_width=0.24",
                color=color,
                lw=1.25,
            ),
            zorder=4,
        )

        for x, y, s, a in zip(xs, ys, marker_sizes, fill_alphas):
            ax.scatter(
                x, y,
                s=s,
                marker="o",
                facecolors=_blend_with_white(color, a),
                edgecolors=color,
                linewidths=0.95,
                zorder=5,
            )

        dx12, dy12, ha12, va12 = endpoint_offsets[strat_key]["12"]
        ax.text(
            xs[0] + dx12, ys[0] + dy12, "12",
            fontsize=6.9, fontweight="semibold", color=title_color,
            ha=ha12, va=va12, zorder=6,
        )
        dx96, dy96, ha96, va96 = endpoint_offsets[strat_key]["96"]
        ax.text(
            xs[-1] + dx96, ys[-1] + dy96, "96",
            fontsize=6.9, fontweight="semibold", color=title_color,
            ha=ha96, va=va96, zorder=6,
        )

        # Clean rounded summary callout card in open whitespace
        cx, cy, cha, cva = card_pos
        ax.text(
            cx, cy, card_text,
            transform=ax.transAxes,
            fontsize=6.9,
            color=NC_PALETTE["ink"],
            ha=cha, va=cva,
            linespacing=1.12,
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="#F8FAFC",
                edgecolor=NC_PALETTE["border"],
                linewidth=0.65,
                alpha=0.94,
            ),
            zorder=7,
        )

        if r == 0:
            plt.setp(ax.get_xticklabels(), visible=False)
        if c == 1:
            plt.setp(ax.get_yticklabels(), visible=False)

    pos_bl = axes_2x2[2].get_position()
    pos_br = axes_2x2[3].get_position()
    pos_tl = axes_2x2[0].get_position()
    fig.text(
        0.5 * (pos_bl.x0 + pos_br.x1),
        0.025,
        "Zero-hit risk, ZHR@B",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=NC_PALETTE["ink"],
    )
    fig.text(
        pos_bl.x0 - 0.052,
        0.5 * (pos_bl.y0 + pos_tl.y1),
        "DP-P@B",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.6,
        color=NC_PALETTE["ink"],
    )


def build_figure(data: Dict[str, Any]) -> plt.Figure:
    """Build complete 183.0 mm x 96.0 mm Fig. 7 v4 canvas."""
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 96.0 * MM_TO_INCH))

    gs_outer = gridspec.GridSpec(
        1, 2,
        figure=fig,
        width_ratios=[1.02, 1.18],
        wspace=0.25,
        left=0.072,
        right=0.985,
        top=0.915,
        bottom=0.120,
    )

    ax_a = fig.add_subplot(gs_outer[0, 0])
    _plot_panel_a(ax_a, data["panel_a"])
    _plot_panel_b_small_multiples(fig, gs_outer[0, 1], data["panel_b"])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nature Communications Fig. 7 (v4).")
    parser.add_argument(
        "--out",
        default="/working_dir/c_0b5cabd450d74699/artifacts/file_generation/ttl=63d/output/07_risk_return_v4",
        help="Output path stem (without extension).",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Directory containing canonical_results.json, random_plate_14.json, and cascade_results.csv.",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Optional repository/workspace root (checks <repo>/05_results and <repo>/results).",
    )
    args = parser.parse_args()

    results_dir = _resolve_results_dir(
        Path(args.repo) if args.repo else None,
        Path(args.results_dir) if args.results_dir else None,
    )
    out_path = Path(args.out)
    if not out_path.is_absolute():
        base = Path(args.repo).resolve() if args.repo else Path.cwd()
        out_path = base / out_path

    data = load_fig7_data(results_dir)
    fig = build_figure(data)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
