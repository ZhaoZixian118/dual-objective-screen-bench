"""Fig. 7 (Nature Communications): Risk–return trade-off and budget trajectories.

Layout (183 mm x 92 mm, width_ratios=[1.0, 1.18]):
  - Left  (A): Risk–return trade-off at B = 24
      * Top-left "Better (↑ yield, ↓ empty plates)" directional arrow
      * Semi-transparent hatched "Dominated by ESM-2" region anchored at ESM-2
      * Softened non-dominated frontier dashed line (ThermoMPNN -> C4 stability-first)
      * Short leader lines for C1 z-score and C3 Pareto (routed clear of frontier)
  - Right (B): 2x2 ghost-comparison small multiples for budget trajectories (B = 12–96)
      * Shared axes across all 4 facets (ESM-2, C4 stability-first, C2 RRF, ThermoMPNN)
      * Other 3 strategies rendered in light grey (#DCDCDC) as background reference
      * Current strategy highlighted in unified NC_PALETTE color
      * Monotonically increasing circular marker area (B=12 hollow small -> B=96 solid large)
      * Single mid-segment directional arrow + clean "12" / "96" endpoint labels
      * Unified single-row budget legend above the 2x2 grid

Usage:
    python3 plot_fig7_nc.py --out figures/final/07_risk_return
    python3 plot_fig7_nc.py --no-auto-load --out /tmp/test_fig7

Data sources (loaded by default via --auto-load):
    - results/canonical_results.json ("strategy_summary_14", "budget_curves")
    - results/random_plate_14.json
    - results/cascade_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Ensure local sibling nature_style.py is always importable regardless of CWD
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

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

# =============================================================================
# VERIFIED DATA BLOCK (used only when --no-auto-load or --allow-fallback-demo)
# =============================================================================
DATA: Dict[str, Any] = {
    "panel_a": {
        "ESM-2":              {"zhr": 0.3392857142857143,  "dpp": 0.13169642857142858},
        "ThermoMPNN":         {"zhr": 0.23809523809523808, "dpp": 0.07341269841269842},
        "C1 z-score":         {"zhr": 0.2916666666666667,  "dpp": 0.12574404761904762},
        "C2 RRF":             {"zhr": 0.39880952380952384, "dpp": 0.11681547619047619},
        "C3 Pareto":          {"zhr": 0.30357142857142855, "dpp": 0.11929563492063493},
        "C4 stability-first": {"zhr": 0.2857142857142857,  "dpp": 0.14831349206349206},
        "C5 ESM-2-first":     {"zhr": 0.4226190476190476,  "dpp": 0.10069444444444445},
        "random plate":       {"zhr": 0.40452002021439304, "dpp": 0.04147192050067578},
    },
    "panel_b": {
        "budgets": [12, 24, 48, 96],
        "trajectories": {
            "ESM-2": {
                "zhr": [0.4583333333333333, 0.3392857142857143, 0.21428571428571427, 0.14285714285714285],
                "dpp": [0.11557539682539682, 0.13169642857142858, 0.11470734126984126, 0.1101810515873016],
            },
            "C4 stability-first": {
                "zhr": [0.42857142857142855, 0.2857142857142857, 0.14285714285714285, 0.14285714285714285],
                "dpp": [0.14186507936507936, 0.14831349206349206, 0.12958829365079366, 0.11340525793650794],
            },
            "C2 RRF": {
                "zhr": [0.5059523809523809, 0.39880952380952384, 0.14285714285714285, 0.10714285714285714],
                "dpp": [0.12351190476190477, 0.11681547619047619, 0.10838293650793651, 0.1013764880952381],
            },
            "ThermoMPNN": {
                "zhr": [0.5833333333333334, 0.23809523809523808, 0.14285714285714285, 0.07142857142857142],
                "dpp": [0.08829365079365079, 0.07341269841269842, 0.07564484126984128, 0.07341269841269842],
            },
        },
    },
}

_REQUIRED_BUDGETS: Tuple[int, ...] = (12, 24, 48, 96)
_REQUIRED_RAW_STRATEGIES: Dict[str, str] = {
    "S_act": "ESM-2",
    "S_stb": "ThermoMPNN",
    "C1": "C1 z-score",
    "C2": "C2 RRF",
    "C3": "C3 Pareto",
    "C4": "C4 stability-first",
    "C5": "C5 ESM-2-first",
}
_REQUIRED_PANEL_A_KEYS: Tuple[str, ...] = tuple(_REQUIRED_RAW_STRATEGIES.values()) + ("random plate",)
_REQUIRED_PANEL_B_KEYS: Tuple[str, ...] = ("ESM-2", "C4 stability-first", "C2 RRF", "ThermoMPNN")


def _require_finite_float(val: Any, label: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {label}: {val!r}") from exc
    if not np.isfinite(v):
        raise ValueError(f"Non-finite value for {label}: {val!r}")
    return v


def load_fig7_data(
    repo: Path,
    auto_load: bool = True,
    allow_fallback_demo: bool = False,
) -> Dict[str, Any]:
    """Return Fig. 7 data dict; populate strictly from results/ when auto_load=True.

    When auto_load=True and allow_fallback_demo=False, raises FileNotFoundError /
    KeyError / RuntimeError if any required file, strategy (S_act, S_stb, C1..C5,
    random), or budget (12, 24, 48, 96) is missing or malformed.
    """
    if not auto_load:
        return deepcopy(DATA)

    canon_path = repo / "results" / "canonical_results.json"
    rand_path = repo / "results" / "random_plate_14.json"
    casc_path = repo / "results" / "cascade_results.csv"

    required_paths = [canon_path, rand_path, casc_path]
    missing = [p for p in required_paths if not p.is_file()]
    if missing:
        if not allow_fallback_demo:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"--auto-load requires results files that were not found: {missing_str}. "
                "Pass --allow-fallback-demo to fall back to embedded DATA."
            )
        print(
            "[WARN] --allow-fallback-demo active: missing results files "
            f"({', '.join(str(p) for p in missing)}); using verified DATA defaults where needed."
        )

    out: Dict[str, Any] = (
        deepcopy(DATA)
        if allow_fallback_demo
        else {"panel_a": {}, "panel_b": {"budgets": list(_REQUIRED_BUDGETS), "trajectories": {}}}
    )
    loaded_sources: List[str] = []
    gene_to_cluster: Dict[str, str] = {}

    # 1. canonical_results.json -> strategy_summary_14 & budget_curves.cluster14
    if canon_path.is_file():
        try:
            canon = json.loads(canon_path.read_text(encoding="utf-8"))
            summary = get_with_warn(canon, "strategy_summary_14", str(canon_path))
            for raw_k, cname in _REQUIRED_RAW_STRATEGIES.items():
                rec = get_with_warn(summary, raw_k, f"{canon_path}['strategy_summary_14']")
                zhr = _require_finite_float(
                    get_with_warn(rec, "zhr", f"{canon_path}['strategy_summary_14']['{raw_k}']"),
                    f"strategy_summary_14.{raw_k}.zhr",
                )
                dpp = _require_finite_float(
                    get_with_warn(rec, "dp_p", f"{canon_path}['strategy_summary_14']['{raw_k}']"),
                    f"strategy_summary_14.{raw_k}.dp_p",
                )
                out["panel_a"][cname] = {"zhr": zhr, "dpp": dpp}

            curves = get_with_warn(canon, "budget_curves", str(canon_path))
            bc14 = get_with_warn(curves, "cluster14", f"{canon_path}['budget_curves']")
            for raw_k, cname in (("S_act", "ESM-2"), ("C4", "C4 stability-first"), ("C2", "C2 RRF")):
                zhr_list: List[float] = []
                dpp_list: List[float] = []
                for b in _REQUIRED_BUDGETS:
                    b_rec = get_with_warn(bc14, str(b), f"{canon_path}['budget_curves']['cluster14']")
                    s_rec = get_with_warn(
                        b_rec, raw_k, f"{canon_path}['budget_curves']['cluster14']['{b}']"
                    )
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
                out["panel_b"]["trajectories"][cname] = {"zhr": zhr_list, "dpp": dpp_list}
            loaded_sources.append(str(canon_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN] Could not parse {canon_path}: {exc}; using verified DATA defaults.")

    # 2. random_plate_14.json -> random plate at B = 24 + 14-cluster membership map
    if rand_path.is_file():
        try:
            rand = json.loads(rand_path.read_text(encoding="utf-8"))
            rp14 = get_with_warn(rand, "cluster14", str(rand_path))
            rp_src = f"{rand_path}['cluster14']"
            zhr_rp = _require_finite_float(get_with_warn(rp14, "zhr", rp_src), f"{rp_src}.zhr")
            dpp_rp = _require_finite_float(get_with_warn(rp14, "dp_p", rp_src), f"{rp_src}.dp_p")
            out["panel_a"]["random plate"] = {"zhr": zhr_rp, "dpp": dpp_rp}

            per_cluster = get_with_warn(rp14, "per_cluster", rp_src)
            if not isinstance(per_cluster, dict) or len(per_cluster) != 14:
                raise RuntimeError(
                    f"Expected 14 clusters in {rp_src}['per_cluster'], got {len(per_cluster) if isinstance(per_cluster, dict) else type(per_cluster).__name__}"
                )
            for cluster_name, cinfo in per_cluster.items():
                members = get_with_warn(cinfo, "members", f"{rp_src}['per_cluster']['{cluster_name}']")
                for gene in members:
                    gene_to_cluster[str(gene)] = str(cluster_name)
            loaded_sources.append(str(rand_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN] Could not parse {rand_path}: {exc}; using verified DATA defaults.")

    # 3. cascade_results.csv -> verify all strategies x budgets & compute 14-cluster S_stb (ThermoMPNN) curve
    if casc_path.is_file():
        try:
            by_sb_cluster: Dict[Tuple[str, int, str], List[Tuple[float, float]]] = defaultdict(list)
            seen_strategies: set[str] = set()
            seen_budgets: set[int] = set()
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
                seen_strategies.add(raw_s)
                seen_budgets.add(b_val)
                if gene in gene_to_cluster:
                    by_sb_cluster[(raw_s, b_val, gene_to_cluster[gene])].append((zhr, dpp))

            missing_s = [s for s in _REQUIRED_RAW_STRATEGIES if s not in seen_strategies]
            missing_b = [b for b in _REQUIRED_BUDGETS if b not in seen_budgets]
            if missing_s or missing_b:
                raise KeyError(
                    f"Missing required entries in {casc_path}: strategies={missing_s}, budgets={missing_b}"
                )

            if not gene_to_cluster:
                raise RuntimeError(
                    f"Cannot compute 14-cluster S_stb trajectory from {casc_path}: cluster map unavailable."
                )

            clusters_sorted = sorted(set(gene_to_cluster.values()))
            stb_zhr: List[float] = []
            stb_dpp: List[float] = []
            for b in _REQUIRED_BUDGETS:
                c_zhrs: List[float] = []
                c_dpps: List[float] = []
                for c_name in clusters_sorted:
                    pts = by_sb_cluster.get(("S_stb", b, c_name))
                    if not pts:
                        raise KeyError(
                            f"Missing cluster '{c_name}' for strategy='S_stb', budget={b} in {casc_path}"
                        )
                    c_zhrs.append(float(np.mean([p[0] for p in pts])))
                    c_dpps.append(float(np.mean([p[1] for p in pts])))
                stb_zhr.append(float(np.mean(c_zhrs)))
                stb_dpp.append(float(np.mean(c_dpps)))
            out["panel_b"]["trajectories"]["ThermoMPNN"] = {"zhr": stb_zhr, "dpp": stb_dpp}
            loaded_sources.append(str(casc_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN] Could not parse {casc_path}: {exc}; using verified DATA defaults.")

    # Strict final completeness assertions when allow_fallback_demo=False
    if not allow_fallback_demo:
        missing_a = [k for k in _REQUIRED_PANEL_A_KEYS if k not in out["panel_a"]]
        if missing_a:
            raise KeyError(f"Panel A missing required strategies after auto-load: {missing_a}")
        missing_b_traj = [
            k
            for k in _REQUIRED_PANEL_B_KEYS
            if k not in out["panel_b"]["trajectories"]
            or len(out["panel_b"]["trajectories"][k]["zhr"]) != len(_REQUIRED_BUDGETS)
            or len(out["panel_b"]["trajectories"][k]["dpp"]) != len(_REQUIRED_BUDGETS)
        ]
        if missing_b_traj:
            raise KeyError(
                f"Panel B missing required budget trajectories ({_REQUIRED_BUDGETS}): {missing_b_traj}"
            )

    if loaded_sources:
        print(f"[INFO] --auto-load merged data from: {', '.join(loaded_sources)}")
    else:
        print("[WARN] --allow-fallback-demo active: no external results/ files found; using verified DATA block.")

    return out


def _blend_with_white(hex_color: str, alpha: float) -> Tuple[float, float, float]:
    """Blend hex_color with pure white; alpha=0 -> white, alpha=1 -> full color."""
    rgb = np.array(mcolors.to_rgb(hex_color))
    blended = (1.0 - alpha) * np.ones(3) + alpha * rgb
    return tuple(blended.tolist())


def _plot_panel_a(ax: plt.Axes, data_a: Dict[str, Dict[str, float]]) -> None:
    """Plot Panel A: Risk-return trade-off at B = 24."""
    set_panel_title(ax, "A", r"Risk–return trade-off at $B = 24$", pad=6.0)

    xlim = (0.05, 0.478)
    ylim = (0.025, 0.168)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([0.1, 0.2, 0.3, 0.4])
    ax.set_yticks([0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16])
    ax.grid(True, color="#EFEFEF", lw=0.45, zorder=0)

    # 1. Dominated-by-ESM-2 shaded + softened hatched region (lower-right of ESM-2)
    esm_x, esm_y = data_a["ESM-2"]["zhr"], data_a["ESM-2"]["dpp"]
    dom_rect_fill = mpatches.Rectangle(
        (esm_x, ylim[0]),
        xlim[1] - esm_x,
        esm_y - ylim[0],
        facecolor=NC_PALETTE["warn_wash"],
        edgecolor="none",
        alpha=0.65,
        zorder=1,
    )
    dom_rect_hatch = mpatches.Rectangle(
        (esm_x, ylim[0]),
        xlim[1] - esm_x,
        esm_y - ylim[0],
        facecolor="none",
        edgecolor="#CBD5E1",
        hatch="////",
        linewidth=0.35,
        alpha=0.22,
        zorder=1.2,
    )
    ax.add_patch(dom_rect_fill)
    ax.add_patch(dom_rect_hatch)
    ax.plot([esm_x, esm_x], [ylim[0], esm_y], color=NC_PALETTE["tier2"], ls=":", lw=0.75, zorder=1.5)
    ax.plot([esm_x, xlim[1]], [esm_y, esm_y], color=NC_PALETTE["tier2"], ls=":", lw=0.75, zorder=1.5)

    ax.text(
        0.352,
        0.062,
        "Dominated by\nESM-2",
        fontsize=6.9,
        fontstyle="italic",
        color=NC_PALETTE["tier2_edge"],
        ha="left",
        va="center",
        linespacing=1.12,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=NC_PALETTE["warn_wash"], edgecolor="none", alpha=0.88),
        zorder=2.2,
    )

    # 2. Top-left "Better" directional arrow
    ax.annotate(
        "",
        xy=(0.065, 0.163),
        xytext=(0.122, 0.153),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=NC_PALETTE["muted"],
            lw=1.15,
        ),
        zorder=4,
    )
    ax.text(
        0.065,
        0.150,
        "Better\n(↑ yield,\n↓ empty plates)",
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["muted"],
        ha="left",
        va="top",
        linespacing=1.12,
        zorder=4,
    )

    # 3. Softened non-dominated frontier dashed line: ThermoMPNN -> C4 stability-first
    th_x, th_y = data_a["ThermoMPNN"]["zhr"], data_a["ThermoMPNN"]["dpp"]
    c4_x, c4_y = data_a["C4 stability-first"]["zhr"], data_a["C4 stability-first"]["dpp"]
    ax.plot(
        [th_x, c4_x],
        [th_y, c4_y],
        color="#64748B",
        ls="--",
        lw=0.9,
        alpha=0.50,
        label="Non-dominated frontier",
        zorder=2.5,
    )

    # 4. Plot strategy markers (ESM-2 hero circle; C4 demoted muted slate open star)
    styles: Dict[str, Dict[str, Any]] = {
        "ESM-2": {
            "marker": "o", "s": 88, "fc": NC_PALETTE["esm2"], "ec": "white", "lw": 1.35, "z": 6.2,
        },
        "C4 stability-first": {
            "marker": "*", "s": 96, "fc": "#EEF3F7", "ec": NC_PALETTE["tier1"], "lw": 1.2, "z": 5.2,
        },
        "ThermoMPNN": {
            "marker": "^", "s": 66, "fc": NC_PALETTE["thermo"], "ec": "white", "lw": 0.65, "z": 5.0,
        },
        "C1 z-score": {
            "marker": "s", "s": 50, "fc": NC_PALETTE["saprot"], "ec": "white", "lw": 0.65, "z": 4.5,
        },
        "C3 Pareto": {
            "marker": "D", "s": 50, "fc": "#7B3294", "ec": "white", "lw": 0.65, "z": 4.5,
        },
        "C2 RRF": {
            "marker": "X", "s": 64, "fc": NC_PALETTE["fusion"], "ec": "white", "lw": 0.55, "z": 5.0,
        },
        "C5 ESM-2-first": {
            "marker": "v", "s": 54, "fc": NC_PALETTE["muted"], "ec": "white", "lw": 0.55, "z": 4.5,
        },
        "random plate": {
            "marker": "P", "s": 58, "fc": NC_PALETTE["muted"], "ec": NC_PALETTE["ink"], "lw": 0.55, "z": 4.5,
        },
    }

    # Outer bold dark ring behind ESM-2 hero circle for crisp white/dark double ring
    ax.scatter(
        esm_x,
        esm_y,
        marker="o",
        s=130,
        facecolors="white",
        edgecolors=NC_PALETTE["ink"],
        linewidths=1.05,
        zorder=6.0,
    )

    for name, st in styles.items():
        if name not in data_a:
            continue
        pt = data_a[name]
        ax.scatter(
            pt["zhr"],
            pt["dpp"],
            marker=st["marker"],
            s=st["s"],
            facecolors=st["fc"],
            edgecolors=st["ec"],
            linewidths=st["lw"],
            zorder=st["z"],
        )

    # 5. Direct labels & short crisp leader lines (zero crossing of frontier)
    ax.text(
        c4_x + 0.015,
        c4_y + 0.003,
        "C4 stability-first\n(exploratory;\nfails P90 & WT)",
        fontsize=6.9,
        color=NC_PALETTE["tier1"],
        ha="left",
        va="center",
        linespacing=1.05,
        zorder=5.5,
    )

    ax.text(
        esm_x + 0.015,
        esm_y + 0.003,
        "ESM-2",
        fontsize=7.2,
        fontweight="bold",
        color=NC_PALETTE["esm2"],
        ha="left",
        va="bottom",
        zorder=6.5,
    )

    c1_x, c1_y = data_a["C1 z-score"]["zhr"], data_a["C1 z-score"]["dpp"]
    ax.annotate(
        "C1\nz-score",
        xy=(c1_x - 0.006, c1_y - 0.003),
        xytext=(0.332, 0.093),
        fontsize=6.9,
        fontweight="semibold",
        color=NC_PALETTE["saprot_text"],
        ha="right",
        va="top",
        linespacing=1.05,
        arrowprops=dict(
            arrowstyle="-",
            color="#94A3B8",
            lw=0.65,
            shrinkA=1.5,
            shrinkB=2.0,
            connectionstyle="arc3,rad=-0.32",
        ),
        zorder=5,
    )

    c3_x, c3_y = data_a["C3 Pareto"]["zhr"], data_a["C3 Pareto"]["dpp"]
    ax.annotate(
        "C3\nPareto",
        xy=(c3_x + 0.004, c3_y - 0.004),
        xytext=(0.333, 0.114),
        fontsize=6.9,
        fontweight="semibold",
        color="#7B3294",
        ha="right",
        va="top",
        linespacing=1.05,
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65, shrinkA=1.5, shrinkB=2.0),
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
    )

    c2_x, c2_y = data_a["C2 RRF"]["zhr"], data_a["C2 RRF"]["dpp"]
    ax.text(
        c2_x + 0.003,
        c2_y + 0.0065,
        "C2 RRF",
        fontsize=7.0,
        fontweight="semibold",
        color=NC_PALETTE["fusion"],
        ha="center",
        va="bottom",
    )

    c5_x, c5_y = data_a["C5 ESM-2-first"]["zhr"], data_a["C5 ESM-2-first"]["dpp"]
    ax.annotate(
        "C5 ESM-2-first",
        xy=(c5_x, c5_y - 0.005),
        xytext=(0.470, 0.082),
        fontsize=6.9,
        color=NC_PALETTE["muted"],
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=NC_PALETTE["warn_wash"], edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6, shrinkA=1.5, shrinkB=2.0),
        zorder=5,
    )

    rp_x, rp_y = data_a["random plate"]["zhr"], data_a["random plate"]["dpp"]
    ax.text(
        rp_x,
        rp_y - 0.0075,
        "random plate",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        ha="center",
        va="top",
    )

    ax.set_xlabel("Zero-hit risk, ZHR@B")
    ax.set_ylabel("Dual-positive precision, DP-P@B")
    ax.legend(loc="lower left", fontsize=6.9, handlelength=1.8, borderaxespad=0.35)


def _plot_panel_b_small_multiples(
    fig: plt.Figure,
    right_spec: gridspec.SubplotSpec,
    data_b: Dict[str, Any],
) -> None:
    """Plot Panel B as 2x2 ghost-comparison small multiples with unified budget legend."""
    budgets: List[int] = data_b["budgets"]
    trajs: Dict[str, Dict[str, List[float]]] = data_b["trajectories"]

    gs_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=right_spec, height_ratios=[0.145, 1.0], hspace=0.14
    )

    ax_hdr = fig.add_subplot(gs_right[0, 0])
    ax_hdr.set_axis_off()
    set_panel_title(ax_hdr, "B", r"Budget trajectories ($B = 12$–$96$)", pad=6.0)

    marker_sizes = [16.0, 28.0, 44.0, 66.0]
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
        Line2D([0], [0], color="#DCDCDC", lw=1.25, label="Other strategies")
    )

    ax_hdr.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(-0.03, 0.42),
        ncol=5,
        fontsize=6.9,
        columnspacing=0.65,
        handletextpad=0.30,
        handlelength=1.0,
        frameon=False,
    )

    gs_grid = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_right[1, 0], hspace=0.32, wspace=0.13
    )

    facet_specs = [
        ("ESM-2", "ESM-2", NC_PALETTE["esm2"]),
        ("C4 stability-first", "C4 stability-first", NC_PALETTE["tier1"]),
        ("C2 RRF", "C2 RRF", NC_PALETTE["fusion"]),
        ("ThermoMPNN", "ThermoMPNN", NC_PALETTE["thermo"]),
    ]

    endpoint_offsets: Dict[str, Dict[str, Tuple[float, float, str, str]]] = {
        "ESM-2": {
            "12": (0.026, -0.002, "left", "center"),
            "96": (-0.004, -0.013, "center", "top"),
        },
        "C4 stability-first": {
            "12": (0.026, 0.001, "left", "center"),
            "96": (-0.002, -0.013, "center", "top"),
        },
        "C2 RRF": {
            "12": (0.022, 0.004, "left", "bottom"),
            "96": (-0.012, -0.011, "center", "top"),
        },
        "ThermoMPNN": {
            "12": (-0.002, 0.010, "center", "bottom"),
            "96": (0.002, 0.011, "center", "bottom"),
        },
    }

    arrow_seg_idx = {
        "ESM-2": 1,
        "C4 stability-first": 1,
        "C2 RRF": 1,
        "ThermoMPNN": 0,
    }

    axes_2x2: List[plt.Axes] = []
    for idx, (strat_key, display_title, color) in enumerate(facet_specs):
        r, c = divmod(idx, 2)
        share_x = axes_2x2[0] if idx > 0 else None
        share_y = axes_2x2[0] if idx > 0 else None
        ax = fig.add_subplot(gs_grid[r, c], sharex=share_x, sharey=share_y)
        axes_2x2.append(ax)

        ax.set_xlim(0.02, 0.635)
        ax.set_ylim(0.045, 0.165)
        ax.set_xticks([0.1, 0.3, 0.5])
        ax.set_yticks([0.06, 0.10, 0.14])
        ax.grid(True, color="#F2F2F2", lw=0.45, zorder=0)

        title_color = NC_PALETTE["thermo_text"] if strat_key == "ThermoMPNN" else color
        ax.set_title(display_title, loc="left", fontsize=7.1, fontweight="semibold", color=title_color, pad=3.0)

        for other_key, other_pts in trajs.items():
            if other_key == strat_key:
                continue
            ax.plot(
                other_pts["zhr"],
                other_pts["dpp"],
                color="#DCDCDC",
                lw=0.95,
                zorder=1,
            )
            ax.scatter(
                other_pts["zhr"],
                other_pts["dpp"],
                s=6.5,
                color="#DCDCDC",
                edgecolors="none",
                zorder=1.1,
            )

        xs = trajs[strat_key]["zhr"]
        ys = trajs[strat_key]["dpp"]
        ax.plot(xs, ys, color=color, lw=1.45, zorder=3)

        seg = arrow_seg_idx[strat_key]
        x0, y0 = xs[seg], ys[seg]
        x1, y1 = xs[seg + 1], ys[seg + 1]
        ax.annotate(
            "",
            xy=(x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0)),
            xytext=(x0 + 0.42 * (x1 - x0), y0 + 0.42 * (y1 - y0)),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.42,head_width=0.26",
                color=color,
                lw=1.35,
            ),
            zorder=4,
        )

        for x, y, s, a in zip(xs, ys, marker_sizes, fill_alphas):
            ax.scatter(
                x,
                y,
                s=s,
                marker="o",
                facecolors=_blend_with_white(color, a),
                edgecolors=color,
                linewidths=0.95,
                zorder=5,
            )

        dx12, dy12, ha12, va12 = endpoint_offsets[strat_key]["12"]
        ax.text(
            xs[0] + dx12,
            ys[0] + dy12,
            "12",
            fontsize=6.9,
            fontweight="semibold",
            color=title_color,
            ha=ha12,
            va=va12,
            zorder=6,
        )
        dx96, dy96, ha96, va96 = endpoint_offsets[strat_key]["96"]
        ax.text(
            xs[-1] + dx96,
            ys[-1] + dy96,
            "96",
            fontsize=6.9,
            fontweight="semibold",
            color=title_color,
            ha=ha96,
            va=va96,
            zorder=6,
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
        fontsize=7.2,
        color=NC_PALETTE["ink"],
    )
    fig.text(
        pos_bl.x0 - 0.052,
        0.5 * (pos_bl.y0 + pos_tl.y1),
        "DP-P@B",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.2,
        color=NC_PALETTE["ink"],
    )


def build_figure(data: Dict[str, Any]) -> plt.Figure:
    """Build complete 183 mm x 92 mm Fig. 7 canvas."""
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 92.0 * MM_TO_INCH))

    gs_outer = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.0, 1.18],
        wspace=0.25,
        left=0.075,
        right=0.985,
        top=0.915,
        bottom=0.125,
    )

    ax_a = fig.add_subplot(gs_outer[0, 0])
    _plot_panel_a(ax_a, data["panel_a"])
    _plot_panel_b_small_multiples(fig, gs_outer[0, 1], data["panel_b"])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nature Communications Fig. 7.")
    parser.add_argument(
        "--out",
        default="figures/final/07_risk_return",
        help="Output path stem (without extension).",
    )
    parser.add_argument(
        "--auto-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-load metrics from results/canonical_results.json, random_plate_14.json, and cascade_results.csv (default: True).",
    )
    parser.add_argument(
        "--allow-fallback-demo",
        action="store_true",
        help="Allow falling back to embedded DATA if external results/ files are missing or malformed.",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Optional repository root override for --auto-load.",
    )
    args = parser.parse_args()

    repo = Path(args.repo).resolve() if args.repo else get_repo_root(Path(__file__))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo / out_path

    data = load_fig7_data(
        repo,
        auto_load=args.auto_load,
        allow_fallback_demo=args.allow_fallback_demo,
    )
    fig = build_figure(data)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
