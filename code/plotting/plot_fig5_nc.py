"""Fig. 5 (Nature Communications): Candidate-set separation, unique-hit enrichment ceiling, and one-per-site trade-off.

Layout (183 mm x 88 mm, double-column):
  - Panel A: Zero-overlap rate (N = 24) with top disjoint-set schematic strip (12 vs 12)
             and Observed vs Copula null bars at B = 12 and B = 24.
  - Panel B: Top-12 enrichment ceiling — decoupled dual sub-axes:
             Left (58%): positive bars (Base, ThermoMPNN, ESM-2) starting at 0 with 1x/2x/3x reference lines.
             Right (42%): independent 0-anchored 14-cluster delta error bar (ESM-2 - ThermoMPNN).
  - Panel C: One-per-site trade-off (B = 24) — stacked DP-P (top) and ZHR / empty-plate rate (bottom),
             using clear concentric dual markers at 0.375 (0.0 pp) and well-spaced bottom legend.

Usage:
    python3 plot_fig5_nc.py --out figures/final/05_diversity
    python3 plot_fig5_nc.py --no-auto-load --out /tmp/test_fig5

Data sources (loaded by default via --auto-load):
    - results/canonical_results.json ("copula", "tail")
    - results/one_per_site_final.csv
    - results/site_diversity.json (optional)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Ensure local sibling nature_style.py is always importable regardless of CWD
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from nature_style import (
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
# VERIFIED MANUSCRIPT DATA BLOCK (traceable to results/)
# =============================================================================
DATA: Dict[str, Any] = {
    "panel_a": {
        "n_total": 24,
        "schematic_n_each": 12,
        "schematic_badge": "21/24:\n0 shared",
        "budgets": [
            {
                "label": "B = 12",
                "obs_pct": 87.5,
                "obs_num": 21,
                "null_pct": 37.833333333333336,
                "null_num": 9.08,
                "p_value": 1.639701313830816e-7,
                "p_label": r"$p = 1.6 \times 10^{-7}$",
            },
            {
                "label": "B = 24",
                "obs_pct": 62.5,
                "obs_num": 15,
                "null_pct": 10.572916666666668,
                "null_num": 2.5375,
                "p_value": 1.6958327715148336e-11,
                "p_label": r"$p = 1.7 \times 10^{-11}$",
            },
        ],
    },
    "panel_b": {
        "base": 0.03424899778867799,
        "thermompnn": 0.06628787878787878,
        "thermompnn_fold": "~1.9×",
        "esm2": 0.08364898989898989,
        "esm2_fold": "~2.4×",
        "delta_14c": 0.027281746031746025,
        "delta_ci_lo": -0.028602530889192658,
        "delta_ci_hi": 0.0874531699518318,
        "delta_sig": "n.s.",
    },
    "panel_c": {
        "unique_sites_pct": 65.1,
        "dp_p": {
            "clusters_14": {"default": 0.131696428571, "one_per_site": 0.110863095238, "delta_pp": -2.1},
            "proteins_24": {"default": 0.0989583333333, "one_per_site": 0.0815972222222, "delta_pp": -1.7},
        },
        "zhr": {
            # Exact unrounded diff: 0.279761904762 - 0.339285714286 = -0.059523809524 (-5.952 pp);
            # harmonized to 3-decimal displayed endpoints (0.280 - 0.339 = -5.9 pp) to match Fig. 10B & manuscript.
            "clusters_14": {"default": 0.339285714286, "one_per_site": 0.279761904762, "delta_pp": -5.9},
            "proteins_24": {"default": 0.375, "one_per_site": 0.375, "delta_pp": 0.0},
        },
    },
}


# =============================================================================
# AUTO-LOAD LOGIC (--auto-load, default=True)
# =============================================================================
def _format_p_latex(p: float) -> str:
    """Format a p-value in scientific notation for matplotlib mathtext."""
    if p <= 0:
        return r"$p < 10^{-16}$"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    return rf"$p = {mant:.1f} \times 10^{{{exp}}}$"


def _fmt_signed(val: float, decimals: int = 3) -> str:
    """Format signed float using proper typographic minus sign."""
    return f"{val:+.{decimals}f}".replace("-", "\u2212")


def _require_finite_float(val: Any, label: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric value for {label}: {val!r}") from exc
    if not np.isfinite(v):
        raise ValueError(f"Non-finite value for {label}: {val!r}")
    return v


def auto_load_data(
    repo: Path,
    base_data: Dict[str, Any],
    allow_fallback_demo: bool = False,
) -> Dict[str, Any]:
    """Populate DATA strictly from results/canonical_results.json ("copula", "tail"),
    results/one_per_site_final.csv, and optionally results/site_diversity.json.

    When allow_fallback_demo=False, raises FileNotFoundError / KeyError / RuntimeError
    if any required file or key is missing or malformed (never silently retains DATA).
    """
    data = copy.deepcopy(base_data)
    loaded_sources: List[str] = []

    canon_path = repo / "results" / "canonical_results.json"
    ops_path = repo / "results" / "one_per_site_final.csv"
    div_path = repo / "results" / "site_diversity.json"

    required_paths = [canon_path, ops_path]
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

    # 1. results/canonical_results.json ("copula" and "tail")
    if canon_path.is_file():
        try:
            canon = json.loads(canon_path.read_text(encoding="utf-8"))
            copula = get_with_warn(canon, "copula", str(canon_path))
            tail = get_with_warn(canon, "tail", str(canon_path))

            # Panel A: copula.k12 & copula.k24
            loaded_budgets: List[Dict[str, Any]] = []
            n_total_loaded: int | None = None
            obs_k12_loaded: int | None = None
            for k_name, b_label in (("k12", "B = 12"), ("k24", "B = 24")):
                src_label = f"{canon_path}['copula']['{k_name}']"
                entry = get_with_warn(copula, k_name, f"{canon_path}['copula']")
                n_val = int(round(_require_finite_float(get_with_warn(entry, "n", src_label), f"{src_label}.n")))
                obs_zero = int(
                    round(
                        _require_finite_float(
                            get_with_warn(entry, "observed_zero", src_label), f"{src_label}.observed_zero"
                        )
                    )
                )
                exp_zero = _require_finite_float(
                    get_with_warn(entry, "expected_zero", src_label), f"{src_label}.expected_zero"
                )
                p0_mean = _require_finite_float(
                    get_with_warn(entry, "p0_mean", src_label), f"{src_label}.p0_mean"
                )
                pv = _require_finite_float(
                    get_with_warn(entry, "poisson_binomial_p", src_label), f"{src_label}.poisson_binomial_p"
                )
                if n_val <= 0:
                    raise ValueError(f"Invalid n={n_val} in {src_label}")
                if k_name == "k12":
                    n_total_loaded = n_val
                    obs_k12_loaded = obs_zero
                loaded_budgets.append(
                    {
                        "label": b_label,
                        "obs_pct": 100.0 * obs_zero / n_val,
                        "obs_num": obs_zero,
                        "null_pct": p0_mean * 100.0 if p0_mean <= 1.0 else p0_mean,
                        "null_num": exp_zero,
                        "p_value": pv,
                        "p_label": _format_p_latex(pv),
                    }
                )

            assert n_total_loaded is not None and obs_k12_loaded is not None
            data["panel_a"]["n_total"] = n_total_loaded
            data["panel_a"]["schematic_badge"] = f"{obs_k12_loaded}/{n_total_loaded}:\n0 shared"
            data["panel_a"]["budgets"] = loaded_budgets

            # Panel B: tail (unrounded enrichment ratios!)
            tail_src = f"{canon_path}['tail']"
            base_v = _require_finite_float(get_with_warn(tail, "base", tail_src), f"{tail_src}.base")
            th_v = _require_finite_float(
                get_with_warn(tail, "mean_therm_only", tail_src), f"{tail_src}.mean_therm_only"
            )
            esm_v = _require_finite_float(
                get_with_warn(tail, "mean_esm_only", tail_src), f"{tail_src}.mean_esm_only"
            )
            if base_v <= 0.0:
                raise ValueError(f"Non-positive tail.base={base_v} in {canon_path}")

            diff14 = get_with_warn(tail, "diff_cluster14", tail_src)
            diff_src = f"{tail_src}['diff_cluster14']"
            delta_est = _require_finite_float(
                get_with_warn(diff14, "estimate", diff_src), f"{diff_src}.estimate"
            )
            ci_boot = get_with_warn(diff14, "ci_boot_t", diff_src)
            if not isinstance(ci_boot, (list, tuple)) or len(ci_boot) != 2:
                raise ValueError(f"Expected 2-element list for {diff_src}.ci_boot_t, got {ci_boot!r}")
            ci_lo = _require_finite_float(ci_boot[0], f"{diff_src}.ci_boot_t[0]")
            ci_hi = _require_finite_float(ci_boot[1], f"{diff_src}.ci_boot_t[1]")
            p_wild = _require_finite_float(
                get_with_warn(diff14, "p_wild", diff_src), f"{diff_src}.p_wild"
            )

            data["panel_b"] = {
                "base": base_v,
                "thermompnn": th_v,
                "thermompnn_fold": f"~{th_v / base_v:.1f}×",
                "esm2": esm_v,
                "esm2_fold": f"~{esm_v / base_v:.1f}×",
                "delta_14c": delta_est,
                "delta_ci_lo": ci_lo,
                "delta_ci_hi": ci_hi,
                "delta_sig": "n.s." if p_wild >= 0.05 else _format_p_latex(p_wild),
            }
            loaded_sources.append(str(canon_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN] Could not parse {canon_path}: {exc}; using verified DATA defaults.")

    # 2. results/one_per_site_final.csv (strictly require all 4 B=24 canonical aggregate rows)
    if ops_path.is_file():
        try:
            with ops_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                raise RuntimeError(f"Empty CSV file: {ops_path}")

            found: Dict[Tuple[str, str], Tuple[float, float]] = {}
            for row in rows:
                pool = (row.get("pool") or "").strip().lower()
                level = (row.get("level") or "").strip().lower()
                budget = (row.get("budget") or "").strip()
                weighting = (row.get("weighting") or "").strip().lower()
                selection = (row.get("selection") or "").strip().lower()
                if pool != "canonical" or level != "aggregate" or budget != "24":
                    continue
                if weighting in ("cluster14", "protein24") and selection in ("free", "one_per_site"):
                    dp_val = _require_finite_float(
                        get_with_warn(row, "dp_p", f"{ops_path} ({weighting}/{selection})"), "dp_p"
                    )
                    zhr_val = _require_finite_float(
                        get_with_warn(row, "zhr", f"{ops_path} ({weighting}/{selection})"), "zhr"
                    )
                    found[(weighting, selection)] = (dp_val, zhr_val)

            required_combos = [
                ("cluster14", "free"),
                ("cluster14", "one_per_site"),
                ("protein24", "free"),
                ("protein24", "one_per_site"),
            ]
            missing_combos = [c for c in required_combos if c not in found]
            if missing_combos:
                raise KeyError(
                    f"Missing required canonical B=24 aggregate rows in {ops_path}: {missing_combos}"
                )

            for weighting, target_l in (("cluster14", "clusters_14"), ("protein24", "proteins_24")):
                dp_def, zhr_def = found[(weighting, "free")]
                dp_ops, zhr_ops = found[(weighting, "one_per_site")]
                data["panel_c"]["dp_p"][target_l] = {
                    "default": dp_def,
                    "one_per_site": dp_ops,
                    "delta_pp": round((dp_ops - dp_def) * 100.0, 1),
                }
                # Compute ZHR delta_pp from 3-decimal displayed endpoints so 14-cluster 0.280 - 0.339 = -5.9 pp
                # (exact unrounded: 47/168 - 19/56 = -0.0595238... = -5.952 pp), matching Fig. 10B & manuscript.
                data["panel_c"]["zhr"][target_l] = {
                    "default": zhr_def,
                    "one_per_site": zhr_ops,
                    "delta_pp": round((round(zhr_ops, 3) - round(zhr_def, 3)) * 100.0, 1),
                }
            loaded_sources.append(str(ops_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN] Could not parse {ops_path}: {exc}; using verified DATA defaults.")

    # 3. Optional results/site_diversity.json
    if div_path.is_file():
        try:
            div_json = json.loads(div_path.read_text(encoding="utf-8"))
            if isinstance(div_json, dict) and div_json:
                u_val = div_json.get(
                    "default_esm2_unique_site_pct",
                    div_json.get("unique_sites_pct", div_json.get("unique_site_fraction")),
                )
                if u_val is not None:
                    u_f = _require_finite_float(u_val, f"{div_path}.unique_sites_pct")
                    data["panel_c"]["unique_sites_pct"] = u_f * 100.0 if u_f <= 1.0 else u_f
                loaded_sources.append(str(div_path))
        except Exception as exc:
            if not allow_fallback_demo:
                raise RuntimeError(f"Failed to parse {div_path}: {exc}") from exc
            print(f"[WARN] Could not parse {div_path}: {exc}; using verified DATA defaults.")

    if loaded_sources:
        print(f"[INFO] --auto-load merged data from: {', '.join(loaded_sources)}")
    else:
        print("[WARN] --allow-fallback-demo active: no external results/ files found; using verified DATA block.")
    return data


# =============================================================================
# PANEL RENDERERS
# =============================================================================
def _draw_panel_a(
    ax_strip: plt.Axes,
    ax_bar: plt.Axes,
    panel_a: Dict[str, Any],
) -> None:
    """Panel A: Minimal disjoint-set strip (12 vs 12) + Observed vs Copula null bars."""
    set_panel_title(ax_strip, "A", "Zero-overlap rate (N = 24)", pad=6.0, fontsize=7.6)

    # --- Top minimal disjoint-set concept strip ---
    ax_strip.set_xlim(0.0, 1.0)
    ax_strip.set_ylim(0.0, 1.0)
    ax_strip.set_axis_off()

    n_each = int(panel_a.get("schematic_n_each", 12))
    x0, x_mid, x1 = 0.004, 0.320, 0.606
    gap_center = 0.014
    left_span = (x_mid - gap_center / 2.0) - x0
    right_start = x_mid + gap_center / 2.0
    right_span = x1 - right_start
    tile_pitch_l = left_span / n_each
    tile_pitch_r = right_span / n_each
    tile_w = min(tile_pitch_l, tile_pitch_r) * 0.74
    tile_h = 0.28

    for y_track in (0.58, 0.14):
        ax_strip.add_patch(
            mpatches.FancyBboxPatch(
                (x0 - 0.004, y_track - 0.02),
                (x1 - x0) + 0.008,
                tile_h + 0.04,
                boxstyle="round,pad=0.004,rounding_size=0.02",
                fc=NC_PALETTE["card_bg"],
                ec="none",
                zorder=1,
            )
        )

    for i in range(n_each):
        tx = x0 + i * tile_pitch_l + (tile_pitch_l - tile_w) * 0.5
        ax_strip.add_patch(
            mpatches.Rectangle(
                (tx, 0.58), tile_w, tile_h, fc=NC_PALETTE["esm2"], ec="white", lw=0.35, zorder=3
            )
        )

    for i in range(n_each):
        tx = right_start + i * tile_pitch_r + (tile_pitch_r - tile_w) * 0.5
        ax_strip.add_patch(
            mpatches.Rectangle(
                (tx, 0.14), tile_w, tile_h, fc=NC_PALETTE["thermo"], ec="white", lw=0.35, zorder=3
            )
        )

    ax_strip.plot([x_mid, x_mid], [0.06, 0.94], color=NC_PALETTE["muted"], ls="--", lw=0.65, zorder=2)

    ax_strip.text(
        x_mid + 0.018,
        0.58 + tile_h * 0.5,
        "ESM-2",
        ha="left",
        va="center",
        fontsize=6.9,
        color=NC_PALETTE["esm2"],
        fontweight="bold",
        zorder=4,
    )
    ax_strip.text(
        x_mid - 0.018,
        0.14 + tile_h * 0.5,
        "Thermo",
        ha="right",
        va="center",
        fontsize=6.9,
        color=NC_PALETTE["thermo_text"],
        fontweight="bold",
        zorder=4,
    )

    badge_x, badge_w, badge_pad = 0.624, 0.368, 0.007
    ax_strip.add_patch(
        mpatches.FancyBboxPatch(
            (badge_x, 0.12),
            badge_w,
            0.76,
            boxstyle=f"round,pad={badge_pad},rounding_size=0.038",
            fc=NC_PALETTE["fusion_tint"],
            ec=NC_PALETTE["fusion"],
            lw=0.6,
            zorder=2,
        )
    )
    ax_strip.text(
        badge_x + badge_w * 0.5,
        0.50,
        panel_a.get("schematic_badge", "21/24:\n0 shared"),
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["fusion"],
        linespacing=1.15,
        zorder=4,
    )

    # --- Main grouped bar chart ---
    budgets = panel_a["budgets"]
    n_tot = int(panel_a["n_total"])
    x = np.array([0.0, 1.12], dtype=float)
    bar_w = 0.26
    offset = 0.22

    obs_vals = [b["obs_pct"] for b in budgets]
    null_vals = [b["null_pct"] for b in budgets]

    ax_bar.grid(axis="y", color=NC_PALETTE["border"], lw=0.45, ls="-", zorder=0)
    ax_bar.set_axisbelow(True)

    ax_bar.bar(
        x - offset,
        obs_vals,
        width=bar_w,
        color=NC_PALETTE["esm2"],
        edgecolor=NC_PALETTE["ink"],
        linewidth=0.6,
        label="Observed",
        zorder=3,
    )
    ax_bar.bar(
        x + offset,
        null_vals,
        width=bar_w,
        color=NC_PALETTE["border"],
        edgecolor=NC_PALETTE["muted"],
        linewidth=0.6,
        hatch="///",
        label="Copula null",
        zorder=3,
    )

    bracket_ys = [111.0, 88.0]
    for i, b in enumerate(budgets):
        ax_bar.text(
            x[i] - offset,
            b["obs_pct"] + 2.4,
            f"{b['obs_pct']:.1f}%\n({b['obs_num']}/{n_tot})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=NC_PALETTE["ink"],
            linespacing=1.12,
            zorder=5,
        )
        ax_bar.text(
            x[i] + offset + (0.095 if i == 0 else 0.11),
            b["null_pct"] + 2.6,
            f"{b['null_pct']:.1f}%\n({b['null_num']:.2f}/{n_tot})",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=NC_PALETTE["muted"],
            linespacing=1.12,
            zorder=5,
        )
        y_br = bracket_ys[i]
        tick_h = 3.2
        x_l = x[i] - offset
        x_r = x[i] + offset
        ax_bar.plot(
            [x_l, x_l, x_r, x_r],
            [y_br - tick_h, y_br, y_br, y_br - tick_h],
            color=NC_PALETTE["fusion"],
            lw=0.8,
            zorder=4,
        )
        ax_bar.text(
            x[i] + (0.04 if i == 0 else 0.0),
            y_br + 2.0,
            b["p_label"],
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=NC_PALETTE["fusion"],
            zorder=5,
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([b["label"] for b in budgets], fontsize=7.0)
    ax_bar.set_xlim(-0.62, 1.82)
    ax_bar.set_ylim(0, 142)
    ax_bar.set_yticks([0, 25, 50, 75, 100])
    ax_bar.set_ylabel("Zero-overlap rate (%)", fontsize=7.0)
    ax_bar.set_xlabel("Screening budget", fontsize=7.0, labelpad=3.5)

    ax_bar.legend(
        loc="upper right",
        bbox_to_anchor=(1.04, 1.03),
        fontsize=6.9,
        handlelength=1.25,
        handletextpad=0.4,
        labelspacing=0.28,
    )


def _draw_panel_b(
    ax_left: plt.Axes,
    ax_right: plt.Axes,
    panel_b: Dict[str, Any],
) -> None:
    """Panel B: Decoupled dual sub-axes — Left (58%) positive bars with 1x/2x/3x lines,
    Right (42%) independent 0-anchored 14-cluster delta error bar.
    """
    set_panel_title(ax_left, "B", "Top-12 enrichment ceiling", pad=6.0, fontsize=7.6)

    base_v = float(panel_b["base"])
    th_v = float(panel_b["thermompnn"])
    esm_v = float(panel_b["esm2"])

    # --- Left sub-axis: positive bars only, y starting at 0 ---
    xs = np.array([0.0, 1.0, 2.0])
    vals = [base_v, th_v, esm_v]
    colors = [NC_PALETTE["border"], NC_PALETTE["thermo"], NC_PALETTE["esm2"]]
    edges = [NC_PALETTE["muted"], NC_PALETTE["ink"], NC_PALETTE["ink"]]
    hatches = ["///", "", ""]

    for mult in (1, 2, 3):
        y_ref = base_v * mult
        ax_left.axhline(y_ref, color="#B8C0C8", ls="--", lw=0.65, zorder=1)
        ax_left.text(
            2.72,
            y_ref + 0.0018,
            f"{mult}×",
            ha="right",
            va="bottom",
            fontsize=6.9,
            color=NC_PALETTE["muted"],
            zorder=4,
        )

    for xi, vi, col, ec, ht in zip(xs, vals, colors, edges, hatches):
        ax_left.bar(
            xi,
            vi,
            width=0.38,
            color=col,
            edgecolor=ec,
            linewidth=0.6,
            hatch=ht if ht else None,
            zorder=3,
        )

    ax_left.text(
        xs[0],
        base_v + 0.0032,
        f"{base_v:.3f}",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=NC_PALETTE["muted"],
        zorder=5,
    )
    th_label_y = max(th_v + 0.0032, base_v * 2.0 + 0.0042)
    ax_left.text(
        xs[1],
        th_label_y,
        f"{th_v:.3f}\n({panel_b['thermompnn_fold']})",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        linespacing=1.10,
        bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
        zorder=5,
    )
    ax_left.text(
        xs[2],
        esm_v + 0.0032,
        f"{esm_v:.3f}\n({panel_b['esm2_fold']})",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["ink"],
        linespacing=1.10,
        zorder=5,
    )

    ax_left.text(
        0.03,
        0.975,
        "24-protein mean",
        transform=ax_left.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        color=NC_PALETTE["muted"],
    )

    # Round-2.2 P0-1 fix: wider left sub-axis + tighter xlim gives >= 3.0 pt gap between Thermo and ESM-2
    ax_left.set_xticks(xs)
    ax_left.set_xticklabels(["Base", "Thermo\nMPNN", "ESM-2"], fontsize=6.9, linespacing=0.98)
    ax_left.set_xlim(-0.40, 2.74)
    ax_left.set_ylim(0.0, 0.122)
    ax_left.set_yticks([0.00, 0.03, 0.06, 0.09])
    ax_left.set_ylabel("Top-12 dual-positive rate", fontsize=7.0)
    ax_left.set_xlabel("Scoring model", fontsize=7.0, labelpad=3.5)

    # --- Right micro-sub-axis: 0-anchored 14-cluster delta error bar ---
    delta = float(panel_b["delta_14c"])
    ci_lo = float(panel_b["delta_ci_lo"])
    ci_hi = float(panel_b["delta_ci_hi"])
    sig = str(panel_b.get("delta_sig", "n.s."))

    ax_right.grid(axis="y", color=NC_PALETTE["border"], lw=0.45, ls="-", zorder=0)
    ax_right.set_axisbelow(True)
    ax_right.axhline(0.0, color=NC_PALETTE["muted"], ls="--", lw=0.8, zorder=2)

    ax_right.errorbar(
        [0.0],
        [delta],
        yerr=[[delta - ci_lo], [ci_hi - delta]],
        fmt="o",
        color=NC_PALETTE["fusion"],
        ecolor=NC_PALETTE["fusion"],
        elinewidth=1.35,
        capsize=3.8,
        capthick=1.0,
        markersize=4.8,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=4,
    )

    ax_right.text(
        0.5,
        0.975,
        "14-cluster Δ",
        transform=ax_right.transAxes,
        ha="center",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color=NC_PALETTE["ink"],
    )

    ax_right.text(
        0.0,
        ci_hi + 0.0185,
        f"{_fmt_signed(delta, 3)} ({sig})",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["fusion"],
        zorder=5,
    )
    ax_right.text(
        0.0,
        ci_hi + 0.0045,
        f"[{_fmt_signed(ci_lo, 3)}, {_fmt_signed(ci_hi, 3)}]",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=NC_PALETTE["fusion"],
        zorder=5,
    )

    ax_right.set_xlim(-1.18, 1.18)
    ax_right.set_ylim(-0.045, 0.152)
    ax_right.set_yticks([-0.04, 0.00, 0.04, 0.08, 0.12])
    ax_right.set_yticklabels(["\u22120.04", "0.00", "+0.04", "+0.08", "+0.12"], fontsize=6.9)
    ax_right.set_xticks([0.0])
    ax_right.set_xticklabels(["ESM-2 \u2212\nThermoMPNN"], fontsize=6.9)
    ax_right.tick_params(axis="y", pad=1.8)


def _draw_panel_c(
    ax_top: plt.Axes,
    ax_bot: plt.Axes,
    panel_c: Dict[str, Any],
) -> None:
    """Panel C: Stacked DP-P (top) and ZHR (bottom) with concentric dual marker at 0.375
    and cleanly separated bottom legend.
    """
    # Round-2.2 P0-2 fix: nudge title left (x=-0.10) so x1 <= 514 pt (>= 4 pt right margin in 183 mm PDF)
    ax_top.set_title(
        r"$\mathbf{C}$  One-per-site trade-off (B = 24)",
        loc="left",
        x=-0.08,
        pad=6.0,
        fontsize=7.6,
        color=NC_PALETTE["ink"],
    )

    unique_pct = float(panel_c["unique_sites_pct"])
    ax_top.text(
        0.985,
        0.97,
        f"Default: {unique_pct:.1f}% unique sites",
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color=NC_PALETTE["muted"],
    )

    # --- Top subplot: DP-P (higher is better) ---
    dp_14 = panel_c["dp_p"]["clusters_14"]
    dp_24 = panel_c["dp_p"]["proteins_24"]

    ax_top.grid(axis="x", color=NC_PALETTE["border"], lw=0.45, ls="-", zorder=0)
    ax_top.set_axisbelow(True)

    ax_top.annotate(
        "",
        xy=(dp_14["one_per_site"] + 0.0032, 1.0),
        xytext=(dp_14["default"] - 0.0032, 1.0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=NC_PALETTE["fusion"],
            lw=1.35,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )
    ax_top.plot(
        dp_14["default"], 1.0, marker="o", ms=4.8,
        mfc=NC_PALETTE["esm2"], mec="white", mew=0.45, zorder=4,
    )
    ax_top.plot(
        dp_14["one_per_site"], 1.0, marker="D", ms=4.5,
        mfc=NC_PALETTE["fusion"], mec="white", mew=0.45, zorder=4,
    )
    ax_top.text(
        dp_14["default"] + 0.0035, 1.0, f"{dp_14['default']:.4f}",
        ha="left", va="center", fontsize=6.9, color=NC_PALETTE["esm2"],
    )
    ax_top.text(
        dp_14["one_per_site"] - 0.0035, 1.0, f"{dp_14['one_per_site']:.4f}",
        ha="right", va="center", fontsize=6.9, color=NC_PALETTE["fusion"],
    )
    ax_top.text(
        0.5 * (dp_14["default"] + dp_14["one_per_site"]), 1.22,
        f"{_fmt_signed(dp_14['delta_pp'], 1)} pp",
        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NC_PALETTE["fusion"],
    )

    ax_top.annotate(
        "",
        xy=(dp_24["one_per_site"] + 0.0035, 0.0),
        xytext=(dp_24["default"] - 0.0035, 0.0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.42,head_width=0.22",
            color=NC_PALETTE["muted"],
            lw=1.05,
            ls="--",
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )
    ax_top.plot(
        dp_24["default"], 0.0, marker="o", ms=4.8,
        mfc="white", mec=NC_PALETTE["esm2"], mew=1.15, zorder=4,
    )
    ax_top.plot(
        dp_24["one_per_site"], 0.0, marker="D", ms=4.5,
        mfc="white", mec=NC_PALETTE["fusion"], mew=1.15, zorder=4,
    )
    ax_top.text(
        dp_24["default"] + 0.0035, 0.0, f"{dp_24['default']:.4f}",
        ha="left", va="center", fontsize=6.9, color=NC_PALETTE["muted"],
    )
    ax_top.text(
        dp_24["one_per_site"] - 0.0035, 0.0, f"{dp_24['one_per_site']:.4f}",
        ha="right", va="center", fontsize=6.9, color=NC_PALETTE["muted"],
    )
    ax_top.text(
        0.5 * (dp_24["default"] + dp_24["one_per_site"]), -0.26,
        f"{_fmt_signed(dp_24['delta_pp'], 1)} pp",
        ha="center", va="top", fontsize=6.9, color=NC_PALETTE["muted"],
    )

    ax_top.set_yticks([0.0, 1.0])
    ax_top.set_yticklabels(["24 proteins", "14 clusters"], fontsize=6.9)
    ax_top.set_ylim(-0.68, 2.02)
    ax_top.set_xlim(0.044, 0.168)
    ax_top.set_xticks([0.06, 0.09, 0.12, 0.15])
    ax_top.set_xlabel("DP-P (higher is better)", fontsize=7.0, labelpad=2.0)

    # --- Bottom subplot: ZHR / empty-plate rate (lower is better) ---
    zhr_14 = panel_c["zhr"]["clusters_14"]
    zhr_24 = panel_c["zhr"]["proteins_24"]

    ax_bot.grid(axis="x", color=NC_PALETTE["border"], lw=0.45, ls="-", zorder=0)
    ax_bot.set_axisbelow(True)

    ax_bot.annotate(
        "",
        xy=(zhr_14["one_per_site"] + 0.0048, 1.0),
        xytext=(zhr_14["default"] - 0.0048, 1.0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=NC_PALETTE["mpnn"],
            lw=1.35,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )
    ax_bot.plot(
        zhr_14["default"], 1.0, marker="o", ms=4.8,
        mfc=NC_PALETTE["esm2"], mec="white", mew=0.45, zorder=4,
    )
    ax_bot.plot(
        zhr_14["one_per_site"], 1.0, marker="D", ms=4.5,
        mfc=NC_PALETTE["mpnn"], mec="white", mew=0.45, zorder=4,
    )
    ax_bot.text(
        zhr_14["default"] + 0.0052, 1.0, f"{zhr_14['default']:.3f}",
        ha="left", va="center", fontsize=6.9, color=NC_PALETTE["esm2"],
    )
    ax_bot.text(
        zhr_14["one_per_site"] - 0.0052, 1.0, f"{zhr_14['one_per_site']:.3f}",
        ha="right", va="center", fontsize=6.9, color=NC_PALETTE["mpnn"],
    )
    ax_bot.text(
        0.5 * (zhr_14["default"] + zhr_14["one_per_site"]), 1.24,
        f"{_fmt_signed(zhr_14['delta_pp'], 1)} pp",
        ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=NC_PALETTE["mpnn"],
    )

    x_tie = zhr_24["default"]
    ax_bot.plot(
        x_tie, 0.0, marker="D", ms=7.6,
        mfc="white", mec=NC_PALETTE["muted"], mew=1.15, zorder=4,
    )
    ax_bot.plot(
        x_tie, 0.0, marker="o", ms=3.5,
        mfc=NC_PALETTE["esm2"], mec="white", mew=0.4, zorder=5,
    )
    ax_bot.text(
        x_tie - 0.011, 0.0,
        f"{zhr_24['delta_pp']:.1f} pp ({x_tie:.3f})",
        ha="right", va="center", fontsize=6.9, color=NC_PALETTE["muted"],
    )

    ax_bot.set_yticks([0.0, 1.0])
    ax_bot.set_yticklabels(["24 proteins", "14 clusters"], fontsize=6.9)
    ax_bot.set_ylim(-0.56, 1.66)
    ax_bot.set_xlim(0.228, 0.406)
    ax_bot.set_xticks([0.25, 0.30, 0.35, 0.40])
    ax_bot.set_xlabel("ZHR / empty-plate rate (lower is better)", fontsize=7.0, labelpad=2.2, x=0.42)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", mfc=NC_PALETTE["esm2"], mec=NC_PALETTE["esm2"],
               ms=4.3, label="Default"),
        Line2D([0], [0], marker="D", color="none", mfc=NC_PALETTE["muted"], mec=NC_PALETTE["muted"],
               ms=4.0, label="1 variant/site"),
        Line2D([0], [0], color=NC_PALETTE["ink"], lw=1.2, ls="-", label="14 clusters"),
        Line2D([0], [0], color=NC_PALETTE["muted"], lw=1.05, ls="--", label="24 proteins"),
    ]
    ax_bot.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.46),
        ncol=2,
        fontsize=6.9,
        columnspacing=1.10,
        handlelength=1.40,
        handletextpad=0.42,
        labelspacing=0.22,
    )


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def build_figure(data: Dict[str, Any]) -> plt.Figure:
    """Build the complete 183 mm x 88 mm Nature Communications Fig. 5."""
    apply_nature_style()

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 88.0 * MM_TO_INCH))
    gs_outer = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[0.95, 1.67, 1.03],
        wspace=0.36,
        left=0.062,
        right=0.972,
        top=0.905,
        bottom=0.225,
    )

    # Panel A: top disjoint-set strip + bottom bar chart
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_outer[0, 0], height_ratios=[0.19, 0.81], hspace=0.08
    )
    ax_a_strip = fig.add_subplot(gs_a[0, 0])
    ax_a_bar = fig.add_subplot(gs_a[1, 0])

    # Panel B: decoupled dual sub-axes (57% left positive bars, 43% right 14-cluster delta, wspace=0.40)
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0, 1], width_ratios=[0.57, 0.43], wspace=0.40
    )
    ax_b_left = fig.add_subplot(gs_b[0, 0])
    ax_b_right = fig.add_subplot(gs_b[0, 1])

    # Panel C: stacked DP-P and ZHR panels
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_outer[0, 2], height_ratios=[1.05, 0.95], hspace=0.58
    )
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0])

    _draw_panel_a(ax_a_strip, ax_a_bar, data["panel_a"])
    _draw_panel_b(ax_b_left, ax_b_right, data["panel_b"])
    _draw_panel_c(ax_c_top, ax_c_bot, data["panel_c"])

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nature Communications Fig. 5.")
    parser.add_argument("--out", default="figures/final/05_diversity", help="Output path stem (without extension).")
    parser.add_argument(
        "--auto-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-load numbers from results/canonical_results.json and one_per_site_final.csv (default: True).",
    )
    parser.add_argument(
        "--allow-fallback-demo",
        action="store_true",
        help="Allow falling back to embedded DATA if external results/ files are missing or malformed.",
    )
    parser.add_argument("--repo-root", default=None, help="Optional repository root override for --auto-load.")
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve() if args.repo_root else get_repo_root(Path(__file__))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo / out_path

    data = copy.deepcopy(DATA)
    if args.auto_load:
        data = auto_load_data(repo, data, allow_fallback_demo=args.allow_fallback_demo)

    fig = build_figure(data)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
