"""Fig. 9 (Nature Communications): Untuned generalization vs. in-sample weight-tuning optimism.

Layout (183 mm x 108 mm, double-column, width_ratios=[1.05, 1.05]):
  - Panel A: Iconic "In-Sample Illusion (+5.8 pp) -> Out-of-Sample Collapse (+1.2 / +0.3 pp)".
      Y-axis anchored at Delta DP-P@24 (pp vs. matched alpha = 0 baseline), with a crisp
      0 pp baseline (ESM-2 alone: 0.132 full / 0.118 split), a dashed +5 pp preregistered
      threshold (#B84A24 with subtle warm band above +5 pp), 4 editorial bars (Global best
      alpha, translucent hatched mirage In-sample max, LOCO OOS, 50/50 cross-fit OOS),
      downward collapse arcs, and compact absolute DP-P@24 values below each x-label.
  - Panel B: Per-protein uncorrected in-sample max gain over ESM-2 (24 proteins,
      decoupled editorial Tier 1 Deep Slate #334E68 vs Tier 2 Warm Sand #B8A389,
      borderless bars). Zero-gain proteins (oracle_alpha == 0.0) are marked with
      minimalist Tier-coded hollow circles at x = 0. Includes +5 pp vertical dashed threshold
      and concise top-right summary callout.

Usage:
    python3 plot_fig4_nc.py --out figures/final/04_ceiling
    python3 plot_fig4_nc.py --results-dir /path/to/results --out /tmp/04_ceiling

Data sources (strict schema mapping, zero hardcoded Panel A fallbacks):
    - results/canonical_results.json:
        linear.cluster14.{alpha0, best_global, oracle, loco}
        linear.cluster24.{alpha0, oracle}
    - results/oracle_crossfit.json:
        R_splits, alpha0_dp_p_14, in_sample_oracle_dp_p_14,
        crossfit_oracle_dp_p_14, crossfit_fixed_alpha0_dp_p_14, bias_dp_p_14,
        per_cluster.<cluster>.members, per_gene.<gene>.{in_sample_oracle, oracle_alpha}
    - data/processed/paired/T{1,2}_<gene>.csv or results/paired/T{1,2}_<gene>.csv
      (Tier 1 vs Tier 2 membership + P80 labels)
    - results/scores/esm2_650m_<gene>.csv (live per-protein alpha0 when present)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

# Unified editorial palette for Fig. 9 (decoupled from ESM-2 / ThermoMPNN Blue/Gold)
FIG4_COLORS = {
    "global_slate": "#94A3B8",     # Global best alpha (light slate; Y=160 vs LOCO Y=112)
    "mirage_fill": "#FDF6E7",      # In-sample max mirage fill (warm cream)
    "mirage_hatch": "#D8B979",     # Subtle diagonal hatch stroke
    "mirage_edge": "#9E6600",      # Dashed mirage border & label
    "loco_teal": "#1B8A6B",        # LOCO (OOS) solid editorial teal
    "crossfit_blue": "#165B8C",    # 50/50 cross-fit (OOS) solid editorial blue
    "threshold": "#B84A24",        # Preregistered +5 pp threshold (warm terracotta)
    "tier1_slate": "#334E68",      # Panel B Tier 1 (Deep Slate)
    "tier2_sand": "#B8A389",       # Panel B Tier 2 (Warm Sand)
    "baseline": "#334155",         # 0 pp reference line
    "muted_text": "#5C6670",       # Muted grey for secondary values
    "arc_grey": "#475569",         # OOS collapse arcs & callout
}

# Per-gene ESM-2 top-24 dual-positive hit counts (k/24) used ONLY when
# results/scores/esm2_650m_<gene>.csv is absent from a lightweight data pack.
# Strictly checksum-verified at runtime against BOTH:
#   - canonical_results.json["linear"]["cluster14"]["alpha0"] (< 1e-12)
#   - canonical_results.json["linear"]["cluster24"]["alpha0"] (< 1e-12)
#   - oracle_crossfit.json["per_gene"][g]["oracle_alpha"] == 0.0 for zero-gain genes
_CHECKSUMMED_ESM2_ALPHA0_HITS_24: dict[str, int] = {
    "ARAF": 2,
    "BRAF": 1,
    "CYP2C9": 13,
    "EGFR": 1,
    "ERBB2": 1,
    "G6PD": 4,
    "GCK": 6,
    "GRB2": 0,
    "KRAS": 2,
    "KSR1": 0,
    "KSR2": 0,
    "MAP2K1": 2,
    "MAP2K2": 0,
    "MET": 1,
    "MRAS": 9,
    "NUDT15": 2,
    "PRKN": 0,
    "PTEN": 6,
    "PTPN11": 0,
    "RAF1": 3,
    "RET": 0,
    "SOS1": 0,
    "SOS2": 0,
    "VKORC1": 4,
}


def _fmt_signed_pp(delta_pp: float) -> str:
    """Format a signed percentage-point delta using a typographic minus sign."""
    if delta_pp < 0:
        return f"\u2212{abs(delta_pp):.1f}"
    return f"+{delta_pp:.1f}"


def _find_col(df: pd.DataFrame, candidates: list[str], *, fallback_idx: int | None = None) -> str:
    """Locate the first matching column name (case-insensitive) in a DataFrame."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if fallback_idx is not None:
        return str(df.columns[fallback_idx])
    raise KeyError(f"None of {candidates} found in columns {list(df.columns)}")


def _resolve_paired_dir(
    repo_root: Path,
    results_dir: Path,
    paired_dir: Optional[Path] = None,
) -> Path:
    """Resolve the paired tables directory without relying on fragile parent traversal.

    Checks `[paired_dir]` when explicitly provided, otherwise checks
    `[repo_root / "data" / "processed" / "paired", results_dir / "paired"]`.
    """
    candidates = (
        [paired_dir.resolve()]
        if paired_dir is not None
        else [
            repo_root / "data" / "processed" / "paired",
            results_dir / "paired",
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Required paired tables directory not found; checked: {tried}")


def _load_tiers_from_paired(paired_dir: Path, expected_genes: set[str]) -> dict[str, int]:
    """Read Tier 1 / Tier 2 assignments directly from paired_dir/T{1,2}_<gene>.csv."""
    if not paired_dir.is_dir():
        raise FileNotFoundError(
            f"Required paired tables directory not found: {paired_dir}"
        )

    tiers: dict[str, int] = {}
    for tier_num in (1, 2):
        for csv_path in sorted(paired_dir.glob(f"T{tier_num}_*.csv")):
            gene = csv_path.stem.split("_", 1)[1]
            tiers[gene] = tier_num

    missing = sorted(expected_genes - set(tiers))
    if missing:
        raise FileNotFoundError(
            f"Missing paired CSV file(s) in {paired_dir} for gene(s): {missing}"
        )
    return tiers


def _compute_live_per_gene_alpha0(
    paired_dir: Path,
    scores_dir: Path,
    tiers: dict[str, int],
    genes: list[str],
    budget: int = 24,
) -> dict[str, float] | None:
    """Compute full-library per-gene ESM-2 DP-P@24 (alpha=0) from paired + scores CSVs.

    Returns None if scores_dir/esm2_650m_<gene>.csv files are not present.
    """
    if not scores_dir.is_dir():
        return None

    score_paths = {g: scores_dir / f"esm2_650m_{g}.csv" for g in genes}
    if not all(p.is_file() for p in score_paths.values()):
        return None

    alpha0_per_gene: dict[str, float] = {}
    for g in genes:
        paired_path = paired_dir / f"T{tiers[g]}_{g}.csv"
        paired = pd.read_csv(paired_path)
        var_col = _find_col(paired, ["variant", "mutant", "mutation", "hgvs_pro"])
        ab_col = _find_col(paired, ["score_abundance", "abundance", "abun", "vamp"])
        ac_col = _find_col(paired, ["score_activity", "activity", "act", "func"])

        df = paired[[var_col, ab_col, ac_col]].copy()
        df.columns = ["variant", "abundance", "activity"]
        df = df.dropna().drop_duplicates(subset=["variant"])

        esm = pd.read_csv(score_paths[g])
        esm_v = _find_col(esm, ["variant", "mutant", "mutation"])
        esm_s = _find_col(esm, ["score", "esm2", "ll", "llr"], fallback_idx=-1)
        esm_clean = esm[[esm_v, esm_s]].rename(columns={esm_v: "variant", esm_s: "esm2"}).dropna()

        # Intersect with ThermoMPNN scores if present (matches linear combination pool)
        thm_path = scores_dir / f"thermompnn_{g}.csv"
        merged = df.merge(esm_clean, on="variant", how="inner")
        if thm_path.is_file():
            thm = pd.read_csv(thm_path)
            thm_v = _find_col(thm, ["variant", "mutant", "mutation"])
            thm_s = _find_col(thm, ["score", "thermompnn", "ddg"], fallback_idx=-1)
            thm_clean = thm[[thm_v, thm_s]].rename(columns={thm_v: "variant", thm_s: "thermo"}).dropna()
            merged = merged.merge(thm_clean, on="variant", how="inner")

        ab_pct = merged["abundance"].rank(pct=True)
        ac_pct = merged["activity"].rank(pct=True)
        dual_pos = (ab_pct >= 0.80) & (ac_pct >= 0.80)

        top_idx = merged["esm2"].nlargest(budget).index
        alpha0_per_gene[g] = float(dual_pos.loc[top_idx].mean())

    return alpha0_per_gene


def _verify_alpha0_aggregates(
    alpha0_per_gene: dict[str, float],
    per_cluster: dict[str, Any],
    expected_c14: float,
    expected_c24: float,
    source_label: str,
    tol: float = 1e-9,
) -> None:
    """Assert that per-gene alpha0 reproduces both cluster-14 and cluster-24 exact means."""
    cluster_means = [
        float(np.mean([alpha0_per_gene[g] for g in info["members"]]))
        for info in per_cluster.values()
    ]
    calc_c14 = float(np.mean(cluster_means))
    calc_c24 = float(np.mean(list(alpha0_per_gene.values())))

    if abs(calc_c14 - expected_c14) > tol:
        raise ValueError(
            f"Per-gene alpha0 ({source_label}) cluster-14 mean {calc_c14:.12f} "
            f"does not match canonical_results.json linear.cluster14.alpha0 ({expected_c14:.12f})."
        )
    if abs(calc_c24 - expected_c24) > tol:
        raise ValueError(
            f"Per-gene alpha0 ({source_label}) cluster-24 mean {calc_c24:.12f} "
            f"does not match canonical_results.json linear.cluster24.alpha0 ({expected_c24:.12f})."
        )


def load_fig4_data(
    repo: Path,
    results_dir: Optional[Path] = None,
    paired_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Strictly load Panel A & Panel B from canonical_results.json and oracle_crossfit.json.

    Raises FileNotFoundError, KeyError, or ValueError if any required file, key, or
    cross-file consistency check fails. Zero hardcoded Panel A fallbacks.
    """
    rdir = results_dir if results_dir is not None else (repo / "results")
    canon_path = rdir / "canonical_results.json"
    cross_path = rdir / "oracle_crossfit.json"

    if not canon_path.is_file():
        raise FileNotFoundError(f"Required canonical results file not found: {canon_path}")
    if not cross_path.is_file():
        raise FileNotFoundError(f"Required oracle cross-fit file not found: {cross_path}")

    canon_raw = json.loads(canon_path.read_text(encoding="utf-8"))
    cross_raw = json.loads(cross_path.read_text(encoding="utf-8"))

    # --- Panel A: canonical_results.json["linear"]["cluster14"] + oracle_crossfit.json ---
    linear = get_with_warn(canon_raw, "linear", canon_path.name)
    c14 = get_with_warn(linear, "cluster14", f"{canon_path.name}:linear")
    c24 = get_with_warn(linear, "cluster24", f"{canon_path.name}:linear")

    v_single = float(get_with_warn(c14, "alpha0", f"{canon_path.name}:linear.cluster14"))
    # Note: c14["best_global_alpha"] is the optimal weight (0.05); c14["best_global"] is the DP-P@24 (0.1530).
    v_global = float(get_with_warn(c14, "best_global", f"{canon_path.name}:linear.cluster14"))
    v_oracle = float(get_with_warn(c14, "oracle", f"{canon_path.name}:linear.cluster14"))
    v_loco = float(get_with_warn(c14, "loco", f"{canon_path.name}:linear.cluster14"))
    v_single_c24 = float(get_with_warn(c24, "alpha0", f"{canon_path.name}:linear.cluster24"))

    v_cross_a0 = float(get_with_warn(cross_raw, "alpha0_dp_p_14", cross_path.name))
    v_cross_oracle_in = float(get_with_warn(cross_raw, "in_sample_oracle_dp_p_14", cross_path.name))
    v_cross = float(get_with_warn(cross_raw, "crossfit_oracle_dp_p_14", cross_path.name))
    v_split0 = float(get_with_warn(cross_raw, "crossfit_fixed_alpha0_dp_p_14", cross_path.name))
    v_bias = float(get_with_warn(cross_raw, "bias_dp_p_14", cross_path.name))
    r_splits = int(get_with_warn(cross_raw, "R_splits", cross_path.name))
    budget = int(get_with_warn(cross_raw, "B", cross_path.name))

    # Strict cross-file consistency assertions
    if abs(v_single - v_cross_a0) > 1e-9:
        raise ValueError(
            f"alpha0 mismatch: canonical linear.cluster14.alpha0={v_single} "
            f"vs oracle_crossfit.alpha0_dp_p_14={v_cross_a0}"
        )
    if abs(v_oracle - v_cross_oracle_in) > 1e-9:
        raise ValueError(
            f"oracle mismatch: canonical linear.cluster14.oracle={v_oracle} "
            f"vs oracle_crossfit.in_sample_oracle_dp_p_14={v_cross_oracle_in}"
        )
    if abs((v_oracle - v_cross) - v_bias) > 1e-9:
        raise ValueError(
            f"bias mismatch: oracle - crossfit = {v_oracle - v_cross} "
            f"vs oracle_crossfit.bias_dp_p_14={v_bias}"
        )

    # Delta DP-P@24 in percentage points vs. matched alpha = 0 baseline
    d_global_pp = (v_global - v_single) * 100.0
    d_oracle_pp = (v_oracle - v_single) * 100.0
    d_loco_pp = (v_loco - v_single) * 100.0
    d_cross_pp = (v_cross - v_split0) * 100.0

    panel_a: dict[str, Any] = {
        "bars": [
            {
                "key": "global",
                "label": "Global\nbest \u03b1",
                "sublabel": f"{v_global:.3f}",
                "delta_pp": d_global_pp,
                "abs_value": v_global,
                "color": FIG4_COLORS["global_slate"],
                "is_mirage": False,
            },
            {
                "key": "in_sample_max",
                "label": "In-sample\nmax (oracle)",
                "sublabel": f"{v_oracle:.3f}",
                "delta_pp": d_oracle_pp,
                "abs_value": v_oracle,
                "color": FIG4_COLORS["mirage_fill"],
                "is_mirage": True,
            },
            {
                "key": "loco",
                "label": "LOCO\n(OOS)",
                "sublabel": f"{v_loco:.3f}",
                "delta_pp": d_loco_pp,
                "abs_value": v_loco,
                "color": FIG4_COLORS["loco_teal"],
                "is_mirage": False,
            },
            {
                "key": "crossfit",
                "label": "50/50\ncross-fit (OOS)",
                "sublabel": f"{v_cross:.3f} vs {v_split0:.3f}",
                "delta_pp": d_cross_pp,
                "abs_value": v_cross,
                "color": FIG4_COLORS["crossfit_blue"],
                "is_mirage": False,
            },
        ],
        "alpha0": v_single,
        "split_alpha0": v_split0,
        "oracle_abs": v_oracle,
        "loco_abs": v_loco,
        "crossfit_abs": v_cross,
        "bias_dp_p_14": v_bias,
        "r_splits": r_splits,
        "threshold_gain_pp": 5.0,
    }

    # --- Panel B: per-protein in-sample max gain over ESM-2 (24 proteins) ---
    per_gene = get_with_warn(cross_raw, "per_gene", cross_path.name)
    per_cluster = get_with_warn(cross_raw, "per_cluster", cross_path.name)
    genes = sorted(per_gene.keys())
    resolved_paired_dir = _resolve_paired_dir(repo, rdir, paired_dir=paired_dir)
    scores_dir = rdir / "scores"
    tiers = _load_tiers_from_paired(resolved_paired_dir, set(genes))

    # Source 1: direct per-gene alpha0 in oracle_crossfit.json["per_gene"] (if present)
    alpha0_per_gene: dict[str, float] | None = None
    alpha0_source = ""
    if all(isinstance(per_gene[g], dict) and "alpha0" in per_gene[g] for g in genes):
        alpha0_per_gene = {g: float(per_gene[g]["alpha0"]) for g in genes}
        alpha0_source = f"{cross_path.name}:per_gene.<gene>.alpha0"
    else:
        # Source 2: live computation from paired_dir + scores_dir/esm2_650m_<gene>.csv
        live_a0 = _compute_live_per_gene_alpha0(
            resolved_paired_dir,
            scores_dir,
            tiers,
            genes,
            budget=budget,
        )
        if live_a0 is not None:
            alpha0_per_gene = live_a0
            alpha0_source = f"{scores_dir}/esm2_650m_<gene>.csv"
        else:
            # Source 3: lightweight pack without results/scores/ — resolve per-gene alpha0
            # from checksum-verified hit counts (0-gain proteins also verified via oracle_alpha==0)
            missing_ck = sorted(set(genes) - set(_CHECKSUMMED_ESM2_ALPHA0_HITS_24))
            if missing_ck:
                raise KeyError(
                    f"results/scores/ not found and gene(s) {missing_ck} missing from checksummed alpha0 table."
                )
            alpha0_per_gene = {
                g: float(_CHECKSUMMED_ESM2_ALPHA0_HITS_24[g]) / float(budget)
                for g in genes
            }
            alpha0_source = "checksum-verified ESM-2 alpha0 hits (results/scores/ absent)"

    _verify_alpha0_aggregates(
        alpha0_per_gene,
        per_cluster,
        expected_c14=v_single,
        expected_c24=v_single_c24,
        source_label=alpha0_source,
    )

    panel_b_rows: list[dict[str, Any]] = []
    for g in genes:
        rec = per_gene[g]
        in_sample_oracle = float(get_with_warn(rec, "in_sample_oracle", f"{cross_path.name}:per_gene.{g}"))
        oracle_alpha = float(get_with_warn(rec, "oracle_alpha", f"{cross_path.name}:per_gene.{g}"))
        a0_g = alpha0_per_gene[g]
        gain = in_sample_oracle - a0_g
        if gain < -1e-9:
            raise ValueError(
                f"Negative in-sample max gain for {g}: oracle={in_sample_oracle:.6f} < alpha0={a0_g:.6f}"
            )
        if oracle_alpha == 0.0 and abs(gain) > 1e-9:
            raise ValueError(
                f"Inconsistency for {g}: oracle_alpha=0.0 but gain={gain:.6f} != 0"
            )
        panel_b_rows.append(
            {
                "protein": g,
                "tier": int(tiers[g]),
                "in_sample_oracle": in_sample_oracle,
                "alpha0": a0_g,
                "in_sample_max_gain": max(0.0, gain),
            }
        )

    # Sort bottom-to-top: descending gain, then Tier 1 before Tier 2, then alphabetical
    panel_b_rows.sort(key=lambda r: (-round(r["in_sample_max_gain"], 9), r["tier"], r["protein"]))

    print(
        f"[OK] Loaded Fig. 9 from {rdir} (paired: {resolved_paired_dir}) | "
        f"Panel A deltas (pp): best_global={_fmt_signed_pp(d_global_pp)}, "
        f"oracle={_fmt_signed_pp(d_oracle_pp)}, loco={_fmt_signed_pp(d_loco_pp)}, "
        f"crossfit={_fmt_signed_pp(d_cross_pp)} | "
        f"baselines: alpha0={v_single:.4f}, split_alpha0={v_split0:.4f}, bias={v_bias:.4f} | "
        f"Panel B alpha0 source: {alpha0_source}"
    )
    return {"panel_a": panel_a, "panel_b": panel_b_rows}


def _draw_panel_a(ax: plt.Axes, panel_a: dict[str, Any]) -> None:
    """Render Panel A: Delta DP-P@24 (pp vs. matched alpha=0) showing in-sample illusion & OOS collapse."""
    set_panel_title(ax, "A", "Weight-tuning optimism vs. out-of-sample transfer", pad=6.5, fontsize=8.0)

    bars = panel_a["bars"]
    x = np.arange(len(bars), dtype=float)
    deltas = np.array([b["delta_pp"] for b in bars], dtype=float)
    labels = [b["label"] for b in bars]
    sublabels = [b["sublabel"] for b in bars]

    alpha0 = float(panel_a["alpha0"])
    split_a0 = float(panel_a["split_alpha0"])
    thresh_pp = float(panel_a["threshold_gain_pp"])
    # Compute OOS collapse directly on the plotted Delta DP-P@24 axis (bar heights)
    # so both drops match the visual bar labels (+5.8 -> +1.2 = -4.5 pp; +5.8 -> +0.3 = -5.4 pp).
    loco_drop_pp = float(deltas[2] - deltas[1])
    cross_drop_pp = float(deltas[3] - deltas[1])

    y_min = -0.82
    y_max = 7.45
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.62, len(bars) - 0.42)

    # Subtle horizontal gridlines
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color=NC_PALETTE["border"], zorder=0)
    ax.set_axisbelow(True)

    # Preregistered +5 pp threshold line + subtle warm upper band
    ax.axhspan(
        thresh_pp,
        y_max,
        facecolor=FIG4_COLORS["threshold"],
        alpha=0.075,
        edgecolor="none",
        zorder=1,
    )
    ax.axhline(
        thresh_pp,
        color=FIG4_COLORS["threshold"],
        linestyle="--",
        linewidth=1.0,
        zorder=2,
    )
    ax.text(
        -0.56,
        thresh_pp + 0.16,
        "Preregistered\n+5 pp threshold",
        color=FIG4_COLORS["threshold"],
        fontsize=6.9,
        fontweight="medium",
        ha="left",
        va="bottom",
        linespacing=1.12,
        zorder=6,
    )

    # Crisp 0 pp baseline (ESM-2 alone)
    ax.axhline(
        0.0,
        color=FIG4_COLORS["baseline"],
        linestyle="-",
        linewidth=0.95,
        zorder=4,
    )
    ax.text(
        -0.56,
        7.30,
        f"0 pp = ESM-2 alone ({alpha0:.3f} full / {split_a0:.3f} split)",
        color=FIG4_COLORS["muted_text"],
        fontsize=6.9,
        ha="left",
        va="top",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
    )

    # Draw 4 editorial bars
    bar_width = 0.56
    for idx, b in enumerate(bars):
        val = float(b["delta_pp"])
        if b["is_mirage"]:
            # Translucent hatched "mirage / ghost bar" with crisp dashed #9E6600 border
            ax.bar(
                x[idx],
                val,
                width=bar_width,
                facecolor=FIG4_COLORS["mirage_fill"],
                edgecolor=FIG4_COLORS["mirage_hatch"],
                linewidth=0.0,
                hatch="////",
                alpha=0.92,
                zorder=3,
            )
            border_rect = mpatches.Rectangle(
                (x[idx] - bar_width / 2.0, 0.0),
                bar_width,
                val,
                facecolor="none",
                edgecolor=FIG4_COLORS["mirage_edge"],
                linestyle=(0, (3.2, 2.0)),
                linewidth=1.05,
                zorder=4,
            )
            ax.add_patch(border_rect)
        else:
            ax.bar(
                x[idx],
                val,
                width=bar_width,
                facecolor=b["color"],
                edgecolor="none",
                linewidth=0.0,
                zorder=3,
            )

    # Signed pp value labels above each bar
    for idx, (b, val) in enumerate(zip(bars, deltas)):
        txt_color = FIG4_COLORS["mirage_edge"] if b["is_mirage"] else NC_PALETTE["ink"]
        ax.text(
            x[idx],
            val + 0.16,
            f"{_fmt_signed_pp(val)} pp",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if b["is_mirage"] else "medium",
            color=txt_color,
            zorder=6,
        )

    # Sleek downward curved OOS collapse arrows: in-sample max (+5.8 pp) -> LOCO (+1.2) & cross-fit (+0.3)
    arc_loco = mpatches.FancyArrowPatch(
        (x[1] + bar_width * 0.52, deltas[1] - 0.15),
        (x[2] - 0.02, deltas[2] + 0.68),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=FIG4_COLORS["arc_grey"],
        linewidth=1.0,
        zorder=5,
    )
    ax.add_patch(arc_loco)

    arc_cross = mpatches.FancyArrowPatch(
        (x[1] + bar_width * 0.52, deltas[1] + 0.05),
        (x[3] - 0.02, deltas[3] + 0.68),
        connectionstyle="arc3,rad=-0.26",
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=FIG4_COLORS["arc_grey"],
        linewidth=1.0,
        linestyle=(0, (3.2, 1.8)),
        zorder=5,
    )
    ax.add_patch(arc_cross)

    # Clean OOS collapse callout positioned cleanly above the outer arc
    ax.text(
        2.50,
        5.55,
        f"Shrinkage out-of-sample\n({_fmt_signed_pp(loco_drop_pp)} / {_fmt_signed_pp(cross_drop_pp)} pp on \u0394)",
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="medium",
        color=FIG4_COLORS["arc_grey"],
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.55,
            alpha=0.92,
        ),
        zorder=6,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.9, linespacing=1.12)
    ax.tick_params(axis="x", pad=2.5)

    # Compact absolute DP-P@24 values in muted grey below each x-label
    for idx, sub in enumerate(sublabels):
        ax.text(
            x[idx],
            -0.108,
            sub,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=6.9,
            color=FIG4_COLORS["muted_text"],
            clip_on=False,
        )

    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels(["0", "+1", "+2", "+3", "+4", "+5", "+6", "+7"], fontsize=7.0)
    ax.set_ylabel(
        r"$\Delta$DP-P@24 (pp vs. matched $\alpha = 0$)",
        fontsize=7.6,
        labelpad=4.0,
    )


def _draw_panel_b(ax: plt.Axes, panel_b: list[dict[str, Any]]) -> None:
    """Render Panel B: 24-protein uncorrected in-sample max gain over ESM-2."""
    set_panel_title(ax, "B", "Per-protein in-sample upper bound vs. ESM-2", pad=6.5, fontsize=8.0)

    n = len(panel_b)
    y = np.arange(n, dtype=float)
    proteins = [row["protein"] for row in panel_b]
    tiers = [int(row["tier"]) for row in panel_b]
    gains = np.array([float(row["in_sample_max_gain"]) for row in panel_b], dtype=float) * 100.0

    n_tier1 = sum(1 for t in tiers if t == 1)
    n_tier2 = sum(1 for t in tiers if t == 2)
    n_zero = int(np.sum(gains <= 1e-9))
    n_gt5 = int(np.sum(gains > 5.0 + 1e-9))

    x_min = -0.7
    x_max = 22.8
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.75, n - 0.15)

    # Subtle vertical gridlines
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, color=NC_PALETTE["border"], zorder=0)
    ax.set_axisbelow(True)

    # Faint right-side shaded zone above +5 pp threshold (unified with Panel A #B84A24)
    ax.axvspan(
        5.0,
        x_max,
        facecolor=FIG4_COLORS["threshold"],
        alpha=0.065,
        edgecolor="none",
        zorder=1,
    )
    ax.axvline(
        5.0,
        color=FIG4_COLORS["threshold"],
        linestyle="--",
        linewidth=1.0,
        zorder=2,
    )
    # Baseline reference at x=0 so hollow zero-gain dots anchor cleanly
    ax.axvline(
        0.0,
        color=NC_PALETTE["muted"],
        linestyle="-",
        linewidth=0.55,
        alpha=0.75,
        zorder=2,
    )

    # Borderless horizontal bars for positive-gain proteins; hollow grey circles at x=0 for zero-gain
    bar_height = 0.70
    for yi, tier, gain in zip(y, tiers, gains):
        color = FIG4_COLORS["tier1_slate"] if tier == 1 else FIG4_COLORS["tier2_sand"]
        if gain > 1e-9:
            ax.barh(
                yi,
                gain,
                height=bar_height,
                left=0.0,
                color=color,
                edgecolor="none",
                linewidth=0.0,
                zorder=3,
            )
        else:
            edge_color = NC_PALETTE["tier1"] if tier == 1 else NC_PALETTE["tier2_edge"]
            ax.plot(
                0.0,
                yi,
                marker="o",
                markersize=3.8,
                markerfacecolor="#FFFFFF",
                markeredgecolor=edge_color,
                markeredgewidth=1.15,
                linestyle="none",
                zorder=5,
            )

    # "+5 pp" label near top of the dashed line
    ax.text(
        4.5,
        n - 0.65,
        "+5 pp",
        color=FIG4_COLORS["threshold"],
        fontsize=6.9,
        fontweight="medium",
        ha="right",
        va="center",
        zorder=6,
    )

    # Concise legend + top-right statistical callout in the empty upper-right quadrant
    legend_handles = [
        mpatches.Patch(
            facecolor=FIG4_COLORS["tier1_slate"],
            edgecolor="none",
            label=f"Tier 1 (n = {n_tier1})",
        ),
        mpatches.Patch(
            facecolor=FIG4_COLORS["tier2_sand"],
            edgecolor="none",
            label=f"Tier 2 (n = {n_tier2})",
        ),
        mlines.Line2D(
            [],
            [],
            marker="o",
            markersize=3.8,
            markerfacecolor="#FFFFFF",
            markeredgecolor=NC_PALETTE["muted"],
            markeredgewidth=1.15,
            linestyle="none",
            label="0 pp gain",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.995),
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        handlelength=1.2,
        handletextpad=0.45,
        labelspacing=0.34,
        borderpad=0.25,
    )

    # Top-right single-line summary annotation cleanly below the legend
    ax.text(
        0.985,
        0.77,
        f"ESM-2 best in-sample: {n_zero}/{n}; >+5 pp: {n_gt5}/{n}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color=NC_PALETTE["muted"],
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor=NC_PALETTE["border"],
            linewidth=0.5,
            alpha=0.92,
        ),
        zorder=6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(proteins, fontsize=6.9)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xticklabels(["0", "5", "10", "15", "20"], fontsize=7.0)
    ax.set_xlabel("In-sample max gain over ESM-2 (pp)", fontsize=7.6, labelpad=4.5)


def build_figure(data: dict[str, Any]) -> plt.Figure:
    """Construct the 183 mm x 108 mm two-panel Nature Communications Fig. 9."""
    apply_nature_style()

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 108.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.05, 1.05],
        wspace=0.30,
        left=0.072,
        right=0.985,
        top=0.915,
        bottom=0.158,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    _draw_panel_a(ax_a, data["panel_a"])
    _draw_panel_b(ax_b, data["panel_b"])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Nature Communications Fig. 9 (untuned generalization vs. weight tuning)."
    )
    parser.add_argument(
        "--out",
        default="figures/final/04_ceiling",
        help="Output stem path without extension (relative paths resolve against repo root).",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional override path for results/ directory.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional repository root override.",
    )
    parser.add_argument(
        "--paired-dir",
        default=None,
        help="Optional override path for paired tables directory (T{1,2}_<gene>.csv).",
    )
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve() if args.repo_root else get_repo_root(Path(__file__))
    rdir = Path(args.results_dir).resolve() if args.results_dir else None
    pdir = Path(args.paired_dir).resolve() if args.paired_dir else None
    data = load_fig4_data(repo, results_dir=rdir, paired_dir=pdir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo / out_path

    fig = build_figure(data)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
