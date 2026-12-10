"""Fig. 2 (Nature Communications): Benchmark composition & abundance-activity coupling by tier.

Layout (183 mm x 122 mm, double-column):
  - Left margins: two-level hierarchical brackets
      * Outer brackets: Tier 1 (7 independent enzyme clusters) vs Tier 2 (MAPK pathway, 7 family clusters)
      * Inner brackets: multi-member MAPK family clusters (RAS, MEK, RTK, RAF, adaptor/GEF, KSR)
      * Non-catalytic proteins (GRB2, KSR1, KSR2, SOS1, SOS2) italicized with asterisk (*)
  - Panel A (width ratio 0.68): Paired single-substitution sample size per protein (desaturated tones)
  - Panel B (width ratio 1.32): Spearman(abundance, activity) with positive/negative coupling zones,
    piecewise tier median dashed lines, white-capsule annotations, and grayscale-distinguishable encoding.

Data & schema notes:
  - All 24 paired DMS CSVs (`data/processed/paired/T{1,2}_<GENE>.csv`, columns
    `variant, pos, wt, mut, score_abundance, score_activity`) contain 173,023 paired single
    substitutions in total.
  - Intersecting with the five model score tables (`results/scores/{esm2_650m,mpnn,thermompnn,
    saprot_650m,esmif1}_<gene>.csv`) drops 18 variants lacking at least one model score/structure,
    yielding 173,005 scored variants (stored as `n_variants` in `four_paradigm_stats.json`).

Usage:
    python3 plot_fig2_nc.py --out figures/final/02_benchmark
    python3 plot_fig2_nc.py --data-dir data/processed/paired --strict-total 173023
    python3 plot_fig2_nc.py --data-dir data/processed/paired --intersect-scores --strict-total 173005
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_repo_root,
    save_nature_figure,
    set_panel_title,
)

EXPECTED_PAIRED_TOTAL = 173023
EXPECTED_SCORED_TOTAL = 173005
VALID_TOTAL_VARIANTS = (EXPECTED_PAIRED_TOTAL, EXPECTED_SCORED_TOTAL)
FIVE_MODEL_SCORE_PREFIXES = (
    "esm2_650m",
    "mpnn",
    "thermompnn",
    "saprot_650m",
    "esmif1",
)

# =============================================================================
# STRUCTURAL METADATA (24 proteins across 2 Tiers and 14 family clusters)
# -----------------------------------------------------------------------------
# n_variants and spearman_rho are ALWAYS computed live from the 24 paired CSVs
# (and optionally intersected with the 5 model score files via --intersect-scores).
# The script fails loudly if any of the 24 CSVs are missing or if total_variants
# does not match the canonical benchmark totals (173,023 paired / 173,005 scored).
#
# Clusters (14 total):
#   - Tier 1 (7 independent enzyme clusters): CYP2C9, G6PD, NUDT15, PTEN, PRKN, VKORC1, GCK
#   - Tier 2 (7 MAPK family clusters):        RAS, RAF, MEK, KSR, RTK, adaptor/GEF, PTPN11
# Non-catalytic proteins (italic + asterisk): GRB2, KSR1, KSR2, SOS1, SOS2
# =============================================================================
PROTEIN_METADATA: list[dict[str, Any]] = [
    # --- Tier 1: 7 independent enzyme clusters ---
    {"protein": "CYP2C9", "tier": 1, "cluster": "CYP2C9",      "non_catalytic": False},
    {"protein": "G6PD",   "tier": 1, "cluster": "G6PD",        "non_catalytic": False},
    {"protein": "NUDT15", "tier": 1, "cluster": "NUDT15",      "non_catalytic": False},
    {"protein": "PTEN",   "tier": 1, "cluster": "PTEN",        "non_catalytic": False},
    {"protein": "PRKN",   "tier": 1, "cluster": "PRKN",        "non_catalytic": False},
    {"protein": "VKORC1", "tier": 1, "cluster": "VKORC1",      "non_catalytic": False},
    {"protein": "GCK",    "tier": 1, "cluster": "GCK",         "non_catalytic": False},
    # --- Tier 2: 7 MAPK family clusters (17 proteins) ---
    # RAS (2)
    {"protein": "MRAS",   "tier": 2, "cluster": "RAS",         "non_catalytic": False},
    {"protein": "KRAS",   "tier": 2, "cluster": "RAS",         "non_catalytic": False},
    # PTPN11 (1)
    {"protein": "PTPN11", "tier": 2, "cluster": "PTPN11",      "non_catalytic": False},
    # MEK (2)
    {"protein": "MAP2K2", "tier": 2, "cluster": "MEK",         "non_catalytic": False},
    {"protein": "MAP2K1", "tier": 2, "cluster": "MEK",         "non_catalytic": False},
    # RTK (4)
    {"protein": "ERBB2",  "tier": 2, "cluster": "RTK",         "non_catalytic": False},
    {"protein": "EGFR",   "tier": 2, "cluster": "RTK",         "non_catalytic": False},
    {"protein": "MET",    "tier": 2, "cluster": "RTK",         "non_catalytic": False},
    {"protein": "RET",    "tier": 2, "cluster": "RTK",         "non_catalytic": False},
    # RAF (3)
    {"protein": "RAF1",   "tier": 2, "cluster": "RAF",         "non_catalytic": False},
    {"protein": "ARAF",   "tier": 2, "cluster": "RAF",         "non_catalytic": False},
    {"protein": "BRAF",   "tier": 2, "cluster": "RAF",         "non_catalytic": False},
    # adaptor/GEF (3)
    {"protein": "GRB2",   "tier": 2, "cluster": "adaptor/GEF", "non_catalytic": True},
    {"protein": "SOS1",   "tier": 2, "cluster": "adaptor/GEF", "non_catalytic": True},
    {"protein": "SOS2",   "tier": 2, "cluster": "adaptor/GEF", "non_catalytic": True},
    # KSR (2)
    {"protein": "KSR2",   "tier": 2, "cluster": "KSR",         "non_catalytic": True},
    {"protein": "KSR1",   "tier": 2, "cluster": "KSR",         "non_catalytic": True},
]

# Display labels for multi-member MAPK family brackets (wrapped cleanly where needed)
CLUSTER_DISPLAY_LABELS: dict[str, str] = {
    "RAS": "RAS",
    "MEK": "MEK",
    "RTK": "RTK",
    "RAF": "RAF",
    "adaptor/GEF": "adaptor/\nGEF",
    "KSR": "KSR",
}

# Candidate column names for paired DMS CSV ingestion (exact local schema listed first)
_ABUND_COL_CANDIDATES = (
    "score_abundance", "abundance", "abundance_score", "dms_score_abundance",
    "abund", "abund_score", "vamp_score",
)
_ACT_COL_CANDIDATES = (
    "score_activity", "activity", "activity_score", "dms_score_activity",
    "act", "act_score", "func_score",
)
_VARIANT_COL_CANDIDATES = ("variant", "mutant", "mutation", "var", "id")
_SCORE_COL_CANDIDATES = ("score", "ll_ratio", "delta_logp", "ddg", "pred", "prediction")
_NON_SCORE_META_COLS = {"variant", "mutant", "mutation", "var", "id", "pos", "position", "wt", "mut", "gene", "protein"}


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation (uses scipy if available, else exact average-rank fallback)."""
    try:
        from scipy.stats import spearmanr  # type: ignore

        res = spearmanr(x, y)
        return float(res.statistic)
    except Exception:
        def _rankdata(arr: np.ndarray) -> np.ndarray:
            order = np.argsort(arr, kind="mergesort")
            ranks = np.empty(len(arr), dtype=float)
            s = arr[order]
            i = 0
            n = len(s)
            while i < n:
                j = i + 1
                while j < n and s[j] == s[i]:
                    j += 1
                avg_rank = 0.5 * (i + j - 1) + 1.0
                ranks[order[i:j]] = avg_rank
                i = j
            return ranks

        rx = _rankdata(x)
        ry = _rankdata(y)
        rx -= rx.mean()
        ry -= ry.mean()
        denom = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
        return float(np.dot(rx, ry) / denom) if denom > 0 else float("nan")


def _detect_pair_columns(fieldnames: list[str]) -> tuple[str, str, str | None]:
    """Identify abundance, activity, and optional variant columns in a paired DMS CSV."""
    lower_map = {c.strip().lower(): c for c in fieldnames}
    abund_col = next((lower_map[c] for c in _ABUND_COL_CANDIDATES if c in lower_map), None)
    act_col = next((lower_map[c] for c in _ACT_COL_CANDIDATES if c in lower_map), None)
    var_col = next((lower_map[c] for c in _VARIANT_COL_CANDIDATES if c in lower_map), None)
    if abund_col is None:
        abund_col = next((c for c in fieldnames if "abund" in c.lower()), None)
    if act_col is None:
        act_col = next((c for c in fieldnames if "act" in c.lower() or "func" in c.lower()), None)
    if abund_col is None or act_col is None:
        raise KeyError(f"Could not detect abundance/activity columns in {fieldnames}")
    return abund_col, act_col, var_col


def _load_five_model_scored_variants(
    scores_dir: Path,
    protein: str,
    tier: int,
    score_lookup: dict[str, Path],
) -> set[str]:
    """Return variant IDs with finite scores across all 5 model score files for one protein."""
    prot_u = protein.upper()
    intersection: set[str] | None = None
    missing_models: list[str] = []

    for prefix in FIVE_MODEL_SCORE_PREFIXES:
        pref_u = prefix.upper()
        candidates = (
            f"{pref_u}_{prot_u}",
            f"{pref_u}_T{tier}_{prot_u}",
        )
        score_path = next((score_lookup[k] for k in candidates if k in score_lookup), None)
        if score_path is None:
            missing_models.append(f"{prefix}_{protein}.csv")
            continue

        valid_vars: set[str] = set()
        with score_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise RuntimeError(f"Empty score file: {score_path}")
            fnames = list(reader.fieldnames)
            lower_map = {c.strip().lower(): c for c in fnames}
            var_col = next((lower_map[c] for c in _VARIANT_COL_CANDIDATES if c in lower_map), None)
            if var_col is None:
                raise KeyError(f"No variant column found in {score_path}: {fnames}")
            score_col = next((lower_map[c] for c in _SCORE_COL_CANDIDATES if c in lower_map), None)
            if score_col is None:
                score_col = next(
                    (c for c in fnames if c.strip().lower() not in _NON_SCORE_META_COLS),
                    None,
                )
            if score_col is None:
                raise KeyError(f"No numeric score column found in {score_path}: {fnames}")

            for line in reader:
                vid = (line.get(var_col) or "").strip()
                if not vid:
                    continue
                try:
                    sv = float(line[score_col])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(sv):
                    valid_vars.add(vid)

        intersection = valid_vars if intersection is None else (intersection & valid_vars)

    if missing_models:
        raise RuntimeError(
            f"Missing {len(missing_models)}/5 model score file(s) for {protein} in {scores_dir}: "
            f"{', '.join(missing_models)}"
        )
    return intersection or set()


def _discover_scored_total_from_stats(repo: Path, paired_dir: Path) -> int:
    """Read canonical 5-model scored total from four_paradigm_stats.json if available."""
    candidates = (
        repo / "results/four_paradigm_stats.json",
        paired_dir.parent / "four_paradigm_stats.json",
    )
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                n_var = int(data["n_variants"])
                if n_var > 0:
                    return n_var
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return EXPECTED_SCORED_TOTAL


def auto_load_paired_csvs(
    rows: list[dict[str, Any]],
    paired_dir: Path,
    *,
    intersect_scores: bool = False,
    scores_dir: Path | None = None,
    strict_total: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Populate n_variants and spearman_rho from data/processed/paired/*.csv.

    Never falls back to hardcoded demo counts. Asserts that all 24 proteins are
    loaded and that the total variant count matches the canonical benchmark total
    (173,023 for paired CSVs; 173,005 when --intersect-scores is enabled).
    """
    updated = [dict(r) for r in rows]
    if not paired_dir.is_dir():
        raise RuntimeError(
            f"Expected 24 paired CSVs in {paired_dir}, found directory missing. "
            "Refusing to fall back to hardcoded numbers."
        )

    csv_files = list(paired_dir.glob("*.csv"))
    lookup: dict[str, Path] = {}
    for p in csv_files:
        stem = p.stem.upper()
        lookup[stem] = p
        if "_" in stem:
            lookup[stem.split("_", 1)[1]] = p

    # If user passed --strict-total 173005 without --intersect-scores and scores_dir exists,
    # automatically enable 5-model intersection so the request is honored cleanly.
    effective_intersect = intersect_scores
    if (
        not effective_intersect
        and strict_total == EXPECTED_SCORED_TOTAL
        and scores_dir is not None
        and scores_dir.is_dir()
        and any(scores_dir.glob("*.csv"))
    ):
        print(
            f"[INFO] --strict-total {EXPECTED_SCORED_TOTAL:,} requested and {scores_dir} is present; "
            "enabling 5-model score intersection."
        )
        effective_intersect = True

    score_lookup: dict[str, Path] = {}
    if effective_intersect:
        if scores_dir is None or not scores_dir.is_dir():
            raise RuntimeError(
                f"--intersect-scores requested, but scores directory was not found: {scores_dir}"
            )
        for sp in scores_dir.glob("*.csv"):
            score_lookup[sp.stem.upper()] = sp

    loaded_count = 0
    missing_proteins: list[str] = []
    for rec in updated:
        prot = rec["protein"].upper()
        candidates = (f"T{rec['tier']}_{prot}", prot)
        csv_path = next((lookup[k] for k in candidates if k in lookup), None)
        if csv_path is None:
            missing_proteins.append(rec["protein"])
            continue

        allowed_variants: set[str] | None = None
        if effective_intersect and scores_dir is not None:
            allowed_variants = _load_five_model_scored_variants(
                scores_dir, rec["protein"], int(rec["tier"]), score_lookup
            )

        xs: list[float] = []
        ys: list[float] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                missing_proteins.append(rec["protein"])
                continue
            abund_col, act_col, var_col = _detect_pair_columns(list(reader.fieldnames))
            if allowed_variants is not None and var_col is None:
                raise KeyError(
                    f"Cannot intersect scores for {csv_path.name}: no variant ID column in {reader.fieldnames}"
                )
            for line in reader:
                if allowed_variants is not None and var_col is not None:
                    if (line.get(var_col) or "").strip() not in allowed_variants:
                        continue
                try:
                    xv = float(line[abund_col])
                    yv = float(line[act_col])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(xv) and math.isfinite(yv):
                    xs.append(xv)
                    ys.append(yv)

        if len(xs) < 3:
            missing_proteins.append(rec["protein"])
            continue

        rec["n_variants"] = len(xs)
        rec["spearman_rho"] = _spearman_rho(np.asarray(xs), np.asarray(ys))
        loaded_count += 1

    if loaded_count != 24:
        raise RuntimeError(
            f"Expected 24 paired CSVs in {paired_dir}, loaded {loaded_count} "
            f"(missing: {', '.join(missing_proteins)}). Refusing to fall back to hardcoded numbers."
        )

    total_variants = sum(int(r["n_variants"]) for r in updated)
    mode_label = "5-model scored intersection" if effective_intersect else "paired CSVs"
    print(
        f"[INFO] Loaded {loaded_count}/24 proteins from {paired_dir} ({mode_label}) | "
        f"Total: {total_variants:,} variants"
    )

    if total_variants not in VALID_TOTAL_VARIANTS:
        raise RuntimeError(
            f"Unexpected total variant count: loaded {total_variants:,} variants; "
            f"expected one of {VALID_TOTAL_VARIANTS} "
            f"({EXPECTED_PAIRED_TOTAL:,} paired or {EXPECTED_SCORED_TOTAL:,} 5-model scored)."
        )

    expected_for_mode = EXPECTED_SCORED_TOTAL if effective_intersect else EXPECTED_PAIRED_TOTAL
    if strict_total is None:
        if total_variants != expected_for_mode:
            raise RuntimeError(
                f"Total variant count mismatch for {mode_label}: loaded {total_variants:,}, "
                f"expected {expected_for_mode:,}."
            )
    else:
        if total_variants != strict_total:
            if (
                not effective_intersect
                and strict_total == EXPECTED_SCORED_TOTAL
                and total_variants == EXPECTED_PAIRED_TOTAL
            ):
                print(
                    f"[INFO] Loaded paired-table total {total_variants:,} "
                    f"(5-model scored intersection = {EXPECTED_SCORED_TOTAL:,}; "
                    "pass --intersect-scores with results/scores/ to filter per protein)."
                )
            else:
                raise RuntimeError(
                    f"Strict total variant count check failed: loaded {total_variants:,} variants, "
                    f"expected {strict_total:,}."
                )

    load_meta = {
        "loaded_count": loaded_count,
        "total_variants": total_variants,
        "intersected_scores": effective_intersect,
    }
    return updated, load_meta


def _validate_and_order(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Validate 24-protein / 14-cluster structure and compute grouped y-coordinates."""
    if len(rows) != 24:
        raise ValueError(f"Expected 24 proteins, got {len(rows)}")
    clusters = {r["cluster"] for r in rows}
    if len(clusters) != 14:
        raise ValueError(f"Expected 14 family clusters, got {len(clusters)}: {sorted(clusters)}")

    t1 = sorted([r for r in rows if r["tier"] == 1], key=lambda r: r["spearman_rho"], reverse=True)
    t2_raw = [r for r in rows if r["tier"] == 2]

    # Group Tier 2 by MAPK family cluster and order clusters by median Spearman rho descending
    t2_groups: dict[str, list[dict[str, Any]]] = {}
    for r in t2_raw:
        t2_groups.setdefault(r["cluster"], []).append(r)
    for cname in t2_groups:
        t2_groups[cname].sort(key=lambda r: r["spearman_rho"], reverse=True)

    ordered_cluster_names = sorted(
        t2_groups.keys(),
        key=lambda c: (float(np.median([x["spearman_rho"] for x in t2_groups[c]])),
                       max(x["spearman_rho"] for x in t2_groups[c])),
        reverse=True,
    )

    ordered_rows: list[dict[str, Any]] = []
    y_positions: list[float] = []
    cluster_spans: list[tuple[str, float, float, int]] = []

    y = 0.0
    t1_start = y
    for i, rec in enumerate(t1):
        ordered_rows.append(rec)
        y_positions.append(y)
        if i < len(t1) - 1:
            y += 1.0
    t1_end = y

    tier_sep_y = t1_end + 0.68
    y = t1_end + 1.36
    t2_start = y

    for ci, cname in enumerate(ordered_cluster_names):
        members = t2_groups[cname]
        c_start = y
        for mi, rec in enumerate(members):
            ordered_rows.append(rec)
            y_positions.append(y)
            if mi < len(members) - 1:
                y += 1.0
        c_end = y
        cluster_spans.append((cname, c_start, c_end, len(members)))
        if ci < len(ordered_cluster_names) - 1:
            y += 1.38
    t2_end = y

    meta = {
        "t1_span": (t1_start, t1_end),
        "t2_span": (t2_start, t2_end),
        "tier_sep_y": tier_sep_y,
        "t2_cluster_spans": cluster_spans,
    }
    return ordered_rows, y_positions, meta


def _fmt_signed_rho(val: float) -> str:
    """Format signed correlation with proper Unicode minus sign."""
    if val >= 0:
        return f"+{val:.2f}"
    return f"\u2212{abs(val):.2f}"


def _draw_bracket(
    fig: plt.Figure,
    ax: plt.Axes,
    x_spine: float,
    x_tip: float,
    y0: float,
    y1: float,
    color: str,
    lw: float = 0.8,
) -> None:
    """Draw a crisp square bracket using figure-x and data-y coordinates."""
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    xs = [x_tip, x_spine, x_spine, x_tip]
    ys = [y0, y0, y1, y1]
    ax.plot(xs, ys, transform=trans, color=color, lw=lw, clip_on=False, solid_capstyle="butt")


def build_figure(
    rows: list[dict[str, Any]],
    *,
    intersected_scores: bool = False,
    scored_total: int = EXPECTED_SCORED_TOTAL,
) -> plt.Figure:
    """Build the 183 mm x 122 mm Nature Communications Fig. 2."""
    apply_nature_style()
    plt.rcParams["hatch.linewidth"] = 0.65
    ordered, y_pos, meta = _validate_and_order(rows)
    y_arr = np.asarray(y_pos, dtype=float)

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 122.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[0.68, 1.32],
        left=0.228,
        right=0.985,
        top=0.920,
        bottom=0.105,
        wspace=0.068,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)

    # Colors: soft tints in Panel A; decoupled NC_PALETTE Tier colors in Panel B; distinct BT.709 luminance + hatch
    t1_fill_a, t1_edge_a = "#7A93AA", NC_PALETTE["tier1"]
    t2_fill_a, t2_edge_a = "#D6C8B6", NC_PALETTE["tier2_edge"]
    t1_fill_b, t1_edge_b = NC_PALETTE["tier1"], "#1F3347"
    t2_fill_b, t2_edge_b = NC_PALETTE["tier2"], NC_PALETTE["tier2_edge"]
    noncat_hatch = "///"

    bar_h = 0.72
    y_top_lim = -2.15
    y_bot_lim = y_arr[-1] + 0.85

    # --- Panel A: Benchmark size (paired single substitutions) ---
    ax_a.set_axisbelow(True)
    ax_a.xaxis.grid(True, color="#E4E7EC", lw=0.5, ls="-", zorder=0)
    for rec, y in zip(ordered, y_arr):
        is_t1 = rec["tier"] == 1
        fc = t1_fill_a if is_t1 else t2_fill_a
        ec = t1_edge_a if is_t1 else t2_edge_a
        hatch = noncat_hatch if rec["non_catalytic"] else None
        ax_a.barh(
            y,
            rec["n_variants"],
            height=bar_h,
            color=fc,
            edgecolor=ec,
            linewidth=0.65 if rec["non_catalytic"] else 0.55,
            hatch=hatch,
            zorder=2,
        )

    max_n = max(r["n_variants"] for r in ordered)
    x_a_max = max(14000, int(math.ceil(max_n / 2000.0) * 2000))
    ax_a.set_xlim(0, x_a_max * 1.03)
    ax_a.set_xticks([0, 4000, 8000, 12000])
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{int(v / 1000)}k"))
    ax_a.tick_params(axis="x", labelsize=6.9)
    ax_a.set_xlabel("Paired single substitutions", fontsize=7.0, labelpad=3.5)
    set_panel_title(ax_a, "A", "Benchmark size (variants)", pad=5.0)

    # Y-axis protein labels (italic + asterisk for non-catalytic proteins)
    ax_a.set_yticks(y_arr)
    tick_labels = [f"{r['protein']}*" if r["non_catalytic"] else r["protein"] for r in ordered]
    ax_a.set_yticklabels(tick_labels, fontsize=6.9)
    for tick_txt, rec in zip(ax_a.get_yticklabels(), ordered):
        if rec["non_catalytic"]:
            tick_txt.set_fontstyle("italic")
            tick_txt.set_color(NC_PALETTE["muted"])
        else:
            tick_txt.set_color(NC_PALETTE["ink"])

    # Tier divider line across Panel A
    ax_a.axhline(meta["tier_sep_y"], color=NC_PALETTE["muted"], lw=0.75, ls=":", zorder=3)

    # Clear paired vs 5-model-scored total note in Panel A top headroom (wrapped cleanly within panel)
    total_n = sum(int(r["n_variants"]) for r in ordered)
    if intersected_scores:
        total_label = f"Total: {total_n:,} scored\n(5-model intersection)"
    elif total_n == EXPECTED_PAIRED_TOTAL:
        total_label = f"Total: {total_n:,} paired\n({scored_total:,} scored across 5 models)"
    else:
        total_label = f"Total: {total_n:,} variants"

    ax_a.text(
        0.99,
        -1.28,
        total_label,
        transform=blended_transform_factory(ax_a.transAxes, ax_a.transData),
        ha="right",
        va="center",
        fontsize=6.9,
        linespacing=1.15,
        color=NC_PALETTE["muted"],
    )

    # --- Panel B: Abundance-activity coupling (Spearman rho) ---
    x_b_min, x_b_max = -0.76, 0.86
    ax_b.set_xlim(x_b_min, x_b_max)
    ax_b.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_b.tick_params(axis="x", labelsize=6.9)
    ax_b.set_xlabel("Spearman correlation, ρ (abundance vs. activity)", fontsize=7.0, labelpad=3.5)
    set_panel_title(ax_b, "B", "Abundance\u2013activity coupling by tier", pad=5.0)

    # Positive / negative coupling tinted background zones
    ax_b.axvspan(x_b_min, 0.0, facecolor="#F7F3ED", edgecolor="none", zorder=0)
    ax_b.axvspan(0.0, x_b_max, facecolor="#EEF3F7", edgecolor="none", zorder=0)

    # Subtle vertical reference gridlines (excluding 0)
    for gx in (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8):
        ax_b.axvline(gx, color="#D8DEE6", lw=0.45, ls=":", zorder=1)
    ax_b.axvline(0.0, color=NC_PALETTE["ink"], lw=0.85, zorder=3)

    # Zone headers in dedicated top headroom (aligned with Panel A headroom, zero overlap with bars)
    ax_b.text(
        -0.38,
        -1.28,
        "Negative coupling (ρ < 0)",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#6B5742",
        zorder=4,
    )
    ax_b.text(
        0.43,
        -1.28,
        "Positive coupling (ρ > 0)",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#1F3347",
        zorder=4,
    )

    # Bars in Panel B
    for rec, y in zip(ordered, y_arr):
        is_t1 = rec["tier"] == 1
        fc = t1_fill_b if is_t1 else t2_fill_b
        ec = t1_edge_b if is_t1 else t2_edge_b
        hatch = noncat_hatch if rec["non_catalytic"] else None
        ax_b.barh(
            y,
            rec["spearman_rho"],
            height=bar_h,
            color=fc,
            edgecolor=ec,
            linewidth=0.65 if rec["non_catalytic"] else 0.55,
            hatch=hatch,
            zorder=2,
        )

    # Tier divider line across Panel B
    ax_b.axhline(meta["tier_sep_y"], color=NC_PALETTE["muted"], lw=0.75, ls=":", zorder=3)

    # Piecewise tier median dashed lines + white-capsule labels
    t1_rhos = [r["spearman_rho"] for r in ordered if r["tier"] == 1]
    t2_rhos = [r["spearman_rho"] for r in ordered if r["tier"] == 2]
    med_t1 = float(np.median(t1_rhos))
    med_t2 = float(np.median(t2_rhos))

    t1_y0, t1_y1 = meta["t1_span"]
    t2_y0, t2_y1 = meta["t2_span"]

    ax_b.plot(
        [med_t1, med_t1],
        [t1_y0 - 0.44, t1_y1 + 0.44],
        color="#1F3347",
        ls="--",
        lw=1.05,
        zorder=5,
    )
    ax_b.plot(
        [med_t2, med_t2],
        [t2_y0 - 0.44, t2_y1 + 0.44],
        color="#6B5742",
        ls="--",
        lw=1.05,
        zorder=5,
    )

    # Tier 1 white capsule label (fits cleanly within x < 0.84 right of VKORC1/GCK)
    ax_b.annotate(
        f"Median ρ = {_fmt_signed_rho(med_t1)}",
        xy=(med_t1, t1_y1 - 1.0),
        xytext=(med_t1 + 0.045, t1_y1 - 1.0),
        ha="left",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#1F3347",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["tier1"], lw=0.75),
        arrowprops=dict(arrowstyle="-", color="#1F3347", lw=0.7, shrinkA=0, shrinkB=1),
        zorder=6,
    )

    # Tier 2 white capsule label (placed in open negative-side whitespace beside RAS/PTPN11)
    ax_b.annotate(
        f"Median ρ = {_fmt_signed_rho(med_t2)}",
        xy=(med_t2, t2_y0 + 1.45),
        xytext=(med_t2 - 0.045, t2_y0 + 1.45),
        ha="right",
        va="center",
        fontsize=6.9,
        fontweight="semibold",
        color="#6B5742",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NC_PALETTE["tier2_edge"], lw=0.75),
        arrowprops=dict(arrowstyle="-", color="#6B5742", lw=0.7, shrinkA=0, shrinkB=1),
        zorder=6,
    )

    # Hide duplicate y-tick labels on Panel B while keeping outward tick marks aligned
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_a.set_ylim(y_bot_lim, y_top_lim)

    # Compact legend in open bottom-right quadrant of Panel B
    legend_handles = [
        mpatches.Patch(facecolor=t1_fill_b, edgecolor=t1_edge_b, lw=0.6, label="Tier 1 (independent enzymes)"),
        mpatches.Patch(facecolor=t2_fill_b, edgecolor=t2_edge_b, lw=0.6, label="Tier 2 (MAPK catalytic)"),
        mpatches.Patch(
            facecolor=t2_fill_b,
            edgecolor=t2_edge_b,
            lw=0.65,
            hatch=noncat_hatch,
            label="Tier 2 (non-catalytic*)",
        ),
    ]
    leg = ax_b.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.068),
        frameon=True,
        facecolor="white",
        edgecolor=NC_PALETTE["border"],
        framealpha=0.95,
        fontsize=6.9,
        handlelength=1.40,
        handleheight=0.92,
        borderpad=0.40,
        labelspacing=0.32,
    )
    leg.get_frame().set_linewidth(0.6)

    # Non-catalytic footnote strictly inside open positive-side bottom-right space
    ax_b.text(
        0.982,
        0.015,
        "*Italicized: non-catalytic protein",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.9,
        fontstyle="italic",
        color=NC_PALETTE["muted"],
        zorder=6,
    )

    # --- Left Two-Level Hierarchical Brackets (Figure-X x Data-Y) ---
    trans_fig_data = blended_transform_factory(fig.transFigure, ax_a.transData)

    # Inner brackets: multi-member MAPK family clusters (n >= 2)
    x_inner_spine = 0.140
    x_inner_tip = 0.148
    x_inner_txt = 0.134
    for cname, c0, c1, count in meta["t2_cluster_spans"]:
        if count < 2:
            continue
        _draw_bracket(
            fig,
            ax_a,
            x_spine=x_inner_spine,
            x_tip=x_inner_tip,
            y0=c0 - 0.30,
            y1=c1 + 0.30,
            color=NC_PALETTE["muted"],
            lw=0.7,
        )
        disp = CLUSTER_DISPLAY_LABELS.get(cname, cname)
        ax_a.text(
            x_inner_txt,
            0.5 * (c0 + c1),
            disp,
            transform=trans_fig_data,
            ha="right",
            va="center",
            fontsize=6.9,
            color=NC_PALETTE["ink"],
            linespacing=0.95,
            clip_on=False,
        )

    # Outer brackets: Tier 1 (7 independent enzyme clusters) and Tier 2 (MAPK, 7 family clusters)
    x_outer_spine = 0.062
    x_outer_tip = 0.070
    x_outer_txt = 0.032

    _draw_bracket(
        fig,
        ax_a,
        x_spine=x_outer_spine,
        x_tip=x_outer_tip,
        y0=t1_y0 - 0.35,
        y1=t1_y1 + 0.35,
        color=NC_PALETTE["tier1"],
        lw=1.0,
    )
    ax_a.text(
        x_outer_txt,
        0.5 * (t1_y0 + t1_y1),
        "Tier 1\n(7 independent\nenzymes)",
        transform=trans_fig_data,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.9,
        fontweight="semibold",
        color="#1F3347",
        linespacing=1.05,
        clip_on=False,
    )

    _draw_bracket(
        fig,
        ax_a,
        x_spine=x_outer_spine,
        x_tip=x_outer_tip,
        y0=t2_y0 - 0.35,
        y1=t2_y1 + 0.35,
        color=NC_PALETTE["tier2_edge"],
        lw=1.0,
    )
    ax_a.text(
        x_outer_txt,
        0.5 * (t2_y0 + t2_y1),
        "Tier 2: MAPK pathway\n(17 proteins, 7 clusters)",
        transform=trans_fig_data,
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.9,
        fontweight="semibold",
        color="#6B5742",
        linespacing=1.08,
        clip_on=False,
    )

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Nature Communications Fig. 2 (benchmark size & abundance-activity coupling)."
    )
    parser.add_argument(
        "--out",
        default="figures/final/02_benchmark",
        help="Output path stem without extension (relative paths resolve against repo root).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Optional directory containing paired CSVs (defaults to <repo_root>/data/processed/paired).",
    )
    parser.add_argument(
        "--intersect-scores",
        action="store_true",
        default=False,
        help=(
            "Intersect paired CSVs with the 5 model score files in results/scores/ "
            "({esm2_650m,mpnn,thermompnn,saprot_650m,esmif1}_<gene>.csv) to obtain "
            "the 173,005 5-model scored per-protein counts."
        ),
    )
    parser.add_argument(
        "--scores-dir",
        default=None,
        help="Optional directory containing 5-model score CSVs (defaults to <repo_root>/results/scores).",
    )
    parser.add_argument(
        "--strict-total",
        type=int,
        default=None,
        help=(
            "Optional exact total variant count check (defaults to 173023 for paired CSVs, "
            "or 173005 when --intersect-scores is enabled)."
        ),
    )
    args = parser.parse_args()

    repo = get_repo_root(Path(__file__))
    paired_dir = Path(args.data_dir) if args.data_dir else (repo / "data/processed/paired")
    scores_dir = Path(args.scores_dir) if args.scores_dir else (repo / "results/scores")

    rows, load_meta = auto_load_paired_csvs(
        PROTEIN_METADATA,
        paired_dir,
        intersect_scores=args.intersect_scores,
        scores_dir=scores_dir,
        strict_total=args.strict_total,
    )
    scored_total = _discover_scored_total_from_stats(repo, paired_dir)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = repo / out_path

    fig = build_figure(
        rows,
        intersected_scores=bool(load_meta["intersected_scores"]),
        scored_total=scored_total,
    )
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
