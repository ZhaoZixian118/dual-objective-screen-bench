"""Fig. 3 (Nature Communications): Per-protein model-phenotype correlations & inter-model collinearity.

Editorial v3 redesign:
  - 183 mm x 158 mm double-column layout, GridSpec(2, 2, width_ratios=[1.14, 0.96], height_ratios=[0.92, 1.46])
  - Panel A: Phenotype-regrouped 24 x 6 heatmap (Cellular abundance [ESM-2, ProteinMPNN, ThermoMPNN] |
    whitespace gap | Functional activity [ESM-2, ProteinMPNN, ThermoMPNN]) with top phenotype group
    headers, subtle "Structure" bracket over ProteinMPNN + ThermoMPNN, Tier 2 sorted by mean Activity
    Spearman rho (descending), clean cell bodies (no 144-number wall), and bold numeric labels ONLY
    on the bottom Median summary strip.
  - Panel B: Noise-free 3-cell lower-triangular collinearity matrix with soft editorial #1F2933 /
    #52606D borders and #B84A24 highlight on ESM-2 x ThermoMPNN ("used in C2", 0.544), plus
    preregistered exclusion cutoff "excl. >0.85 (none)" integrated into the bottom colorbar.
  - Panel C: Half-violin density + Tukey 1.5 x IQR whiskers + IQR spine + decoupled Tier scatter
    colors (Tier 1 = #334E68 Deep Slate circles; Tier 2 = #B8A389 Warm Sand diamonds), paired
    Abun -> Act median drop annotations (ESM-2: -0.05, ProteinMPNN: -0.20, ThermoMPNN: -0.16),
    and crisp collision-free leader lines for key outliers (G6PD, KSR1, MET).

Usage:
    python3 plot_fig3_nc.py --out figures/final/03_correlation
    python3 plot_fig3_nc.py --repo-root /path/to/repo --out /tmp/test_fig3
    python3 plot_fig3_nc.py --allow-fallback-demo --out /tmp/demo_fig3

Data sources (loaded by default; fails loudly unless --allow-fallback-demo is set):
    - results/score_validation.csv
    - results/model_correlation.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from scipy.stats import gaussian_kde

from nature_style import (
    DOUBLE_COL_IN,
    MM_TO_INCH,
    PARADIGM_COLORS,
    apply_nature_style,
    get_repo_root,
    save_nature_figure,
    set_panel_title,
)

# =============================================================================
# Editorial Palette (decoupled Tier colors + soft charcoal/slate ink)
# =============================================================================
INK_PRIMARY = "#1F2933"
INK_SECONDARY = "#52606D"
RULE_LIGHT = "#D9E2EC"
PANEL_B_HIGHLIGHT = "#B84A24"

# Decoupled Tier colors (eliminating Blue/Gold collision with ESM-2 / ThermoMPNN)
TIER1_COLOR = "#334E68"       # Deep Slate (circles)
TIER2_COLOR = "#B8A389"       # Warm Sand (diamonds)
TIER2_EDGE_COLOR = "#6E5B45"  # Crisp muted umber outline for grayscale clarity
TIER2_TEXT_COLOR = "#7A6348"  # High-contrast warm umber for text labels

# Model accent/violin colors (consistent with nature_style PARADIGM_COLORS)
MODEL_COLORS = {
    "ESM-2": PARADIGM_COLORS["ESM-2"],             # #0072B2
    "ProteinMPNN": PARADIGM_COLORS["ProteinMPNN"], # #009E73
    "ThermoMPNN": PARADIGM_COLORS["ThermoMPNN"],   # #E69F00
}

# Darkened header text color for ThermoMPNN (#B87800) for WCAG contrast & grayscale readability
MODEL_HEADER_TEXT_COLORS = {
    "ESM-2": PARADIGM_COLORS["ESM-2"],
    "ProteinMPNN": PARADIGM_COLORS["ProteinMPNN"],
    "ThermoMPNN": "#B87800",
}

# =============================================================================
# DATA BLOCK — Embedded reference/demo data (24 proteins x 6 cols).
# NEVER used silently: only active when --allow-fallback-demo is explicitly set.
# =============================================================================
DATA: Dict[str, Any] = {
    "columns": [
        ("ESM-2", "Abun."),
        ("ESM-2", "Act."),
        ("ProteinMPNN", "Abun."),
        ("ProteinMPNN", "Act."),
        ("ThermoMPNN", "Abun."),
        ("ThermoMPNN", "Act."),
    ],
    # Each entry: (protein, tier, non_catalytic, [ESM2_Ab, ESM2_Ac, PMPNN_Ab, PMPNN_Ac, TMPNN_Ab, TMPNN_Ac])
    "proteins": [
        # Tier 1 (n = 7)
        ("CYP2C9", 1, False, [0.62, 0.69, 0.59, 0.60, 0.59, 0.56]),
        ("VKORC1", 1, False, [0.53, 0.41, 0.58, 0.21, 0.53, 0.22]),
        ("NUDT15", 1, False, [0.38, 0.53, 0.51, 0.32, 0.61, 0.32]),
        ("PTEN",   1, False, [0.48, 0.51, 0.49, 0.38, 0.55, 0.42]),
        ("GCK",    1, False, [0.37, 0.52, 0.38, 0.33, 0.41, 0.33]),
        ("G6PD",   1, False, [0.37, 0.75, 0.43, 0.36, 0.43, 0.45]),
        ("PRKN",   1, False, [0.32, 0.33, 0.43, 0.26, 0.32, 0.15]),
        # Tier 2 (n = 17)
        ("ARAF",   2, False, [0.17,  0.01,  0.25,  0.04,  0.13, -0.01]),
        ("BRAF",   2, False, [0.20, -0.04,  0.23, -0.01,  0.18,  0.02]),
        ("EGFR",   2, False, [0.28,  0.48,  0.39,  0.30,  0.38,  0.30]),
        ("ERBB2",  2, False, [0.34,  0.59,  0.41,  0.48,  0.39,  0.53]),
        ("GRB2",   2, True,  [0.27, -0.26,  0.33, -0.31,  0.26, -0.34]),
        ("KRAS",   2, False, [0.37,  0.33,  0.38,  0.16,  0.36,  0.21]),
        ("KSR1",   2, True,  [0.39, -0.46,  0.33, -0.43,  0.32, -0.41]),
        ("KSR2",   2, True,  [0.34, -0.32,  0.37, -0.37,  0.34, -0.32]),
        ("MAP2K1", 2, False, [0.15, -0.03,  0.14, -0.08,  0.17, -0.12]),
        ("MAP2K2", 2, False, [0.27,  0.05,  0.29, -0.08,  0.33, -0.13]),
        ("MET",    2, False, [-0.08, 0.56, -0.10,  0.45, -0.12,  0.46]),
        ("MRAS",   2, False, [0.46,  0.59,  0.52,  0.41,  0.48,  0.43]),
        ("PTPN11", 2, False, [0.19,  0.16,  0.13,  0.13,  0.14,  0.18]),
        ("RAF1",   2, False, [0.54,  0.22,  0.50,  0.16,  0.45,  0.16]),
        ("RET",    2, False, [0.04,  0.24,  0.06,  0.19,  0.05,  0.16]),
        ("SOS1",   2, True,  [0.22,  0.13,  0.25,  0.09,  0.29,  0.09]),
        ("SOS2",   2, True,  [0.23,  0.06,  0.24, -0.06,  0.27, -0.05]),
    ],
    # Full-precision medians matching score_validation.csv (recomputed on auto-load)
    "medians": [0.331, 0.286, 0.373, 0.174, 0.331, 0.172],
    # Panel 3B lower-triangular inter-model collinearity (median Spearman rho & range)
    "collinearity": {
        "row_labels": ["ProteinMPNN", "ThermoMPNN"],
        "col_labels": ["ESM-2", "ProteinMPNN"],
        "cells": [
            # (row_idx, col_idx, median_rho, range_str, note_str, highlight_c2)
            (0, 0, 0.587, None,        None,         False),
            (1, 0, 0.544, None,        "used in C2", True),
            (1, 1, 0.717, "0.58–0.79", None,         False),
        ],
        "exclusion_cutoff": 0.85,
        "exclusion_label": "excl. >0.85 (none)",
    },
}

NON_CATALYTIC_SET = {"GRB2", "KSR1", "KSR2", "SOS1", "SOS2"}


# =============================================================================
# Strict auto-load from results/score_validation.csv & results/model_correlation.csv
# =============================================================================
def _normalize_model_name(raw: str) -> str:
    s = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if "esm2" in s:
        return "ESM-2"
    if "thermompnn" in s or "tmpnn" in s:
        return "ThermoMPNN"
    if "proteinmpnn" in s or "pmpnn" in s or s == "mpnn":
        return "ProteinMPNN"
    return raw.strip()


def _normalize_assay(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("abun"):
        return "Abun."
    if s.startswith("act") or s.startswith("func"):
        return "Act."
    return raw.strip()


def _parse_finite_float(raw: Any, context: str) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Unparseable float {raw!r} in {context}") from exc
    if not math.isfinite(val):
        raise RuntimeError(f"Non-finite float {raw!r} in {context}")
    return val


def auto_load_data(
    repo_root: Path,
    base_data: Dict[str, Any],
    *,
    allow_fallback_demo: bool = False,
) -> Dict[str, Any]:
    """Load exact values from results/score_validation.csv & results/model_correlation.csv.

    When allow_fallback_demo is False (the default), raises FileNotFoundError or
    RuntimeError immediately if either CSV is missing, has < 24 complete proteins,
    lacks any required model pair, or contains unparseable/non-finite floats.
    """
    data = {
        "columns": list(base_data["columns"]),
        "proteins": [tuple(p) for p in base_data["proteins"]],
        "medians": list(base_data["medians"]),
        "collinearity": {
            "row_labels": list(base_data["collinearity"]["row_labels"]),
            "col_labels": list(base_data["collinearity"]["col_labels"]),
            "cells": [tuple(c) for c in base_data["collinearity"]["cells"]],
            "exclusion_cutoff": base_data["collinearity"]["exclusion_cutoff"],
            "exclusion_label": base_data["collinearity"]["exclusion_label"],
        },
    }

    val_csv = repo_root / "results" / "score_validation.csv"
    corr_csv = repo_root / "results" / "model_correlation.csv"

    # ------------------------------------------------------------------
    # 1. Load results/score_validation.csv (wide or long schema)
    # ------------------------------------------------------------------
    if not val_csv.is_file():
        if not allow_fallback_demo:
            raise FileNotFoundError(
                f"Required validation CSV not found: {val_csv} "
                "(pass --allow-fallback-demo to render with embedded demo DATA)."
            )
        print(f"[WARN][allow-fallback-demo] {val_csv} not found; using embedded DATA.")
    else:
        col_index = {col: idx for idx, col in enumerate(data["columns"])}
        protein_order = [p[0] for p in data["proteins"]]
        tier_map = {p[0]: p[1] for p in data["proteins"]}
        matrix_map: Dict[str, List[Optional[float]]] = {p: [None] * 6 for p in protein_order}

        try:
            with val_csv.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                h_lower = {h.lower(): h for h in headers}

                prot_col = next((h_lower[k] for k in ("protein", "gene", "target", "name") if k in h_lower), None)
                model_col = next((h_lower[k] for k in ("model", "method", "scorer") if k in h_lower), None)
                tier_col = next((h_lower[k] for k in ("tier",) if k in h_lower), None)

                # Wide schema: rho_abundance & rho_activity columns on each (model, gene) row
                rho_ab_col = next(
                    (h_lower[k] for k in ("rho_abundance", "spearman_abundance", "abundance_rho") if k in h_lower),
                    None,
                )
                rho_ac_col = next(
                    (h_lower[k] for k in ("rho_activity", "spearman_activity", "activity_rho") if k in h_lower),
                    None,
                )
                # Long schema: phenotype/assay + spearman_rho columns
                assay_col = next((h_lower[k] for k in ("phenotype", "assay", "objective", "property") if k in h_lower), None)
                rho_col = next((h_lower[k] for k in ("spearman_rho", "spearman", "rho", "correlation", "r") if k in h_lower), None)

                if not (prot_col and model_col) or not ((rho_ab_col and rho_ac_col) or (assay_col and rho_col)):
                    raise RuntimeError(
                        f"{val_csv} has unrecognized schema (headers={headers}); expected "
                        "(protein/gene, model) plus either (rho_abundance, rho_activity) or (assay, rho)."
                    )

                for row_idx, row in enumerate(reader, start=2):
                    prot = (row.get(prot_col) or "").strip().rstrip("*")
                    m = _normalize_model_name(row.get(model_col) or "")
                    if not prot:
                        raise RuntimeError(f"Empty protein/gene at {val_csv}:{row_idx}")
                    if prot not in matrix_map:
                        matrix_map[prot] = [None] * 6
                        protein_order.append(prot)
                    if tier_col and row.get(tier_col):
                        t_raw = str(row[tier_col]).strip().upper().replace("TIER", "").replace("T", "").strip()
                        if t_raw.isdigit():
                            tier_map[prot] = int(t_raw)

                    if rho_ab_col and rho_ac_col:
                        if (m, "Abun.") in col_index:
                            matrix_map[prot][col_index[(m, "Abun.")]] = _parse_finite_float(
                                row.get(rho_ab_col),
                                f"{val_csv}:{row_idx} ({prot}, {m}, {rho_ab_col})",
                            )
                        if (m, "Act.") in col_index:
                            matrix_map[prot][col_index[(m, "Act.")]] = _parse_finite_float(
                                row.get(rho_ac_col),
                                f"{val_csv}:{row_idx} ({prot}, {m}, {rho_ac_col})",
                            )
                    else:
                        assert assay_col is not None and rho_col is not None
                        a = _normalize_assay(row.get(assay_col) or "")
                        if (m, a) in col_index:
                            matrix_map[prot][col_index[(m, a)]] = _parse_finite_float(
                                row.get(rho_col),
                                f"{val_csv}:{row_idx} ({prot}, {m}, {a})",
                            )

            loaded_proteins = []
            for prot in protein_order:
                vals = matrix_map.get(prot, [None] * 6)
                if all(v is not None for v in vals):
                    loaded_proteins.append(
                        (prot, tier_map.get(prot, 2), prot in NON_CATALYTIC_SET, [float(v) for v in vals])
                    )

            if len(loaded_proteins) < 24:
                raise RuntimeError(
                    f"{val_csv} yielded only {len(loaded_proteins)} complete 6-cell proteins (expected >= 24)."
                )

            loaded_proteins.sort(key=lambda x: (x[1], protein_order.index(x[0])))
            data["proteins"] = loaded_proteins
            arr = np.array([p[3] for p in loaded_proteins], dtype=float)
            data["medians"] = [float(np.median(arr[:, i])) for i in range(6)]
            print(f"[auto-load] Loaded {len(loaded_proteins)}x6 correlations from {val_csv}")
        except RuntimeError as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN][allow-fallback-demo] {exc}; using embedded DATA.")

    # ------------------------------------------------------------------
    # 2. Load results/model_correlation.csv (pair column or model_a/model_b)
    # ------------------------------------------------------------------
    if not corr_csv.is_file():
        if not allow_fallback_demo:
            raise FileNotFoundError(
                f"Required model correlation CSV not found: {corr_csv} "
                "(pass --allow-fallback-demo to render with embedded demo DATA)."
            )
        print(f"[WARN][allow-fallback-demo] {corr_csv} not found; using embedded DATA.")
    else:
        try:
            pair_vals: Dict[Tuple[str, str], List[float]] = {}
            with corr_csv.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                h_lower = {h.lower(): h for h in headers}
                m1_col = next((h_lower[k] for k in ("model_a", "model1", "model_1", "m1") if k in h_lower), None)
                m2_col = next((h_lower[k] for k in ("model_b", "model2", "model_2", "m2") if k in h_lower), None)
                pair_col = next((h_lower[k] for k in ("pair", "model_pair") if k in h_lower), None)
                r_col = next(
                    (h_lower[k] for k in ("spearman_rho", "spearman", "rho", "correlation", "median_rho") if k in h_lower),
                    None,
                )

                if not r_col or not ((m1_col and m2_col) or pair_col):
                    raise RuntimeError(
                        f"{corr_csv} has unrecognized schema (headers={headers}); expected "
                        "(pair | model_a+model_b) and rho column."
                    )

                for row_idx, row in enumerate(reader, start=2):
                    if m1_col and m2_col:
                        m1 = _normalize_model_name(row.get(m1_col) or "")
                        m2 = _normalize_model_name(row.get(m2_col) or "")
                    else:
                        assert pair_col is not None
                        raw_pair = (row.get(pair_col) or "").strip()
                        sep = "|" if "|" in raw_pair else (":" if ":" in raw_pair else None)
                        if sep is None:
                            raise RuntimeError(
                                f"Unparseable model pair {raw_pair!r} at {corr_csv}:{row_idx}"
                            )
                        parts = [p.strip() for p in raw_pair.split(sep, 1)]
                        m1 = _normalize_model_name(parts[0])
                        m2 = _normalize_model_name(parts[1])
                    if m1 == m2:
                        continue
                    val = _parse_finite_float(
                        row.get(r_col),
                        f"{corr_csv}:{row_idx} ({m1}|{m2}, {r_col})",
                    )
                    key = tuple(sorted((m1, m2)))
                    pair_vals.setdefault(key, []).append(val)

            row_labels = data["collinearity"]["row_labels"]
            col_labels = data["collinearity"]["col_labels"]
            required_pairs = [
                tuple(sorted((row_labels[r_idx], col_labels[c_idx])))
                for r_idx, c_idx, *_ in data["collinearity"]["cells"]
            ]
            missing_pairs = [k for k in required_pairs if not pair_vals.get(k)]
            if missing_pairs:
                raise RuntimeError(
                    f"{corr_csv} is missing required model pair(s): {missing_pairs} "
                    f"(found: {sorted(pair_vals.keys())})."
                )

            updated_cells = []
            for r_idx, c_idx, med, rng, note, hi in data["collinearity"]["cells"]:
                key = tuple(sorted((row_labels[r_idx], col_labels[c_idx])))
                vals = np.asarray(pair_vals[key], dtype=float)
                med = float(np.median(vals))
                if rng is not None and len(vals) > 1:
                    rng = f"{np.min(vals):.2f}–{np.max(vals):.2f}"
                updated_cells.append((r_idx, c_idx, med, rng, note, hi))
            data["collinearity"]["cells"] = updated_cells
            print(f"[auto-load] Loaded inter-model collinearity from {corr_csv}")
        except RuntimeError as exc:
            if not allow_fallback_demo:
                raise
            print(f"[WARN][allow-fallback-demo] {exc}; using embedded DATA.")

    return data


# =============================================================================
# Visual Helpers
# =============================================================================
def _truncated_cmap(name: str, lo: float = 0.10, hi: float = 0.90, n: int = 256) -> LinearSegmentedColormap:
    base = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_{lo:.2f}_{hi:.2f}", base(np.linspace(lo, hi, n)))


def _contrast_text_color(rgba: Tuple[float, float, float, float], threshold: float = 0.49) -> str:
    """Choose crisp white or near-black text based on BT.709 perceptual luminance."""
    r, g, b = rgba[:3]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#FFFFFF" if luma < threshold else INK_PRIMARY


def _fmt_signed(val: float, decimals: int = 2) -> str:
    """Format signed value with proper typographic minus sign (U+2212)."""
    s = f"{val:.{decimals}f}"
    if s in ("-0.00", "-0.000"):
        s = s[1:]
    return s.replace("-", "\u2212")


def _deterministic_lane_offsets(values: np.ndarray, tol: float = 0.032, step: float = 0.028, max_span: float = 0.056) -> np.ndarray:
    """Compute tiny deterministic beeswarm-like y-offsets within a scatter lane to prevent collisions."""
    n = len(values)
    offsets = np.zeros(n, dtype=float)
    order = np.argsort(values)
    placed: List[Tuple[float, float]] = []
    candidates = [0.0, -step, step, -2 * step, 2 * step]
    for idx in order:
        x = float(values[idx])
        best_dy = 0.0
        for dy in candidates:
            if abs(dy) > max_span + 1e-9:
                continue
            conflict = any(abs(x - px) < tol and abs(dy - py) < step * 0.85 for px, py in placed)
            if not conflict:
                best_dy = dy
                break
        offsets[idx] = best_dy
        placed.append((x, best_dy))
    return offsets


# =============================================================================
# Panel A: Phenotype-Regrouped 24 x 6 Heatmap + Clean Body + Median Strip
# =============================================================================
def draw_panel_a(
    ax: plt.Axes,
    cax: plt.Axes,
    data: Dict[str, Any],
) -> None:
    columns = data["columns"]
    col_lookup = {col: idx for idx, col in enumerate(columns)}
    # Phenotype -> Model display order:
    #   Left block  (0-2): Cellular abundance (ESM-2, ProteinMPNN, ThermoMPNN)
    #   Right block (3-5): Functional activity (ESM-2, ProteinMPNN, ThermoMPNN)
    display_cols = [
        ("ESM-2", "Abun."),
        ("ProteinMPNN", "Abun."),
        ("ThermoMPNN", "Abun."),
        ("ESM-2", "Act."),
        ("ProteinMPNN", "Act."),
        ("ThermoMPNN", "Act."),
    ]
    perm = [col_lookup[c] for c in display_cols]
    act_raw_indices = [
        col_lookup[("ESM-2", "Act.")],
        col_lookup[("ProteinMPNN", "Act.")],
        col_lookup[("ThermoMPNN", "Act.")],
    ]

    proteins = data["proteins"]
    raw_medians = data["medians"]
    disp_medians = [raw_medians[i] for i in perm]

    t1_rows = [p for p in proteins if p[1] == 1]
    # Sort Tier 2 rows by mean Activity Spearman rho (descending)
    t2_rows = sorted(
        [p for p in proteins if p[1] == 2],
        key=lambda p: float(np.mean([p[3][idx] for idx in act_raw_indices])),
        reverse=True,
    )
    n_t1 = len(t1_rows)
    n_t2 = len(t2_rows)

    cmap = _truncated_cmap("RdBu_r", 0.10, 0.90)
    norm = TwoSlopeNorm(vmin=-0.60, vcenter=0.0, vmax=0.75)

    # Column geometry: clean whitespace column gap separating Abundance vs Activity
    col_w = 1.0
    pheno_gap = 0.42
    col_x = [
        0.0,
        1.0,
        2.0,
        3.0 + pheno_gap,
        4.0 + pheno_gap,
        5.0 + pheno_gap,
    ]
    total_w = col_x[-1] + col_w

    # Row geometry (top-down, y increases downward)
    row_h = 1.0
    tier_gap = 0.72       # whitespace isolation band between Tier 1 and Tier 2
    median_gap = 0.88     # separation before independent Median summary strip
    median_h = 1.42

    t1_y = [i * row_h for i in range(n_t1)]
    t2_start = n_t1 * row_h + tier_gap
    t2_y = [t2_start + i * row_h for i in range(n_t2)]
    median_y = t2_start + n_t2 * row_h + median_gap
    total_h = median_y + median_h

    ax.set_xlim(-0.04, total_w + 0.04)
    ax.set_ylim(total_h + 0.12, -4.45)  # clean top headroom for phenotype + Structure + model headers
    ax.set_axis_off()

    # Inline NC panel title
    set_panel_title(ax, "A", "Per-protein model–phenotype correlation (Spearman ρ)", pad=4.0, fontsize=8.0)

    # Phenotype group blocks: (title, start_col, end_col)
    pheno_blocks = [
        ("Cellular abundance", 0, 2),
        ("Functional activity", 3, 5),
    ]
    model_short_labels = {
        "ESM-2": "ESM-2",
        "ProteinMPNN": "Protein-\nMPNN",
        "ThermoMPNN": "Thermo-\nMPNN",
    }

    for pheno_title, c_start, c_end in pheno_blocks:
        bx0 = col_x[c_start]
        bx1 = col_x[c_end] + col_w
        bxm = 0.5 * (bx0 + bx1)

        # Top phenotype header + crisp editorial underline
        ax.text(
            bxm, -3.55, pheno_title,
            ha="center", va="bottom", fontsize=7.3, fontweight="bold",
            color=INK_PRIMARY, clip_on=False,
        )
        ax.plot(
            [bx0 + 0.04, bx1 - 0.04], [-3.28, -3.28],
            color=INK_PRIMARY, lw=1.05, solid_capstyle="butt", clip_on=False,
        )

        # Subtle "Structure" bracket over ProteinMPNN + ThermoMPNN (c_start+1 .. c_end)
        sx0 = col_x[c_start + 1] + 0.08
        sx1 = col_x[c_end] + col_w - 0.08
        sxm = 0.5 * (sx0 + sx1)
        by_top = -2.18
        by_tip = -1.96
        ax.plot(
            [sx0, sx0, sx1, sx1], [by_tip, by_top, by_top, by_tip],
            color=INK_SECONDARY, lw=0.75, solid_capstyle="butt", clip_on=False,
        )
        ax.text(
            sxm, by_top - 0.14, "Structure",
            ha="center", va="bottom", fontsize=6.9, fontstyle="italic",
            color=INK_SECONDARY, clip_on=False,
        )

        # Per-column paradigm-colored model labels + accent bars
        for c_idx in range(c_start, c_end + 1):
            model_name = display_cols[c_idx][0]
            cx0 = col_x[c_idx]
            cxm = cx0 + 0.5 * col_w
            ax.plot(
                [cx0 + 0.08, cx0 + col_w - 0.08], [-0.26, -0.26],
                color=MODEL_COLORS[model_name], lw=1.6, solid_capstyle="butt", clip_on=False,
            )
            ax.text(
                cxm, -0.45, model_short_labels[model_name],
                ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                linespacing=0.92, color=MODEL_HEADER_TEXT_COLORS[model_name],
                clip_on=False,
            )

    # Draw heatmap cells helper (body rows have NO cell numbers; Median strip gets bold labels)
    def _draw_row(
        y0: float,
        h: float,
        vals: List[float],
        *,
        annotate: bool = False,
        decimals: int = 3,
    ) -> None:
        for c_idx, val in enumerate(vals):
            rgba = cmap(norm(val))
            rect = mpatches.Rectangle(
                (col_x[c_idx], y0),
                col_w,
                h,
                facecolor=rgba,
                edgecolor="#FFFFFF",
                linewidth=0.60,
                zorder=2,
            )
            ax.add_patch(rect)
            if annotate:
                ax.text(
                    col_x[c_idx] + 0.5 * col_w,
                    y0 + 0.5 * h,
                    _fmt_signed(val, decimals=decimals),
                    ha="center",
                    va="center",
                    fontsize=6.9,
                    fontweight="bold",
                    color=_contrast_text_color(rgba),
                    zorder=3,
                )

    # Tier 1 rows (clean colormap cells, zero text clutter)
    for (prot, _tier, non_cat, raw_vals), y0 in zip(t1_rows, t1_y):
        vals = [raw_vals[i] for i in perm]
        _draw_row(y0, row_h, vals, annotate=False)
        label = f"{prot}*" if non_cat else prot
        ax.text(
            -0.14, y0 + 0.5 * row_h, label,
            ha="right", va="center", fontsize=6.9,
            fontstyle="italic" if non_cat else "normal",
            color=INK_PRIMARY,
        )

    # Tier 2 rows (sorted by mean Activity rho descending; clean colormap cells)
    for (prot, _tier, non_cat, raw_vals), y0 in zip(t2_rows, t2_y):
        vals = [raw_vals[i] for i in perm]
        _draw_row(y0, row_h, vals, annotate=False)
        label = f"{prot}*" if non_cat else prot
        ax.text(
            -0.14, y0 + 0.5 * row_h, label,
            ha="right", va="center", fontsize=6.9,
            fontstyle="italic" if non_cat else "normal",
            color=INK_PRIMARY,
        )

    # Soft editorial outer borders around each phenotype block for Tier 1 and Tier 2
    for _title, c_start, c_end in pheno_blocks:
        x0 = col_x[c_start]
        bw = (col_x[c_end] + col_w) - x0
        ax.add_patch(mpatches.Rectangle((x0, 0.0), bw, n_t1 * row_h, fc="none", ec=INK_SECONDARY, lw=0.65, zorder=4))
        ax.add_patch(mpatches.Rectangle((x0, t2_start), bw, n_t2 * row_h, fc="none", ec=INK_SECONDARY, lw=0.65, zorder=4))

    # Independent Median summary strip (ONLY row with bold numeric labels)
    _draw_row(median_y, median_h, disp_medians, annotate=True, decimals=3)
    for _title, c_start, c_end in pheno_blocks:
        x0 = col_x[c_start]
        bw = (col_x[c_end] + col_w) - x0
        ax.add_patch(mpatches.Rectangle((x0, median_y), bw, median_h, fc="none", ec=INK_PRIMARY, lw=0.95, zorder=5))
    ax.text(
        -0.14, median_y + 0.5 * median_h, "Median",
        ha="right", va="center", fontsize=7.0, fontweight="bold", color=INK_PRIMARY,
    )

    # Left Tier vertical accent bars + labels using decoupled Tier colors
    bar_x = -1.38
    ax.plot(
        [bar_x, bar_x], [0.06, n_t1 * row_h - 0.06],
        color=TIER1_COLOR, lw=2.2, solid_capstyle="round", clip_on=False,
    )
    ax.text(
        bar_x - 0.24, 0.5 * n_t1 * row_h, f"Tier 1 (n = {n_t1})",
        ha="center", va="center", rotation=90, fontsize=6.9, fontweight="bold",
        color=TIER1_COLOR, clip_on=False,
    )

    ax.plot(
        [bar_x, bar_x], [t2_start + 0.06, t2_start + n_t2 * row_h - 0.06],
        color=TIER2_COLOR, lw=2.2, solid_capstyle="round", clip_on=False,
    )
    ax.text(
        bar_x - 0.24, t2_start + 0.5 * n_t2 * row_h, f"Tier 2 (n = {n_t2})",
        ha="center", va="center", rotation=90, fontsize=6.9, fontweight="bold",
        color=TIER2_TEXT_COLOR, clip_on=False,
    )

    # Horizontal colorbar below Panel A
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor(INK_SECONDARY)
    cb.set_ticks([-0.60, -0.30, 0.00, 0.30, 0.60, 0.75])
    cb.set_ticklabels(["\u22120.60", "\u22120.30", "0.00", "0.30", "0.60", "0.75"])
    cb.ax.tick_params(labelsize=6.9, length=2.4, width=0.65, pad=1.8, colors=INK_PRIMARY)
    cb.set_label("Within-protein Spearman ρ", fontsize=7.0, labelpad=2.0, color=INK_PRIMARY)

    # Footnote for non-catalytic signaling proteins + Tier 2 sort order
    cax.text(
        0.0, -2.55, "* Non-catalytic signaling protein; Tier 2 sorted by mean activity ρ",
        transform=cax.transAxes, ha="left", va="top",
        fontsize=6.9, fontstyle="italic", color=INK_SECONDARY,
    )


# =============================================================================
# Panel B: Lower-Triangular 3-Cell Inter-Model Collinearity + Cutoff Colorbar
# =============================================================================
def draw_panel_b(
    ax: plt.Axes,
    cax: plt.Axes,
    data: Dict[str, Any],
) -> None:
    coll = data["collinearity"]
    col_labels = coll["col_labels"]
    cells = coll["cells"]
    cutoff = float(coll["exclusion_cutoff"])
    cutoff_label = coll["exclusion_label"]

    cmap = _truncated_cmap("YlOrBr", 0.06, 0.88)
    norm = Normalize(vmin=0.40, vmax=0.90)

    ax.set_xlim(-0.04, 2.04)
    ax.set_ylim(2.04, -0.04)
    ax.set_aspect("equal", adjustable="box")
    for spine in ax.spines.values():
        spine.set_visible(False)

    gap = 0.026
    for r_idx, c_idx, val, rng_str, note_str, highlight in cells:
        rgba = cmap(norm(val))
        txt_col = _contrast_text_color(rgba, threshold=0.46)
        rect = mpatches.Rectangle(
            (c_idx + gap, r_idx + gap),
            1.0 - 2 * gap,
            1.0 - 2 * gap,
            facecolor=rgba,
            edgecolor=PANEL_B_HIGHLIGHT if highlight else INK_SECONDARY,
            linewidth=1.5 if highlight else 0.75,
            zorder=4 if highlight else 2,
        )
        ax.add_patch(rect)

        cx = c_idx + 0.5
        cy = r_idx + 0.5

        if note_str:
            ax.text(
                cx, cy - 0.16, f"{val:.3f}",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color=txt_col, zorder=5,
            )
            ax.text(
                cx, cy + 0.19, note_str,
                ha="center", va="center", fontsize=6.9, fontweight="normal",
                color=PANEL_B_HIGHLIGHT if txt_col != "#FFFFFF" else "#FFFFFF", zorder=5,
            )
        elif rng_str:
            ax.text(
                cx, cy - 0.16, f"{val:.3f}",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color=txt_col, zorder=5,
            )
            ax.text(
                cx, cy + 0.19, rng_str,
                ha="center", va="center", fontsize=6.9,
                color=txt_col, zorder=5,
            )
        else:
            ax.text(
                cx, cy, f"{val:.3f}",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color=txt_col, zorder=5,
            )

    # Clean axis ticks (only the 2 active rows and 2 active columns)
    display_col_labels = [
        "Protein-\nMPNN" if lbl == "ProteinMPNN" else lbl for lbl in col_labels
    ]
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(display_col_labels, fontsize=6.9, linespacing=0.95, color=INK_PRIMARY)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Protein-\nMPNN", "Thermo-\nMPNN"], fontsize=6.9, linespacing=0.95, color=INK_PRIMARY)
    ax.tick_params(axis="both", length=0, pad=3.0)

    # Bottom horizontal colorbar with integrated preregistered exclusion threshold
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.65)
    cb.outline.set_edgecolor(INK_SECONDARY)
    cb.set_ticks([0.40, 0.55, 0.70, 0.85])
    cb.set_ticklabels(["0.40", "0.55", "0.70", "0.85"])
    cb.ax.tick_params(labelsize=6.9, length=2.4, width=0.65, pad=1.8, colors=INK_PRIMARY)

    # Cutoff line directly on colorbar at 0.85 + crisp editorial #B84A24 label below ticks
    cax.axvline(cutoff, color=PANEL_B_HIGHLIGHT, lw=1.8, zorder=6)
    cax.plot(
        [cutoff], [1.08], marker="v", markersize=3.8, color=PANEL_B_HIGHLIGHT,
        transform=cax.get_xaxis_transform(), clip_on=False, zorder=7,
    )
    cax.text(
        0.5, -1.62, cutoff_label,
        transform=cax.transAxes,
        ha="center", va="top", fontsize=6.9, fontweight="bold",
        color=PANEL_B_HIGHLIGHT, clip_on=False,
    )


# =============================================================================
# Panel C: Half-Violin + Tukey 1.5xIQR + Decoupled Tiers + Paired Drop Callouts
# =============================================================================
def draw_panel_c(ax: plt.Axes, data: Dict[str, Any]) -> None:
    proteins = data["proteins"]
    columns = data["columns"]
    arr = np.array([p[3] for p in proteins], dtype=float)
    tiers = np.array([p[1] for p in proteins], dtype=int)
    names = [p[0] for p in proteins]

    t1_mask = tiers == 1
    t2_mask = tiers == 2

    # Vertical positions (inverted y-axis: row 0 at top, row 5 at bottom)
    y_pos = np.array([0.0, 1.08, 2.52, 3.60, 5.04, 6.12], dtype=float)
    row_labels = [f"{m}\n{a}" for m, a in columns]

    set_panel_title(ax, "C", "Correlation distribution across 24 proteins", pad=15.0, fontsize=8.0)

    # Zero reference line
    ax.axvline(0.0, color=INK_SECONDARY, ls="--", lw=0.8, zorder=1)

    # Subtle dividers between the 3 model groups
    for y_div in [1.82, 4.34]:
        ax.axhline(y_div, color=RULE_LIGHT, lw=0.70, zorder=0)

    # Store exact plotted coordinates of outlier points for clean leader lines
    point_coords: Dict[Tuple[str, int], Tuple[float, float]] = {}
    medians_by_col: List[float] = []

    for col_idx, (model_name, _assay) in enumerate(columns):
        yc = y_pos[col_idx]
        vals = arr[:, col_idx]
        mcol = MODEL_COLORS[model_name]

        # 1. Upper half-violin (extends upward in inverted y -> yc - density)
        kde = gaussian_kde(vals, bw_method="scott")
        x_lo = max(-0.78, float(np.min(vals)) - 0.14)
        x_hi = min(0.95, float(np.max(vals)) + 0.14)
        xs = np.linspace(x_lo, x_hi, 180)
        dens = kde(xs)
        if np.max(dens) > 0:
            dens = dens / np.max(dens) * 0.36
        ax.fill_between(
            xs, yc, yc - dens,
            facecolor=mcol, alpha=0.20, edgecolor="none", zorder=2,
        )
        ax.plot(xs, yc - dens, color=mcol, lw=0.85, alpha=0.85, zorder=3)

        # 2. Minimalist IQR spine directly on yc (Tukey 1.5 x IQR whiskers)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        medians_by_col.append(float(med))
        iqr = q75 - q25
        w_lo = float(np.min(vals[vals >= q25 - 1.5 * iqr]))
        w_hi = float(np.max(vals[vals <= q75 + 1.5 * iqr]))
        ax.plot([w_lo, w_hi], [yc, yc], color=INK_SECONDARY, lw=0.90, zorder=3)
        ax.plot([q25, q75], [yc, yc], color=INK_PRIMARY, lw=2.5, solid_capstyle="round", zorder=4)
        ax.scatter(
            [med], [yc], s=18, facecolor="#FFFFFF", edgecolor=INK_PRIMARY,
            linewidth=0.95, zorder=6,
        )

        # 3. Decoupled Tier scatter lanes below yc:
        #    Tier 1 = #334E68 (Deep Slate circles)
        #    Tier 2 = #B8A389 (Warm Sand diamonds)
        t1_vals = vals[t1_mask]
        t1_names = [names[i] for i in range(len(names)) if t1_mask[i]]
        t1_dy = _deterministic_lane_offsets(t1_vals, tol=0.036, step=0.032, max_span=0.035)
        t1_ys = yc + 0.16 + t1_dy
        ax.scatter(
            t1_vals, t1_ys, s=17.0, marker="o",
            facecolor=TIER1_COLOR, edgecolor="#FFFFFF", linewidth=0.45,
            zorder=5, label="Tier 1 (n = 7)" if col_idx == 0 else None,
        )
        for nm, xv, yv in zip(t1_names, t1_vals, t1_ys):
            point_coords[(nm, col_idx)] = (float(xv), float(yv))

        t2_vals = vals[t2_mask]
        t2_names = [names[i] for i in range(len(names)) if t2_mask[i]]
        t2_dy = _deterministic_lane_offsets(t2_vals, tol=0.036, step=0.034, max_span=0.052)
        t2_ys = yc + 0.35 + t2_dy
        ax.scatter(
            t2_vals, t2_ys, s=15.5, marker="D",
            facecolor=TIER2_COLOR, edgecolor=TIER2_EDGE_COLOR, linewidth=0.40,
            zorder=5, label="Tier 2 (n = 17)" if col_idx == 0 else None,
        )
        for nm, xv, yv in zip(t2_names, t2_vals, t2_ys):
            point_coords[(nm, col_idx)] = (float(xv), float(yv))

    # 4. Crisp paired Abun -> Act median drop annotations in dedicated right gutter
    x_brk = 1.04
    x_tick_in = 0.99
    x_drop_txt = 1.095
    ax.text(
        x_drop_txt + 0.13, -0.40, "Δ med.",
        ha="center", va="bottom", fontsize=6.9, fontweight="bold",
        color=INK_SECONDARY, clip_on=False,
    )
    model_pairs = [
        ("ESM-2", 0, 1),
        ("ProteinMPNN", 2, 3),
        ("ThermoMPNN", 4, 5),
    ]
    for model_name, i_ab, i_ac in model_pairs:
        y_ab = y_pos[i_ab]
        y_ac = y_pos[i_ac]
        y_mid = 0.5 * (y_ab + y_ac)
        drop = medians_by_col[i_ac] - medians_by_col[i_ab]
        mcol = MODEL_HEADER_TEXT_COLORS[model_name]

        # Paired bracket with subtle downward direction cue (Abun -> Act)
        ax.plot(
            [x_tick_in, x_brk, x_brk, x_tick_in],
            [y_ab, y_ab, y_ac, y_ac],
            color=mcol, lw=0.90, solid_capstyle="butt", zorder=5,
        )
        ax.plot(
            [x_tick_in], [y_ac],
            marker="<", markersize=3.0, color=mcol, zorder=6,
        )
        ax.text(
            x_drop_txt, y_mid, _fmt_signed(drop, decimals=2),
            ha="left", va="center", fontsize=6.9, fontweight="bold",
            color=mcol, zorder=7,
        )

    # 5. Collision-free leader lines for the 3 core outlier proteins
    #    - KSR1 & MET use pure horizontal leaders into left whitespace
    #    - G6PD uses a crisp short drop-elbow into the open whitespace below ESM-2 Act. right tail
    if ("G6PD", 1) in point_coords:
        px, py = point_coords[("G6PD", 1)]
        elbow_y = py + 0.30
        ax.plot([px, px, px + 0.055], [py + 0.06, elbow_y, elbow_y], color=TIER1_COLOR, lw=0.80, zorder=6)
        ax.text(
            px + 0.070, elbow_y, "G6PD",
            ha="left", va="center", fontsize=6.9, fontweight="bold",
            color=TIER1_COLOR, zorder=7,
        )

    horiz_outliers = [
        ("KSR1", 1, -0.065, "right", TIER2_TEXT_COLOR),
        ("MET",  4, -0.145, "right", TIER2_TEXT_COLOR),
    ]
    for prot, c_idx, dx, ha, col in horiz_outliers:
        if (prot, c_idx) not in point_coords:
            continue
        px, py = point_coords[(prot, c_idx)]
        x_tip = px + (0.028 if dx > 0 else -0.028)
        x_end = px + dx
        ax.plot([x_tip, x_end], [py, py], color=col, lw=0.80, zorder=6)
        x_txt = x_end + (0.018 if ha == "left" else -0.018)
        ax.text(
            x_txt, py, prot,
            ha=ha, va="center", fontsize=6.9, fontweight="bold",
            color=col, zorder=7,
        )

    # Compact legend cleanly tucked above the data area
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.075),
        ncol=2,
        frameon=False,
        fontsize=6.9,
        handletextpad=0.30,
        columnspacing=0.95,
        borderaxespad=0.0,
    )

    ax.set_xlim(-0.84, 1.38)
    ax.set_ylim(6.68, -0.56)
    ax.set_xticks([-0.4, 0.0, 0.4, 0.8])
    ax.set_xticklabels(["\u22120.4", "0.0", "0.4", "0.8"], fontsize=6.9, color=INK_PRIMARY)
    ax.set_yticks(y_pos + 0.14)
    ax.set_yticklabels(row_labels, fontsize=6.9, linespacing=0.95, color=INK_PRIMARY)
    ax.tick_params(axis="y", length=0, pad=4.0)
    ax.spines["bottom"].set_color(INK_SECONDARY)
    ax.spines["left"].set_color(INK_SECONDARY)
    ax.set_xlabel("Spearman ρ across 24 proteins", fontsize=7.2, labelpad=3.0, color=INK_PRIMARY)


# =============================================================================
# Figure Assembly
# =============================================================================
def build_figure(data: Dict[str, Any]) -> plt.Figure:
    apply_nature_style()

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 158.0 * MM_TO_INCH))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=[1.14, 0.96],
        height_ratios=[0.92, 1.46],
        left=0.115,
        right=0.986,
        top=0.952,
        bottom=0.092,
        wspace=0.28,
        hspace=0.30,
    )

    # Left column: Panel A heatmap + bottom colorbar
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs[:, 0],
        height_ratios=[1.0, 0.028],
        hspace=0.028,
    )
    ax_a = fig.add_subplot(gs_a[0, 0])
    cax_a = fig.add_subplot(gs_a[1, 0])

    # Top-right: Panel B 3-cell collinearity matrix + bottom colorbar
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 1,
        subplot_spec=gs[0, 1],
        height_ratios=[1.0, 0.105],
        hspace=0.52,
    )
    ax_b = fig.add_subplot(gs_b[0, 0])
    cax_b = fig.add_subplot(gs_b[1, 0])

    # Bottom-right: Panel C half-violin + decoupled Tier scatter + paired drop callouts
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, cax_a, data)
    draw_panel_b(ax_b, cax_b, data)
    draw_panel_c(ax_c, data)

    # Center cax_a cleanly under Panel A heatmap columns & cax_b under Panel B cells
    pos_a = ax_a.get_position()
    pos_ca = cax_a.get_position()
    cax_a.set_position([pos_a.x0 + 0.03 * pos_a.width, pos_ca.y0, 0.94 * pos_a.width, pos_ca.height])

    pos_b = ax_b.get_position()
    pos_cb = cax_b.get_position()
    cax_b.set_position([pos_b.x0, pos_cb.y0, pos_b.width, pos_cb.height])

    # Align Panel B inline title horizontally with Panel C's left edge and vertically with Panel A's title
    pos_c = ax_c.get_position()
    fig.text(
        pos_c.x0,
        pos_a.y1 + 0.008,
        r"$\mathbf{B}$  Inter-model collinearity (median ρ)",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=INK_PRIMARY,
    )

    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Nature Communications Fig. 3 (correlation landscape).")
    parser.add_argument(
        "--out",
        type=str,
        default="figures/final/03_correlation",
        help="Output file stem without extension (relative paths resolve against repo root).",
    )
    parser.add_argument(
        "--auto-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load values from results/score_validation.csv and results/model_correlation.csv (default: True).",
    )
    parser.add_argument(
        "--allow-fallback-demo",
        action="store_true",
        default=False,
        help="Allow falling back to embedded demo DATA if CSVs are missing or incomplete (default: False).",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional repository root override.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else get_repo_root(Path(__file__))
    if args.auto_load:
        data = auto_load_data(root, DATA, allow_fallback_demo=args.allow_fallback_demo)
    elif args.allow_fallback_demo:
        print("[WARN][allow-fallback-demo] --no-auto-load specified; using embedded DATA.")
        data = DATA
    else:
        raise RuntimeError(
            "--no-auto-load requires --allow-fallback-demo to prevent silent fallback to embedded DATA."
        )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path

    fig = build_figure(data)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
