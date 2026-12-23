#!/usr/bin/env python3
"""Nature Communications Figure 8: HSP90 buffering and cellular-vs-in-vitro gap.

Two-tier editorial layout: 183.0 mm x 148.0 mm double-column figure:
  Top row    (height_ratio=0.86) — Editorial Biological Context Diptych:
             Left  (unlettered conceptual header above Panel A): In-cell HSP90 chaperone buffering
             Right (Panel B): In vitro purified SHP2 construct mismatch (n=79 shared, aggregate rho=+0.252)
  Bottom row (height_ratio=1.00, width_ratios=[1.05, 1.05], wspace=0.30):
             Panel A: Expanded HSP90i slopegraph (10 individual Tier 2 genes + 3 bold model means)
             Panel C: Purified in vitro enzymes (BglB n=78 & SHP2 PTP n=87 grouped bars, five models)

LEGAL / LICENSE COMPLIANCE:
  SHP2 (CC-BY-NC-ND 4.0) per-variant measurements are NEVER read, stored, or plotted.
  Panels B and C display exclusively aggregate Spearman rho summaries and biological context.

Usage:
  python3 plot_fig8_nc.py --out figures/final/08_biological
  python3 plot_fig8_nc.py --allow-fallback-demo --out /tmp/test_fig8
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Patch

# Ensure sibling nature_style.py is importable regardless of working directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from nature_style import (  # noqa: E402
    DOUBLE_COL_IN,
    MM_TO_INCH,
    NC_PALETTE,
    apply_nature_style,
    get_repo_root,
    get_with_warn,
    load_clean_white_asset,
    save_nature_figure,
    set_panel_title,
)

# =============================================================================
# UNIFIED EDITORIAL PALETTE (harmonized across Panels A & B via NC_PALETTE)
# =============================================================================
PALETTE: Dict[str, str] = {
    "ProteinMPNN": NC_PALETTE["mpnn"],
    "ESM-2": NC_PALETTE["esm2"],
    "ThermoMPNN": NC_PALETTE["thermo"],
    "ThermoMPNN_text": NC_PALETTE["thermo_text"],  # WCAG & grayscale legible darkened amber
    "SaProt-650M": NC_PALETTE["saprot"],
    "SaProt-650M_text": NC_PALETTE["saprot_text"],
    "ESM-IF1": NC_PALETTE["if1"],
    "ESM-IF1_text": NC_PALETTE["if1_text"],
}

MODEL_STYLE: Dict[str, Dict[str, Any]] = {
    "ProteinMPNN": {
        "color": PALETTE["ProteinMPNN"],
        "edge": "#115A45",
        "text_color": PALETTE["ProteinMPNN"],
        "marker": "s",
        "linestyle": "--",
    },
    "ESM-2": {
        "color": PALETTE["ESM-2"],
        "edge": "#0E3C5C",
        "text_color": PALETTE["ESM-2"],
        "marker": "o",
        "linestyle": "-",
    },
    "ThermoMPNN": {
        "color": PALETTE["ThermoMPNN"],
        "edge": "#9E6600",
        "text_color": PALETTE["ThermoMPNN_text"],
        "marker": "^",
        "linestyle": "-.",
    },
    "SaProt-650M": {
        "color": PALETTE["SaProt-650M"],
        "edge": "#8E4468",
        "text_color": PALETTE["SaProt-650M_text"],
        "marker": "D",
        "linestyle": "-",
    },
    "ESM-IF1": {
        "color": PALETTE["ESM-IF1"],
        "edge": "#4A8BB8",
        "text_color": PALETTE["ESM-IF1_text"],
        "marker": "v",
        "linestyle": ":",
    },
}

MODEL_ORDER_5: List[str] = ["ESM-2", "SaProt-650M", "ESM-IF1", "ProteinMPNN", "ThermoMPNN"]
MODEL_KEY_MAP: Dict[str, str] = {
    "esm2_650m": "ESM-2",
    "saprot_650m": "SaProt-650M",
    "esmif1": "ESM-IF1",
    "mpnn": "ProteinMPNN",
    "thermompnn": "ThermoMPNN",
}

# =============================================================================
# DATA BLOCK (verified aggregates only; zero SHP2 per-variant records)
# =============================================================================
DATA: Dict[str, Any] = {
    "fig8a_context": {
        "n_shared": 79,
        "spearman_rho": 0.252,
    },
    "fig8b": {
        "n_genes": 10,
        "n_clusters": 5,
        "iqr_ratio": 0.8427896233750203,
        "by_gene": [
            {"gene": "ARAF", "vehicle": 0.18244328, "hsp90i": 0.18104002},
            {"gene": "BRAF", "vehicle": 0.20466667, "hsp90i": 0.39500000},
            {"gene": "EGFR", "vehicle": 0.34866667, "hsp90i": 0.50333333},
            {"gene": "KSR2", "vehicle": 0.34833333, "hsp90i": 0.34866667},
            {"gene": "MAP2K1", "vehicle": 0.15500000, "hsp90i": 0.31000000},
            {"gene": "MAP2K2", "vehicle": 0.29900000, "hsp90i": 0.59100000},
            {"gene": "MET", "vehicle": -0.09833333, "hsp90i": 0.39866667},
            {"gene": "RAF1", "vehicle": 0.50100000, "hsp90i": 0.52500000},
            {"gene": "RET", "vehicle": 0.05133333, "hsp90i": 0.44900000},
            {"gene": "SOS2", "vehicle": 0.25000000, "hsp90i": 0.39500000},
        ],
        "models": [
            {
                "name": "ProteinMPNN",
                "vehicle": 0.2381023503801005,
                "hsp90i": 0.42276792977880717,
                "delta_10g": 0.18466557939870668,
                "pos_10g": "8/10",
                "p_10g": 0.009765625,
                "delta_5c": 0.15701680736932935,
                "pos_5c": "4/5",
                "p_5c": 0.125,
            },
            {
                "name": "ESM-2",
                "vehicle": 0.2149460340298837,
                "hsp90i": 0.4060909632274903,
                "delta_10g": 0.19114492919760662,
                "pos_10g": "10/10",
                "p_10g": 0.001953125,
                "delta_5c": 0.1596908474143962,
                "pos_5c": "5/5",
                "p_5c": 0.0625,
            },
            {
                "name": "ThermoMPNN",
                "vehicle": 0.21946228079737648,
                "hsp90i": 0.40026657258581705,
                "delta_10g": 0.18080429178844057,
                "pos_10g": "9/10",
                "p_10g": 0.005859375,
                "delta_5c": 0.15724823993649498,
                "pos_5c": "5/5",
                "p_5c": 0.0625,
            },
        ],
    },
    "fig8c": {
        "models": list(MODEL_ORDER_5),
        "enzymes": [
            {
                "name": "BglB",
                "n": 78,
                "subtitle": r"apparent $T_{\mathrm{m}}$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$",
                "assays": [
                    {
                        "label": "Activity",
                        "values": {
                            "ESM-2": 0.68,
                            "SaProt-650M": 0.69,
                            "ESM-IF1": 0.59,
                            "ProteinMPNN": 0.07,
                            "ThermoMPNN": 0.16,
                        },
                    },
                    {
                        "label": "Stability",
                        "values": {
                            "ESM-2": -0.24,
                            "SaProt-650M": -0.16,
                            "ESM-IF1": -0.11,
                            "ProteinMPNN": 0.21,
                            "ThermoMPNN": 0.19,
                        },
                    },
                ],
            },
            {
                "name": "SHP2 PTP",
                "n": 87,
                "subtitle": r"urea $\Delta G$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$",
                "assays": [
                    {
                        "label": "Activity",
                        "values": {
                            "ESM-2": 0.27,
                            "SaProt-650M": -0.01,
                            "ESM-IF1": -0.14,
                            "ProteinMPNN": -0.08,
                            "ThermoMPNN": 0.00,
                        },
                    },
                    {
                        "label": "Stability",
                        "values": {
                            "ESM-2": 0.61,
                            "SaProt-650M": 0.58,
                            "ESM-IF1": 0.68,
                            "ProteinMPNN": 0.63454,
                            "ThermoMPNN": 0.59,
                        },
                    },
                ],
            },
        ],
    },
}


# =============================================================================
# AUTO-LOAD FROM REPO JSONs (strictly aggregate HSP90i outputs; never SHP2 CSV)
# =============================================================================
def _normalize_model_key(raw: str) -> str:
    low = raw.lower().replace("_", "").replace("-", "").replace(" ", "")
    if "esm2" in low:
        return "ESM-2"
    if "thermompnn" in low or "tmpnn" in low:
        return "ThermoMPNN"
    if low == "mpnn" or "proteinmpnn" in low or "pmpnn" in low:
        return "ProteinMPNN"
    return raw


def _require_float(mapping: Dict[str, Any], key: str, source_name: str) -> float:
    val = get_with_warn(mapping, key, source_name)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Expected numeric value for '{key}' in {source_name}, got {type(val).__name__}: {val!r}"
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite numeric value for '{key}' in {source_name}: {val!r}")
    return fval


def _require_int(mapping: Dict[str, Any], key: str, source_name: str) -> int:
    val = get_with_warn(mapping, key, source_name)
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(
            f"Expected int value for '{key}' in {source_name}, got {type(val).__name__}: {val!r}"
        )
    return int(val)


def _require_str(mapping: Dict[str, Any], key: str, source_name: str) -> str:
    val = get_with_warn(mapping, key, source_name)
    if not isinstance(val, str) or not val.strip():
        raise TypeError(
            f"Expected non-empty str value for '{key}' in {source_name}, got {type(val).__name__}: {val!r}"
        )
    return val.strip()


def load_data_from_repo(
    base_data: Dict[str, Any],
    repo_root: Path,
    allow_fallback_demo: bool = False,
) -> Dict[str, Any]:
    """Refresh Panel 8A (HSP90i) aggregates & per-gene slopes from results/hsp90i_*.json.

    Cross-validates hsp90i_table_s8.json 1:1 against hsp90i_context.json, and loads
    all 10 individual gene trajectories from hsp90i_context.json['correlations']['by_gene'].
    Strictly ignores any per-variant SHP2 files (CC-BY-NC-ND 4.0 compliance).
    """
    data = copy.deepcopy(base_data)
    ctx_path = repo_root / "results" / "hsp90i_context.json"
    tbl_path = repo_root / "results" / "hsp90i_table_s8.json"

    missing = [p for p in (tbl_path, ctx_path) if not p.is_file()]
    if missing:
        if allow_fallback_demo:
            print(
                f"[WARN] --allow-fallback-demo active: missing {', '.join(str(p) for p in missing)}; "
                "using verified embedded DATA.",
                file=sys.stderr,
            )
            return data
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"--auto-load requires HSP90i JSON file(s) that were not found: {missing_str}. "
            "Pass --allow-fallback-demo to fall back to embedded DATA."
        )

    try:
        tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    except Exception as exc:
        if allow_fallback_demo:
            print(f"[WARN] Could not parse {tbl_path}: {exc}; using embedded DATA.", file=sys.stderr)
            return data
        raise RuntimeError(f"Failed to parse {tbl_path}: {exc}") from exc

    try:
        ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
    except Exception as exc:
        if allow_fallback_demo:
            print(f"[WARN] Could not parse {ctx_path}: {exc}; using embedded DATA.", file=sys.stderr)
            return data
        raise RuntimeError(f"Failed to parse {ctx_path}: {exc}") from exc

    if not isinstance(tbl, dict):
        raise TypeError(f"Expected JSON object in {tbl_path}, got {type(tbl).__name__}")
    if not isinstance(ctx, dict):
        raise TypeError(f"Expected JSON object in {ctx_path}, got {type(ctx).__name__}")

    # 1. Dynamic range control (median_iqr_ratio & n_genes)
    spread_check = get_with_warn(tbl, "spread_check", str(tbl_path))
    if not isinstance(spread_check, dict):
        raise TypeError(f"Expected object at {tbl_path}['spread_check'], got {type(spread_check).__name__}")

    iqr_ratio = _require_float(spread_check, "median_iqr_ratio", f"{tbl_path}['spread_check']")
    n_genes = _require_int(spread_check, "n_genes", f"{tbl_path}['spread_check']")

    # 2. Model rows from hsp90i_table_s8.json["table_s8"]
    table_s8 = get_with_warn(tbl, "table_s8", str(tbl_path))
    if not isinstance(table_s8, list) or not table_s8:
        raise KeyError(f"Expected non-empty list at {tbl_path}['table_s8']")

    s8_by_model: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(table_s8):
        if not isinstance(row, dict):
            raise TypeError(f"Expected object at {tbl_path}['table_s8'][{idx}], got {type(row).__name__}")
        raw_name = row.get("model") or row.get("model_key")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise KeyError(f"Missing 'model'/'model_key' in {tbl_path}['table_s8'][{idx}]")
        s8_by_model[_normalize_model_key(raw_name)] = row

    # 3. Cross-check aggregate model stats from hsp90i_context.json["correlations"]["aggregate"]
    corrs = get_with_warn(ctx, "correlations", str(ctx_path))
    if not isinstance(corrs, dict):
        raise TypeError(f"Expected object at {ctx_path}['correlations'], got {type(corrs).__name__}")
    agg_node = get_with_warn(corrs, "aggregate", f"{ctx_path}['correlations']")
    if not isinstance(agg_node, dict) or not agg_node:
        raise KeyError(f"Expected non-empty object at {ctx_path}['correlations']['aggregate']")

    ctx_by_model: Dict[str, Dict[str, Any]] = {}
    for raw_k, vals in agg_node.items():
        if isinstance(vals, dict):
            ctx_by_model[_normalize_model_key(raw_k)] = vals

    n_clusters_seen: List[int] = []

    for rec in data["fig8b"]["models"]:
        mname = rec["name"]
        if mname not in s8_by_model:
            raise KeyError(
                f"Model '{mname}' missing from {tbl_path}['table_s8'] (found: {sorted(s8_by_model.keys())})"
            )
        if mname not in ctx_by_model:
            raise KeyError(
                f"Model '{mname}' missing from {ctx_path}['correlations']['aggregate'] "
                f"(found: {sorted(ctx_by_model.keys())})"
            )

        s8_row = s8_by_model[mname]
        s8_src = f"{tbl_path}['table_s8'][{mname}]"
        c_row = ctx_by_model[mname]
        c_src = f"{ctx_path}['correlations']['aggregate'][{mname}]"

        vehicle = _require_float(s8_row, "rho_vehicle", s8_src)
        hsp90i = _require_float(s8_row, "rho_hsp90i", s8_src)
        delta_10g = _require_float(s8_row, "delta", s8_src)
        pos_10g = _require_str(s8_row, "genes_positive", s8_src)
        p_10g = _require_float(s8_row, "gene_level_p", s8_src)
        delta_5c = _require_float(s8_row, "delta_cluster_equal", s8_src)
        pos_5c = _require_str(s8_row, "clusters_positive", s8_src)
        p_5c = _require_float(s8_row, "cluster_level_p", s8_src)
        n_clusters = _require_int(s8_row, "n_clusters", s8_src)

        c_n_genes = _require_int(c_row, "n_genes", c_src)
        c_vehicle = _require_float(c_row, "mean_rho_vehicle", c_src)
        c_hsp90i = _require_float(c_row, "mean_rho_hsp90i", c_src)
        c_delta_10g = _require_float(c_row, "mean_delta", c_src)
        c_n_pos_10g = _require_int(c_row, "n_positive", c_src)
        c_pos_10g = f"{c_n_pos_10g}/{c_n_genes}"
        c_p_10g = _require_float(c_row, "wilcoxon_p", c_src)

        ce_node = get_with_warn(c_row, "cluster_equal", c_src)
        if not isinstance(ce_node, dict):
            raise TypeError(f"Expected object at {c_src}['cluster_equal']")
        c_n_clusters = _require_int(ce_node, "n_clusters", f"{c_src}['cluster_equal']")
        ce_delta = get_with_warn(ce_node, "delta", f"{c_src}['cluster_equal']")
        if not isinstance(ce_delta, dict):
            raise TypeError(f"Expected object at {c_src}['cluster_equal']['delta']")
        c_delta_5c = _require_float(ce_delta, "mean", f"{c_src}['cluster_equal']['delta']")
        c_n_5c = _require_int(ce_delta, "n", f"{c_src}['cluster_equal']['delta']")
        c_n_pos_5c = _require_int(ce_delta, "n_positive", f"{c_src}['cluster_equal']['delta']")
        c_pos_5c = f"{c_n_pos_5c}/{c_n_5c}"
        c_p_5c = _require_float(ce_delta, "wilcoxon_p", f"{c_src}['cluster_equal']['delta']")

        for field_name, v_s8, v_ctx in (
            ("rho_vehicle", vehicle, c_vehicle),
            ("rho_hsp90i", hsp90i, c_hsp90i),
            ("delta_10g", delta_10g, c_delta_10g),
            ("p_10g", p_10g, c_p_10g),
            ("delta_5c", delta_5c, c_delta_5c),
            ("p_5c", p_5c, c_p_5c),
        ):
            if not math.isclose(v_s8, v_ctx, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"Cross-file mismatch for {mname}.{field_name}: table_s8={v_s8!r} vs context={v_ctx!r}"
                )

        if c_n_genes != n_genes:
            raise ValueError(f"Cross-file mismatch for {mname}.n_genes: table_s8={n_genes} vs context={c_n_genes}")
        if c_n_clusters != n_clusters:
            raise ValueError(
                f"Cross-file mismatch for {mname}.n_clusters: table_s8={n_clusters} vs context={c_n_clusters}"
            )
        if pos_10g != c_pos_10g:
            raise ValueError(
                f"Cross-file mismatch for {mname}.genes_positive: table_s8={pos_10g!r} vs context={c_pos_10g!r}"
            )
        if pos_5c != c_pos_5c:
            raise ValueError(
                f"Cross-file mismatch for {mname}.clusters_positive: table_s8={pos_5c!r} vs context={c_pos_5c!r}"
            )

        rec["vehicle"] = vehicle
        rec["hsp90i"] = hsp90i
        rec["delta_10g"] = delta_10g
        rec["pos_10g"] = pos_10g
        rec["p_10g"] = p_10g
        rec["delta_5c"] = delta_5c
        rec["pos_5c"] = pos_5c
        rec["p_5c"] = p_5c
        n_clusters_seen.append(n_clusters)

    if len(set(n_clusters_seen)) != 1:
        raise ValueError(f"Inconsistent n_clusters across models in {tbl_path}: {n_clusters_seen}")

    # 4. Extract individual gene trajectories from hsp90i_context.json["correlations"]["by_gene"]
    by_gene_node = get_with_warn(corrs, "by_gene", f"{ctx_path}['correlations']")
    if not isinstance(by_gene_node, dict) or len(by_gene_node) != n_genes:
        raise ValueError(
            f"Expected {n_genes} gene entries in {ctx_path}['correlations']['by_gene'], "
            f"got {len(by_gene_node) if isinstance(by_gene_node, dict) else type(by_gene_node).__name__}"
        )

    gene_records: List[Dict[str, Any]] = []
    for gene_name in sorted(by_gene_node.keys()):
        g_entry = by_gene_node[gene_name]
        if not isinstance(g_entry, dict):
            raise TypeError(f"Expected dict for gene '{gene_name}' in by_gene")
        norm_g = {_normalize_model_key(k): v for k, v in g_entry.items() if isinstance(v, dict)}
        veh_vals: List[float] = []
        inh_vals: List[float] = []
        for mname in ("ProteinMPNN", "ESM-2", "ThermoMPNN"):
            if mname not in norm_g:
                raise KeyError(f"Model '{mname}' missing for gene '{gene_name}' in by_gene")
            src_g = f"{ctx_path}['correlations']['by_gene']['{gene_name}']['{mname}']"
            veh_vals.append(_require_float(norm_g[mname], "rho_vehicle", src_g))
            inh_vals.append(_require_float(norm_g[mname], "rho_hsp90i", src_g))
        gene_records.append(
            {
                "gene": gene_name,
                "vehicle": float(np.mean(veh_vals)),
                "hsp90i": float(np.mean(inh_vals)),
            }
        )

    data["fig8b"]["n_genes"] = n_genes
    data["fig8b"]["n_clusters"] = n_clusters_seen[0]
    data["fig8b"]["iqr_ratio"] = iqr_ratio
    data["fig8b"]["by_gene"] = gene_records

    print(
        f"[INFO] --auto-load refreshed Panel 8A (n_genes={n_genes}, n_clusters={n_clusters_seen[0]}, "
        f"median_iqr_ratio={iqr_ratio:.4f}, by_gene={len(gene_records)}) from: {tbl_path}, {ctx_path}"
    )
    return data


def load_fig8c_from_summary(data: Dict[str, Any], repo_root: Path, allow_fallback_demo: bool = False) -> Dict[str, Any]:
    """Load 5-model Tier 3 aggregate Spearman rho and p values from the summary CSV.

    Reads ONLY the aggregate file (never any per-variant SHP2 CSV; CC-BY-NC-ND 4.0).
    """
    candidates = [
        repo_root / "results" / "aggregate" / "tier3_saprot_esmif1_summary.csv",
        repo_root / "results" / "tier3_saprot_esmif1_summary.csv",
    ]
    csv_path = next((p for p in candidates if p.is_file()), None)
    if csv_path is None:
        if allow_fallback_demo:
            print("[WARN] --allow-fallback-demo: tier3 summary CSV missing; using embedded 5-model DATA.", file=sys.stderr)
            return data
        raise FileNotFoundError(f"Tier 3 summary CSV not found in {candidates}")
    import csv as _csv
    rows = list(_csv.DictReader(csv_path.open(newline="", encoding="utf-8")))
    by_ds: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in rows:
        ds = r["dataset"].strip()
        m = MODEL_KEY_MAP.get(r["model"].strip())
        if m is None:
            continue
        by_ds.setdefault(ds, {})[m] = {
            "activity": float(r["rho_activity"]),
            "activity_p": float(r["p_activity"]),
            "stability": float(r["rho_stability"]),
            "stability_p": float(r["p_stability"]),
        }
    enzymes = []
    for ds, display, n, subtitle in [
        ("BglB", "BglB", 78, r"apparent $T_{\mathrm{m}}$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$"),
        ("SHP2", "SHP2 PTP", 87, r"urea $\Delta G$ & $k_{\mathrm{cat}}/K_{\mathrm{M}}$"),
    ]:
        dvals = by_ds.get(ds, {})
        if not all(m in dvals for m in MODEL_ORDER_5):
            if allow_fallback_demo:
                return data
            raise KeyError(f"Missing model rows in {csv_path} for dataset {ds}: found {sorted(dvals)}")
        enzymes.append({
            "name": display,
            "n": n,
            "subtitle": subtitle,
            "assays": [
                {
                    "label": "Activity",
                    "values": {m: dvals[m]["activity"] for m in MODEL_ORDER_5},
                    "p_values": {m: dvals[m]["activity_p"] for m in MODEL_ORDER_5},
                    "raw_key": "activity",
                },
                {
                    "label": "Stability",
                    "values": {m: dvals[m]["stability"] for m in MODEL_ORDER_5},
                    "p_values": {m: dvals[m]["stability_p"] for m in MODEL_ORDER_5},
                    "raw_key": "stability",
                },
            ],
        })
    data["fig8c"] = {"models": list(MODEL_ORDER_5), "enzymes": enzymes}
    print(f"[INFO] --auto-load refreshed Panel 8C (5 models x 2 enzymes x 2 readouts) from: {csv_path}")
    return data


def _significance_stars(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# =============================================================================
# TOP DIPTYCH: Unlettered HSP90 Conceptual Header (left) + Panel C SHP2 (right)
# =============================================================================
def draw_panel_a(
    ax: mpl.axes.Axes,
    d: Dict[str, Any],
    asset_path: Path,
) -> None:
    ax.set_axis_off()

    # Full-width axes aspect ratio in physical figure coordinates (~174 mm x 56 mm -> ~3.1)
    # Keep artwork at exact aspect="equal" (zero distortion) inside pure-white matted canvas.
    fig = ax.figure
    pos = ax.get_position()
    fig_w_in, fig_h_in = fig.get_size_inches()
    ax_w_in = pos.width * fig_w_in
    ax_h_in = pos.height * fig_h_in
    ax_aspect = ax_w_in / max(ax_h_in, 1e-6)

    if asset_path.is_file():
        img = load_clean_white_asset(asset_path, white_threshold=248)
        h_px, w_px = img.shape[:2]
        img_aspect = w_px / float(h_px)  # 2720 / 1530 = 1.7778

        # Map y to [0.0, 1.0] and x to [0.0, ax_aspect] so aspect="equal" fills the exact axes box.
        # Place the diptych so its central white gutter (0.50 of image width) lands right on x = 0.50 * ax_aspect.
        # Slightly scale image height to 0.90 of axes height (y in [0.015, 0.915]) to reserve crisp top white band.
        img_h = 0.90
        img_w = img_h * img_aspect
        img_y0 = 0.015
        img_y1 = img_y0 + img_h
        img_x0 = 0.50 * ax_aspect - 0.50 * img_w
        img_x1 = img_x0 + img_w

        ax.imshow(
            img,
            extent=[img_x0, img_x1, img_y0, img_y1],
            interpolation="lanczos",
            aspect="equal",
            zorder=0,
        )
        ax.set_xlim(0.0, ax_aspect)
        ax.set_ylim(0.0, 1.0)
    else:
        ax.set_xlim(0.0, ax_aspect)
        ax.set_ylim(0.0, 1.0)
        ax.add_patch(
            FancyBboxPatch(
                (0.02, 0.08),
                0.96,
                0.82,
                boxstyle="round,pad=0.015",
                fc=NC_PALETTE["card_bg"],
                ec=NC_PALETTE["muted"],
                ls="--",
                lw=0.8,
                transform=ax.transAxes,
            )
        )
        ax.text(
            0.5,
            0.5,
            f"Missing editorial asset: {asset_path.name}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.2,
            color=NC_PALETTE["muted"],
        )

    # Vertical dashed divider cleanly in the central pure-white gutter (x = 0.50)
    ax.plot(
        [0.50, 0.50],
        [0.03, 0.98],
        transform=ax.transAxes,
        color=NC_PALETTE["muted"],
        linestyle="--",
        linewidth=0.85,
        alpha=0.70,
        zorder=2,
    )

    # --- Top-left unlettered conceptual header directly above Panel A ---
    ax.text(
        0.24,
        0.985,
        r"$\mathbf{A}$  In-cell HSP90 chaperone buffering",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color=NC_PALETTE["ink"],
        zorder=4,
    )

    # Left-margin sub-labels (strictly in reserved pure-white left margin beside cell)
    ax.text(
        0.218,
        0.67,
        "Vehicle:\nbuffered",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["ESM-2"],
        linespacing=1.18,
        zorder=4,
    )
    ax.plot(
        [0.228, 0.268],
        [0.67, 0.67],
        transform=ax.transAxes,
        color=PALETTE["ESM-2"],
        linewidth=0.85,
        linestyle="-",
        alpha=0.75,
        zorder=3,
    )

    ax.text(
        0.218,
        0.29,
        "+HSP90i:\nstability\nunmasked",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=NC_PALETTE["fusion"],
        linespacing=1.18,
        zorder=4,
    )
    ax.plot(
        [0.228, 0.268],
        [0.29, 0.29],
        transform=ax.transAxes,
        color=NC_PALETTE["fusion"],
        linewidth=0.85,
        linestyle="-",
        alpha=0.75,
        zorder=3,
    )

    # --- Top-right Panel C header (SHP2 construct mismatch, matching set_panel_title style) ---
    ax.text(
        0.525,
        0.985,
        r"$\mathbf{B}$  In vitro purified SHP2 construct mismatch",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=NC_PALETTE["ink"],
        zorder=4,
    )

    # Right-side sub-labels (strictly in reserved pure-white right margin beside SHP2 complexes)
    ax.text(
        0.74,
        0.68,
        "Full-length PTPN11\n(autoinhibited:\nN-SH2/C-SH2 + PTP)",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        linespacing=1.18,
        zorder=4,
    )

    ax.text(
        0.74,
        0.25,
        "Isolated SHP2 PTP\n(247–517, open cleft)",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.9,
        color=NC_PALETTE["ink"],
        linespacing=1.18,
        zorder=4,
    )

    # Right-middle pure-white pocket: crisp editorial pill (aggregate rho only; zero per-variant SHP2 data)
    pill_text = f"n = {d['n_shared']} shared variants · aggregate ρ = +{d['spearman_rho']:.3f}"
    ax.text(
        0.755,
        0.47,
        pill_text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=NC_PALETTE["fusion"],
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.35",
            facecolor=NC_PALETTE["fusion_tint"],
            edgecolor=NC_PALETTE["fusion"],
            linewidth=0.95,
        ),
        zorder=5,
    )


# =============================================================================
# PANEL A (bottom-left): Expanded HSP90i Slopegraph (10 genes + 3 bold means)
# =============================================================================
def draw_panel_b(ax: mpl.axes.Axes, d: Dict[str, Any]) -> None:
    ax.set_title(
        "HSP90 inhibition unmasks stability signal",
        loc="left",
        fontsize=7.8,
        pad=4.5,
        color=NC_PALETTE["ink"],
    )

    # Expanded slopegraph occupies left ~46% of panel; compact callouts occupy right ~54%
    x_veh = 0.0
    x_inh = 1.0
    ax.set_xlim(-0.22, 2.72)
    ax.set_ylim(-0.16, 0.67)

    # Subtle grey shading for +HSP90i half of slopegraph
    ax.axvspan(0.50, 1.14, color=NC_PALETTE["card_bg"], alpha=0.90, zorder=0)

    # Vertical condition guides and y=0 baseline
    ax.axvline(x_veh, color=NC_PALETTE["border"], lw=0.75, zorder=1)
    ax.axvline(x_inh, color=NC_PALETTE["border"], lw=0.75, zorder=1)
    ax.axhline(0.0, color=NC_PALETTE["muted"], lw=0.6, linestyle="--", alpha=0.55, zorder=1)

    # Horizontal gridlines
    ax.yaxis.grid(True, linestyle=":", linewidth=0.55, color=NC_PALETTE["border"], zorder=0)
    ax.set_axisbelow(True)

    # 10 individual Tier 2 genes as faint light-grey connecting lines behind bold model means
    for g in d["by_gene"]:
        ax.plot(
            [x_veh, x_inh],
            [g["vehicle"], g["hsp90i"]],
            color="#666666",
            alpha=0.25,
            lw=0.7,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            [x_veh, x_inh],
            [g["vehicle"], g["hsp90i"]],
            s=7.5,
            color="#666666",
            alpha=0.25,
            edgecolors="none",
            zorder=2,
        )

    # Visual x-offset to cleanly separate the 3 overlapping model means and endpoints
    categorical_dx = {
        "ProteinMPNN": 0.0,
        "ESM-2": -0.048,
        "ThermoMPNN": 0.048,
    }

    # Plot 3 bold model means with distinct linestyles for color + grayscale separation
    for m in d["models"]:
        st = MODEL_STYLE[m["name"]]
        color = st["color"]
        marker = st["marker"]
        ls = st["linestyle"]
        dx = categorical_dx.get(m["name"], 0.0)
        ax.plot(
            [x_veh + dx, x_inh + dx],
            [m["vehicle"], m["hsp90i"]],
            color=color,
            linestyle=ls,
            lw=2.1,
            solid_capstyle="round",
            zorder=4,
        )
        ax.scatter(
            [x_veh + dx, x_inh + dx],
            [m["vehicle"], m["hsp90i"]],
            s=30,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=5,
        )

    # Compact, non-overlapping 3-block color-coded callouts strictly inside Panel A
    block_centers_y = [0.525, 0.345, 0.165]
    x_swatch = 1.24
    x_text = 1.34

    for m, y_mid in zip(d["models"], block_centers_y):
        st = MODEL_STYLE[m["name"]]
        color = st["color"]
        text_color = st["text_color"]
        marker = st["marker"]

        ax.scatter(
            [x_swatch],
            [y_mid + 0.044],
            s=22,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
        line1 = f"{m['name']} {m['vehicle']:.3f}→{m['hsp90i']:.3f}"
        line2 = f"Δρ +{m['delta_10g']:.3f} ({m['pos_10g']}, p={m['p_10g']:.3f})"
        line3 = f"5c +{m['delta_5c']:.3f} ({m['pos_5c']}, p={m['p_5c']:.4f})"

        ax.text(
            x_text,
            y_mid + 0.044,
            line1,
            color=text_color,
            fontsize=6.9,
            fontweight="bold",
            ha="left",
            va="center",
        )
        ax.text(
            x_text,
            y_mid - 0.002,
            line2,
            color=text_color,
            fontsize=6.9,
            ha="left",
            va="center",
        )
        ax.text(
            x_text,
            y_mid - 0.048,
            line3,
            color=text_color,
            fontsize=6.9,
            ha="left",
            va="center",
        )

    # Clean subtitle/note inside bottom whitespace of Panel A
    note_text = (
        f"{d['n_genes']} Tier 2 genes ({d['n_clusters']} clusters) · "
        f"median IQR ratio = {d['iqr_ratio']:.2f}"
    )
    ax.text(
        0.50,
        -0.145,
        note_text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=6.9,
        color=NC_PALETTE["muted"],
    )

    ax.set_xticks([x_veh, x_inh])
    ax.set_xticklabels(["Vehicle", "+HSP90i"], fontsize=7.2, fontweight="bold", color=NC_PALETTE["ink"])
    ax.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_ylabel("Abundance Spearman ρ", fontsize=7.6, labelpad=2.5)
    ax.spines["bottom"].set_bounds(-0.22, 1.14)


# =============================================================================
# PANEL B (bottom-right): Purified in vitro enzymes (grouped bars)
# =============================================================================
def draw_panel_c(ax: mpl.axes.Axes, d: Dict[str, Any]) -> None:
    set_panel_title(
        ax,
        "C",
        "Purified in vitro enzymes",
        pad=4.5,
        fontsize=7.8,
    )

    models = d["models"]
    assert models == MODEL_ORDER_5, f"Unexpected Panel C model order: {models}"
    bar_w = 0.165
    offsets = [-0.36, -0.18, 0.0, 0.18, 0.36]
    group_centers = [0.0, 1.18, 2.66, 3.84]
    divider_x = 1.92

    ax.set_xlim(-0.56, 4.40)
    ax.set_ylim(-0.38, 0.98)

    ax.yaxis.grid(True, linestyle=":", linewidth=0.55, color=NC_PALETTE["border"], zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color=NC_PALETTE["ink"], linewidth=0.75, zorder=3)
    ax.axvline(divider_x, ymax=0.82, color=NC_PALETTE["muted"], linestyle="--", linewidth=0.8, alpha=0.70, zorder=2)

    assay_flat = []
    for enz in d["enzymes"]:
        for assay in enz["assays"]:
            assay_flat.append(assay)

    for g_idx, (gx, assay) in enumerate(zip(group_centers, assay_flat)):
        for m_idx, (mname, dx) in enumerate(zip(models, offsets)):
            val = float(assay["values"][mname])
            pval = assay.get("p_values", {}).get(mname)
            st = MODEL_STYLE[mname]
            x_pos = gx + dx

            if abs(val) < 1e-6:
                ax.plot(
                    [x_pos - bar_w * 0.42, x_pos + bar_w * 0.42],
                    [0.0, 0.0],
                    color=st["color"],
                    lw=2.0,
                    solid_capstyle="butt",
                    zorder=4,
                )
            else:
                ax.bar(
                    x_pos,
                    val,
                    width=bar_w,
                    color=st["color"],
                    edgecolor=st["edge"],
                    linewidth=0.35,
                    zorder=3,
                )

            lbl = f"{val:+.2f}".replace("-", "\u2212") + _significance_stars(pval)
            # Tall positive bars: vertical label inside the bar near the top (prevents
            # collision with the enzyme group headers above the 0.98 y-limit). Short or
            # negative bars: label outside the bar tip.
            if val > 0.40:
                y_lbl, va = val - 0.028, "top"
                lbl_color = "white" if mname in ("ESM-2", "ProteinMPNN") else NC_PALETTE["ink"]
            elif val > 0.0:
                y_lbl, va = val + 0.022, "bottom"
                lbl_color = st["text_color"]
            elif val < 0.0:
                if val <= -0.17:
                    # Deep bar: extend upward inside the bar without crossing y = 0
                    y_lbl, va = val + 0.012, "bottom"
                    lbl_color = "white" if mname in ("ESM-2", "ProteinMPNN") else NC_PALETTE["ink"]
                else:
                    # Shallow negative bar: place colored label below tip to prevent white-on-white clipping
                    y_lbl, va = val - 0.022, "top"
                    lbl_color = st["text_color"]
            else:
                y_lbl, va = 0.022, "bottom"
                lbl = "0.00"
                lbl_color = st["text_color"]
            ax.text(
                x_pos,
                y_lbl,
                lbl,
                ha="center",
                va=va,
                rotation=90,
                fontsize=6.9,
                fontweight="bold",
                color=lbl_color,
                zorder=5,
            )

    enz_centers = [0.59, 3.25]
    for enz, cx in zip(d["enzymes"], enz_centers):
        ax.text(
            cx,
            0.955,
            f"{enz['name']} (n = {enz['n']})",
            ha="center",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color=NC_PALETTE["ink"],
        )
        ax.text(
            cx,
            0.875,
            enz["subtitle"],
            ha="center",
            va="top",
            fontsize=6.9,
            color=NC_PALETTE["muted"],
        )

    ax.set_xticks(group_centers)
    ax.set_xticklabels([a["label"] for a in assay_flat], fontsize=7.1, color=NC_PALETTE["ink"])
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Spearman ρ", fontsize=7.6, labelpad=2.0)

    legend_handles = [
        Patch(facecolor=MODEL_STYLE[m]["color"], edgecolor=MODEL_STYLE[m]["edge"], linewidth=0.4, label=m)
        for m in models
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.145),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.2,
        handletextpad=0.35,
        columnspacing=0.90,
    )


# =============================================================================
# FIGURE ASSEMBLY & CLI
# =============================================================================
def build_figure(data: Dict[str, Any], asset_path: Path) -> mpl.figure.Figure:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 148.0 * MM_TO_INCH))

    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[0.86, 1.00],
        width_ratios=[1.05, 1.05],
        left=0.072,
        right=0.978,
        bottom=0.118,
        top=0.968,
        hspace=0.22,
        wspace=0.30,
    )

    ax_a = fig.add_subplot(gs[0, :])
    # Expand top diptych cleanly across full editorial width (no y-axis spine/ticks)
    pa = ax_a.get_position()
    ax_a.set_position([0.025, pa.y0, 0.950, pa.height])

    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_a, data["fig8a_context"], asset_path)
    draw_panel_b(ax_b, data["fig8b"])
    draw_panel_c(ax_c, data["fig8c"])
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Nature Communications Fig. 8 (183 x 148 mm, PDF + PNG + graycheck)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="figures/final/08_biological",
        help="Output path stem without extension (default: figures/final/08_biological).",
    )
    parser.add_argument(
        "--asset-8bio",
        type=str,
        default="figures/assets/fig8_biology_v3.jpg",
        help="Path to top biological context diptych asset (default: figures/assets/fig8_biology_v3.jpg).",
    )
    parser.add_argument(
        "--auto-load",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-load Panel 8A aggregates & per-gene slopes from results/hsp90i_context.json and "
            "results/hsp90i_table_s8.json (default: True; use --no-auto-load to disable)."
        ),
    )
    parser.add_argument(
        "--allow-fallback-demo",
        action="store_true",
        help="Allow falling back to embedded DATA if results/hsp90i_*.json files or keys are missing.",
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Optional repository root override for --auto-load and relative asset/output paths.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.repo_root).resolve() if args.repo_root else get_repo_root(Path(__file__))
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path

    asset_path = Path(args.asset_8bio)
    if not asset_path.is_absolute():
        asset_path = root / asset_path

    data = copy.deepcopy(DATA)
    if args.auto_load:
        data = load_data_from_repo(
            data,
            root,
            allow_fallback_demo=args.allow_fallback_demo,
        )
        data = load_fig8c_from_summary(
            data,
            root,
            allow_fallback_demo=args.allow_fallback_demo,
        )

    fig = build_figure(data, asset_path=asset_path)
    save_nature_figure(fig, out_path, expected_width_mm=183.0, check_gray=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
