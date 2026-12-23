#!/usr/bin/env python3
"""Aggregate Tier 3 (BglB n=78 public; SHP2 n=87 strictly private) metrics across all available models.

Privacy guarantee (CC-BY-NC-ND 4.0):
  - Reads SHP2 per-variant scores strictly from local gitignored `data/private_shp2/scores/`.
  - Writes ONLY aggregate rank-correlation and AUROC statistics (zero per-variant rows or IDs).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

MODELS = [
    ("esm2_650m", "ESM-2 650M"),
    ("esmc_600m", "ESM-C 600M"),
    ("saprot_650m", "SaProt-650M"),
    ("gemme", "GEMME"),
    ("vespag", "VespaG"),
    ("mpnn", "ProteinMPNN"),
    ("esmif1", "ESM-IF1"),
    ("thermompnn", "ThermoMPNN"),
    ("foldx5", "FoldX 5.1"),
]

VARIANT_RE = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{1,4}[ACDEFGHIKLMNPQRSTVWY]\b")


def load_csv_map(path: Path, key_col: str, val_cols: List[str]) -> Dict[str, Tuple[float, ...]]:
    out: Dict[str, Tuple[float, ...]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            k = (row.get(key_col) or "").strip()
            if not k:
                continue
            vals = []
            ok = True
            for c in val_cols:
                raw = row.get(c)
                if raw is None or raw == "":
                    ok = False
                    break
                try:
                    v = float(raw)
                except ValueError:
                    ok = False
                    break
                if not math.isfinite(v):
                    ok = False
                    break
                vals.append(v)
            if ok:
                out[k] = tuple(vals)
    return out


def auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U exact rank formula
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    s_sorted = y_score[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    r_pos = float(np.sum(ranks[y_true == 1]))
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return (r_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def eval_dataset(
    dataset_name: str,
    obs_csv: Path,
    score_dir: Path,
    ab_col: str,
    act_col: str,
    variant_col: str = "variant",
) -> List[Dict[str, object]]:
    if not obs_csv.exists():
        return []
    obs = load_csv_map(obs_csv, variant_col, [ab_col, act_col])
    if not obs:
        return []
    all_ab = np.array([v[0] for v in obs.values()], dtype=float)
    all_ac = np.array([v[1] for v in obs.values()], dtype=float)
    q_ab = float(np.quantile(all_ab, 0.80))
    q_ac = float(np.quantile(all_ac, 0.80))

    rows: List[Dict[str, object]] = []
    for model_key, display_name in MODELS:
        sc_path = score_dir / f"{model_key}_{dataset_name}.csv"
        if not sc_path.exists():
            continue
        sc = load_csv_map(sc_path, variant_col, ["score"])
        common = sorted(set(obs).intersection(sc))
        if len(common) < 5:
            continue
        ab = np.array([obs[v][0] for v in common], dtype=float)
        ac = np.array([obs[v][1] for v in common], dtype=float)
        sv = np.array([sc[v][0] for v in common], dtype=float)
        dual = ((ab >= q_ab) & (ac >= q_ac)).astype(int)

        r_ab = spearmanr(sv, ab)
        r_ac = spearmanr(sv, ac)
        auc = auroc_binary(dual, sv)
        rows.append(
            {
                "dataset": dataset_name,
                "model": model_key,
                "display_name": display_name,
                "n_variants": len(common),
                "n_dual_p80": int(np.sum(dual)),
                "rho_stability": round(float(r_ab.statistic), 5),
                "p_stability": float(f"{float(r_ab.pvalue):.4e}"),
                "rho_activity": round(float(r_ac.statistic), 5),
                "p_activity": float(f"{float(r_ac.pvalue):.4e}"),
                "auroc_dual_p80": round(float(auc), 5) if math.isfinite(auc) else None,
            }
        )
    return rows


def detect_cols(csv_path: Path) -> Tuple[str, str]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        cols = csv.DictReader(fh).fieldnames or []
    ab = next((c for c in ("stability", "tm", "abundance", "expr", "ddg_exp") if c in cols), None)
    ac = next((c for c in ("activity", "kcat_km", "catalytic", "func") if c in cols), None)
    if not ab or not ac:
        raise ValueError(f"Could not infer stability/activity columns from {csv_path}: {cols}")
    return ab, ac


def run_selftest() -> int:
    rng = np.random.default_rng(20261126)
    y_true = np.array([0, 0, 0, 1, 1], dtype=int)
    y_score = np.array([0.1, 0.2, 0.3, 0.8, 0.9], dtype=float)
    auc = auroc_binary(y_true, y_score)
    assert abs(auc - 1.0) < 1e-12, f"Expected AUROC=1.0, got {auc}"
    # Privacy regex test
    sample_row = json.dumps({"dataset": "SHP2", "model": "esmc_600m", "n_variants": 87, "rho_activity": 0.412})
    assert VARIANT_RE.search(sample_row) is None
    _ = rng.normal(size=10)
    print("PASS: 84_aggregate_tier3_unified.py selftest passed (AUROC exact, privacy regex verified).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified Tier 3 (BglB + private SHP2 aggregate-only) summary.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out-csv", type=Path, default=Path("results/aggregate/tier3_unified_summary.csv"))
    ap.add_argument("--out-json", type=Path, default=Path("results/aggregate/tier3_unified_summary.json"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    root = args.root.resolve()
    all_rows: List[Dict[str, object]] = []

    bglb_obs = root / "data" / "processed" / "tier3_BglB_only.csv"
    if bglb_obs.exists():
        ab_c, ac_c = detect_cols(bglb_obs)
        all_rows.extend(eval_dataset("BglB", bglb_obs, root / "results" / "scores", ab_c, ac_c))

    shp2_obs = root / "data" / "private_shp2" / "tier3_SHP2_private.csv"
    if not shp2_obs.exists():
        cand = list((root / "data" / "private_shp2").glob("*SHP2*.csv")) if (root / "data" / "private_shp2").exists() else []
        shp2_obs = cand[0] if cand else shp2_obs
    if shp2_obs.exists():
        ab_c, ac_c = detect_cols(shp2_obs)
        all_rows.extend(eval_dataset("SHP2", shp2_obs, root / "data" / "private_shp2" / "scores", ab_c, ac_c))

    # Strict privacy assertion: zero variant-like tokens in serialized output
    serialized = json.dumps(all_rows)
    if VARIANT_RE.search(serialized):
        raise RuntimeError("PRIVACY ABORT: Variant-like token detected in aggregate Tier 3 output!")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset", "model", "display_name", "n_variants", "n_dual_p80",
        "rho_stability", "p_stability", "rho_activity", "p_activity", "auroc_dual_p80",
    ]
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    args.out_json.write_text(json.dumps({"rows": all_rows, "privacy_mode": "aggregate_only"}, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_rows)} aggregate Tier 3 rows -> {args.out_csv} & {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
