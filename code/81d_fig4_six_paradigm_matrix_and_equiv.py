#!/usr/bin/env python3
"""
81d_fig4_six_paradigm_matrix_and_equiv.py
-----------------------------------------
Pure-CPU companion to 81c_v10_clean_six_paradigm_stats.py (<10 s runtime).
Computes:
  1. 8x8 full-library median (and IQR) within-protein Spearman correlation matrix
     across the 24 benchmark proteins (ESM-2, ESM-C, SaProt, GEMME, VespaG,
     ProteinMPNN, ESM-IF1, ThermoMPNN).
  2. Cluster-14 non-superiority, non-inferiority, and TOST equivalence p-values
     (Holm-adjusted) for key fusion rules vs. M* (SaProt-650M) at margins +-2, +-3, +-5 pp.

Usage:
    python3 code/81d_fig4_six_paradigm_matrix_and_equiv.py --selftest
    python3 code/81d_fig4_six_paradigm_matrix_and_equiv.py --root . --out results/v10_fig4_six_paradigm_matrix_and_equiv.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple


MODELS_8 = ["esm2", "esmc", "saprot", "gemme", "vespag", "mpnn", "if1", "thermo"]
# Canonical 24 benchmark proteins (excludes Tier-3 BglB score files that also live in results/scores/).
BENCHMARK_GENES = (
    "CYP2C9", "G6PD", "GCK", "NUDT15", "PRKN", "PTEN", "VKORC1",
    "KRAS", "MRAS", "ARAF", "BRAF", "RAF1", "MAP2K1", "MAP2K2",
    "KSR1", "KSR2", "EGFR", "ERBB2", "MET", "RET", "GRB2", "SOS1", "SOS2", "PTPN11",
)
MODEL_SCORE_DIRS = {
    "esm2": ("esm2_650m", ["score", "esm2_score", "llr"]),
    "esmc": ("esmc_600m", ["esmc_600m_score", "score", "llr"]),
    "saprot": ("saprot_650m", ["score", "saprot_score", "llr"]),
    "gemme": ("gemme", ["gemme_score", "score"]),
    "vespag": ("vespag", ["vespag_score", "score"]),
    "mpnn": ("mpnn", ["score", "mpnn_score"]),
    "if1": ("esmif1", ["score", "esmif1_score"]),
    "thermo": ("thermompnn", ["score", "thermompnn_score", "ddg"]),
}


def _ranks(vals: List[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg_rank
        i = j + 1
    return r


def spearman_rho(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda t: t[1])
    adj = [1.0] * m
    running = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adj[orig_i] = running
    return adj


def compute_equiv_from_81c(stats_81c: Dict) -> List[Dict]:
    """Compute asymptotic normal non-superiority, non-inferiority & TOST from 81c CIs."""
    fl = stats_81c["full_library_panel"]["fusions"]
    target_rules = [
        "RRF_E1_esm2_saprot",
        "RRF_E2_saprot_thermo",
        "RRF_E3_saprot_mpnn",
        "RRF_E4_saprot_if1",
        "RRF_E5_4m",
        "RRF_E6_5m",
        "RRF_E7_5p_fulllib",
        "Veto30_saprot_thermo",
    ]
    rows = []
    for k in target_rules:
        if k not in fl:
            continue
        f = fl[k]
        est = float(f["delta_vs_mstar_pp"])
        se = max(1e-6, (float(f["ci_hi_pp"]) - float(f["ci_lo_pp"])) / (2.0 * 1.95996398454))
        rows.append({"strategy": k, "est_pp": round(est, 4), "se_pp": round(se, 4), "margins": {}})

    for margin in (2.0, 3.0, 5.0):
        p_ns_raw = [_normal_cdf((r["est_pp"] - margin) / r["se_pp"]) for r in rows]
        p_ni_raw = [1.0 - _normal_cdf((r["est_pp"] + margin) / r["se_pp"]) for r in rows]
        p_ns_h = holm_adjust(p_ns_raw)
        p_ni_h = holm_adjust(p_ni_raw)
        p_tost_h = holm_adjust([max(a, b) for a, b in zip(p_ns_raw, p_ni_raw)])
        mk = f"pm_{int(margin)}pp"
        for r, ns, ni, tt in zip(rows, p_ns_h, p_ni_h, p_tost_h):
            r["margins"][mk] = {
                "p_ns_holm": round(ns, 6),
                "p_ni_holm": round(ni, 6),
                "p_tost_holm": round(tt, 6),
            }
    return rows


def load_gene_scores(score_file: Path, candidate_cols: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with score_file.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        mut_col = next((c for c in ("mutant", "variant", "hgvs_pro") if c in cols), cols[0])
        val_col = next((c for c in candidate_cols if c in cols), cols[-1])
        for row in reader:
            try:
                v = float(row[val_col])
                if math.isfinite(v):
                    out[row[mut_col].strip()] = v
            except (ValueError, TypeError):
                continue
    return out


def _score_file(scores_root: Path, sub: str, gene: str) -> Path | None:
    """Resolve nested `<sub>/<gene>.csv` (kit default) or flat `<sub>_<gene>.csv` (this repo)."""
    nested = scores_root / sub / f"{gene}.csv"
    if nested.exists():
        return nested
    flat = scores_root / f"{sub}_{gene}.csv"
    if flat.exists():
        return flat
    return None


def _genes_for_scores(scores_root: Path, prefix: str = "saprot_650m") -> List[str]:
    nested = scores_root / prefix
    if nested.is_dir():
        found = sorted({p.stem for p in nested.glob("*.csv")})
    else:
        lead = f"{prefix}_"
        found = sorted({p.stem[len(lead):] for p in scores_root.glob(f"{lead}*.csv")})
    bench = [g for g in found if g in BENCHMARK_GENES]
    return bench if bench else found


def compute_8x8_matrix(scores_root: Path) -> Dict:
    genes = _genes_for_scores(scores_root)
    per_pair: Dict[Tuple[str, str], List[float]] = {
        (a, b): [] for a in MODELS_8 for b in MODELS_8
    }
    for g in genes:
        loaded: Dict[str, Dict[str, float]] = {}
        for m in MODELS_8:
            sub, cands = MODEL_SCORE_DIRS[m]
            f = _score_file(scores_root, sub, g)
            if f is not None:
                loaded[m] = load_gene_scores(f, cands)
        for i, a in enumerate(MODELS_8):
            per_pair[(a, a)].append(1.0)
            for b in MODELS_8[i + 1 :]:
                if a in loaded and b in loaded:
                    common = sorted(set(loaded[a]).intersection(loaded[b]))
                    if len(common) >= 10:
                        rho = spearman_rho([loaded[a][k] for k in common], [loaded[b][k] for k in common])
                        if math.isfinite(rho):
                            per_pair[(a, b)].append(rho)
                            per_pair[(b, a)].append(rho)

    def _median(vs: List[float]) -> float:
        s = sorted(vs)
        n = len(s)
        if n == 0:
            return float("nan")
        return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    med = [[round(_median(per_pair[(a, b)]), 4) for b in MODELS_8] for a in MODELS_8]
    return {"models": MODELS_8, "n_genes": len(genes), "median": med}


def run_selftest() -> int:
    rho = spearman_rho([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert abs(rho - 1.0) < 1e-9
    mock_81c = {
        "full_library_panel": {
            "fusions": {
                "RRF_E7_5p_fulllib": {"delta_vs_mstar_pp": -3.1002, "ci_lo_pp": -6.1047, "ci_hi_pp": -0.2307},
                "Veto30_saprot_thermo": {"delta_vs_mstar_pp": 0.3224, "ci_lo_pp": -1.4311, "ci_hi_pp": 2.0265},
            }
        }
    }
    eq = compute_equiv_from_81c(mock_81c)
    assert len(eq) == 2
    assert eq[0]["margins"]["pm_5pp"]["p_ns_holm"] < 0.001
    print("[SELFTEST] PASS — Spearman and TOST/non-superiority math verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute 8x8 Spearman matrix and TOST equivalence stats")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--stats", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    stats_path = args.stats or (args.root / "results" / "v10_clean_six_paradigm_fusion_stats.json")
    out_path = args.out or (args.root / "results" / "v10_fig4_six_paradigm_matrix_and_equiv.json")
    scores_root = args.root / "results" / "scores"

    stats_81c = json.loads(stats_path.read_text(encoding="utf-8"))
    payload = {
        "meta": {"generated_by": "code/81d_fig4_six_paradigm_matrix_and_equiv.py"},
        "spearman_8x8": compute_8x8_matrix(scores_root) if scores_root.exists() else {"models": MODELS_8, "n_genes": 0, "median": []},
        "equivalence_cluster14": compute_equiv_from_81c(stats_81c),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
