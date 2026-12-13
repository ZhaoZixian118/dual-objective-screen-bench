#!/usr/bin/env python3
"""72_copula_10k.py — Gaussian-copula top-set overlap null with 10,000 draws.

Parallel across proteins.  For each protein the ESM-2 and ThermoMPNN score
tables are intersected; the per-protein probability of zero top-k overlap is
estimated under a bivariate normal with that protein's observed Spearman rho.
The same draws give both k = 12 and k = 24.  Per-protein probabilities define
Poisson-binomial nulls for the number of zero-overlap proteins.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "results" / "scores"
OUT = ROOT / "results" / "copula_10k.json"
SEED = 20261126
N_DRAW = 10_000
CHUNK = 2000


def load_scores(path: Path) -> dict[str, float]:
    with open(path, newline="") as fh:
        return {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}


def one_gene(gene: str) -> dict:
    esm = load_scores(SCORES / f"esm2_650m_{gene}.csv")
    thm = load_scores(SCORES / f"thermompnn_{gene}.csv")
    keys = sorted(set(esm) & set(thm))
    if len(keys) < 500:
        return {}
    x = np.array([esm[v] for v in keys], dtype=np.float64)
    y = np.array([thm[v] for v in keys], dtype=np.float64)
    rho = float(stats.spearmanr(x, y)[0])
    n = len(keys)
    obs12 = int(len(set(np.argsort(-x)[:12]) & set(np.argsort(-y)[:12])) == 0)
    obs24 = int(len(set(np.argsort(-x)[:24]) & set(np.argsort(-y)[:24])) == 0)

    rng = np.random.default_rng(SEED + sum(map(ord, gene)))
    hit12 = hit24 = 0
    for _ in range(N_DRAW // CHUNK):
        z = rng.standard_normal((CHUNK, n, 2), dtype=np.float32)
        z[:, :, 1] = rho * z[:, :, 0] + math.sqrt(max(0.0, 1 - rho**2)) * z[:, :, 1]
        idx = np.arange(CHUNK)[:, None]
        pe = np.argpartition(z[:, :, 0], n - 24, axis=1)[:, -24:]
        pt = np.argpartition(z[:, :, 1], n - 24, axis=1)[:, -24:]
        ve = np.take_along_axis(z[:, :, 0], pe, axis=1)
        vt = np.take_along_axis(z[:, :, 1], pt, axis=1)
        # order the 24 candidates by score, descending; first 12 are the top-12
        oe = np.argsort(-ve, axis=1)
        ot = np.argsort(-vt, axis=1)
        pe12 = np.take_along_axis(pe, oe[:, :12], axis=1)
        pt12 = np.take_along_axis(pt, ot[:, :12], axis=1)
        for i in range(CHUNK):
            s24e, s24t = set(pe[i]), set(pt[i])
            hit24 += int(len(s24e & s24t) == 0)
            s12e, s12t = set(pe12[i]), set(pt12[i])
            hit12 += int(len(s12e & s12t) == 0)
    return {"gene": gene, "n": n, "rho": round(rho, 4),
            "obs12": obs12, "p12": hit12 / N_DRAW,
            "obs24": obs24, "p24": hit24 / N_DRAW}


def pb(p0s: list[float], observed: int) -> float:
    dist = np.array([1.0])
    for p in p0s:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[observed:].sum())


def main() -> None:
    genes = sorted(p.stem.replace("esm2_650m_", "") for p in SCORES.glob("esm2_650m_*.csv"))
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = [r for r in ex.map(one_gene, genes) if r]
    out = {"draws": N_DRAW, "seed": SEED, "per_gene": rows}
    for k in (12, 24):
        p0s = [r[f"p{k}"] for r in rows]
        observed = sum(r[f"obs{k}"] for r in rows)
        out[f"k{k}"] = {
            "n_proteins": len(p0s), "observed_zero": observed,
            "expected_zero": sum(p0s), "p0_mean": statistics.mean(p0s),
            "max_mc_se": max(math.sqrt(max(p * (1 - p), 1e-12) / N_DRAW) for p in p0s),
            "poisson_binomial_p": pb(p0s, observed),
        }
    OUT.write_text(json.dumps(out, indent=1))
    for k in (12, 24):
        r = out[f"k{k}"]
        print(f"k={k}: observed={r['observed_zero']} expected={r['expected_zero']:.3f} "
              f"p0mean={r['p0_mean']:.4f} maxSE={r['max_mc_se']:.5f} "
              f"p={r['poisson_binomial_p']:.3e}", flush=True)


if __name__ == "__main__":
    main()
