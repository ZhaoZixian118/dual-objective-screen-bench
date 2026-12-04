#!/usr/bin/env python3
"""QC for the new SaProt / ESM-IF1 score matrices.

Checks per-gene variant coverage against ESM-2, score finiteness, and
within-protein Spearman correlations (new model vs ESM-2 and vs abundance).
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
SCORES = HERE / "results" / "scores"
PROC = HERE / "data" / "processed" / "paired"


def load(f):
    return {r["variant"]: float(r["score"]) for r in csv.DictReader(open(f))}


def main():
    out = {}
    for pref in ("saprot_650m", "esmif1"):
        files = sorted(SCORES.glob(f"{pref}_*.csv"))
        rows = {}
        for f in files:
            g = f.stem[len(pref) + 1:]
            a = load(f)
            e = load(SCORES / f"esm2_650m_{g}.csv")
            keys = sorted(set(a) & set(e))
            vals = np.array([a[k] for k in keys])
            finite = bool(np.all(np.isfinite(vals)))
            rho = spearmanr([a[k] for k in keys], [e[k] for k in keys]).statistic
            # abundance correlation where paired table exists
            obs = {}
            for tier in ("T1", "T2"):
                p = PROC / f"{tier}_{g}.csv"
                if p.exists():
                    obs = {r["variant"]: float(r["score_abundance"])
                           for r in csv.DictReader(open(p))}
                    break
            ak = [k for k in keys if k in obs]
            rho_ab = (spearmanr([a[k] for k in ak], [obs[k] for k in ak]).statistic
                      if len(ak) > 2 else None)
            rows[g] = {"n": len(a), "n_esm": len(e), "n_common": len(keys),
                       "finite": finite, "rho_esm2": float(rho),
                       "rho_abundance": None if rho_ab is None else float(rho_ab)}
        out[pref] = rows
    print(json.dumps(out, indent=1))
    (HERE / "results" / "new_models_qc.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
