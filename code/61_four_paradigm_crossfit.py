#!/usr/bin/env python3
"""50 x 50/50 cross-fit for the four-paradigm simplex (protocol amendment 2026-12-03).

Design (matches the 2-model cross-fit in code/52):
  * per protein, variants are split 50/50 at random (R = int(os.environ.get("FP_R", "50")) splits);
  * within-half percentile ranks are recomputed for all four paradigms;
  * the simplex weights are chosen on one half by cluster-weighted DP-P@24
    over all 24 proteins, and evaluated on the other half;
  * the ESM-2-only rule (weights 1,0,0,0) and SaProt-650M-only rule (weights 0,1,0,0)
    are evaluated on the identical half as the matched half-library baselines;
  * both directions (A->B, B->A) are averaged, giving 100 held-out evaluations;
  * dual-positive labels are the fixed full-protein P80 labels.

Writes results/four_paradigm_crossfit.json.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np
from scipy import stats as sps

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    __import__("os").environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results" / "four_paradigm_crossfit.json"

# reuse the exact data loading and cluster definitions of code/57
spec = importlib.util.spec_from_file_location("fp57", HERE / "code" / "57_four_paradigm_stats.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

MODELS4 = ("esm2", "saprot", "if1", "thermo")
SEED = fp.SEED
R = int(os.environ.get("FP_R", "50"))
B = fp.B
ESM2_ONLY = (1.0, 0.0, 0.0, 0.0)
SAPROT_ONLY = (0.0, 1.0, 0.0, 0.0)


def pct_rank(x: np.ndarray) -> np.ndarray:
    n = x.size
    order = np.argsort(np.argsort(x))
    return order / (n - 1)


def main() -> int:
    data = fp.load()
    genes = sorted(data)
    cl14 = fp.clusters(genes, 14)
    cand = [tuple(x / 20 for x in w)
            for w in itertools.product(range(21), repeat=4) if sum(w) == 20]
    cand = np.asarray(cand, dtype=np.float32)          # (1771, 4)
    W = cand.T.copy()                                  # (4, 1771)
    esm_idx = int(np.flatnonzero((cand == np.asarray(ESM2_ONLY, dtype=np.float32)).all(1))[0])
    saprot_idx = int(np.flatnonzero((cand == np.asarray(SAPROT_ONLY, dtype=np.float32)).all(1))[0])

    # fixed per-protein inputs
    keys = {g: data[g]["keys"] for g in genes}
    dual = {g: np.array([k in data[g]["dual"] for k in keys[g]]) for g in genes}
    raw = {g: np.column_stack(
        [[data[g]["scores"][m][k] for k in keys[g]] for m in MODELS4]).astype(np.float32)
        for g in genes}

    gain = []
    gain_m = []
    chosen = np.zeros(len(cand))
    chosen_esm = 0
    for r in range(R):
        rng = np.random.default_rng(SEED + 7000 + r)
        dp = {h: {} for h in (0, 1)}
        for g in genes:
            n = len(keys[g])
            perm = rng.permutation(n)
            for h, idx in ((0, perm[:n // 2]), (1, perm[n // 2:])):
                P = raw[g][idx]
                Rk = np.column_stack([pct_rank(P[:, j]) for j in range(4)])
                lab = dual[g][idx]
                out = np.empty(len(cand), dtype=np.float32)
                for j0 in range(0, len(cand), 128):           # chunked for cache locality
                    j1 = min(j0 + 128, len(cand))
                    S = Rk @ W[:, j0:j1]
                    top = np.argpartition(-S, B - 1, axis=0)[:B]
                    out[j0:j1] = lab[top].sum(0) / B
                dp[h][g] = out                                # (1771,)
        for h_tr, h_ev in ((0, 1), (1, 0)):
            means = np.stack([np.mean(np.stack([dp[h_tr][g] for g in mem]), 0)
                              for mem in cl14.values()])       # (14, 1771)
            score = means.mean(0)
            best = int(np.argmax(score))
            chosen[best] += 1
            ev = np.stack([np.mean(np.stack([dp[h_ev][g] for g in mem]), 0)
                           for mem in cl14.values()]).mean(0)
            gain.append(float(ev[best] - ev[esm_idx]))
            gain_m.append(float(ev[best] - ev[saprot_idx]))
            if best == esm_idx:
                chosen_esm += 1

    gain = np.array(gain)
    n = len(gain)
    mean = float(gain.mean())
    se = float(gain.std(ddof=1) / math.sqrt(n))
    tcrit = float(sps.t.ppf(.975, n - 1))
    q1, q3 = np.quantile(gain, [0.25, 0.75])
    gm = np.array(gain_m)
    mean_m = float(gm.mean())
    out = {
        "generated_by": "code/61_four_paradigm_crossfit.py",
        "seed": SEED, "splits": R, "evaluations": n, "B": B,
        "candidates": len(cand), "step": 0.05,
        "heldout_gain_pp": 100 * mean,
        # dispersion of the gain across held-out evaluations.  This is NOT a
        # confidence interval: it is Monte Carlo variability over random splits,
        # and its width shrinks as R grows.
        "heldout_gain_sd_pp": 100 * float(gain.std(ddof=1)),
        "heldout_gain_iqr_pp": [100 * float(q1), 100 * float(q3)],
        "heldout_gain_sem95_pp": [100 * (mean - tcrit * se), 100 * (mean + tcrit * se)],
        "heldout_gain_se_pp": 100 * se,
        "interval_note": (f"sd/iqr/sem95 describe variability across the {n} held-out "
                          "evaluations (Monte Carlo over random 50/50 variant splits); "
                          "none of them is a cluster-level confidence interval"),
        "gains_pp": [100 * float(x) for x in gain],
        "fraction_splits_positive": float((gain > 0).mean()),
        "heldout_gain_vs_mstar_pp": 100 * mean_m,
        "heldout_gain_vs_mstar_sd_pp": 100 * float(gm.std(ddof=1)),
        "heldout_gain_vs_mstar_iqr_pp": [100 * float(np.quantile(gm, 0.25)), 100 * float(np.quantile(gm, 0.75))],
        "gains_vs_mstar_pp": (gm * 100.0).tolist(),
        "fraction_vs_mstar_positive": float((gm > 0).mean()),
        "fraction_vs_mstar_ge_5pp": float((gm >= 0.05).mean()),
        "fraction_esm2_only_chosen": chosen_esm / n,
        "weights_chosen_share": {str(tuple(round(float(x), 2) for x in cand[i])): float(chosen[i] / n)
                                 for i in np.argsort(-chosen)[:6]},
        "note": ("weights chosen by cluster-weighted DP-P@24 on one half of the variants "
                 "and evaluated on the other; gains_pp is vs ESM-2 (1,0,0,0) and "
                 "gains_vs_mstar_pp is vs SaProt-650M (0,1,0,0) on the same half"),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
