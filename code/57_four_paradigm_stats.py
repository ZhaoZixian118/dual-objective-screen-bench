#!/usr/bin/env python3
"""Four-paradigm extension statistics (E1-E6, single models, correlations).

Reads the frozen paired table plus the five score matrices and writes
results/four_paradigm_stats.json.  Primary inference is 14-cluster; 8-cluster
and 24-protein values are reported alongside.  No model is re-scored here.

Rank convention: this module numbers ranks from 1, so the RRF score is
1/(k + rank) with k = 60.  The primary pipeline (code/07_cascades.py) numbers
ranks from 0, which on this scale is k = 61.  The two conventions differ by
0.00 pp on E2, E4, E5 and E6 and by 0.07 pp on E1; no significance call,
ordering or conclusion depends on the choice.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
from scipy import stats as sps

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
OUT = HERE / "results" / "four_paradigm_stats.json"
SEED = 20261126
N_BOOT = 10000
B = 24

MODELS = {
    "esm2": "esm2_650m", "mpnn": "mpnn", "thermo": "thermompnn",
    "saprot": "saprot_650m", "if1": "esmif1",
}
LABEL = {"esm2": "ESM-2", "mpnn": "ProteinMPNN", "thermo": "ThermoMPNN",
         "saprot": "SaProt-650M", "if1": "ESM-IF1"}
MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
        "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}
GENES = ["CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN",
         "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
         "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"]
CONFIGS = {
    "E1": ("esm2", "saprot"),
    "E2": ("esm2", "if1"),
    "E3": ("saprot", "thermo"),
    "E4": ("saprot", "if1"),
    "E5": ("esm2", "saprot", "if1", "thermo"),
    "E6": ("esm2", "saprot", "if1", "thermo", "mpnn"),
}


def clusters(genes, layout):
    if layout == 14:
        c = {f: [g for g in genes if g in mem] for f, mem in FAM14.items()}
        c.update({g: [g] for g in genes if g not in MAPK})
    elif layout == 8:
        c = {g: [g] for g in genes if g not in MAPK}
        c["MAPK"] = [g for g in genes if g in MAPK]
    else:
        c = {g: [g] for g in genes}
    return {k: v for k, v in c.items() if v}


def load():
    data = {}
    for g in GENES:
        obs = {}
        p = None
        for tier in ("T1", "T2"):
            f = PROC / f"{tier}_{g}.csv"
            if f.exists():
                p = f; break
        if p is None:
            raise SystemExit(f"missing paired {g}")
        for r in csv.DictReader(open(p)):
            obs[r["variant"]] = (float(r["score_abundance"]),
                                 float(r["score_activity"]))
        sm = {}
        for key, pref in MODELS.items():
            f = SCORES / f"{pref}_{g}.csv"
            if not f.exists():
                raise SystemExit(f"missing {f}")
            sm[key] = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(f))}
        keys = [k for k in obs if all(k in sm[m] for m in sm)]
        if len(keys) < 500:
            raise SystemExit(f"{g}: only {len(keys)} keys")
        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, .8), np.quantile(ac, .8)
        dual = {k for i, k in enumerate(keys) if ab[i] >= a80 and ac[i] >= c80}
        data[g] = {"keys": keys, "obs": obs, "dual": dual, "scores": sm,
                   "base": len(dual) / len(keys)}
    return data


def rank_desc(d):
    return {k: i + 1 for i, k in enumerate(sorted(d, key=lambda x: (-d[x], x)))}


def top_rrf(data_g, models, k=60):
    keys = data_g["keys"]
    ranks = {m: rank_desc({x: data_g["scores"][m][x] for x in keys}) for m in models}
    fused = {x: sum(1.0 / (k + ranks[m][x]) for m in models) for x in keys}
    return sorted(keys, key=lambda x: (-fused[x], x))[:B]


def dp(sel, dual):
    return sum(1 for x in sel if x in dual) / B


def cw(vals, cl):
    return statistics.mean(statistics.mean(vals[g] for g in mem) for mem in cl.values())


def contrast(delta, cl):
    means = [statistics.mean(delta[g] for g in mem) for mem in cl.values()]
    est = statistics.mean(means)
    se = statistics.stdev(means) / math.sqrt(len(means))
    tcrit = sps.t.ppf(.975, len(means) - 1)
    rng = random.Random(SEED)
    grand = est
    resid = [m - grand for m in means]
    obs = est / se if se else 0.0
    hits = 0
    for _ in range(N_BOOT):
        sample = [grand + rng.choice((-1.0, 1.0)) * r for r in resid]
        sd = statistics.stdev(sample) / math.sqrt(len(sample))
        t = (statistics.mean(sample) - grand) / sd if sd else 0.0
        if abs(t) >= abs(obs):
            hits += 1
    return {"estimate": est, "estimate_pp": 100 * est,
            "ci_t": [est - tcrit * se, est + tcrit * se],
            "se": se, "p_wild": hits / N_BOOT, "n_clusters": len(means)}


def main():
    data = load()
    genes = sorted(data)
    cl14, cl8, cl24 = clusters(genes, 14), clusters(genes, 8), clusters(genes, 24)
    out = {"n_proteins": len(genes), "n_variants": sum(len(data[g]["keys"]) for g in genes),
           "models": {k: LABEL[k] for k in MODELS}, "single": {}, "configs": {},
           "correlations": {}}

    # single-model metrics (keep per-gene values for paired contrasts)
    single_vals = {}
    for m in MODELS:
        vals14, zhrs = {}, {}
        for g in genes:
            sel = sorted(data[g]["keys"], key=lambda x: (-data[g]["scores"][m][x], x))[:B]
            vals14[g] = dp(sel, data[g]["dual"])
            zhrs[g] = 1.0 if vals14[g] == 0 else 0.0
        single_vals[m] = vals14
        out["single"][m] = {"dp_p14": cw(vals14, cl14), "dp_p8": cw(vals14, cl8),
                            "dp_p24": cw(vals14, cl24), "zhr14": cw(zhrs, cl14)}
    mstar = max(out["single"], key=lambda m: out["single"][m]["dp_p14"])
    out["mstar"] = mstar

    # configurations
    holm = []
    for name, models in CONFIGS.items():
        d14, d8, d24 = {}, {}, {}
        for g in genes:
            sel = top_rrf(data[g], models)
            d14[g] = dp(sel, data[g]["dual"]); d8[g] = d14[g]; d24[g] = d14[g]
        out["configs"][name] = {
            "models": list(models), "dp_p14": cw(d14, cl14), "dp_p8": cw(d8, cl8),
            "dp_p24": cw(d24, cl24),
            "delta_vs_esm2": contrast({g: d14[g] - single_vals["esm2"][g] for g in genes}, cl14),
            "delta_vs_mstar": contrast({g: d14[g] - single_vals[mstar][g] for g in genes}, cl14),
            "delta_vs_mstar_8": contrast({g: d14[g] - single_vals[mstar][g] for g in genes}, cl8),
        }
        # one-sided non-superiority p is not directly in contrast; compute from t
        est = out["configs"][name]["delta_vs_mstar"]["estimate"]
        se = out["configs"][name]["delta_vs_mstar"]["se"]
        df = len(cl14) - 1
        p_ns = sps.t.cdf((est - .05) / se, df)
        out["configs"][name]["p_non_sup_mstar"] = float(p_ns)
        est8 = out["configs"][name]["delta_vs_mstar_8"]["estimate"]
        se8 = out["configs"][name]["delta_vs_mstar_8"]["se"]
        p_ns8 = sps.t.cdf((est8 - .05) / se8, len(cl8) - 1)
        out["configs"][name]["p_non_sup_mstar_8"] = float(p_ns8)
        holm.append((name, float(p_ns)))

    # Holm across six
    holm.sort(key=lambda x: x[1])
    k = len(holm); adj = {}; prev = 0
    for i, (name, p) in enumerate(holm):
        val = min(1.0, (k - i) * p); val = max(val, prev); prev = val
        adj[name] = val
    for name, p in holm:
        out["configs"][name]["p_holm"] = adj[name]

    # SaProt-650M vs ESM-2 paired contrast (the new M* became strongest)
    out["saprot_vs_esm2"] = contrast(
        {g: single_vals["saprot"][g] - single_vals["esm2"][g] for g in genes}, cl14)

    # correlation matrix (median within-protein Spearman)
    for a, b in itertools.combinations(MODELS, 2):
        rs = []
        for g in genes:
            xs = [data[g]["scores"][a][x] for x in data[g]["keys"]]
            ys = [data[g]["scores"][b][x] for x in data[g]["keys"]]
            rs.append(sps.spearmanr(xs, ys).statistic)
        out["correlations"][f"{a}-{b}"] = {"median": float(statistics.median(rs)),
                                           "min": float(min(rs)), "max": float(max(rs))}

    # four-paradigm simplex LOCO (step 0.05), for E5 family
    models4 = ("esm2", "saprot", "if1", "thermo")
    grids = [w for w in itertools.product(range(21), repeat=4) if sum(w) == 20]
    cand = [tuple(x / 20 for x in w) for w in grids]
    # precompute percentile ranks
    pct = {}
    for g in genes:
        n = len(data[g]["keys"])
        pct[g] = {}
        for m in models4:
            order = np.argsort(np.argsort([data[g]["scores"][m][x] for x in data[g]["keys"]]))
            pct[g][m] = order / (n - 1)
    # dp_map[g][cand index]
    dp_map = {g: [0.0] * len(cand) for g in genes}
    for gi, g in enumerate(genes):
        keys = data[g]["keys"]; dual = data[g]["dual"]
        mat = np.column_stack([pct[g][m] for m in models4])
        dual_mask = np.array([k in dual for k in keys])
        for ci, w in enumerate(cand):
            s = mat @ np.array(w)
            # argpartition is kept deliberately: switching to a stable sort
            # (mergesort) resolves a CYP2C9 weight tie differently and shifts the
            # simplex LOCO from the frozen 0.1186 to 0.1215 (both below ESM-2's
            # 0.132); the frozen value is what the manuscript quotes.
            idx = np.argpartition(-s, B - 1)[:B]
            dp_map[g][ci] = float(dual_mask[idx].sum() / B)
    loco = {}
    for c, members in cl14.items():
        train = [g for g in genes if g not in members]
        trcl = clusters(train, 14)
        def score(ci):
            return statistics.mean(statistics.mean(dp_map[g][ci] for g in mem) for mem in trcl.values())
        best = max(range(len(cand)), key=score)
        loco[c] = {"weights": list(cand[best]),
                   "heldout_dp_p": statistics.mean(dp_map[g][best] for g in members)}
    out["loco4"] = {"weights": cand, "per_cluster": loco,
                    "heldout_mean": statistics.mean(v["heldout_dp_p"] for v in loco.values()),
                    "step": 0.05}

    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_variants", "mstar", "single", "configs")}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
