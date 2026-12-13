#!/usr/bin/env python3
"""Sensitivity of the four-paradigm contrasts on the 18 chains <= 1,022 aa.

The six long chains are where ESM-IF1 degrades; they are also intrinsically hard
for every model (ESM-2 protein-weighted DP-P@24 = 0.021 there), so the pooled
comparison could hide either a floor effect or a long-chain-driven deficit.  This
script repeats the single-model and E1-E6 contrasts on the 18 short chains
(13 clusters, df = 12) using the existing score matrices.

Writes results/four_paradigm_short18.json.
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics
from pathlib import Path

from scipy import stats as sps

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results" / "four_paradigm_short18.json"
LONG = {"EGFR", "ERBB2", "MET", "RET", "SOS1", "SOS2"}
N_BOOT = 10000

spec = importlib.util.spec_from_file_location("fp57", HERE / "code" / "57_four_paradigm_stats.py")
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

MODELS = ("esm2", "saprot", "if1", "thermo", "mpnn")


def contrast(delta, cl, seed=fp.SEED):
    """Paired cluster-level contrast: t interval, bootstrap-t interval, wild p."""
    means = [statistics.mean(delta[g] for g in mem) for mem in cl.values()]
    est = statistics.mean(means)
    k = len(means)
    se = statistics.stdev(means) / math.sqrt(k)
    tcrit = sps.t.ppf(.975, k - 1)
    rng = random.Random(seed)
    resid = [m - est for m in means]
    obs = est / se if se else 0.0
    hits = 0
    tstars = []
    for _ in range(N_BOOT):
        sample = [est + rng.choice((-1.0, 1.0)) * r for r in resid]
        sd = statistics.stdev(sample) / math.sqrt(k)
        t = (statistics.mean(sample) - est) / sd if sd else 0.0
        tstars.append(abs(t))
        if abs(t) >= abs(obs):
            hits += 1
    q = sorted(tstars)[int(0.95 * len(tstars)) - 1]
    return {
        "estimate_pp": 100 * est,
        "ci_t_pp": [100 * (est - tcrit * se), 100 * (est + tcrit * se)],
        "ci_boot_t_pp": [100 * (est - q * se), 100 * (est + q * se)],
        "se_pp": 100 * se,
        "p_wild": hits / N_BOOT,
        "p_non_sup_005": float(sps.t.cdf((est - .05) / se, k - 1)),
        "n_clusters": k,
    }


def main() -> int:
    data = fp.load()
    genes = sorted(g for g in data if g not in LONG)
    cl = fp.clusters(genes, 14)
    out = {"genes": genes, "n_proteins": len(genes), "n_clusters": len(cl),
           "clusters": {c: mem for c, mem in cl.items()},
           "n_variants": sum(len(data[g]["keys"]) for g in genes)}

    single = {}
    for m in MODELS:
        vals = {}
        for g in genes:
            sel = sorted(data[g]["keys"], key=lambda x: (-data[g]["scores"][m][x], x))[:fp.B]
            vals[g] = fp.dp(sel, data[g]["dual"])
        single[m] = vals
    out["single"] = {m: {"dp_p13": fp.cw(v, cl)} for m, v in single.items()}

    out["configs"] = {}
    for name, models in fp.CONFIGS.items():
        vals = {}
        for g in genes:
            vals[g] = fp.dp(fp.top_rrf(data[g], models), data[g]["dual"])
        out["configs"][name] = {
            "models": list(models),
            "dp_p13": fp.cw(vals, cl),
            "vs_esm2": contrast({g: vals[g] - single["esm2"][g] for g in genes}, cl),
            "vs_mstar": contrast({g: vals[g] - single["saprot"][g] for g in genes}, cl),
        }
    out["if1_vs_esm2"] = contrast({g: single["if1"][g] - single["esm2"][g] for g in genes}, cl)

    # Holm across E1-E6 on the one-sided non-superiority p
    rows = sorted(((n, c["vs_esm2"]["p_non_sup_005"]) for n, c in out["configs"].items()),
                  key=lambda x: x[1])
    k = len(rows)
    prev = 0.0
    for i, (n, p) in enumerate(rows):
        val = min(1.0, (k - i) * p)
        val = max(val, prev)
        prev = val
        out["configs"][n]["p_non_sup_holm"] = val
    rows_m = sorted(((n, c["vs_mstar"]["p_non_sup_005"]) for n, c in out["configs"].items()),
                    key=lambda x: x[1])
    prev = 0.0
    for i, (n, p) in enumerate(rows_m):
        val = min(1.0, (k - i) * p); val = max(val, prev); prev = val
        out["configs"][n]["p_non_sup_holm_mstar"] = val

    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "clusters"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
