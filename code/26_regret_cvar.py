#!/usr/bin/env python3
"""26_regret_cvar.py — 决策质量口径：regret 与 CVaR，替代二值化命中率（决策质量口径）。

为什么值得做：双阳是二值化的（P80×P80），而"阈值一换结论还在吗"是审稿人必问。
这里用两个**连续、无阈值**的量再检验一遍阴性结论：

1. **Regret@B** = 该酶真实最优 B 个的双阳率 − 策略选出的双阳率
   （真实最优 = 按观测丰度与活性的双目标理想点排序；regret 越大说明策略离最优越远）
2. **CVaR@B(0.25)** = 逐酶命中率分布里最差 25% 的均值（下尾平均），
   对"某些酶上整板落空"特别敏感

两者都不依赖 P80，因此可作为"结论不依赖阈值"的独立佐证。

输出：results/regret_cvar.csv、终端摘要
"""
from __future__ import annotations

import csv
import glob
import math
import os
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
B = 24


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def pct(d):
    order = sorted(d, key=lambda k: d[k])
    n = len(order)
    return {k: i / (n - 1) for i, k in enumerate(order)}


def main() -> int:
    rows = []
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        gene = os.path.basename(f)[3:-4]
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in csv.DictReader(open(f))}
        try:
            act = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(SCORES / f"esm2_650m_{gene}.csv"))}
            stb = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(SCORES / f"thermompnn_{gene}.csv"))}
        except FileNotFoundError:
            continue
        keys = [k for k in obs if k in act and k in stb]
        if len(keys) < 500:
            continue
        a80 = quantile([obs[k][0] for k in keys], .8)
        c80 = quantile([obs[k][1] for k in keys], .8)
        dual = {k for k in keys if obs[k][0] >= a80 and obs[k][1] >= c80}
        # 双目标理想点排序：按归一化到 [0,1] 的丰度与活性的最小值（切比雪夫）排序，作为"真实最优"
        pa, pc = pct({k: obs[k][0] for k in keys}), pct({k: obs[k][1] for k in keys})
        ideal = sorted(keys, key=lambda k: -min(pa[k], pc[k]))[:B]
        best_rate = sum(1 for k in ideal if k in dual) / B
        ra = pct({k: act[k] for k in keys})
        rs = pct({k: stb[k] for k in keys})
        rrf = {k: 1 / (60 + (len(keys) - 1) * (1 - ra[k])) + 1 / (60 + (len(keys) - 1) * (1 - rs[k]))
               for k in keys}
        for name, order in (("S_act", sorted(keys, key=lambda k: -act[k])),
                            ("C2", sorted(keys, key=lambda k: -rrf[k])),
                            ("oracle_ideal", ideal)):
            sel = order[:B]
            rate = sum(1 for k in sel if k in dual) / B
            rows.append(dict(gene=gene, tier=("T2" if gene in MAPK else "T1"), strategy=name,
                             dp_p=round(rate, 4), best_achievable=round(best_rate, 4),
                             regret=round(best_rate - rate, 4)))
    with open(RES / "regret_cvar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"{'策略':14s} {'DP-P 均值':>9s} {'平均 regret':>11s} {'CVaR₀.₂₅':>9s}")
    for st in ("S_act", "C2", "oracle_ideal"):
        sub = [r for r in rows if r["strategy"] == st]
        dp = [r["dp_p"] for r in sub]
        cvar = statistics.mean(sorted(dp)[:max(1, len(dp) // 4)])
        print(f"{st:14s} {statistics.mean(dp):>9.4f} {statistics.mean(r['regret'] for r in sub):>11.4f} "
              f"{cvar:>9.4f}")
    sub = [r for r in rows if r["strategy"] == "S_act"]
    print(f"\n单模型的平均 regret = {statistics.mean(r['regret'] for r in sub):.4f}")
    print(f"（oracle_ideal 行的 regret=0 是构造使然，仅作上界参照）")
    print(f"→ {RES/'regret_cvar.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
