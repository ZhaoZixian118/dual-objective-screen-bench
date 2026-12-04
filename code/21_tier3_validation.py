#!/usr/bin/env python3
"""21_tier3_validation.py — 把主基准冻结的规则原样搬到 Tier 3（体外）上。

PREREG §12 T3-b/c：**零调参迁移**。规则与主基准完全相同：
  S_act = 按 ESM-2（活性轴）排序
  C2    = RRF(k=60) 融合 ESM-2 与 ThermoMPNN
  C4    = ThermoMPNN 过该数据集稳定性中位数后再按 ESM-2 排序
双阳定义：该数据集内 稳定性 ≥ P80 且 活性 ≥ P80。

只报逐数据集的结果：DP-P、相对随机超几何期望的富集倍数、是否零命中；
**不跨数据集合并、不做 p 值**（n 是单酶，无法推断到总体）。

另外报 AUROC：每个模型分数区分"双阳 vs 其余"的能力（无阈值指标）。
"""
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
TIER3 = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def load(model, ds):
    p = SCORES / f"{model}_{ds}.csv"
    if not p.exists():
        return {}
    return {r["variant"]: float(r["score"]) for r in csv.DictReader(open(p))}


def auroc(pos, neg):
    """Mann-Whitney U 统计量换算成 AUROC。"""
    if not pos or not neg:
        return float("nan")
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return u / (len(pos) * len(neg))


def main() -> int:
    data = {}
    for r in csv.DictReader(open(TIER3)):
        data.setdefault(r["dataset"], {})[r["variant"]] = (float(r["stability"]),
                                                           float(r["activity"]))
    rows = []
    print(f"{'数据集':6s} {'策略':>6s} {'B':>3s} {'双阳数':>6s} {'随机期望':>8s} {'富集':>6s} {'零命中':>5s}")
    for ds, obs in data.items():
        act = load("esm2_650m", ds)
        stb = load("thermompnn", ds)
        keys = [k for k in obs if k in act and k in stb]
        if len(keys) < 20:
            continue
        a80 = quantile([obs[k][0] for k in keys], .8)
        c80 = quantile([obs[k][1] for k in keys], .8)
        dual = {k for k in keys if obs[k][0] >= a80 and obs[k][1] >= c80}
        base = len(dual) / len(keys)
        for B in (12, 24):
            if B > len(keys) // 2:
                continue
            for strat in ("S_act", "C2", "C4"):
                if strat == "S_act":
                    sel = sorted(keys, key=lambda k: -act[k])[:B]
                elif strat == "C2":
                    ra = {k: i for i, k in enumerate(sorted(keys, key=lambda k: -act[k]))}
                    rs = {k: i for i, k in enumerate(sorted(keys, key=lambda k: -stb[k]))}
                    fused = {k: 1 / (60 + ra[k]) + 1 / (60 + rs[k]) for k in keys}
                    sel = sorted(keys, key=lambda k: -fused[k])[:B]
                else:
                    med = statistics.median([stb[k] for k in keys])
                    cand = [k for k in keys if stb[k] >= med] or keys
                    sel = sorted(cand, key=lambda k: -act[k])[:B]
                hits = sum(1 for k in sel if k in dual)
                exp = B * base
                rows.append(dict(dataset=ds, strategy=strat, B=B, n_sel=len(sel), hits=hits,
                                 expected=round(exp, 2),
                                 enrichment=round(hits / exp, 2) if exp else "",
                                 zero_hit=int(hits == 0)))
                print(f"{ds:6s} {strat:>6s} {B:>3d} {hits:>6d} {exp:>8.2f} "
                      f"{(hits/exp if exp else 0):>6.2f} {'是' if hits==0 else '否':>5s}")
        for m, sc in (("ESM-2", act), ("ThermoMPNN", stb)):
            pos = [sc[k] for k in keys if k in dual]
            neg = [sc[k] for k in keys if k not in dual]
            print(f"{ds:6s} {m:>10s} AUROC(区分双阳) = {auroc(pos, neg):+.3f}  (双阳 {len(pos)}/{len(keys)})")
        print()

    with open(RES / "tier3_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"→ {RES/'tier3_validation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
