#!/usr/bin/env python3
"""18_complementarity.py — 小预算场景下的模型互补性指标（比全局秩相关更贴题）。

全局 Spearman 由大量有害突变主导，而级联真正关心的是"送测的那 B 个重合多少"。
因此报三个指标：

1. **Overlap@B** = |TopB(1) ∩ TopB(2)| / B      —— 直接量化送测集合的重合度
2. **Unique hit** = TopB(1) 与 TopB(2) 各自命中的双阳里，只被一方捕获的比例
3. **Gated ρ**    = 在第一级模型 Top-K 的候选池内部，第二级模型对目标真值的局内秩相关
   （级联的收益来自"过第一关后剩下的那部分梯度"，不是全局排序）

输出：results/complementarity.csv + 终端摘要
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
        "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}


def quantile(v, q):
    s = sorted(v)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def load(model, gene):
    p = SCORES / f"{model}_{gene}.csv"
    if not p.exists():
        return {}
    return {r["variant"]: float(r["score"]) for r in csv.DictReader(open(p))}


def topk(sc: dict[str, float], k: int) -> list[str]:
    return sorted(sc, key=lambda x: -sc[x])[:k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, default=["esm2_650m", "thermompnn"],
                    help="固定跨轴配对（默认主融合：活性轴 × 稳定性轴）")
    ap.add_argument("--budgets", nargs="*", type=int, default=[12, 24, 48, 96])
    ap.add_argument("--gate-k", type=int, default=96)
    args = ap.parse_args()
    m1, m2 = args.pair

    rows = []
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("*.csv")})
    for gene in genes:
        s1, s2 = load(m1, gene), load(m2, gene)
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in csv.DictReader(open(PROC / f"{'T2' if gene in MAPK else 'T1'}_{gene}.csv"))}
        common = [k for k in s1 if k in s2 and k in obs]
        if len(common) < 200:
            continue
        a80 = quantile([obs[k][0] for k in common], .8)
        c80 = quantile([obs[k][1] for k in common], .8)
        dual = {k for k in common if obs[k][0] >= a80 and obs[k][1] >= c80}
        base = len(dual) / len(common)

        for B in args.budgets:
            t1 = set(topk({k: s1[k] for k in common}, B))
            t2 = set(topk({k: s2[k] for k in common}, B))
            inter = t1 & t2
            h1, h2 = t1 & dual, t2 & dual
            uniq = (h2 - h1) | (h1 - h2)
            rows.append(dict(
                gene=gene, pair=f"{m1}|{m2}", budget=B, n=len(common),
                overlap=len(inter) / B,
                n_dual_m1=len(h1), n_dual_m2=len(h2),
                unique_hit_frac=(len(uniq) / max(len(h1 | h2), 1)),
                base_rate=round(base, 4)))

        # gated ρ：在 m1 的 Top-K 池内，m2 对活性真值的局内秩相关
        gate = topk({k: s1[k] for k in common}, args.gate_k)
        if len(gate) >= 50:
            rho, _ = spearmanr([s2[k] for k in gate], [obs[k][1] for k in gate])
            rows.append(dict(gene=gene, pair=f"{m1}|{m2}", budget="gated",
                             n=len(gate), overlap=round(float(rho), 4),
                             n_dual_m1="", n_dual_m2="", unique_hit_frac="",
                             base_rate=round(base, 4)))

    with open(RES / "complementarity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"配对 {m1} × {m2}")
    print(f"{'B':>6s} {'酶数':>4s} {'Overlap@B 中位':>14s} {'UniqueHit 中位':>15s}")
    for B in args.budgets:
        sub = [r for r in rows if r["budget"] == B]
        if sub:
            print(f"{B:>6d} {len(sub):>4d} "
                  f"{statistics.median(r['overlap'] for r in sub):>14.3f} "
                  f"{statistics.median(float(r['unique_hit_frac']) for r in sub):>15.3f}")
    gated = [float(r["overlap"]) for r in rows if r["budget"] == "gated"]
    if gated:
        print(f"\nGated ρ（第一级 Top-{args.gate_k} 池内，第二级对活性真值）中位 = "
              f"{statistics.median(gated):+.3f}（n={len(gated)} 个酶）")
    print(f"→ {RES/'complementarity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
