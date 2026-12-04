#!/usr/bin/env python3
"""22_fusion_headroom_and_tail_dependence.py — external review 第 13 轮的两条 P0 方向。

A. 融合上界与跨簇泛化
   在每酶百分位秩上扫描权重族 S_α = (1−α)·u + α·v（α = 0…1，步长 0.05）：
   - **oracle 上界**：每酶各自取最优 α（这是"上帝视角"的上限，不是可实现的策略）
   - **LOCO 泛化**：按簇留一，用其余簇选出的 α 应用到留出簇（这才是可实现的）
   回答审稿人最可能的一击："你只测了等权 RRF，换个权重说不定就赢了。"

B. 上下尾极值依赖不对称
   全库 ρ(ESM-2, ThermoMPNN) = 0.544，但 Top-12 在 21/24 个酶里零重叠——
   猜测：两模型在**下尾（最差变体）高度共识**、在**上尾（最好的变体）几乎正交**。
   逐酶算 Bottom-k 与 Top-k 的重叠率对比。

输出：results/fusion_headroom.json、results/tail_dependence.csv
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
        "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
ALPHAS = [round(i * 0.05, 2) for i in range(21)]
B = 24


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def pct_rank(d: dict[str, float]) -> dict[str, float]:
    """转成 [0,1] 百分位秩，越大越好。"""
    order = sorted(d, key=lambda k: d[k])
    n = len(order)
    return {k: i / (n - 1) for i, k in enumerate(order)}


def main() -> int:
    rows = []
    tails = []
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        gene = os.path.basename(f)[3:-4]
        tier = "T2" if gene in MAPK else "T1"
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
        u = pct_rank({k: act[k] for k in keys})
        v = pct_rank({k: stb[k] for k in keys})
        # A：权重扫描
        dp = {}
        for a in ALPHAS:
            fused = {k: (1 - a) * u[k] + a * v[k] for k in keys}
            sel = sorted(keys, key=lambda k: -fused[k])[:B]
            dp[a] = sum(1 for k in sel if k in dual) / B
        rows.append(dict(gene=gene, tier=tier, cluster=("MAPK" if tier == "T2" else gene),
                         dp=dp, base=len(dual) / len(keys)))
        # B：上下尾重叠
        for kk in (12, 24):
            top = lambda d: set(sorted(keys, key=lambda x: -d[x])[:kk])
            bot = lambda d: set(sorted(keys, key=lambda x: d[x])[:kk])
            tails.append(dict(gene=gene, k=kk,
                              top_overlap=len(top(act) & top(stb)) / kk,
                              bottom_overlap=len(bot(act) & bot(stb)) / kk))

    # ---- A 汇总 ----
    s_act = [r["dp"][0.0] for r in rows]
    oracle = [max(r["dp"].values()) for r in rows]
    best_alpha_global = max(ALPHAS, key=lambda a: statistics.mean(r["dp"][a] for r in rows))
    # LOCO：留一簇，其余簇选 α，应用到留出簇
    clusters = sorted({r["cluster"] for r in rows})
    loco = []
    for c in clusters:
        train = [r for r in rows if r["cluster"] != c]
        test = [r for r in rows if r["cluster"] == c]
        if not train or not test:
            continue
        a_hat = max(ALPHAS, key=lambda a: statistics.mean(r["dp"][a] for r in train))
        loco.append(statistics.mean(r["dp"][a_hat] for r in test))
    # LOCO 若按簇取均值、oracle 按酶取均值，两者不可直接比较（MAPK 17 个基因只占 1/8 权重）。
    # 这里额外给出**酶加权**的 LOCO，和 oracle 同口径。
    loco_enzyme = []
    for c in clusters:
        train = [r for r in rows if r["cluster"] != c]
        test = [r for r in rows if r["cluster"] == c]
        if not train or not test:
            continue
        a_hat = max(ALPHAS, key=lambda a: statistics.mean(r["dp"][a] for r in train))
        loco_enzyme.extend(r["dp"][a_hat] for r in test)
    summary = dict(
        n_enzymes=len(rows),
        mean_dp_alpha0=round(statistics.mean(s_act), 4),
        mean_dp_oracle=round(statistics.mean(oracle), 4),
        mean_dp_best_alpha_global=round(statistics.mean(r["dp"][best_alpha_global] for r in rows), 4),
        best_alpha_global=best_alpha_global,
        mean_dp_loco_cluster_weighted=round(statistics.mean(loco), 4),
        mean_dp_loco_enzyme_weighted=round(statistics.mean(loco_enzyme), 4),
        n_clusters=len(loco),
        per_enzyme=[dict(gene=r["gene"], tier=r["tier"], base=round(r["base"], 4),
                         dp_alpha0=r["dp"][0.0], dp_best_alpha=max(r["dp"].values()),
                         best_alpha=max(r["dp"], key=lambda a: r["dp"][a])) for r in rows])
    (RES / "fusion_headroom.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    print("【A】融合上界的三种视角（B=24，双阳定义 P80×P80）")
    print(f"  α=0（纯 ESM-2，即可实现的单模型）      DP-P = {summary['mean_dp_alpha0']:.4f}")
    print(f"  全局最优 α（仍需在你这批酶上选）        DP-P = {summary['mean_dp_best_alpha_global']:.4f}  (α={best_alpha_global})")
    print(f"  **oracle 上界**（每酶各自选最优 α）    DP-P = {summary['mean_dp_oracle']:.4f}")
    print(f"  **LOCO 泛化**（留一簇选 α）  簇加权 {summary['mean_dp_loco_cluster_weighted']:.4f} / "
          f"酶加权 {summary['mean_dp_loco_enzyme_weighted']:.4f}")
    print(f"  → 若 oracle 也不比单模型高多少，说明「换个权重就能赢」这条路走不通")

    with open(RES / "tail_dependence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tails[0]))
        w.writeheader()
        w.writerows(tails)
    print("\n【B】上下尾重叠率（中位）")
    for kk in (12, 24):
        sub = [t for t in tails if t["k"] == kk]
        print(f"  k={kk:2d}: Top 重叠 {statistics.median(t['top_overlap'] for t in sub):.3f}  |  "
              f"Bottom 重叠 {statistics.median(t['bottom_overlap'] for t in sub):.3f}")
    print(f"\n→ {RES/'fusion_headroom.json'}、{RES/'tail_dependence.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
