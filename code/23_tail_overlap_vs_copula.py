#!/usr/bin/env python3
"""23_tail_overlap_vs_copula.py — 上下尾零重叠到底是不是"意外"？

问题：全局 ρ(ESM-2, ThermoMPNN) = 0.544，但 Top-12 在 21/24 个酶里零重叠。
直觉解释是"两个极端最不相关"。**但这条路有个统计陷阱**：
在 N≈7,500、k=24 时 q = k/N ≈ 0.3%。即使是一条完全对称、处处相关 ρ=0.544 的高斯 copula，
它在这么窄的尾部上的重叠期望本来就接近 0（尾部渐近独立）。

所以正确做法不是讲故事，而是**给一条参照线**：对每个酶，按它自己的 N 和实际 ρ 模拟高斯 copula，
算出"如果只是普通的 ρ=0.544 相关，Top-k 重叠的期望是多少"，再与观测比较。

判据：
- 观测 ≈ copula 期望 → **零重叠是统计上的常态，不是悖论**，前面的"误导性指标"说法要撤回
- 观测显著低于 copula 期望 → 才可以说尾部不相关超出总体相关所能解释的范围

输出：results/tail_copula.csv
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"
RNG = np.random.default_rng(20261126)


def main() -> int:
    rows = []
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        gene = os.path.basename(f)[3:-4]
        try:
            a = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(SCORES / f"esm2_650m_{gene}.csv"))}
            b = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(SCORES / f"thermompnn_{gene}.csv"))}
        except FileNotFoundError:
            continue
        ks = [k for k in a if k in b]
        N = len(ks)
        if N < 500:
            continue
        x = np.array([a[k] for k in ks])
        y = np.array([b[k] for k in ks])
        rho = float(spearmanr(x, y)[0])
        for k in (12, 24):
            top_a = set(np.argsort(-x)[:k])
            top_b = set(np.argsort(-y)[:k])
            obs = len(top_a & top_b) / k
            # 高斯 copula 期望：同样的 N、同样的 ρ，重复 200 次
            sims = []
            for _ in range(200):
                z = RNG.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=N)
                sa = set(np.argsort(-z[:, 0])[:k])
                sb = set(np.argsort(-z[:, 1])[:k])
                sims.append(len(sa & sb) / k)
            rows.append(dict(gene=gene, k=k, N=N, rho=round(rho, 4),
                             observed=round(obs, 4),
                             copula_mean=round(float(np.mean(sims)), 4),
                             copula_p95=round(float(np.percentile(sims, 95)), 4)))
    with open(RES / "tail_copula.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"{'k':>3s} {'酶数':>4s} {'观测中位':>9s} {'copula 期望中位':>15s} {'观测=0 的酶':>11s} {'copula 期望<0.02 的酶':>20s}")
    for k in (12, 24):
        sub = [r for r in rows if r["k"] == k]
        if not sub:
            continue
        print(f"{k:>3d} {len(sub):>4d} {statistics.median(r['observed'] for r in sub):>9.3f} "
              f"{statistics.median(r['copula_mean'] for r in sub):>15.3f} "
              f"{sum(1 for r in sub if r['observed']==0):>11d} "
              f"{sum(1 for r in sub if r['copula_mean']<0.02):>20d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
