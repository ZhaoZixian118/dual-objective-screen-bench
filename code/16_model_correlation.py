#!/usr/bin/env python3
"""16_model_correlation.py — 模型之间的秩相关（级联是否有意义的前置检查）。

为什么必须先算这个：
  C2（RRF）与 C3（帕累托）的价值来自"两个模型给出不完全相同的排序"。
  如果 ProteinMPNN 与 ThermoMPNN 的秩相关高达 0.85+，融合就是把同一个排序算两遍，
  级联不可能有增益——这时问题不是"怎么调级联"，而是"该不该做级联"。

输出：results/model_correlation.csv（逐酶）与终端摘要（分 Tier 的中位数）
"""
from __future__ import annotations

import csv
import glob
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


def load(model: str, gene: str) -> dict[str, float]:
    p = SCORES / f"{model}_{gene}.csv"
    if not p.exists():
        return {}
    return {r["variant"]: float(r["score"]) for r in csv.DictReader(open(p))}


def main() -> int:
    models = sorted({p.stem.rsplit("_", 1)[0] for p in SCORES.glob("*.csv")})
    # 配对文件名是 T1_<GENE>.csv / T2_<GENE>.csv，基因名在第二段，不是第一段
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("*.csv")})
    pairs = [(a, b) for i, a in enumerate(models) for b in models[i + 1:]]

    rows = []
    for gene in genes:
        tier = "T2" if gene in MAPK else "T1"
        sc = {m: load(m, gene) for m in models}
        for a, b in pairs:
            ks = [k for k in sc[a] if k in sc[b]]
            if len(ks) < 200:
                continue
            rho = float(spearmanr([sc[a][k] for k in ks], [sc[b][k] for k in ks])[0])
            rows.append(dict(gene=gene, tier=tier, pair=f"{a}|{b}", n=len(ks), rho=round(rho, 4)))

    with open(RES / "model_correlation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["gene", "tier", "pair", "n", "rho"])
        w.writeheader()
        w.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["pair"]].append(r)
    print(f"{'模型对':40s} {'酶数':>4s} {'ρ 中位':>7s} {'ρ 范围':>16s} {'T1 中位':>8s} {'T2 中位':>8s}")
    for pair, rs in sorted(by.items()):
        vals = [r["rho"] for r in rs]
        t1 = [r["rho"] for r in rs if r["tier"] == "T1"]
        t2 = [r["rho"] for r in rs if r["tier"] == "T2"]
        print(f"{pair:40s} {len(rs):>4d} {statistics.median(vals):>7.3f} "
              f"{min(vals):>7.2f}~{max(vals):<7.2f} "
              f"{(statistics.median(t1) if t1 else float('nan')):>8.3f} "
              f"{(statistics.median(t2) if t2 else float('nan')):>8.3f}")
    print(f"\n→ {RES/'model_correlation.csv'}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
