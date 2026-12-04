#!/usr/bin/env python3
"""screenbench — reference implementation for small-budget dual-objective screening.

给的不是"更好的排名"，而是**在花钱做湿实验之前先估一下零命中风险**。

用法：
  # 1) 用你自己的两个模型分数，估计某个预算下拿不到任何双阳的概率
  python3 screenbench.py risk --scores my_scores.csv --budget 24 --n-perm 2000

  # 2) 用仓库自带的 24 酶基准，复现主对比
  python3 screenbench.py contrast --results ../results/cascade_results.csv --budget 24

输入格式（CSV，一行一个变体）：
  variant, pos, wt, mut, score_activity, score_stability        ← 模型分（用于排序选择）
  observed_activity, observed_stability                          ← **实测读数（用于评估）**
  （列名可用 --*-col 改）

⚠️ **评估必须用实测读数**：如果用模型自己的分数来定义"双阳"，就是循环论证——
模型选出自己分高的变体，再夸它命中了。`risk` 命令强制要求 observed 列。

设计约束（写在这而不是写在论文里）：
- 只做"选择 + 风险评估"，不训练、不校准、不用任何标签
- 双阳阈值默认取酶内 P80×P80；可用 --percentile 改
- 零命中风险用**精确超几何**估计，不做蒙特卡洛（能用闭式解就不用模拟）
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path


def quantile(v: list[float], q: float) -> float:
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def hypergeom_zero(N: int, K: int, B: int) -> float:
    """不放回抽 B 个、一个都不属于 K 个阳性 —— 精确超几何。"""
    if B > N:
        raise ValueError("预算超过候选池大小")
    if K == 0:
        return 1.0
    if N - K < B:
        return 0.0
    num = math.comb(N - K, B)
    den = math.comb(N, B)
    return num / den


def load(path: Path, acol: str, scol: str, oacol: str, oscol: str) -> list[dict]:
    """读入模型分与实测读数。缺 observed 列直接退出——不做循环论证。"""
    rows = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        missing = [c for c in (oacol, oscol) if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit(
                f"缺少实测读数列 {missing}。\n"
                f"评估必须用实测读数；只给模型分只能排序，不能算命中率。")
        for r in rd:
            try:
                rows.append(dict(variant=r["variant"], pos=int(r["pos"]),
                                 activity=float(r[acol]), stability=float(r[scol]),
                                 obs_a=float(r[oacol]), obs_s=float(r[oscol])))
            except (KeyError, ValueError):
                continue
    return rows


def select(rows: list[dict], strategy: str, B: int, alpha: float = 0.5) -> list[dict]:
    """返回按策略排序后的前 B 个。策略只依赖本酶内部的分位，不跨酶估参数。"""
    n = len(rows)
    if n <= B:
        return rows
    a = sorted(rows, key=lambda r: r["activity"])
    s = sorted(rows, key=lambda r: r["stability"])
    ra = {r["variant"]: i / (n - 1) for i, r in enumerate(a)}
    rs = {r["variant"]: i / (n - 1) for i, r in enumerate(s)}
    if strategy == "activity":
        return sorted(rows, key=lambda r: -ra[r["variant"]])[:B]
    if strategy == "stability":
        return sorted(rows, key=lambda r: -rs[r["variant"]])[:B]
    if strategy == "weighted":
        fused = {r["variant"]: (1 - alpha) * ra[r["variant"]] + alpha * rs[r["variant"]] for r in rows}
        return sorted(rows, key=lambda r: -fused[r["variant"]])[:B]
    if strategy == "threshold_stab_first":
        med = statistics.median([r["stability"] for r in rows])
        cand = [r for r in rows if r["stability"] >= med] or rows
        return sorted(cand, key=lambda r: -ra[r["variant"]])[:B]
    raise SystemExit(f"未知策略 {strategy}")


def cmd_risk(args) -> int:
    rows = load(Path(args.scores), args.activity_col, args.stability_col,
                args.obs_activity_col, args.obs_stability_col)
    if len(rows) < args.budget:
        raise SystemExit(f"只有 {len(rows)} 个变体，小于预算 {args.budget}")
    # 双阳按**实测读数**的分位定义（不是模型分）
    pa = quantile([r["obs_a"] for r in rows], args.percentile)
    ps = quantile([r["obs_s"] for r in rows], args.percentile)
    dual = [r for r in rows if r["obs_a"] >= pa and r["obs_s"] >= ps]
    base = len(dual) / len(rows)
    print(f"候选池 {len(rows)}，双阳 {len(dual)}（{base:.3%}），预算 B={args.budget}")
    print(f"随机选择的整板零命中概率（精确超几何）= {hypergeom_zero(len(rows), len(dual), args.budget):.4f}")
    for st in ("activity", "stability", "weighted", "threshold_stab_first"):
        sel = select(rows, st, args.budget, args.alpha)
        hits = sum(1 for r in sel if r["obs_a"] >= pa and r["obs_s"] >= ps)
        exp = args.budget * base
        print(f"  {st:22s} 命中 {hits:3d}/{len(sel)}  期望 {exp:5.2f}  富集 {hits/exp if exp else float('nan'):5.2f}"
              f"  零命中={'是' if hits == 0 else '否'}")
    print("\n注意：这是**单酶**估计，不能跨酶外推。级联在多个酶上的收益见论文主对比。")
    return 0


def cmd_contrast(args) -> int:
    rows = list(csv.DictReader(open(args.results)))
    B = str(args.budget)
    a = {r["gene"]: float(r["dp_p"]) for r in rows if r["budget"] == B and r["strategy"] == args.cascade}
    b = {r["gene"]: float(r["dp_p"]) for r in rows if r["budget"] == B and r["strategy"] == args.baseline}
    genes = sorted(set(a) & set(b))
    d = [a[g] - b[g] for g in genes]
    print(f"{args.cascade} vs {args.baseline} @ B={B}：n={len(genes)} 酶")
    print(f"  逐酶平均差 {statistics.mean(d):+.4f}，中位 {statistics.median(d):+.4f}")
    print(f"  变好 {sum(1 for x in d if x>0)}，不变 {sum(1 for x in d if x==0)}，变差 {sum(1 for x in d if x<0)}")
    print("  显著性需用簇级 wild cluster bootstrap（见 code/08_stats.py），此处只给描述统计。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("risk", help="单酶零命中风险与各策略的富集")
    r.add_argument("--scores", required=True)
    r.add_argument("--budget", type=int, default=24)
    r.add_argument("--percentile", type=float, default=0.80)
    r.add_argument("--activity-col", default="score_activity")
    r.add_argument("--stability-col", default="score_stability")
    r.add_argument("--obs-activity-col", default="observed_activity")
    r.add_argument("--obs-stability-col", default="observed_stability")
    r.add_argument("--alpha", type=float, default=0.5, help="weighted 策略里稳定性轴的权重")
    r.set_defaults(func=cmd_risk)

    c = sub.add_parser("contrast", help="用仓库自带结果复现主对比（描述统计）")
    c.add_argument("--results", default="../results/cascade_results.csv")
    c.add_argument("--budget", type=int, default=24)
    c.add_argument("--cascade", default="C2")
    c.add_argument("--baseline", default="S_act")
    c.set_defaults(func=cmd_contrast)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
