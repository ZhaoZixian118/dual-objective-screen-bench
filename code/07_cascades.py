#!/usr/bin/env python3
"""07_cascades.py — 预算约束下的筛选策略与终点计算。

设计依据 `logs/PREREG.md`（冻结版）。本脚本只做**选择与终点**，
不含任何模型推理；模型分数来自 `results/scores/<model>_<GENE>.csv`。

终点（全部按酶内计算，再跨酶聚合）：
- 双阳：丰度 ≥ 本酶 P80 且 活性 ≥ 本酶 P80
- DP-P@B：选出的 B 个里双阳的比例
- ZHR@B：B 个里一个双阳都没有 → 1，否则 0
- EF@B：DP-P@B / 基线双阳率（0.04 左右）
- HV@B：在（丰度, 活性）观测空间里的归一化超体积

策略：
- 单模型：S1 活性轴模型、S2 稳定性轴模型（ThermoMPNN，ΔΔG 越小越稳，取负）
- C1 z-score 等权融合（中位数/MAD 标准化）
- C2 Reciprocal Rank Fusion（k=60），无参
- C3 帕累托非支配分层 + 切比雪夫距离截断，无参
- C4 先稳后活：稳定性轴 ≥ 中位数，再按活性轴排序
- C5 先活后稳：活性轴前 20%，再按稳定性轴排序
（C6 壳层路由需要 M-CSA 注释，本版未实现，PREREG 已声明不满足前置条件就剔除）

用法：
  python3 code/07_cascades.py --esm esm2_650m --stability thermompnn \
      --budgets 12 24 48 96 --out results/cascade_results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
RES = HERE / "results"
BUDGETS = (12, 24, 48, 96)


def load_pairs(gene: str) -> dict[str, dict]:
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if p.exists():
            out = {}
            with open(p) as f:
                for r in csv.DictReader(f):
                    out[r["variant"]] = dict(abn=float(r["score_abundance"]),
                                             act=float(r["score_activity"]))
            return out
    return {}


SCORES_DIR = SCORES


def load_scores(model: str, gene: str) -> dict[str, float]:
    p = SCORES_DIR / f"{model}_{gene}.csv"
    if not p.exists():
        return {}
    with open(p) as f:
        return {r["variant"]: float(r["score"]) for r in csv.DictReader(f)}


def quantile(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def rank_desc(d: dict[str, float]) -> dict[str, int]:
    order = sorted(d, key=lambda k: -d[k])
    return {k: i for i, k in enumerate(order)}


def zscore_mad(d: dict[str, float]) -> dict[str, float]:
    vals = list(d.values())
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals]) or 1e-9
    return {k: (v - med) / (1.4826 * mad) for k, v in d.items()}


def pareto_layers(points: dict[str, tuple[float, float]], max_layers: int = 200) -> dict[str, int]:
    """二维最大化下的非支配分层，O(n · 层数) 且提前停止。

    早期版本对每个点做全库两两比较（O(n²)），在 1.7 万点的酶上直接卡死。
    正确做法：按 x 降序遍历，维护已见最大 y；y 严格高于历史最大值的点构成当前前沿。
    """
    order = sorted(points, key=lambda k: (-points[k][0], -points[k][1]))
    remaining = order
    layer_of: dict[str, int] = {}
    layer = 0
    while remaining and layer < max_layers:
        front = []
        max_y = float("-inf")
        for k in remaining:
            y = points[k][1]
            if y > max_y:
                front.append(k)
                max_y = y
        front_set = set(front)
        for k in front:
            layer_of[k] = layer
        remaining = [k for k in remaining if k not in front_set]
        layer += 1
    for k in remaining:            # 超过 max_layers 的，全塞进最后一层
        layer_of[k] = layer
    return layer_of


def select(strategy: str, act_s: dict[str, float], stb_s: dict[str, float], B: int,
           rrf_k: int = 60) -> list[str]:
    keys = [k for k in act_s if k in stb_s]
    if len(keys) <= B:
        return keys
    a = {k: act_s[k] for k in keys}
    s = {k: stb_s[k] for k in keys}
    if strategy == "S_act":
        return sorted(keys, key=lambda k: -a[k])[:B]
    if strategy == "S_stb":
        return sorted(keys, key=lambda k: -s[k])[:B]
    if strategy == "C1":
        za, zs = zscore_mad(a), zscore_mad(s)
        fused = {k: za[k] + zs[k] for k in keys}
        return sorted(keys, key=lambda k: -fused[k])[:B]
    if strategy == "C2":
        ra, rs = rank_desc(a), rank_desc(s)
        fused = {k: 1 / (rrf_k + ra[k]) + 1 / (rrf_k + rs[k]) for k in keys}
        return sorted(keys, key=lambda k: -fused[k])[:B]
    if strategy == "C3":
        # 先归一到 [0,1]（用秩，避免量纲），再做非支配分层
        n = len(keys)
        ra, rs = rank_desc(a), rank_desc(s)
        pts = {k: (1 - ra[k] / (n - 1), 1 - rs[k] / (n - 1)) for k in keys}
        layer = pareto_layers(pts)
        # 理想点 (1,1)，层内按切比雪夫距离升序
        def keyfun(k):
            x, y = pts[k]
            return (layer[k], max(1 - x, 1 - y))
        return sorted(keys, key=keyfun)[:B]
    if strategy == "C4":
        med = statistics.median(list(s.values()))
        cand = [k for k in keys if s[k] >= med] or keys
        return sorted(cand, key=lambda k: -a[k])[:B]
    if strategy == "C5":
        q80 = quantile(list(a.values()), 0.80)
        cand = [k for k in keys if a[k] >= q80] or keys
        return sorted(cand, key=lambda k: -s[k])[:B]
    raise SystemExit(f"未知策略 {strategy}")


def hypervolume(points: list[tuple[float, float]], ref=(0.0, 0.0)) -> float:
    """二维最大化超体积（点已归一到 [0,1]）。"""
    pts = sorted(points, reverse=True)
    hv, prev_y = 0.0, ref[1]
    for x, y in pts:
        if y > prev_y:
            hv += (x - ref[0]) * (y - prev_y)
            prev_y = y
    return hv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="esm2_650m", help="活性轴模型前缀")
    ap.add_argument("--stb", default="thermompnn", help="稳定性轴模型前缀")
    ap.add_argument("--budgets", nargs="*", type=int, default=list(BUDGETS))
    ap.add_argument("--rrf-k", type=int, default=60, help="RRF 的 k（PREREG 主值 60；消融 20/60/100）")
    ap.add_argument("--percentile", type=float, default=0.80,
                    help="双阳定义的分位阈值；PREREG 主口径 0.80，敏感性扫描用 0.70/0.90")
    ap.add_argument("--out", default=str(RES / "cascade_results.csv"))
    ap.add_argument("--scores-dir", default=str(SCORES), help="模型分数目录")
    ap.add_argument("--summary", default=str(RES / "cascade_summary.csv"))
    args = ap.parse_args()
    global SCORES_DIR
    SCORES_DIR = Path(args.scores_dir)

    strategies = ["S_act", "S_stb", "C1", "C2", "C3", "C4", "C5"]
    rows = []
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("*_*.csv")})
    for gene in genes:
        obs = load_pairs(gene)
        act_s = load_scores(args.act, gene)
        stb_s = load_scores(args.stb, gene)
        if not obs or not act_s or not stb_s:
            missing = "观测" if not obs else ("活性分" if not act_s else "稳定性分")
            print(f"{gene:8s} 跳过（缺{missing}）")
            continue
        common = [k for k in obs if k in act_s and k in stb_s]
        abn = [obs[k]["abn"] for k in common]
        act = [obs[k]["act"] for k in common]
        a80, b80 = quantile(abn, args.percentile), quantile(act, args.percentile)
        dual = {k: (obs[k]["abn"] >= a80 and obs[k]["act"] >= b80) for k in common}
        base_rate = sum(dual.values()) / len(common)
        # 归一化观测空间，用于 HV
        lo_a, hi_a = min(abn), max(abn)
        lo_b, hi_b = min(act), max(act)
        norm = {k: ((obs[k]["abn"] - lo_a) / (hi_a - lo_a or 1),
                    (obs[k]["act"] - lo_b) / (hi_b - lo_b or 1)) for k in common}
        for B in args.budgets:
            for st in strategies:
                sel = select(st, {k: act_s[k] for k in common},
                             {k: stb_s[k] for k in common}, B, rrf_k=args.rrf_k)
                hits = sum(1 for k in sel if dual[k])
                rows.append(dict(
                    gene=gene, tier="T1" if (PROC / f"T1_{gene}.csv").exists() else "T2",
                    budget=B, strategy=st, n_pool=len(common), n_sel=len(sel),
                    n_dual=hits, dp_p=hits / max(len(sel), 1),
                    zhr=int(hits == 0), ef=(hits / max(len(sel), 1)) / (base_rate or 1e-9),
                    hv=hypervolume([norm[k] for k in sel]),
                    base_rate=base_rate))
        print(f"{gene:8s} n={len(common):6d} 双阳率={base_rate:.3f}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # 簇加权的宏平均（Tier 2 全部算一个簇，Tier 1 每个酶单列）
    summary = []
    for B in args.budgets:
        for st in strategies:
            sub = [r for r in rows if r["budget"] == B and r["strategy"] == st]
            if not sub:
                continue
            t1 = [r["dp_p"] for r in sub if r["tier"] == "T1"]
            t2 = [r["dp_p"] for r in sub if r["tier"] == "T2"]
            # Macro mean over the protocol's 8 clusters: each Tier 1 enzyme is
            # its own cluster and all Tier 2 genes form one cluster (their mean
            # enters once, not once per gene).
            n_clusters = (1 if t2 else 0) + len(t1)
            cluster_mean = ((sum(t1) if t1 else 0.0)
                            + (statistics.mean(t2) if t2 else 0.0)) / n_clusters
            summary.append(dict(budget=B, strategy=st, n_genes=len(sub),
                                dp_p_mean=statistics.mean(r["dp_p"] for r in sub),
                                dp_p_cluster=cluster_mean,
                                zhr_mean=statistics.mean(r["zhr"] for r in sub),
                                hv_mean=statistics.mean(r["hv"] for r in sub),
                                t1_dp_p=statistics.mean(t1) if t1 else ""))
    sp = Path(args.summary)
    with open(sp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\n→ {args.out}（{len(rows)} 行）；汇总 → {sp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
