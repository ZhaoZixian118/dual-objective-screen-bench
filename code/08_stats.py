#!/usr/bin/env python3
"""08_stats.py — 主对比的簇级推断、逐酶差值、零命中的分层估计。

依据 `logs/PREREG.md` §7：
- 唯一预设主对比：C2（RRF k=60）在 B=24 上 vs S_act（活性轴单模型）。
- 推断用**簇级 wild cluster bootstrap-t**：重采样单位是簇（同源家族），不是酶。
  本数据里聚类结构：MAPK 通路 17 个基因算 **1 个簇**，7 个 Tier 1 酶各算 1 个簇 → K = 8。
- 其余策略只报点估计与区间，不做推断。

输出：
- results/primary_contrast.json   主对比的点估计、95% CI、bootstrap 的 p
- results/per_enzyme_delta.csv    Fig 2C 的数据（逐酶 ΔHitRate，按簇/层标注）
- results/zhr_summary.csv         各预算下的零命中率与 Beta-Binomial 后验区间
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"

# 聚类：MAPK 图谱的 17 个基因算一个簇，其余各成一个簇
MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
        "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}


def cluster_of(gene: str) -> str:
    return "MAPK" if gene in MAPK else gene


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [dict(r, budget=int(r["budget"]), dp_p=float(r["dp_p"]),
                     zhr=int(r["zhr"]), hv=float(r["hv"]), n_dual=int(r["n_dual"]),
                     n_sel=int(r["n_sel"])) for r in csv.DictReader(f)]


def cluster_weights(rows: list[dict]) -> dict[str, float]:
    """簇级等权：每个簇权重相同，簇内取均值。"""
    cl = {cluster_of(r["gene"]) for r in rows}
    return {c: 1.0 / len(cl) for c in cl}


def weighted_mean(rows: list[dict], key: str) -> float:
    by_cl = defaultdict(list)
    for r in rows:
        by_cl[cluster_of(r["gene"])].append(r[key])
    return sum(statistics.mean(v) for v in by_cl.values()) / len(by_cl)


def wild_cluster_bootstrap(diffs_by_cluster: dict[str, list[float]],
                           n_boot: int = 10000, seed: int = 42) -> dict:
    """簇级 wild cluster bootstrap-t（Rademacher 权重）。

    正确做法（Cameron, Gelbach & Miller 2008）：
    1. 每簇算均值 m_c 与簇内残差 r_ci = d_ci − m_c
    2. H0 下重构 d*_ci = m̄ + w_c · r_ci，w_c ∈ {−1, +1}
    3. 在 d* 上算同一个 t 统计量，比较 |t*| 与 |t_obs|

    早期版本直接对「中心化后的数据乘权重再取均值」，得到的簇均值恒为 0，
    t 全是 0，p 值没有意义（实测给出 p=1.0）。
    区间另用「重采样整个簇」的百分位 bootstrap，二者分开报。
    """
    rng = random.Random(seed)
    clusters = list(diffs_by_cluster)
    obs_means = {c: statistics.mean(diffs_by_cluster[c]) for c in clusters}
    grand = statistics.mean(obs_means.values())
    # 零假设残差必须相对**总均值** grand 取，而不是相对各簇自身均值。
    # 用 obs_means[c] 会让每簇残差均值为 0 → 重采样后所有簇均值都等于 grand → sd=0 → t 恒为 0
    # → p 恒为 0.0（看起来"极显著"，实际是退化统计量）。已实测踩过。
    resid = {c: [x - grand for x in diffs_by_cluster[c]] for c in clusters}

    def tstat(sample: dict[str, list[float]]) -> float:
        m = [statistics.mean(v) for v in sample.values()]
        g = statistics.mean(m)
        if len(m) < 2:
            return 0.0
        sd = statistics.stdev(m) / math.sqrt(len(m))
        return g / sd if sd > 0 else 0.0

    obs_t = tstat(diffs_by_cluster)

    # (a) wild cluster bootstrap 的 p 值
    p_hits = 0
    for _ in range(n_boot):
        sample = {}
        for c in clusters:
            w = rng.choice((-1.0, 1.0))
            # 零假设下**不能**把 grand 加回去：加了会让重采样分布中心停在观测效应量上，
            # 于是 |t*| 与 |t_obs| 同量级，p 恒在 0.5 附近（第二次踩这个坑）。
            # 正确做法：y* = w · (y − grand)，簇均值的期望为 0。
            sample[c] = [w * r for r in resid[c]]
        if abs(tstat(sample)) >= abs(obs_t):
            p_hits += 1
    p = p_hits / n_boot

    # (b) 重采样整个簇的百分位区间
    ests = []
    for _ in range(n_boot):
        draw = [rng.choice(clusters) for _ in clusters]
        ests.append(statistics.mean(obs_means[c] for c in draw))
    ests.sort()
    lo = ests[int(0.025 * len(ests))]
    hi = ests[int(0.975 * len(ests))]

    return dict(estimate=grand, t=obs_t, p_wild=round(p, 4),
                ci_low=round(lo, 6), ci_high=round(hi, 6),
                n_clusters=len(clusters))


def fixed_sequence(rows, budget, cascade, baseline, n_boot):
    """PREREG §7b 的固定序贯：Step 1 验 DP-P@B；通过才进入 Step 2 验 ZHR@B。

    返回每一步的点估计、区间、p，以及 gate 是否通过。
    Step 2 未触发时明确记录"未检验"，不得事后补做。
    """
    def contrast(metric):
        a = {r["gene"]: r[metric] for r in rows
             if r["budget"] == budget and r["strategy"] == cascade}
        b = {r["gene"]: r[metric] for r in rows
             if r["budget"] == budget and r["strategy"] == baseline}
        genes = sorted(set(a) & set(b))
        diffs = defaultdict(list)
        for g in genes:
            diffs[cluster_of(g)].append(a[g] - b[g])
        res = wild_cluster_bootstrap(dict(diffs), n_boot=n_boot)
        res["n_genes"] = len(genes)
        return res

    step1 = contrast("dp_p")
    gate = step1["p_wild"] < 0.05 and step1["ci_low"] > 0
    out = {"step1_DP_P": step1, "step1_gate_passed": bool(gate)}
    if gate:
        out["step2_ZHR"] = contrast("zhr")
    else:
        out["step2_ZHR"] = "NOT_TESTED（Step 1 未通过，按固定序贯规则不再检验）"
    return out


def beta_binom_interval(k: int, n: int, a: float = 1.0, b: float = 1.0,
                        level: float = 0.95) -> tuple[float, float]:
    """Beta-Binomial 后验的等尾区间（用 beta 分位数）。"""
    from scipy.stats import beta as beta_dist
    a2, b2 = a + k, b + (n - k)
    alpha = (1 - level) / 2
    return float(beta_dist.ppf(alpha, a2, b2)), float(beta_dist.ppf(1 - alpha, a2, b2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(RES / "cascade_results.csv"))
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--cascade", default="C2")
    ap.add_argument("--baseline", default="S_act")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-dir", default=str(RES))
    args = ap.parse_args()

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.input))
    out = {}
    _seq = fixed_sequence(rows, args.budget, args.cascade, args.baseline, args.n_boot)
    out["sequential"] = _seq
    print("固定序贯检验：", json.dumps(_seq, ensure_ascii=False, indent=1))

    # ---- 主对比 ----
    a = {r["gene"]: r for r in rows if r["budget"] == args.budget and r["strategy"] == args.cascade}
    b = {r["gene"]: r for r in rows if r["budget"] == args.budget and r["strategy"] == args.baseline}
    genes = sorted(set(a) & set(b))
    diffs = defaultdict(list)
    for g in genes:
        diffs[cluster_of(g)].append(a[g]["dp_p"] - b[g]["dp_p"])
    out["primary"] = dict(
        contrast=f"{args.cascade} vs {args.baseline} @ B={args.budget}",
        n_genes=len(genes),
        mean_delta=weighted_mean([dict(gene=g, d=a[g]["dp_p"] - b[g]["dp_p"]) for g in genes], "d"),
        **wild_cluster_bootstrap(dict(diffs), n_boot=args.n_boot))
    print("主对比：", json.dumps(out["primary"], ensure_ascii=False, indent=1))

    # ---- Fig 2C 数据：逐酶差值 ----
    with open(outdir / "per_enzyme_delta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gene", "tier", "cluster", "budget", "dp_p_cascade", "dp_p_baseline",
                    "delta", "n_dual_cascade", "n_dual_baseline"])
        for B in sorted({r["budget"] for r in rows}):
            aa = {r["gene"]: r for r in rows if r["budget"] == B and r["strategy"] == args.cascade}
            bb = {r["gene"]: r for r in rows if r["budget"] == B and r["strategy"] == args.baseline}
            for g in sorted(set(aa) & set(bb)):
                w.writerow([g, aa[g]["tier"], cluster_of(g), B,
                            aa[g]["dp_p"], bb[g]["dp_p"], aa[g]["dp_p"] - bb[g]["dp_p"],
                            aa[g]["n_dual"], bb[g]["n_dual"]])

    # ---- 零命中率：点估计 + 区间 ----
    with open(outdir / "zhr_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["budget", "strategy", "n_genes", "n_zero_hit", "zhr", "ci_low", "ci_high"])
        for B in sorted({r["budget"] for r in rows}):
            for st in sorted({r["strategy"] for r in rows}):
                sub = [r for r in rows if r["budget"] == B and r["strategy"] == st]
                if not sub:
                    continue
                k = sum(r["zhr"] for r in sub)
                lo, hi = beta_binom_interval(k, len(sub))
                w.writerow([B, st, len(sub), k, k / len(sub), round(lo, 4), round(hi, 4)])

    (outdir / "primary_contrast.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"\n→ {outdir}/primary_contrast.json, per_enzyme_delta.csv, zhr_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
