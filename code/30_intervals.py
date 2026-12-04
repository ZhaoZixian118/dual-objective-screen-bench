#!/usr/bin/env python3
"""30_intervals.py — 主对比与 C4 的区间、等价检验与少簇敏感性。

动机：稿件此前报告的 bootstrap-t 区间是临时算式，没有落盘脚本，审稿人无法复现
（评审主要问题 8）。同时预注册只允许在 CI 跨 0 时写"未能检出"，需要把
"H0: Δ ≥ +0.05 的等价检验"作为**明确标注的事后分析**单独报告。

本脚本产出（写 results/intervals_final.json）：
1. 8 簇 bootstrap-t 区间（Rademacher 权重，固定种子）——主口径
2. Webb 六点权重区间（G < 10 时更稳）作为敏感性
3. t(G−1) 解析区间（少簇下最保守的朴素解）
4. 单侧等价检验：H0: Δ ≥ +0.05，按 t(G−1)
5. exact sign-flip：8 个簇均值是否全部 < +0.05（p = 1/256）
6. 酶加权（G = 24）的同一组数，作为第二口径

口径说明：簇加权 = 每个簇等权（17 个 MAPK 基因合为 1 簇，7 个 Tier 1 各 1 簇）。
酶加权 = 24 个酶等权。两者都报，主估计量是簇加权（预注册 §7）。
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
B = 24
SEED = 20261126
N_BOOT = 20000

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}


def load_deltas():
    d = defaultdict(dict)
    for r in csv.DictReader(open(RES / "cascade_results.csv")):
        if int(r["budget"]) == B:
            d[r["gene"]][r["strategy"]] = float(r["dp_p"])
    return d


def clusters8(genes):
    c = {g: [g] for g in genes if g not in MAPK}
    c["MAPK"] = [g for g in genes if g in MAPK]
    return c


def fam_clusters(genes):
    c = {f: [g for g in genes if g in members] for f, members in FAM14.items()}
    c.update({g: [g] for g in genes if g not in MAPK})
    return {k: v for k, v in c.items() if v}


def stat(vals):
    n = len(vals)
    m = statistics.mean(vals)
    se = statistics.stdev(vals) / math.sqrt(n) if n > 1 else float("nan")
    return m, se, n


def boot_t_ci(diffs, n_boot=N_BOOT, seed=SEED, weights="rademacher"):
    """野生簇 bootstrap-t 区间。

    做法：簇级均值 m_c 与残差 r_ci = d_ci − m̄（对**总均值**取残差，
    否则每簇残差均值为 0 → 重采样后 sd 恒为 0 → 区间塌成一点。这个坑踩过三次）。
    每次重采样：y*_ci = m̄ + w_c · r_ci，算 t* = (mean* − m̄) / se*；
    区间 = [m̄ − q_{.975}(t*)·se_obs, m̄ − q_{.025}(t*)·se_obs]。
    """
    rng = random.Random(seed)
    cl = list(diffs)
    means = {c: statistics.mean(diffs[c]) for c in cl}
    grand = statistics.mean(means.values())
    resid = {c: [x - grand for x in diffs[c]] for c in cl}
    se_obs = statistics.stdev(list(means.values())) / math.sqrt(len(cl))

    if weights == "rademacher":
        def draw_w():
            return [rng.choice((-1.0, 1.0)) for _ in cl]
    elif weights == "webb":
        # Webb (2014) 六点权重：±sqrt(1.5), ±1, ±sqrt(0.5)，各概率 1/6
        vals, probs = [-math.sqrt(1.5), -1.0, -math.sqrt(0.5),
                       math.sqrt(0.5), 1.0, math.sqrt(1.5)], [1 / 6] * 6

        def draw_w():
            return rng.choices(vals, weights=probs, k=len(cl))
    else:
        raise ValueError(weights)

    ts = []
    for _ in range(n_boot):
        w = draw_w()
        sample = {c: [grand + wi * r for r in resid[c]] for c, wi in zip(cl, w)}
        m = [statistics.mean(sample[c]) for c in cl]
        g = statistics.mean(m)
        sd = statistics.stdev(m) / math.sqrt(len(m))
        if sd > 0:
            ts.append((g - grand) / sd)
    ts.sort()
    lo_q = ts[int(0.025 * len(ts))]
    hi_q = ts[int(0.975 * len(ts))]
    return grand - hi_q * se_obs, grand - lo_q * se_obs


def analyse(name, deltas, clusters, out):
    """deltas: gene -> Δ；clusters: cluster -> genes。"""
    d = {c: [deltas[g] for g in genes] for c, genes in clusters.items()}
    means = [statistics.mean(v) for v in d.values()]
    m, se, n = stat(means)
    t = m / se if se else float("nan")
    df = n - 1
    rec = dict(
        estimate=m, se=se, n_units=n, unit=name,
        ci_t=[m - stats.t.ppf(.975, df) * se, m + stats.t.ppf(.975, df) * se],
        p_two_sided_t=float(2 * stats.t.sf(abs(t), df)),
        p_H0_ge_005=float(stats.t.cdf((m - 0.05) / se, df)),
        ci_boot_t_rademacher=list(boot_t_ci(d)),
        ci_boot_t_webb=list(boot_t_ci(d, weights="webb")),
    )
    rec["signflip_all_below_005"] = all(v < 0.05 for v in means)
    rec["signflip_p_H0_ge_005"] = 0.5 ** n if rec["signflip_all_below_005"] else None
    out[name] = rec
    return rec


def main() -> int:
    d = load_deltas()
    genes = sorted(d)
    dC2 = {g: d[g]["C2"] - d[g]["S_act"] for g in genes}
    dC4 = {g: d[g]["C4"] - d[g]["S_act"] for g in genes}

    out = {}
    analyse("C2_cluster8", dC2, clusters8(genes), out)
    analyse("C2_family14", dC2, fam_clusters(genes), out)
    # 酶加权：每个酶一个"簇"，等价于 24 个单值
    out["C2_enzyme24"] = analyse_enzyme = dict(
        estimate=statistics.mean(dC2.values()),
        se=statistics.stdev(dC2.values()) / math.sqrt(len(dC2)),
        n_units=len(dC2), unit="enzyme",
    )
    out["C2_enzyme24"].update(
        ci_t=[out["C2_enzyme24"]["estimate"]
              - stats.t.ppf(.975, len(dC2) - 1) * out["C2_enzyme24"]["se"],
              out["C2_enzyme24"]["estimate"]
              + stats.t.ppf(.975, len(dC2) - 1) * out["C2_enzyme24"]["se"]],
        p_two_sided_t=float(2 * stats.t.sf(abs(out["C2_enzyme24"]["estimate"] / out["C2_enzyme24"]["se"]), len(dC2) - 1)),
        p_H0_ge_005=float(stats.t.cdf((out["C2_enzyme24"]["estimate"] - 0.05) / out["C2_enzyme24"]["se"], len(dC2) - 1)),
    )
    analyse("C4_cluster8", dC4, clusters8(genes), out)
    analyse("C4_family14", dC4, fam_clusters(genes), out)
    out["C4_enzyme24"] = dict(
        estimate=statistics.mean(dC4.values()),
        se=statistics.stdev(dC4.values()) / math.sqrt(len(dC4)),
        n_units=len(dC4), unit="enzyme",
    )
    out["C4_enzyme24"].update(
        ci_t=[out["C4_enzyme24"]["estimate"]
              - stats.t.ppf(.975, len(dC4) - 1) * out["C4_enzyme24"]["se"],
              out["C4_enzyme24"]["estimate"]
              + stats.t.ppf(.975, len(dC4) - 1) * out["C4_enzyme24"]["se"]],
        p_two_sided_t=float(2 * stats.t.sf(abs(out["C4_enzyme24"]["estimate"] / out["C4_enzyme24"]["se"]), len(dC4) - 1)),
    )

    (RES / "intervals_final.json").write_text(json.dumps(out, indent=1))

    print(f"{'口径':16s} {'Δ':>9s} {'SE':>8s} {'t CI':>20s} {'boot-t(Rad)':>20s} {'Webb':>20s}")
    for k, r in out.items():
        line = (f"{k:16s} {r['estimate']:>+9.5f} {r['se']:>8.5f} "
                f"[{r['ci_t'][0]:>+6.3f},{r['ci_t'][1]:>+6.3f}]")
        if r.get("ci_boot_t_rademacher"):
            line += (f" [{r['ci_boot_t_rademacher'][0]:>+6.3f},{r['ci_boot_t_rademacher'][1]:>+6.3f}]"
                     f" [{r['ci_boot_t_webb'][0]:>+6.3f},{r['ci_boot_t_webb'][1]:>+6.3f}]")
        else:
            line += "  (酶加权，无簇重采样)"
        print(line)
    for k in ("C2_cluster8", "C2_family14", "C2_enzyme24", "C4_cluster8", "C4_family14"):
        r = out[k]
        print(f"  {k:16s} p(Δ=0)={r['p_two_sided_t']:.4f}  p(H0:Δ≥.05)={r['p_H0_ge_005']:.2e}"
              + (f"  sign-flip={r.get('signflip_p_H0_ge_005')}" if r.get('signflip_p_H0_ge_005') else ""))
    print(f"→ {RES/'intervals_final.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
