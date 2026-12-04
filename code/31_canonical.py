#!/usr/bin/env python3
"""31_canonical.py — 唯一真源：从分数与配对数据重建论文全部关键数字。

为什么要有这个脚本：此前正文数字散落在十几个 JSON/CSV 里，其中一部分是变体运行、
一部分是临时算式，LEDGER 的来源指向也出现过错配。评审只要跑一遍就对不上。
这里把每个**写进正文**的量从一个确定性流程重算，写进
`results/canonical_results.json`，论文只引用该文件。

主估计量：**14 个同源/平台簇**（7 个 MAPK 家族 + 7 个 Tier 1 酶）。
8 簇（MAPK 全部合 1）与 24 酶作为敏感性口径并列报告。

包含：
  primary      C2 − S_act @ B=24（14 / 8 / 24 三种口径；点估计、t CI、bootstrap-t CI、
               wild bootstrap p、H0: Δ≥+0.05 单侧 p、exact sign-flip）
  c4           C4 − S_act 同上
  strict       预注册 §7c(c) 的字面 Strict 与 strict80（P80 ∧ >WT）
  linear       线性权重族：α=0 / 全局最优 α / oracle / LOCO（簇加权与酶加权）
  copula       高斯 copula 聚合检验（k=12/24）
  tail         模型互不重叠 top-12 池的双阳命中率（判别"分离"vs"互补"）
  mechanical   活性轴诊断的机械零模型
  models       单模型与 per-enzyme best
  bayes        P(Δ>0) 与 ROPE P(|Δ|<0.05)（14 簇）
  wilcoxon     14 簇配对 Wilcoxon
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "mavedb" / "scores"
PLAN = HERE / "data" / "raw" / "mavedb" / "meta" / "plan.json"
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
RES = HERE / "results"

spec = importlib.util.spec_from_file_location("cascades", HERE / "code" / "07_cascades.py")
cascades = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cascades)

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}
BUDGETS = (12, 24, 48, 96)
B = 24
ALPHAS = [i / 20 for i in range(21)]
SEED = 20261126
N_BOOT = 20000


# ---------------------------------------------------------------- data loading
def load_gene(gene: str):
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if not p.exists():
            continue
        obs = {}
        for r in csv.DictReader(open(p)):
            obs[r["variant"]] = (float(r["score_abundance"]), float(r["score_activity"]))
        models = {}
        for m in ("esm2_650m", "thermompnn", "mpnn"):
            f = SCORES / f"{m}_{gene}.csv"
            models[m] = ({r["variant"]: float(r["score"]) for r in csv.DictReader(open(f))}
                         if f.exists() else {})
        return tier, obs, models
    return None, None, None


def synonymous_median(path: Path):
    vals = []
    for row in csv.DictReader(open(path, newline="")):
        h = (row.get("hgvs_pro") or "").strip()
        if h.endswith("="):
            try:
                vals.append(float(row["score"]))
            except (TypeError, ValueError):
                pass
    return (statistics.median(vals) if vals else None), len(vals)


def anchors(plan_rows):
    out = {}
    for r in plan_rows:
        f = RAW / f"{r['tier']}_{r['gene']}_{r['readout']}.csv"
        med, n = synonymous_median(f)
        out.setdefault(r["gene"], {})[r["readout"]] = dict(wt=med, n=n)
    return out


# ---------------------------------------------------------------- statistics
def cluster_sets(genes, layout):
    if layout == 14:
        c = {f: [g for g in genes if g in mem] for f, mem in FAM14.items()}
        c.update({g: [g] for g in genes if g not in MAPK})
    elif layout == 8:
        c = {g: [g] for g in genes if g not in MAPK}
        c["MAPK"] = [g for g in genes if g in MAPK]
    elif layout == 24:
        c = {g: [g] for g in genes}
    return {k: v for k, v in c.items() if v}


def unit_means(delta, clusters):
    return [statistics.mean(delta[g] for g in members) for members in clusters.values()]


def boot_t_ci(means, n_boot=N_BOOT, seed=SEED, weights="rademacher"):
    """簇级 bootstrap-t：残差对总均值取（否则区间塌成一点，这个坑踩过三次）。"""
    rng = random.Random(seed)
    grand = statistics.mean(means)
    resid = [m - grand for m in means]
    se_obs = statistics.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else float("nan")
    if weights == "rademacher":
        draw = lambda: [rng.choice((-1.0, 1.0)) for _ in resid]
    else:
        vals, probs = ([-math.sqrt(1.5), -1.0, -math.sqrt(0.5),
                        math.sqrt(0.5), 1.0, math.sqrt(1.5)], [1 / 6] * 6)
        draw = lambda: rng.choices(vals, weights=probs, k=len(resid))
    ts = []
    for _ in range(n_boot):
        w = draw()
        sample = [grand + wi * r for wi, r in zip(w, resid)]
        g = statistics.mean(sample)
        sd = statistics.stdev(sample) / math.sqrt(len(sample))
        if sd > 0:
            ts.append((g - grand) / sd)
    ts.sort()
    lo, hi = ts[int(.025 * len(ts))], ts[int(.975 * len(ts))]
    return [grand - hi * se_obs, grand - lo * se_obs]


def wild_p(means, n_boot=10000, seed=SEED):
    rng = random.Random(seed)

    def tstat(v):
        m = statistics.mean(v)
        sd = statistics.stdev(v) / math.sqrt(len(v))
        return m / sd if sd > 0 else 0.0
    grand = statistics.mean(means)
    resid = [m - grand for m in means]
    obs = tstat(means)
    hits = 0
    for _ in range(n_boot):
        sample = [rng.choice((-1.0, 1.0)) * r for r in resid]
        if abs(tstat(sample)) >= abs(obs):
            hits += 1
    return hits / n_boot


def signflip_exact(means):
    """精确符号翻转：H0: Δ=0 双侧；并给 H0: Δ≥0.05 的单侧（全部 <0.05 时 = 2^-G）。"""
    k = len(means)
    obs = statistics.mean(means)
    cnt = 0
    for mask in range(1 << k):
        s = statistics.mean(m if (mask >> i) & 1 else -m for i, m in enumerate(means))
        if abs(s) >= abs(obs) - 1e-15:
            cnt += 1
    p_two = cnt / (1 << k)
    p_eq = 0.5 ** k if all(m < 0.05 for m in means) else None
    return p_two, p_eq


def contrast(delta, clusters):
    means = unit_means(delta, clusters)
    g = len(means)
    est = statistics.mean(means)
    se = statistics.stdev(means) / math.sqrt(g) if g > 1 else float("nan")
    t = est / se if se else float("nan")
    p_two, p_eq = signflip_exact(means) if g <= 16 else (float("nan"), None)
    return dict(n_units=g, estimate=est, se=se, t=t,
                ci_t=[est - stats.t.ppf(.975, g - 1) * se, est + stats.t.ppf(.975, g - 1) * se],
                ci_boot_t=boot_t_ci(means) if g > 2 else None,
                ci_boot_t_webb=boot_t_ci(means, weights="webb") if g > 2 else None,
                p_two_sided_t=float(2 * stats.t.sf(abs(t), g - 1)),
                p_wild=wild_p(means) if g > 2 else None,
                p_H0_ge_005=float(stats.t.cdf((est - 0.05) / se, g - 1)) if se else None,
                signflip_p_two=p_two, signflip_p_H0_ge_005=p_eq,
                unit_means=means)


def bayes_normal(means):
    """参考先验下的正态-后验：μ|data ~ t_{G-1}(mean, se)。"""
    g = len(means)
    est, se = statistics.mean(means), statistics.stdev(means) / math.sqrt(g)
    df = g - 1
    p_pos = float(stats.t.sf(-est / se, df))
    p_rope = float(stats.t.cdf((0.05 - est) / se, df) - stats.t.cdf((-0.05 - est) / se, df))
    return dict(p_delta_gt_0=p_pos, p_abs_lt_005=p_rope)


# ---------------------------------------------------------------- main
def main() -> int:
    plan = json.load(open(PLAN))["rows"]
    anch = anchors(plan)
    genes = sorted({r["gene"] for r in plan})
    data = {}
    for g in genes:
        tier, obs, models = load_gene(g)
        if obs and models["esm2_650m"] and models["thermompnn"] and len(obs) >= 500:
            data[g] = dict(tier=tier, obs=obs, models=models)

    out = {"n_genes": len(data), "seed": SEED}

    # ---- 每酶每个定义的双阳集合 ----
    duals = {}
    for g, d in data.items():
        obs = d["obs"]
        keys = [k for k in obs if k in d["models"]["esm2_650m"] and k in d["models"]["thermompnn"]]
        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, .8), np.quantile(ac, .8)
        dual80 = {k for i, k in enumerate(keys) if ab[i] >= a80 and ac[i] >= c80}
        wt = anch[g]
        has_anchor = (wt["abundance"]["wt"] is not None and wt["activity"]["wt"] is not None
                      and wt["abundance"]["n"] >= 10 and wt["activity"]["n"] >= 10)
        strict = set()
        strict80 = dual80
        if has_anchor:
            strict = {k for k in keys if obs[k][0] > wt["abundance"]["wt"]
                      and obs[k][1] > wt["activity"]["wt"]}
            strict80 = {k for k in dual80 if obs[k][0] > wt["abundance"]["wt"]
                        and obs[k][1] > wt["activity"]["wt"]}
        duals[g] = dict(keys=keys, dual80=dual80, strict=strict, strict80=strict80,
                        has_anchor=has_anchor, base=len(dual80) / len(keys),
                        base_strict=len(strict) / len(keys) if has_anchor else None,
                        base_strict80=len(strict80) / len(keys))

    # ---- 终点：策略 × 预算（P80 主定义） ----
    dp = defaultdict(dict)   # (B, strategy) -> gene -> dp
    zhr = defaultdict(dict)
    ef = defaultdict(dict)
    for g, d in data.items():
        keys = duals[g]["keys"]
        act = {k: d["models"]["esm2_650m"][k] for k in keys}
        stb = {k: d["models"]["thermompnn"][k] for k in keys}
        for b in BUDGETS:
            for st in ("S_act", "S_stb", "C1", "C2", "C3", "C4", "C5"):
                sel = cascades.select(st, act, stb, b)
                hits = sum(1 for k in sel if k in duals[g]["dual80"])
                dp[(b, st)][g] = hits / len(sel)
                zhr[(b, st)][g] = int(hits == 0)
                ef[(b, st)][g] = (hits / len(sel)) / (duals[g]["base"] or 1e-9)

    # ---- 阈值敏感性：P70 / P90（P80 即主分析） ----
    thr = {}
    for pct in (0.70, 0.90):
        d4, d2 = {}, {}
        for g, d in data.items():
            keys = duals[g]["keys"]
            ab = np.array([d["obs"][k][0] for k in keys])
            ac = np.array([d["obs"][k][1] for k in keys])
            dual = {k for i, k in enumerate(keys)
                    if ab[i] >= np.quantile(ab, pct) and ac[i] >= np.quantile(ac, pct)}
            act = {k: d["models"]["esm2_650m"][k] for k in keys}
            stb = {k: d["models"]["thermompnn"][k] for k in keys}
            rate = {st: sum(1 for k in cascades.select(st, act, stb, B) if k in dual) / B
                    for st in ("S_act", "C2", "C4")}
            d4[g] = rate["C4"] - rate["S_act"]
            d2[g] = rate["C2"] - rate["S_act"]
        gs = list(d4)
        thr[f"P{int(pct*100)}"] = dict(
            C4={f"cluster{k}": contrast(d4, cluster_sets(gs, k)) for k in (14, 8, 24)},
            C2={f"cluster{k}": contrast(d2, cluster_sets(gs, k)) for k in (14, 8, 24)})
    out["threshold_sensitivity"] = thr

    # ---- 14 簇下各策略的 B=24 汇总（表 2） ----
    cl14 = cluster_sets(genes, 14)
    out["strategy_summary_14"] = {
        st: dict(dp_p=statistics.mean(statistics.mean(dp[(B, st)][g] for g in m) for m in cl14.values()),
                 zhr=statistics.mean(statistics.mean(zhr[(B, st)][g] for g in m) for m in cl14.values()),
                 ef=statistics.mean(statistics.mean(ef[(B, st)][g] for g in m) for m in cl14.values()))
        for st in ("S_act", "S_stb", "C1", "C2", "C3", "C4", "C5")}

    # ---- 主对比 ----
    dC2 = {g: dp[(B, "C2")][g] - dp[(B, "S_act")][g] for g in data}
    dC4 = {g: dp[(B, "C4")][g] - dp[(B, "S_act")][g] for g in data}
    out["primary"] = {f"cluster{k}": contrast(dC2, cluster_sets(genes, k)) for k in (14, 8, 24)}
    out["c4"] = {f"cluster{k}": contrast(dC4, cluster_sets(genes, k)) for k in (14, 8, 24)}
    out["bayes_primary_14"] = bayes_normal(out["primary"]["cluster14"]["unit_means"])
    out["bayes_c4_14"] = bayes_normal(out["c4"]["cluster14"]["unit_means"])
    w = stats.wilcoxon(out["primary"]["cluster14"]["unit_means"])
    out["wilcoxon_primary_14"] = dict(statistic=float(w.statistic), p=float(w.pvalue))
    w = stats.wilcoxon(out["c4"]["cluster14"]["unit_means"])
    out["wilcoxon_c4_14"] = dict(statistic=float(w.statistic), p=float(w.pvalue))

    # ---- 预算曲线（供 Fig 2；簇加权） ----
    curves = {}
    for layout in (14, 8, 24):
        cl = cluster_sets(genes, layout)
        curves[f"cluster{layout}"] = {
            str(b): {st: dict(
                dp_p=statistics.mean(statistics.mean(dp[(b, st)][g] for g in m) for m in cl.values()),
                zhr=statistics.mean(statistics.mean(zhr[(b, st)][g] for g in m) for m in cl.values()),
                ef=statistics.mean(statistics.mean(ef[(b, st)][g] for g in m) for m in cl.values()))
                for st in ("S_act", "C2", "C4")}
            for b in BUDGETS}
    out["budget_curves"] = curves

    # ---- Strict / strict80 ----
    strict_res = {}
    for name, key in (("strict", "strict"), ("strict80", "strict80")):
        delta = {}
        for g in data:
            keys = duals[g]["keys"]
            act = {k: data[g]["models"]["esm2_650m"][k] for k in keys}
            stb = {k: data[g]["models"]["thermompnn"][k] for k in keys}
            d = {}
            for st in ("S_act", "C2", "C4"):
                sel = cascades.select(st, act, stb, B)
                S = duals[g][key]
                d[st] = sum(1 for k in sel if k in S) / len(sel)
            delta[g] = d
        sub = {g: v for g, v in delta.items() if key == "strict80" or duals[g]["has_anchor"]}
        d2 = {g: v["C2"] - v["S_act"] for g, v in sub.items()}
        d4 = {g: v["C4"] - v["S_act"] for g, v in sub.items()}
        strict_res[name] = dict(
            n_genes=len(sub),
            C2={f"cluster{k}": contrast(d2, cluster_sets(list(sub), k)) for k in (14, 8, 24)},
            C4={f"cluster{k}": contrast(d4, cluster_sets(list(sub), k)) for k in (14, 8, 24)},
            tier1_C4=statistics.mean(v for g, v in d4.items() if g not in MAPK),
            tier2_C4=statistics.mean(v for g, v in d4.items() if g in MAPK),
            anchorable_tier1_C4=[g for g in d4 if g not in MAPK],
        )
    out["strict"] = strict_res

    # ---- 线性权重族：oracle / LOCO（14 / 8 / 24） ----
    alphas = defaultdict(dict)
    for g, d in data.items():
        keys = duals[g]["keys"]
        def pct(vals):
            order = sorted(range(len(vals)), key=lambda i: vals[i])
            r = [0] * len(vals)
            for rank, i in enumerate(order):
                r[i] = rank / (len(vals) - 1)
            return r
        act = [d["models"]["esm2_650m"][k] for k in keys]
        stb = [d["models"]["thermompnn"][k] for k in keys]
        u, v = pct(act), pct(stb)
        for a in ALPHAS:
            fused = [(1 - a) * u[i] + a * v[i] for i in range(len(keys))]
            order = sorted(range(len(keys)), key=lambda i: -fused[i])[:B]
            alphas[g][a] = sum(1 for i in order if keys[i] in duals[g]["dual80"]) / B
    linear = {}
    for layout in (14, 8, 24):
        cl = cluster_sets(genes, layout)
        def cw(fn):
            return statistics.mean(statistics.mean(fn(g) for g in members)
                                   for members in cl.values())
        a0 = cw(lambda g: alphas[g][0.0])
        best_global = max(ALPHAS, key=lambda a: cw(lambda g, a=a: alphas[g][a]))
        oracle = cw(lambda g: max(alphas[g].values()))
        loco = []
        for c, members in cl.items():
            train = [g for g in genes if g not in members]
            a_hat = max(ALPHAS, key=lambda a: statistics.mean(
                statistics.mean(alphas[g][a] for g in members2)
                for members2 in cluster_sets(train, layout).values()))
            loco.append(statistics.mean(alphas[g][a_hat] for g in members))
        linear[f"cluster{layout}"] = dict(
            alpha0=a0, best_global_alpha=best_global,
            best_global=cw(lambda g: alphas[g][best_global]),
            oracle=oracle, loco=statistics.mean(loco))
    out["linear"] = linear

    # ---- copula 聚合 ----
    copula = {}
    rng = np.random.default_rng(SEED)
    for k in (12, 24):
        p0s, observed = [], 0
        for g, d in data.items():
            keys = duals[g]["keys"]
            esm = np.array([d["models"]["esm2_650m"][x] for x in keys])
            the = np.array([d["models"]["thermompnn"][x] for x in keys])
            rho = stats.spearmanr(esm, the)[0]
            top_e = set(np.array(keys)[np.argsort(-esm)[:k]])
            top_t = set(np.array(keys)[np.argsort(-the)[:k]])
            observed += int(len(top_e & top_t) == 0)
            N, nrep = len(keys), 400
            z = rng.standard_normal((nrep, N, 2))
            z[:, :, 1] = rho * z[:, :, 0] + math.sqrt(1 - rho ** 2) * z[:, :, 1]
            a = np.zeros((nrep, N), bool); b = np.zeros((nrep, N), bool)
            a[np.arange(nrep)[:, None], np.argpartition(z[:, :, 0], N - k, axis=1)[:, -k:]] = True
            b[np.arange(nrep)[:, None], np.argpartition(z[:, :, 1], N - k, axis=1)[:, -k:]] = True
            p0s.append(float(((a & b).sum(axis=1) == 0).mean()))
        dist = np.array([1.0])
        for p in p0s:
            dist = np.convolve(dist, [1 - p, p])
        copula[f"k{k}"] = dict(n=len(p0s), observed_zero=observed,
                               expected_zero=sum(p0s), p0_mean=statistics.mean(p0s),
                               poisson_binomial_p=float(dist[observed:].sum()))
    out["copula"] = copula

    # ---- 尾部分离 vs 互补：互不重叠 top-12 池的双阳率 ----
    per_gene = {}
    for g, d in data.items():
        keys = duals[g]["keys"]
        act = {k: d["models"]["esm2_650m"][k] for k in keys}
        stb = {k: d["models"]["thermompnn"][k] for k in keys}
        te = set(sorted(keys, key=lambda k: -act[k])[:12])
        tt = set(sorted(keys, key=lambda k: -stb[k])[:12])
        c2 = set(cascades.select("C2", act, stb, 12))
        def rate(S):
            return sum(1 for k in S if k in duals[g]["dual80"]) / len(S) if S else float("nan")
        per_gene[g] = dict(esm_only=rate(te - tt), therm_only=rate(tt - te),
                           rrf=rate(c2), base=duals[g]["base"])
    diff = {g: per_gene[g]["esm_only"] - per_gene[g]["therm_only"] for g in per_gene
            if per_gene[g]["esm_only"] == per_gene[g]["esm_only"]
            and per_gene[g]["therm_only"] == per_gene[g]["therm_only"]}
    out["tail"] = dict(
        per_gene=per_gene,
        mean_esm_only=statistics.mean(v["esm_only"] for v in per_gene.values() if v["esm_only"] == v["esm_only"]),
        mean_therm_only=statistics.mean(v["therm_only"] for v in per_gene.values() if v["therm_only"] == v["therm_only"]),
        mean_rrf=statistics.mean(v["rrf"] for v in per_gene.values()),
        base=statistics.mean(v["base"] for v in per_gene.values()),
        diff_cluster14=contrast(diff, cluster_sets(list(diff), 14)))

    # ---- 机械零模型 ----
    mech = {}
    aam = json.load(open(RES / "activity_axis_mechanism.json"))["records"]
    obs_med = np.array([r["med_pct"] for r in aam])
    pred = []
    for r in aam:
        N, rho = 6000, r["rho_act"]
        z = rng.standard_normal((80, N, 2))
        z[:, :, 1] = rho * z[:, :, 0] + math.sqrt(1 - rho ** 2) * z[:, :, 1]
        act_pct = np.argsort(np.argsort(z[:, :, 1], axis=1), axis=1) / (N - 1)
        sc_pct = np.argsort(np.argsort(z[:, :, 0], axis=1), axis=1) / (N - 1)
        dual = act_pct >= .8
        pred.append(statistics.mean(np.median(sc_pct[i][dual[i]]) for i in range(80)))
    mech["r_mech_vs_obs"] = float(stats.pearsonr(pred, obs_med)[0])
    mech["mean_residual"] = float(np.mean(obs_med - np.array(pred)))
    mech["sd_residual"] = float(np.std(obs_med - np.array(pred)))
    mech["spearman_obs_act"] = float(stats.spearmanr([r["rho_act"] for r in aam], obs_med)[0])
    mech["pearson_obs_abn"] = float(stats.pearsonr([r["rho_abn"] for r in aam], obs_med)[0])
    mech["per_gene"] = [dict(gene=r["gene"], rho_act=r["rho_act"], rho_abn=r["rho_abn"],
                             observed=r["med_pct"], mechanical=p)
                        for r, p in zip(aam, pred)]
    out["mechanical"] = mech

    # ---- 单模型 ----
    mpnn_dp, esm_dp, best = [], [], []
    for g, d in data.items():
        keys = duals[g]["keys"]
        mp = d["models"]["mpnn"]
        if not mp:
            continue
        order = sorted(keys, key=lambda k: -mp.get(k, -1e9))[:B]
        r = sum(1 for k in order if k in duals[g]["dual80"]) / B
        mpnn_dp.append(r)
        esm_dp.append(dp[(B, "S_act")][g])
        best.append(max(r, dp[(B, "S_act")][g], dp[(B, "S_stb")][g]))
    out["models"] = dict(mpnn_alone=statistics.mean(mpnn_dp),
                         esm_alone=statistics.mean(esm_dp),
                         per_enzyme_best=statistics.mean(best),
                         n=len(mpnn_dp))

    # ---- 断言：与既有主结果一致 ----
    assert abs(out["primary"]["cluster8"]["estimate"] + 0.017463235294117637) < 1e-9, out["primary"]
    assert abs(out["c4"]["cluster8"]["estimate"] - 0.02604166666666668) < 1e-9, out["c4"]
    assert abs(out["strict"]["strict80"]["C4"]["cluster8"]["estimate"] - 0.02083333) < 2e-3

    (RES / "canonical_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    print("== 主对比 C2 − S_act (B=24) ==")
    for k, r in out["primary"].items():
        print(f"  {k:10s} n={r['n_units']:2d} Δ={r['estimate']:+.5f} "
              f"tCI[{r['ci_t'][0]:+.4f},{r['ci_t'][1]:+.4f}] p={r['p_two_sided_t']:.4f} "
              f"wild={r['p_wild']} pEq={r['p_H0_ge_005']:.2e} sf={r['signflip_p_H0_ge_005']}")
    print("== C4 − S_act ==")
    for k, r in out["c4"].items():
        print(f"  {k:10s} n={r['n_units']:2d} Δ={r['estimate']:+.5f} "
              f"tCI[{r['ci_t'][0]:+.4f},{r['ci_t'][1]:+.4f}] p={r['p_two_sided_t']:.4f}")
    print("strict:", json.dumps({k: {"n": v["n_genes"],
                                     "C4_14": round(v["C4"]["cluster14"]["estimate"], 5),
                                     "C4_8": round(v["C4"]["cluster8"]["estimate"], 5),
                                     "C4_24": round(v["C4"]["cluster24"]["estimate"], 5),
                                     "C2_14": round(v["C2"]["cluster14"]["estimate"], 5)}
                                 for k, v in out["strict"].items()}, ensure_ascii=False))
    print("linear:", json.dumps(out["linear"], ensure_ascii=False))
    print("copula:", json.dumps(out["copula"], ensure_ascii=False))
    print("tail:", round(out["tail"]["mean_esm_only"], 4), round(out["tail"]["mean_therm_only"], 4),
          round(out["tail"]["mean_rrf"], 4), round(out["tail"]["base"], 4))
    print("bayes:", out["bayes_primary_14"], out["bayes_c4_14"])
    print("wilcoxon:", out["wilcoxon_primary_14"], out["wilcoxon_c4_14"])
    print("models:", out["models"])
    print(f"→ {RES/'canonical_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
