#!/usr/bin/env python3
"""28_contrast_checks.py — 独立的簇级对比复核：稿件中每个数字都从结果文件重新计算。

动机：manuscript/REVIEW.md 是模拟审稿意见，其中的数字是评审者自己算的。
**不能直接引用**——评审者可能算错。本脚本把每一条主张重新算一遍，
输出 results/contrast_checks.json，并在终端打印「稿件值 vs 本脚本复算」。

复算项：
1. 主对比（C2−S_act, B=24）在 8 簇 / 14–15 家族簇 / 24 酶 三种口径下的估计与 SE
2. H0: Δ ≥ +0.05 的单侧 p（test inversion 的正式形式）
3. 8 簇 exact sign-flip
4. C4 的 Tier 1 / Tier 2 分解与三种口径
5. linear family 的簇加权 oracle 与 LOCO
6. copula 聚合检验：期望零重叠酶数、观测值、Poisson-binomial
7. 活性轴机制的机械零模型
8. ProteinMPNN 单模型的 DP-P 与 per-enzyme best

群集定义（8 簇）：7 个 Tier 1 各成 1 簇 + 17 个 MAPK 合成 1 簇。
家族定义（14/15 簇）：按同源家族划分 MAPK，Tier 1 仍各成 1 簇。
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
PROC = HERE / "data" / "processed" / "paired"

B = 24
MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}

# 同源家族（14 簇）：GRB2 与 SOS 合并为 adaptor/GEF
FAM14 = {
    "RAS": {"KRAS", "MRAS"},
    "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"},
    "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"},
    "PTPN11": {"PTPN11"},
}
# 15 簇：GRB2（adaptor）与 SOS（GEF）拆开
FAM15 = dict(FAM14)
FAM15.pop("adaptor/GEF")
FAM15["adaptor"] = {"GRB2"}
FAM15["GEF"] = {"SOS1", "SOS2"}

RNG = np.random.default_rng(20261126)


def load_deltas():
    rows = list(csv.DictReader(open(RES / "cascade_results.csv")))
    d = {}
    for r in rows:
        if int(r["budget"]) != B:
            continue
        d.setdefault(r["gene"], {})[r["strategy"]] = float(r["dp_p"])
    return d


def cluster_means(per_gene: dict, clusters: dict) -> list:
    return [statistics.mean(per_gene[g] for g in members if g in per_gene)
            for members in clusters.values() if any(g in per_gene for g in members)]


def clusters8(genes):
    """7 个 Tier 1 各成 1 簇 + 17 个 MAPK 合成 1 簇（主分析口径）。"""
    c = {g: {g} for g in genes if g not in MAPK}
    c["__MAPK__"] = set(MAPK) & set(genes)
    return c


def stat_block(vals):
    n = len(vals)
    m = statistics.mean(vals)
    se = statistics.stdev(vals) / math.sqrt(n) if n > 1 else float("nan")
    t = m / se if se else float("nan")
    return dict(n=n, mean=m, se=se, t=t,
                p_zero=2 * stats.t.sf(abs(t), n - 1),
                p_H0_ge_005=stats.t.cdf((m - 0.05) / se, n - 1) if se else float("nan"))


def main() -> int:
    out = {}
    d24 = load_deltas()
    dC2 = {g: s["C2"] - s["S_act"] for g, s in d24.items()}
    dC4 = {g: s["C4"] - s["S_act"] for g, s in d24.items()}

    # ---- 1. 主对比，三种口径 ----
    c8 = clusters8(d24)
    fams = {"fam14": {**FAM14, **{g: {g} for g in d24 if g not in MAPK}},
            "fam15": {**FAM15, **{g: {g} for g in d24 if g not in MAPK}}}
    out["C2_cluster8"] = stat_block(cluster_means(dC2, c8))
    out["C2_enzyme"] = stat_block(list(dC2.values()))
    for name, cl in fams.items():
        out[f"C2_{name}"] = stat_block(cluster_means(dC2, cl))
    out["C4_cluster8"] = stat_block(cluster_means(dC4, c8))
    out["C4_enzyme"] = stat_block(list(dC4.values()))
    for name, cl in fams.items():
        out[f"C4_{name}"] = stat_block(cluster_means(dC4, cl))

    # ---- 2. exact sign-flip（8 簇） ----
    cm = cluster_means(dC2, c8)
    # 全部簇均值都 < 0.05 时，单侧（H0: Δ≥0.05）精确 p = (1/2)^8
    out["C2_signflip_all_below_005"] = all(v < 0.05 for v in cm)
    out["C2_signflip_p"] = 0.5 ** len(cm) if out["C2_signflip_all_below_005"] else float("nan")

    # ---- 3. C4 分层 ----
    t1 = [dC4[g] for g in dC4 if g not in MAPK]
    t2 = [dC4[g] for g in dC4 if g in MAPK]
    out["C4_tier1_mean"] = statistics.mean(t1)
    out["C4_tier2_mean"] = statistics.mean(t2)
    out["C4_tier1_wins"] = sum(1 for v in t1 if v > 0)
    out["C4_tier1_ties"] = sum(1 for v in t1 if v == 0)
    out["C4_tier2_pos"] = sum(1 for v in t2 if v > 0)
    out["C4_tier2_neg"] = sum(1 for v in t2 if v < 0)
    out["C4_pos_genes"] = sorted(g for g, v in dC4.items() if v > 0)
    out["C4_neg_genes"] = sorted(g for g, v in dC4.items() if v < 0)
    out["C2_max_gain"] = max(dC2.values())
    out["C2_max_gain_genes"] = sorted(g for g, v in dC2.items() if v == max(dC2.values()))

    # ---- 4. linear family 簇加权 ----
    fh = json.load(open(RES / "fusion_headroom.json"))
    pe = {r["gene"]: r for r in fh["per_enzyme"]}
    cwm = lambda key: statistics.mean(cluster_means({g: r[key] for g, r in pe.items()}, c8))
    out["linear_cluster_a0"] = cwm("dp_alpha0")
    out["linear_cluster_oracle"] = cwm("dp_best_alpha")
    out["linear_cluster_loco"] = fh["mean_dp_loco_cluster_weighted"]
    out["linear_enzyme_a0"] = fh["mean_dp_alpha0"]
    out["linear_enzyme_oracle"] = fh["mean_dp_oracle"]
    out["linear_enzyme_loco"] = fh["mean_dp_loco_enzyme_weighted"]

    # ---- 5. copula 聚合检验（k=12 与 24） ----
    cop = list(csv.DictReader(open(RES / "tail_copula.csv")))
    for k in (12, 24):
        sub = [r for r in cop if int(r["k"]) == k]
        observed = sum(1 for r in sub if float(r["observed"]) == 0)
        p0s = []
        nrep = 400   # P(0) 的 MC 误差 ~0.025/sqrt -> 聚合和误差 ~0.15，足够区分 9 vs 21
        for r in sub:
            N, rho = int(r["N"]), float(r["rho"])
            z = RNG.standard_normal((nrep, N, 2))
            z[:, :, 1] = rho * z[:, :, 0] + math.sqrt(1 - rho ** 2) * z[:, :, 1]
            # top-k 集合 = argpartition 的最后 k 个（O(N)，不做全排序）
            a = np.zeros((nrep, N), dtype=bool)
            b = np.zeros((nrep, N), dtype=bool)
            a[np.arange(nrep)[:, None], np.argpartition(z[:, :, 0], N - k, axis=1)[:, -k:]] = True
            b[np.arange(nrep)[:, None], np.argpartition(z[:, :, 1], N - k, axis=1)[:, -k:]] = True
            overlap = (a & b).sum(axis=1)
            p0s.append(float((overlap == 0).mean()))
        # Poisson-binomial
        dist = np.array([1.0])
        for p in p0s:
            dist = np.convolve(dist, [1 - p, p])
        tail = float(dist[observed:].sum()) if observed < len(dist) else 0.0
        out[f"copula_k{k}"] = dict(
            n_enzymes=len(sub), observed_zero=observed,
            expected_zero=sum(p0s), p0_mean=statistics.mean(p0s),
            poisson_binomial_p=tail)

    # ---- 6. 活性轴机械零模型 ----
    aam = json.load(open(RES / "activity_axis_mechanism.json"))["records"]
    obs_med = np.array([r["med_pct"] for r in aam])
    rho_act = np.array([r["rho_act"] for r in aam])
    rho_abn = np.array([r["rho_abn"] for r in aam])
    mech = []
    for r in aam:
        N = 4000
        rho = r["rho_act"]
        z = RNG.standard_normal((100, N, 2))
        z[:, :, 1] = rho * z[:, :, 0] + math.sqrt(1 - rho ** 2) * z[:, :, 1]
        act_pct = np.argsort(np.argsort(z[:, :, 1], axis=1), axis=1) / (N - 1)
        dual = act_pct >= 0.8
        score_pct = np.argsort(np.argsort(z[:, :, 0], axis=1), axis=1) / (N - 1)
        med = np.array([np.median(score_pct[i][dual[i]]) for i in range(100)])
        mech.append(np.nanmean(med))
    mech = np.array(mech)
    out["activity_axis"] = dict(
        rho_obs_act_vs_med=float(stats.pearsonr(rho_act, obs_med)[0]),
        rho_mech_vs_obs=float(stats.pearsonr(mech, obs_med)[0]),
        spearman_mech_vs_obs=float(stats.spearmanr(mech, obs_med)[0]),
        mean_residual=float(np.mean(obs_med - mech)),
        sd_residual=float(np.std(obs_med - mech)),
        rho_obs_abn_vs_med=float(stats.pearsonr(rho_abn, obs_med)[0]),
    )

    # ---- 7. ProteinMPNN 单模型 ----
    hdr = None
    best_per_enzyme = {}
    dp_mpnn, dp_esm = [], []
    for g in d24:
        tier = "T2" if g in MAPK else "T1"
        p = PROC / f"{tier}_{g}.csv"
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in csv.DictReader(open(p))}
        try:
            mp = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(RES / "scores" / f"mpnn_{g}.csv"))}
        except FileNotFoundError:
            continue
        keys = [k for k in obs if k in mp]
        if len(keys) < 500:
            continue
        a = np.array([obs[k][0] for k in keys])
        c = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(a, .8), np.quantile(c, .8)
        dual = (a >= a80) & (c >= c80)
        order = np.argsort(-np.array([mp[k] for k in keys]))[:B]
        rate = float(dual[order].mean())
        best_per_enzyme[g] = max(rate, d24[g]["S_act"])
        dp_mpnn.append(rate)
        dp_esm.append(d24[g]["S_act"])
    out["mpnn_alone_dp"] = statistics.mean(dp_mpnn)
    out["esm2_alone_dp"] = statistics.mean(dp_esm)
    out["per_enzyme_best_dp"] = statistics.mean(best_per_enzyme.values())
    out["mpnn_beats_esm_count"] = sum(1 for a, b in zip(dp_mpnn, dp_esm) if a > b)

    (RES / "contrast_checks.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    print("=" * 78)
    print("主对比 C2 − S_act（B=24）")
    for k in ("C2_cluster8", "C2_fam14", "C2_fam15", "C2_enzyme"):
        s = out[k]
        print(f"  {k:12s} n={s['n']:2d}  Δ={s['mean']:+.5f}  SE={s['se']:.5f}  "
              f"t={s['t']:+.3f}  p(0)={s['p_zero']:.4f}  p(H0:Δ≥.05)={s['p_H0_ge_005']:.2e}")
    print(f"  sign-flip（8 簇，全部 < .05）: p = {out['C2_signflip_p']:.4f}")
    print(f"  逐酶最大增益 {out['C2_max_gain']:+.4f}（{', '.join(out['C2_max_gain_genes'])}）")
    print("C4 − S_act")
    for k in ("C4_cluster8", "C4_fam14", "C4_fam15", "C4_enzyme"):
        s = out[k]
        print(f"  {k:12s} n={s['n']:2d}  Δ={s['mean']:+.5f}  SE={s['se']:.5f}  "
              f"t={s['t']:+.3f}  p(0)={s['p_zero']:.4f}")
    print(f"  Tier1 {out['C4_tier1_mean']:+.5f}（{out['C4_tier1_wins']}胜/{out['C4_tier1_ties']}平）"
          f"  Tier2 {out['C4_tier2_mean']:+.5f}（{out['C4_tier2_pos']}正/{out['C4_tier2_neg']}负）")
    print(f"  正增益: {', '.join(out['C4_pos_genes'])}")
    print(f"  负增益: {', '.join(out['C4_neg_genes'])}")
    print("linear family")
    print(f"  cluster: α0={out['linear_cluster_a0']:.4f} oracle={out['linear_cluster_oracle']:.4f} "
          f"LOCO={out['linear_cluster_loco']:.4f}")
    print(f"  enzyme : α0={out['linear_enzyme_a0']:.4f} oracle={out['linear_enzyme_oracle']:.4f} "
          f"LOCO={out['linear_enzyme_loco']:.4f}")
    print("copula")
    for k in (12, 24):
        c = out[f"copula_k{k}"]
        print(f"  k={k}: 观测零重叠 {c['observed_zero']}/{c['n_enzymes']}，"
              f"期望 {c['expected_zero']:.2f}（P0 均值 {c['p0_mean']:.3f}），"
              f"Poisson-binomial p = {c['poisson_binomial_p']:.2e}")
    a = out["activity_axis"]
    print("activity axis")
    print(f"  ρ(ρ_act, med)={a['rho_obs_act_vs_med']:+.3f}  "
          f"机械零模型 vs 观测 r={a['rho_mech_vs_obs']:.3f}（Spearman {a['spearman_mech_vs_obs']:.3f}）  "
          f"残差均值 {a['mean_residual']:+.3f}±{a['sd_residual']:.3f}")
    print(f"  ρ(ρ_abn, med)={a['rho_obs_abn_vs_med']:+.3f}")
    print("单模型")
    print(f"  MPNN均值 {out['mpnn_alone_dp']:.4f}  ESM-2均值 {out['esm2_alone_dp']:.4f}  "
          f"per-enzyme best {out['per_enzyme_best_dp']:.4f}  MPNN>ESM 的酶 {out['mpnn_beats_esm_count']}/24")
    print(f"→ {RES/'contrast_checks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
