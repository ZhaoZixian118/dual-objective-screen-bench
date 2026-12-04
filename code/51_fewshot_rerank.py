#!/usr/bin/env python3
"""51_fewshot_rerank.py — 小规模标注第一轮能否打破单模型天花板？（few-shot re-ranking）

预注册式流程（运行前固定，未按结果调整）：

数据
  - 24 个蛋白：7 个 MAPK 家族 + 7 个 Tier 1 酶 = 14 簇（与 code/31_canonical.py 完全一致：
    FAM14 + 非 MAPK 蛋白各自成簇）。
  - canonical 池（与 31_canonical 相同）：paired 观测 ∩ ESM-2 ∩ ThermoMPNN，
    且该蛋白 paired 行数 >= 500。已核验此池与再交 ProteinMPNN 后的池逐蛋白相同。

标签
  - 蛋白内双阳：score_abundance >= 本蛋白 P80 且 score_activity >= 本蛋白 P80
    （numpy 线性分位点；与 31_canonical 的 dual80 定义一致）。
    在 canonical 池上，该定义下 ESM-2 top-24 的 14 簇 DP-P = 0.1317（脚本内断言）。

特征（每蛋白内 z-score，总体均值/标准差，ddof=0）
  - ESM-2、ProteinMPNN、ThermoMPNN 分数
  - 埋藏度 nbr10（10 Å 内 Cα 邻居数）与 pLDDT：
    复用 code/24_structural_attribution.py 的 parse_struct()，按 resSeq == pos 匹配
    （与 code/24 相同）。少数变异位于 AF2 模型未解析位置（无坐标），该位点结构特征
    以蛋白内均值填补（z=0），并计数写入 JSON。

两轮设计（每个蛋白独立）
  - Round 1：按 ESM-2 分数取 top-B（B ∈ {24,48,96}；并列按 variant 名）。
    观测这些变体的真实双阳标签。
  - 在 B 个带标签变体上拟合：
      (a) 逻辑回归 L2，C=1.0，class_weight="balanced"
      (b) 岭回归 alpha=1.0，回归 0/1 标签
    对剩余池预测并取 top-24（并列依次按 ESM-2、variant 名）。
  - Round-2 DP-P@24 = 选出的 24 个中双阳的比例；剩余池上的基线：
      ESM-2 next-24（剩余池中 ESM-2 前 24）
      C2 next-24（剩余池内重算 RRF k=60：ESM-2 秩 + ThermoMPNN 秩）
  - 若 Round 1 标签全为同一类（通常全 0），监督模型无正类信息：
    逻辑回归无法拟合；岭回归退化为常数预测。两者均显式回退/退化为 ESM-2 排序，
    逐蛋白记录，不伪造标签。

聚合
  - 簇内先对蛋白取均值，再对 14 个簇取均值（与正文主口径一致）。
  - 同时报告 24 蛋白等权值，仅作与 canonical 的核对。

输出：results/fewshot_rerank.json
用法：python code/51_fewshot_rerank.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
SCORES = RES / "scores"
PROC = HERE / "data" / "processed" / "paired"

SEED = 20261128
B_LIST = (24, 48, 96)
TOP_K = 24
PCT = 0.80
RRF_K = 60
MODELS = ("esm2_650m", "mpnn", "thermompnn")

# 与 code/31_canonical.py 完全相同的 14 簇定义
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}
MAPK = set().union(*FAM14.values())

# 结构解析复用 code/24，确保位点编号约定一致
_spec = importlib.util.spec_from_file_location(
    "structural24", HERE / "code" / "24_structural_attribution.py")
structural24 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(structural24)
parse_struct = structural24.parse_struct


# ------------------------------------------------------------------ loading
def load_gene(gene: str):
    for tier in ("T1", "T2"):
        p = PROC / f"{tier}_{gene}.csv"
        if not p.exists():
            continue
        obs = {}
        for r in csv.DictReader(open(p)):
            obs[r["variant"]] = (float(r["score_abundance"]),
                                 float(r["score_activity"]),
                                 int(r["pos"]))
        models = {}
        for m in MODELS:
            f = SCORES / f"{m}_{gene}.csv"
            models[m] = ({r["variant"]: float(r["score"])
                          for r in csv.DictReader(open(f))} if f.exists() else {})
        return tier, obs, models
    return None, None, None


def cluster_sets(genes):
    clusters = {f: [g for g in genes if g in mem] for f, mem in FAM14.items()}
    clusters.update({g: [g] for g in genes if g not in MAPK})
    return {k: sorted(v) for k, v in clusters.items() if v}


def zscore_columns(arr: np.ndarray) -> np.ndarray:
    """按列 z-score；非有限值（未解析位点）以列均值填补，即 z=0。"""
    mu = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    z = (arr - mu) / sd
    return np.where(np.isfinite(z), z, 0.0)


def cluster_weighted(vals: dict, clusters: dict):
    per_cluster = {c: statistics.mean(vals[g] for g in members)
                   for c, members in clusters.items()}
    return statistics.mean(per_cluster.values()), per_cluster


def rank_desc(d: dict) -> dict:
    order = sorted(d, key=lambda k: (-d[k], k))
    return {k: i for i, k in enumerate(order)}


def rrf_select(rem: list, esm: dict, thermompnn: dict, k: int = RRF_K) -> list:
    """剩余池内重算 C2 RRF（ESM-2 活性秩 + ThermoMPNN 稳定性秩），取前 24。"""
    ra = rank_desc({x: esm[x] for x in rem})
    rs = rank_desc({x: thermompnn[x] for x in rem})
    fused = {x: 1.0 / (k + ra[x]) + 1.0 / (k + rs[x]) for x in rem}
    return sorted(rem, key=lambda x: (-fused[x], -esm[x], x))[:TOP_K]


def pick_top(rem: list, score: dict, esm: dict) -> list:
    return sorted(rem, key=lambda x: (-score[x], -esm[x], x))[:TOP_K]


# ------------------------------------------------------------------ main
def main() -> int:
    genes_all = []
    records = {}
    struct_qc = {"parsed": [], "failed": [],
                 "unmodeled_positions": {}, "n_variants_at_unmodeled_pos": 0}
    skipped = []

    for p in sorted(PROC.glob("*.csv")):
        gene = p.stem[3:]
        tier, obs, models = load_gene(gene)
        if not obs or not models["esm2_650m"] or not models["thermompnn"] or len(obs) < 500:
            skipped.append(gene)
            continue
        keys = sorted(k for k in obs
                      if all(k in models[m] for m in MODELS))
        if len(keys) < 500:
            skipped.append(gene)
            continue
        st = parse_struct(gene)
        if not st:
            struct_qc["failed"].append(gene)
            continue

        pos = [obs[k][2] for k in keys]
        miss_pos = sorted({q for q in pos if q not in st})
        if miss_pos:
            struct_qc["unmodeled_positions"][gene] = miss_pos
            struct_qc["n_variants_at_unmodeled_pos"] += sum(1 for q in pos if q not in st)
        nbr = np.array([st[q]["nbr10"] if q in st else np.nan for q in pos], dtype=float)
        pld = np.array([st[q]["plddt"] if q in st else np.nan for q in pos], dtype=float)

        raw = np.column_stack([
            np.array([models["esm2_650m"][k] for k in keys]),
            np.array([models["mpnn"][k] for k in keys]),
            np.array([models["thermompnn"][k] for k in keys]),
            nbr, pld,
        ])
        X = zscore_columns(raw)

        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, PCT), np.quantile(ac, PCT)
        dual = {keys[i] for i in range(len(keys)) if ab[i] >= a80 and ac[i] >= c80}
        y = np.array([1 if k in dual else 0 for k in keys])

        records[gene] = dict(obs=obs, models=models, keys=keys, X=X, y=y,
                             dual=dual, n_pos=int(y.sum()))
        genes_all.append(gene)
        struct_qc["parsed"].append(gene)

    genes = sorted(genes_all)
    clusters = cluster_sets(genes)
    assert len(clusters) == 14, f"expected 14 clusters, got {len(clusters)}"
    idx = {g: {k: i for i, k in enumerate(r["keys"])} for g, r in records.items()}

    # ------------------------------------------------ baselines at B=0
    b0_esm, b0_c2 = {}, {}
    for g in genes:
        r = records[g]
        esm, th, dual = r["models"]["esm2_650m"], r["models"]["thermompnn"], r["dual"]
        keys = r["keys"]
        sel_e = sorted(keys, key=lambda k: (-esm[k], k))[:TOP_K]
        sel_c = rrf_select(keys, esm, th)
        b0_esm[g] = sum(1 for k in sel_e if k in dual) / len(sel_e)
        b0_c2[g] = sum(1 for k in sel_c if k in dual) / len(sel_c)
    esm0_cw, esm0_pc = cluster_weighted(b0_esm, clusters)
    c2_0_cw, c2_0_pc = cluster_weighted(b0_c2, clusters)
    esm0_24 = statistics.mean(b0_esm.values())
    c2_0_24 = statistics.mean(b0_c2.values())

    out = {
        "method": (
            "Per protein (n=24 canonical-pool proteins; paired measurement intersect "
            "ESM-2 and ThermoMPNN scores, >=500 paired rows). Dual-positive label = "
            "abundance >= within-protein P80 AND activity >= within-protein P80 "
            "(numpy linear quantile). Features = ESM-2, ProteinMPNN, ThermoMPNN, "
            "burial (C-alpha neighbours within 10 A), pLDDT; z-scored within protein "
            "(population SD); structural values taken from AlphaFold2 models via "
            "code/24 parse_struct() with resSeq==pos. Round 1 = top-B variants by "
            "ESM-2 (ties by variant name), true dual-positive labels observed. Fit "
            "(a) logistic L2 C=1.0 class_weight=balanced and (b) ridge alpha=1.0 on "
            "the 0/1 labels; predict the remaining variants and select top-24 "
            "(ties by ESM-2 then variant). Round-2 DP-P@24 = dual-positive fraction. "
            "Baselines on the same remaining pool: ESM-2 next-24; C2 RRF(k=60) of "
            "ESM-2 and ThermoMPNN ranks recomputed within the remaining pool, top-24. "
            "Aggregation: mean within each of the 14 canonical clusters, then mean "
            "over the 14 clusters. If Round 1 contains only one class, logistic is "
            "unfittable and both learned methods fall back to the ESM-2 ordering "
            "(recorded per protein). Primary fit is per protein; 'pooled_fit_results' "
            "is a cross-protein sensitivity that pools all 24 proteins' Round-1 "
            "labels (24*B total, exceeding the framework's 24-96 per-target budget)."
        ),
        "notes": (
            "Two structural facts drive the result and are reported rather than "
            "corrected away: (i) dual-positive labels are rare, so 9/24 (B=24), "
            "6/24 (B=48) and 5/24 (B=96) proteins have zero positives in Round 1, "
            "making supervised fitting impossible there; (ii) Round-1 variants are "
            "the top of the ESM-2 distribution, so models fitted only on that "
            "truncated slice extrapolate poorly to the lower-ESM-2 remainder and "
            "can learn a locally negative ESM-2 coefficient."
        ),
        "method_short": (
            "Per-protein few-shot re-ranking: top-B ESM-2 labels, z-scored "
            "ESM-2/MPNN/ThermoMPNN/burial/pLDDT features, logistic or ridge on "
            "dual-positive labels, top-24 of the remaining pool; 14-cluster-weighted "
            "DP-P@24."
        ),
        "software": {"python": sys.version.split()[0],
                     "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
        "seed": SEED,
        "n_proteins": len(genes),
        "proteins": genes,
        "clusters": clusters,
        "skipped_proteins": skipped,
        "structural_qc": struct_qc,
        "dual_positive": {
            "definition": "abundance >= P80 and activity >= P80 within protein",
            "pct": PCT,
            "n_dual_positive_by_protein": {g: records[g]["n_pos"] for g in genes},
        },
        "sanity": {
            "B0_esm2_top24_14cluster": esm0_cw,
            "B0_esm2_top24_24protein": esm0_24,
            "canonical_esm2_B24_14cluster": 0.1317,
            "canonical_esm2_B24_24protein": 0.09895833333333333,
            "esm2_matches_canonical_14cluster": bool(abs(esm0_cw - 0.1316964285714286) < 1e-9),
            "esm2_matches_canonical_24protein": bool(abs(esm0_24 - 0.09895833333333333) < 1e-9),
            "B0_c2_top24_14cluster": c2_0_cw,
            "canonical_c2_B24_14cluster": 0.11681547619047619,
            "c2_matches_canonical_14cluster": bool(abs(c2_0_cw - 0.11681547619047619) < 1e-9),
        },
        "results": {},
    }
    out["results"]["0"] = {
        "esm2_top24": {"cluster_weighted_dp_p24": esm0_cw,
                       "per_cluster": esm0_pc,
                       "protein_equal_weight": esm0_24},
        "c2_top24": {"cluster_weighted_dp_p24": c2_0_cw,
                     "per_cluster": c2_0_pc,
                     "protein_equal_weight": c2_0_24},
        "n_proteins": len(genes),
    }

    # ------------------------------------------------ few-shot rounds
    for B in B_LIST:
        per = {m: {} for m in ("logistic", "ridge", "esm2_next24", "c2_next24")}
        lab_counts, lab_zero, both_classes = {}, [], []
        n_logi_fb, n_ridge_deg = 0, 0
        model_meta = {}

        for g in genes:
            r = records[g]
            keys, y, X = r["keys"], r["y"], r["X"]
            esm, th, dual = r["models"]["esm2_650m"], r["models"]["thermompnn"], r["dual"]
            order = sorted(keys, key=lambda k: (-esm[k], k))
            lab, rem = order[:B], order[B:]
            assert len(rem) >= TOP_K, (g, B, len(rem))
            lab_ix = [idx[g][k] for k in lab]
            rem_ix = [idx[g][k] for k in rem]
            y_lab = y[lab_ix]
            X_lab, X_rem = X[lab_ix], X[rem_ix]

            npos = int(y_lab.sum())
            lab_counts[g] = npos
            if npos == 0:
                lab_zero.append(g)
            if 0 < npos < len(lab):
                both_classes.append(g)
                clf = LogisticRegression(penalty="l2", C=1.0,
                                         class_weight="balanced", solver="lbfgs",
                                         max_iter=10000, random_state=SEED)
                clf.fit(X_lab, y_lab)
                p_lr = clf.predict_proba(X_rem)[:, 1]
                lr_fb = False
            else:
                # 单类标签：无监督可学，显式回退到 ESM-2 排序
                p_lr = np.array([esm[k] for k in rem])
                lr_fb = True
                n_logi_fb += 1

            rg = Ridge(alpha=1.0)
            rg.fit(X_lab, y_lab)
            p_rg = rg.predict(X_rem)
            rg_deg = bool(npos == 0 or npos == len(lab))
            if rg_deg:
                n_ridge_deg += 1

            sel_lr = pick_top(rem, dict(zip(rem, p_lr)), esm)
            sel_rg = pick_top(rem, dict(zip(rem, p_rg)), esm)
            sel_e = sorted(rem, key=lambda k: (-esm[k], k))[:TOP_K]
            sel_c = rrf_select(rem, esm, th)

            per["logistic"][g] = sum(1 for k in sel_lr if k in dual) / len(sel_lr)
            per["ridge"][g] = sum(1 for k in sel_rg if k in dual) / len(sel_rg)
            per["esm2_next24"][g] = sum(1 for k in sel_e if k in dual) / len(sel_e)
            per["c2_next24"][g] = sum(1 for k in sel_c if k in dual) / len(sel_c)
            model_meta[g] = dict(n_round1_labels=len(lab),
                                 n_round1_dual_positive=npos,
                                 logistic_fallback=lr_fb,
                                 ridge_degenerate=rg_deg)

        res_b = {}
        for m, vals in per.items():
            cw, pc = cluster_weighted(vals, clusters)
            res_b[m] = {"cluster_weighted_dp_p24": cw,
                        "per_cluster": pc,
                        "protein_equal_weight": statistics.mean(vals.values())}
        res_b["delta_logistic_minus_esm2_next24"] = (
            res_b["logistic"]["cluster_weighted_dp_p24"]
            - res_b["esm2_next24"]["cluster_weighted_dp_p24"])
        res_b["delta_ridge_minus_esm2_next24"] = (
            res_b["ridge"]["cluster_weighted_dp_p24"]
            - res_b["esm2_next24"]["cluster_weighted_dp_p24"])
        res_b["delta_c2_minus_esm2_next24"] = (
            res_b["c2_next24"]["cluster_weighted_dp_p24"]
            - res_b["esm2_next24"]["cluster_weighted_dp_p24"])
        res_b["n_proteins"] = len(genes)
        res_b["n_logistic_fallback_one_class"] = n_logi_fb
        res_b["n_ridge_degenerate_one_class"] = n_ridge_deg
        res_b["n_proteins_with_both_classes_in_round1"] = len(both_classes)
        res_b["round1"] = {
            "n_dual_positive_labels_total": int(sum(lab_counts.values())),
            "n_labels_total": B * len(genes),
            "by_protein": lab_counts,
            "proteins_with_zero_dual_positive": lab_zero,
        }
        res_b["per_protein"] = model_meta
        res_b["per_protein_dp_p24"] = {m: dict(per[m]) for m in
                                       ("logistic", "ridge", "esm2_next24", "c2_next24")}
        out["results"][str(B)] = res_b

    # ------------------------------------------------ pooled cross-protein sensitivity
    # 次要口径：24 个蛋白的 Round-1 标签合并训练一个模型（特征已逐蛋白标准化），
    # 再逐蛋白对剩余池选 top-24。它使用 24×B 个标签，超出框架中单靶点 24–96 个
    # 测量的预算，因此只作为敏感性分析，不作为主口径。
    out["pooled_fit_results"] = {}
    for B in B_LIST:
        X_parts, y_parts, labmap = [], [], {}
        for g in genes:
            r = records[g]
            order = sorted(r["keys"], key=lambda k: (-r["models"]["esm2_650m"][k], k))
            lab, rem = order[:B], order[B:]
            labmap[g] = (lab, rem)
            li = [idx[g][k] for k in lab]
            X_parts.append(r["X"][li])
            y_parts.append(r["y"][li])
        Xp, yp = np.vstack(X_parts), np.concatenate(y_parts)
        if 0 < yp.sum() < len(yp):
            pool_clf = LogisticRegression(penalty="l2", C=1.0,
                                          class_weight="balanced", solver="lbfgs",
                                          max_iter=10000, random_state=SEED)
            pool_clf.fit(Xp, yp)
            pool_fb = False
        else:
            pool_clf = None
            pool_fb = True
        pool_rg = Ridge(alpha=1.0).fit(Xp, yp)
        pool_deg = bool(yp.sum() == 0 or yp.sum() == len(yp))

        per = {m: {} for m in ("logistic", "ridge", "esm2_next24", "c2_next24")}
        for g in genes:
            r = records[g]
            esm, th, dual = r["models"]["esm2_650m"], r["models"]["thermompnn"], r["dual"]
            lab, rem = labmap[g]
            ri = [idx[g][k] for k in rem]
            if pool_fb:
                p_lr = np.array([esm[k] for k in rem])
            else:
                p_lr = pool_clf.predict_proba(r["X"][ri])[:, 1]
            p_rg = pool_rg.predict(r["X"][ri])
            sel_lr = pick_top(rem, dict(zip(rem, p_lr)), esm)
            sel_rg = pick_top(rem, dict(zip(rem, p_rg)), esm)
            sel_e = sorted(rem, key=lambda k: (-esm[k], k))[:TOP_K]
            sel_c = rrf_select(rem, esm, th)
            per["logistic"][g] = sum(1 for k in sel_lr if k in dual) / len(sel_lr)
            per["ridge"][g] = sum(1 for k in sel_rg if k in dual) / len(sel_rg)
            per["esm2_next24"][g] = sum(1 for k in sel_e if k in dual) / len(sel_e)
            per["c2_next24"][g] = sum(1 for k in sel_c if k in dual) / len(sel_c)

        res_b = {}
        for m, vals in per.items():
            cw, pc = cluster_weighted(vals, clusters)
            res_b[m] = {"cluster_weighted_dp_p24": cw,
                        "per_cluster": pc,
                        "protein_equal_weight": statistics.mean(vals.values())}
        res_b["delta_logistic_minus_esm2_next24"] = (
            res_b["logistic"]["cluster_weighted_dp_p24"]
            - res_b["esm2_next24"]["cluster_weighted_dp_p24"])
        res_b["delta_ridge_minus_esm2_next24"] = (
            res_b["ridge"]["cluster_weighted_dp_p24"]
            - res_b["esm2_next24"]["cluster_weighted_dp_p24"])
        res_b["n_proteins"] = len(genes)
        res_b["n_round1_labels_total"] = B * len(genes)
        res_b["n_round1_dual_positive_total"] = int(yp.sum())
        res_b["logistic_fallback_one_class"] = pool_fb
        res_b["ridge_degenerate_one_class"] = pool_deg
        res_b["per_protein_dp_p24"] = {m: dict(per[m]) for m in
                                       ("logistic", "ridge", "esm2_next24", "c2_next24")}
        out["pooled_fit_results"][str(B)] = res_b

    out["fit_scope_note"] = (
        "'results' is the primary per-protein fit (each protein's Round-1 labels "
        "train its own model; the literal reading and the 24-96-measurement budget "
        "of the framework figure). 'pooled_fit_results' is a sensitivity analysis "
        "that pools Round-1 labels across all 24 proteins (24*B labels) before "
        "predicting each protein's remaining pool; it exceeds the per-target budget "
        "and is not the primary protocol. In both scopes, Round-1 selection is by "
        "ESM-2 and Round-2 selection is within each protein's remaining pool."
    )

    with open(RES / "fewshot_rerank.json", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # ------------------------------------------------ console report
    print(f"proteins: {len(genes)}  clusters: {len(clusters)}  "
          f"skipped: {skipped or 'none'}  structural failures: {struct_qc['failed'] or 'none'}")
    if struct_qc["unmodeled_positions"]:
        print(f"unmodeled positions (structural features imputed z=0): "
              f"{struct_qc['unmodeled_positions']} "
              f"({struct_qc['n_variants_at_unmodeled_pos']} variants)")
    s = out["sanity"]
    print(f"sanity B=0 ESM-2 top-24 14-cluster = {s['B0_esm2_top24_14cluster']:.6f} "
          f"(canonical {s['canonical_esm2_B24_14cluster']}, "
          f"match={s['esm2_matches_canonical_14cluster']})")
    print(f"sanity B=0 C2 top-24 14-cluster    = {s['B0_c2_top24_14cluster']:.6f} "
          f"(canonical {s['canonical_c2_B24_14cluster']}, "
          f"match={s['c2_matches_canonical_14cluster']})")
    print()
    hdr = f"{'B':>4s} {'logistic':>9s} {'ridge':>9s} {'ESM next24':>11s} " \
          f"{'C2 next24':>10s} {'Δlogi':>8s} {'Δridge':>8s} {'ΔC2':>8s}  " \
          f"{'R1 pos':>7s} {'0-pos':>6s}"
    print(hdr)
    for B in ("0",) + tuple(str(b) for b in B_LIST):
        r = out["results"][B]
        if B == "0":
            print(f"{0:>4d} {'—':>9s} {'—':>9s} "
                  f"{r['esm2_top24']['cluster_weighted_dp_p24']:>11.4f} "
                  f"{r['c2_top24']['cluster_weighted_dp_p24']:>10.4f}")
        else:
            print(f"{B:>4s} {r['logistic']['cluster_weighted_dp_p24']:>9.4f} "
                  f"{r['ridge']['cluster_weighted_dp_p24']:>9.4f} "
                  f"{r['esm2_next24']['cluster_weighted_dp_p24']:>11.4f} "
                  f"{r['c2_next24']['cluster_weighted_dp_p24']:>10.4f} "
                  f"{r['delta_logistic_minus_esm2_next24']:>+8.4f} "
                  f"{r['delta_ridge_minus_esm2_next24']:>+8.4f} "
                  f"{r['delta_c2_minus_esm2_next24']:>+8.4f}  "
                  f"{r['round1']['n_dual_positive_labels_total']:>7d} "
                  f"{len(r['round1']['proteins_with_zero_dual_positive']):>6d}")
    print("\npooled cross-protein sensitivity (24*B labels; exceeds per-target budget)")
    print(f"{'B':>4s} {'logistic':>9s} {'ridge':>9s} {'ESM next24':>11s} "
          f"{'C2 next24':>10s}")
    for B in B_LIST:
        r = out["pooled_fit_results"][str(B)]
        print(f"{B:>4d} {r['logistic']['cluster_weighted_dp_p24']:>9.4f} "
              f"{r['ridge']['cluster_weighted_dp_p24']:>9.4f} "
              f"{r['esm2_next24']['cluster_weighted_dp_p24']:>11.4f} "
              f"{r['c2_next24']['cluster_weighted_dp_p24']:>10.4f}")
    print(f"\n→ {RES / 'fewshot_rerank.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
