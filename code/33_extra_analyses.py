#!/usr/bin/env python3
"""33_extra_analyses.py — external review 评审要求的 6 组补充分析（纯 CPU、确定性）。

不重新推理、不改动 manuscript 以外的任何文件；模型分数全部复用
`results/scores/<model>_<GENE>.csv`，配对观测复用
`data/processed/paired/<T>_<GENE>.csv`。

口径（与 31_canonical.py 一致）：
- B = 24
- 双阳 = 丰度、活性均 >= 本酶 P80（numpy linear quantile）
- 主分析池 = 配对表 ∩ ESM-2 ∩ ThermoMPNN；本脚本另外核对了三模型交集，
  24 个基因上两者逐基因相同
- 14 簇 = 7 个 MAPK 家族 + 7 个 Tier 1 酶；簇加权 = 每簇等权、簇内酶均值
- 8 簇 = 17 个 MAPK 基因合 1 簇 + 7 个 Tier 1 酶
- 15 簇 = 14 簇里把 adaptor/GEF 拆成 GRB2 与 {SOS1, SOS2}
- 非催化蛋白 = GRB2, KSR1, KSR2, SOS1, SOS2

输出：results/extra_analyses.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
RES = HERE / "results"
STRUCT = HERE / "data" / "raw" / "structures"
OUT = RES / "extra_analyses.json"

SEED = 20261126
B = 24
BOOT_STRUCT = 1000

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
NONCAT = {"GRB2", "KSR1", "KSR2", "SOS1", "SOS2"}
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}
FAM15 = {k: set(v) for k, v in FAM14.items() if k != "adaptor/GEF"}
FAM15["GRB2"] = {"GRB2"}
FAM15["SOS1/SOS2"] = {"SOS1", "SOS2"}

ACC = {
    "CYP2C9": "P11712", "VKORC1": "Q9BQB6", "NUDT15": "Q9NV35", "PTEN": "P60484",
    "GCK": "P35557", "G6PD": "P11413", "PRKN": "O60260", "ARAF": "P10398",
    "BRAF": "P15056", "EGFR": "P00533", "ERBB2": "P04626", "GRB2": "P62993",
    "KRAS": "P01116-2", "KSR1": "Q8IVT5", "KSR2": "Q6VAB6", "MAP2K1": "Q02750",
    "MAP2K2": "P36507", "MET": "P08581", "MRAS": "O14807", "PTPN11": "Q06124",
    "RAF1": "P04049", "RET": "P07949", "SOS1": "Q07889", "SOS2": "Q07890",
}
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cascades = _load_module("cascades33", HERE / "code" / "07_cascades.py")
canon = _load_module("canonical33", HERE / "code" / "31_canonical.py")


# ------------------------------------------------------------------ helpers
def clean(obj):
    """把 numpy 标量/数组等转成可 json 序列化的 Python 对象。"""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(clean(v) for v in obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dual_set(obs: dict, keys: list[str]) -> tuple[set[str], float, float]:
    """P80 双阳；obs 的值为 (abundance, activity)。"""
    ab = np.array([obs[k][0] for k in keys], dtype=float)
    ac = np.array([obs[k][1] for k in keys], dtype=float)
    a80, c80 = float(np.quantile(ab, 0.80)), float(np.quantile(ac, 0.80))
    dual = {k for i, k in enumerate(keys) if ab[i] >= a80 and ac[i] >= c80}
    return dual, a80, c80


def cluster_members(genes: list[str], family: dict[str, set[str]]) -> dict[str, list[str]]:
    """在给定基因子集内按 family 定义簇；不在 MAPK 里的基因各自成簇。"""
    out = {}
    for fam, mem in family.items():
        sub = [g for g in genes if g in mem]
        if sub:
            out[fam] = sub
    for g in genes:
        if g not in MAPK:
            out[g] = [g]
    return out


def contrast_summary(delta: dict[str, float], clusters: dict[str, list[str]]) -> dict:
    """复用 31_canonical.contrast 的簇加权 t 检验 / bootstrap-t / wild p。"""
    r = canon.contrast(delta, clusters)
    return dict(
        n_clusters=r["n_units"],
        estimate=float(r["estimate"]),
        se=float(r["se"]),
        t=float(r["t"]),
        p_two_sided=float(r["p_two_sided_t"]),
        ci95_t=[float(x) for x in r["ci_t"]],
        ci95_boot_t=[float(x) for x in r["ci_boot_t"]] if r["ci_boot_t"] else None,
        p_wild=float(r["p_wild"]) if r["p_wild"] is not None else None,
        signflip_p_two=float(r["signflip_p_two"]),
        unit_means=[float(x) for x in r["unit_means"]],
    )


def cluster_weighted(values: dict[str, float], clusters: dict[str, list[str]]) -> float:
    return statistics.mean(statistics.mean(values[g] for g in m) for m in clusters.values())


def bootstrap_median_ci(values: list[float], n_boot: int = BOOT_STRUCT, seed: int = SEED):
    rng = random.Random(seed)
    n = len(values)
    meds = []
    for _ in range(n_boot):
        meds.append(statistics.median(values[rng.randrange(n)] for _ in range(n)))
    meds.sort()
    return [float(meds[int(0.025 * n_boot)]), float(meds[int(0.975 * n_boot) - 1])]


def bootstrap_median_diff_ci(a: list[float], b: list[float],
                             n_boot: int = BOOT_STRUCT, seed: int = SEED):
    """两组独立重采样的中位数差（unpaired）。"""
    rng = random.Random(seed)
    na, nb = len(a), len(b)
    out = []
    for _ in range(n_boot):
        ma = statistics.median(a[rng.randrange(na)] for _ in range(na))
        mb = statistics.median(b[rng.randrange(nb)] for _ in range(nb))
        out.append(ma - mb)
    out.sort()
    return [float(out[int(0.025 * n_boot)]), float(out[int(0.975 * n_boot) - 1])]


# ------------------------------------------------------------------ loading
def load_data() -> dict[str, dict]:
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("*_*.csv")})
    data = {}
    for g in genes:
        pf = next(PROC / f"{t}_{g}.csv" for t in ("T1", "T2")
                  if (PROC / f"{t}_{g}.csv").exists())
        rows = list(csv.DictReader(open(pf, newline="")))
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in rows}
        pos = {r["variant"]: int(r["pos"]) for r in rows}
        wt = {r["variant"]: r["wt"] for r in rows}
        mut = {r["variant"]: r["mut"] for r in rows}
        models = {}
        for m in ("esm2_650m", "thermompnn", "mpnn"):
            f = SCORES / f"{m}_{g}.csv"
            models[m] = ({r["variant"]: float(r["score"])
                          for r in csv.DictReader(open(f, newline=""))}
                         if f.exists() else {})
        keys2 = [k for k in obs if k in models["esm2_650m"] and k in models["thermompnn"]]
        keys3 = [k for k in keys2 if k in models["mpnn"]]
        dual, a80, c80 = dual_set(obs, keys2)
        rho = float(stats.spearmanr([obs[k][0] for k in obs],
                                    [obs[k][1] for k in obs])[0])
        tier = "T2" if g in MAPK else "T1"
        data[g] = dict(tier=tier, obs=obs, pos=pos, wt=wt, mut=mut, models=models,
                       keys2=keys2, keys3=keys3, dual=dual, a80=a80, c80=c80, rho=rho)
    return data


def parse_struct(gene: str) -> dict:
    p = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
    if not p.exists():
        return dict(length=0, residue={}, plddt={}, nbr10={})
    out, cas = {}, []
    for line in p.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            res = int(line[22:26])
            out[res] = dict(aa=AA3.get(line[17:20].strip(), "X"),
                            plddt=float(line[60:66]), nbr10=0)
            cas.append((res, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    ca = np.array([[c[1], c[2], c[3]] for c in cas])
    if len(ca) > 1:
        d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        nbr = (d < 10.0).sum(axis=1)
        for (res, *_), n in zip(cas, nbr):
            out[res]["nbr10"] = int(n) - 1
    return dict(length=max(out) if out else 0,
                residue={r: v["aa"] for r, v in out.items()},
                plddt={r: v["plddt"] for r, v in out.items()},
                nbr10={r: v["nbr10"] for r, v in out.items()})


def strategy_rate(d: dict, strategy: str, rrf_k: int = 60) -> float:
    keys = d["keys2"]
    act = {k: d["models"]["esm2_650m"][k] for k in keys}
    stb = {k: d["models"]["thermompnn"][k] for k in keys}
    sel = cascades.select(strategy, act, stb, B, rrf_k=rrf_k)
    return sum(1 for k in sel if k in d["dual"]) / len(sel)


def dp_p_by_cluster(rates: dict[str, float], clusters: dict[str, list[str]]) -> dict:
    return {name: statistics.mean(rates[g] for g in members)
            for name, members in clusters.items()}


# ------------------------------------------------------------------ task 1
def task1(data: dict[str, dict]) -> dict:
    genes = sorted(data)
    r_esm = {g: strategy_rate(data[g], "S_act") for g in genes}
    r_c2 = {g: strategy_rate(data[g], "C2") for g in genes}
    r_c4 = {g: strategy_rate(data[g], "C4") for g in genes}
    d2 = {g: r_c2[g] - r_esm[g] for g in genes}
    d4 = {g: r_c4[g] - r_esm[g] for g in genes}

    def subset_block(sub: list[str], label: str, extra: dict | None = None) -> dict:
        cl = cluster_members(sub, FAM14)
        block = dict(n_genes=len(sub), n_clusters=len(cl), genes=sorted(sub),
                     cluster_members=cl,
                     dp_p_cluster_weighted=dict(
                         ESM=cluster_weighted(r_esm, cl),
                         C2=cluster_weighted(r_c2, cl),
                         C4=cluster_weighted(r_c4, cl)),
                     C2_minus_ESM=contrast_summary(d2, cl),
                     C4_minus_ESM=contrast_summary(d4, cl))
        if extra:
            block.update(extra)
        return block

    tier1 = [g for g in genes if g not in MAPK]
    excl_nc = [g for g in genes if g not in NONCAT]
    pos = [g for g in genes if data[g]["rho"] > 0]
    neg = [g for g in genes if data[g]["rho"] < 0]

    return dict(
        definition=("簇只在子集内定义（14 簇布局受限）；每酶双阳阈值仍按本酶 P80；"
                    "B=24；簇加权 = 每簇等权、簇内酶均值。"),
        tier1_only=subset_block(tier1, "7 Tier 1"),
        exclude_noncatalytic=subset_block(excl_nc, "19 catalytic"),
        coupling_sign=dict(
            rho_definition=("每酶在全部配对行上计算 abundance-activity Spearman rho"
                            "（与 Table S2 相同）"),
            per_gene_rho={g: data[g]["rho"] for g in genes},
            positive=subset_block(pos, "positive coupling"),
            negative=subset_block(neg, "negative coupling"),
        ),
    )


# ------------------------------------------------------------------ task 2
def task2(data: dict[str, dict]) -> dict:
    genes = sorted(data)
    cl14 = cluster_members(genes, FAM14)
    r_esm = {g: strategy_rate(data[g], "S_act") for g in genes}
    by_k = {}
    for k in (20, 60, 100):
        r_c2 = {g: strategy_rate(data[g], "C2", rrf_k=k) for g in genes}
        delta = {g: r_c2[g] - r_esm[g] for g in genes}
        by_k[str(k)] = dict(
            k=k,
            C2_dp_p_cluster_weighted=cluster_weighted(r_c2, cl14),
            C2_minus_ESM=contrast_summary(delta, cl14),
        )
    return dict(layout="14 clusters", budget_B=B,
                by_k=by_k,
                note="k=60 应逐位复现 canonical_results.json → primary.cluster14")


# ------------------------------------------------------------------ task 3
def task3(data: dict[str, dict]) -> dict:
    genes = sorted(data)
    cl14 = cluster_members(genes, FAM14)
    rates = {}
    n_mpnn = {}
    for g in genes:
        d = data[g]
        keys = d["keys2"]
        mp = d["models"]["mpnn"]
        sel = sorted(keys, key=lambda x: -mp.get(x, -1e9))[:B]
        n_mpnn[g] = sum(1 for k in sel if k in mp)
        rates[g] = sum(1 for k in sel if k in d["dual"]) / len(sel)
    return dict(
        selection_rule=("ProteinMPNN 分数在 canonical 分析池内降序取前 24；"
                        "极少数无 MPNN 分数的变异排在最后（本面板中不影响前 24）"),
        budget_B=B,
        dp_p_cluster14=cluster_weighted(rates, cl14),
        dp_p_enzyme24_equal_weight=statistics.mean(rates.values()),
        per_gene_dp_p=rates,
        per_cluster_dp_p=dp_p_by_cluster(rates, cl14),
        n_genes_with_mpnn_score=sum(1 for g in genes if data[g]["models"]["mpnn"]),
        n_selected_with_mpnn_score={g: n_mpnn[g] for g in genes},
    )


# ------------------------------------------------------------------ task 4
def task4(data: dict[str, dict]) -> dict:
    genes = sorted(data)
    cl15 = cluster_members(genes, FAM15)
    cl14 = cluster_members(genes, FAM14)
    r_esm = {g: strategy_rate(data[g], "S_act") for g in genes}
    r_c2 = {g: strategy_rate(data[g], "C2") for g in genes}
    r_c4 = {g: strategy_rate(data[g], "C4") for g in genes}
    d2 = {g: r_c2[g] - r_esm[g] for g in genes}
    d4 = {g: r_c4[g] - r_esm[g] for g in genes}
    c2_15 = contrast_summary(d2, cl15)
    c4_15 = contrast_summary(d4, cl15)
    c2_14 = contrast_summary(d2, cl14)
    c4_14 = contrast_summary(d4, cl14)
    return dict(
        budget_B=B, n_clusters=len(cl15), cluster_members=cl15,
        C2_minus_ESM=c2_15, C4_minus_ESM=c4_15,
        delta_vs_14clusters=dict(
            C2_estimate=c2_15["estimate"] - c2_14["estimate"],
            C4_estimate=c4_15["estimate"] - c4_14["estimate"]),
        reference_14cluster=dict(C2_minus_ESM=c2_14, C4_minus_ESM=c4_14),
    )


# ------------------------------------------------------------------ task 5
def task5(data: dict[str, dict], struct_info: dict[str, dict]) -> dict:
    genes = sorted(data)
    per_gene, details_all = {}, []
    inconsistent = []
    dual_diff_rows = []
    for g in genes:
        d = data[g]
        model_sets = {m: set(d["models"][m]) for m in ("esm2_650m", "thermompnn", "mpnn")}
        paired = set(d["obs"])
        missing = {m: sorted(paired - model_sets[m]) for m in model_sets}
        n_paired = len(paired)
        n_i2, n_i3 = len(d["keys2"]), len(d["keys3"])
        diff = n_paired - n_i3
        if diff:
            inconsistent.append(g)

        # Table S2 口径：全部配对行上的 P80 双阳
        dual_full, a80_full, c80_full = dual_set(d["obs"], list(d["obs"]))
        dual_analysis = d["dual"]

        details = []
        for m in ("esm2_650m", "thermompnn", "mpnn"):
            for v in missing[m]:
                pos, wt, mut = d["pos"][v], d["wt"][v], d["mut"][v]
                L = struct_info[g]["length"]
                af_res = struct_info[g]["residue"].get(pos)
                collided_with = []
                if pos > L or pos not in struct_info[g]["residue"]:
                    reason = "position_out_of_range"
                elif m == "thermompnn" and af_res != wt:
                    reason = "wildtype_mismatch_vs_AF"
                elif m == "esm2_650m":
                    sibs = [x for x in paired
                            if d["pos"][x] == pos and d["mut"][x] == mut and x != v]
                    collided_with = [x for x in sibs if x in model_sets[m]]
                    reason = ("position_mutation_key_collision" if collided_with
                              else "unexplained")
                else:
                    reason = "unexplained"
                if reason == "unexplained":
                    raise SystemExit(f"未解释的缺失：{g} {m} {v}")
                rec = dict(model=m, variant=v, pos=pos, wt=wt, mut=mut,
                           af_length=L, af_residue=af_res, reason=reason,
                           dual_positive_in_full_paired_pool=(v in dual_full))
                if collided_with:
                    rec["collided_with_scored_variant"] = collided_with
                details.append(rec)
                details_all.append(dict(gene=g, **rec))

        per_gene[g] = dict(
            tier=d["tier"], n_paired=n_paired,
            n_esm2_650m=len(model_sets["esm2_650m"]),
            n_thermompnn=len(model_sets["thermompnn"]),
            n_mpnn=len(model_sets["mpnn"]),
            n_intersect_esm_thermo=n_i2,
            n_intersect_three_models=n_i3,
            diff_paired_minus_three=diff,
            missing_by_model=missing,
            missing_details=details,
            p80_full_paired=[a80_full, c80_full],
            p80_analysis_pool=[d["a80"], d["c80"]],
            dual_positive_full_paired=len(dual_full),
            dual_positive_analysis_pool=len(dual_analysis),
            n_full_paired=n_paired, n_analysis_pool=n_i2,
            dual_count_full_minus_analysis=len(dual_full) - len(dual_analysis),
        )
        if len(dual_full) != len(dual_analysis):
            missing_dual = sorted({v for m in missing for v in missing[m] if v in dual_full})
            dual_diff_rows.append(dict(
                gene=g,
                dual_positive_full_paired=len(dual_full),
                dual_positive_analysis_pool=len(dual_analysis),
                full_minus_analysis=len(dual_full) - len(dual_analysis),
                missing_variants_dual_in_full_pool=missing_dual,
                explanation=("missing_dual_variant" if missing_dual
                             else "p80_threshold_shift")))

    total_paired = sum(v["n_paired"] for v in per_gene.values())
    total_i2 = sum(v["n_intersect_esm_thermo"] for v in per_gene.values())
    total_i3 = sum(v["n_intersect_three_models"] for v in per_gene.values())
    reason_counts = Counter(r["reason"] for r in details_all)

    grb2 = per_gene["GRB2"]
    return dict(
        analysis_pool_definition=("canonical 池 = paired ∩ ESM-2 ∩ ThermoMPNN；"
                                  "本脚本同时核对三模型交集，24/24 基因与二模型交集相同。"),
        table_s2_definition=("Table S2 的 n 与 dual-positive 在全部配对行上计算"
                             "（每酶自己的 P80），不要求模型分数存在。"),
        totals=dict(
            n_genes=len(genes),
            sum_paired=total_paired,
            sum_intersect_esm_thermo=total_i2,
            sum_intersect_three_models=total_i3,
            paired_minus_three=total_paired - total_i3,
            n_genes_with_any_missing=len(inconsistent),
            inconsistent_genes=inconsistent,
            n_missing_model_variant_pairs=len(details_all),
            n_missing_unique_variants=len({(r["gene"], r["variant"]) for r in details_all}),
            reason_counts=dict(reason_counts),
            n_genes_where_dual_counts_differ=len(dual_diff_rows),
        ),
        per_gene=per_gene,
        dual_count_differences=dual_diff_rows,
        grb2=dict(
            n_paired=grb2["n_paired"],
            n_analysis_pool=grb2["n_analysis_pool"],
            missing_variants=grb2["missing_by_model"],
            missing_details=grb2["missing_details"],
            dual_positive_full_paired=grb2["dual_positive_full_paired"],
            dual_positive_analysis_pool=grb2["dual_positive_analysis_pool"],
            rate_full_paired=grb2["dual_positive_full_paired"] / grb2["n_paired"],
            rate_analysis_pool=grb2["dual_positive_analysis_pool"] / grb2["n_analysis_pool"],
            p80_full_paired=grb2["p80_full_paired"],
            p80_analysis_pool=grb2["p80_analysis_pool"],
            variant_responsible_for_143_vs_142="G258E",
            explanation=("G258E 与 G258N 的 258 位超出 GRB2 AlphaFold 模型长度 217，"
                         "三个模型都未打分；G258E 在 4,072 行配对池里是双阳"
                         "（abundance 0.785 ≥ P80 0.736；activity 14.17 ≥ P80 0.831），"
                         "G258N 不是。因此 4,072 行池 143 个双阳，4,070 行分析池 142 个。"),
        ),
        note=("32 个模型-变体缺失对：位置越界 18、ThermoMPNN 野生型与 AF 结构不符 10、"
              "ESM-2 (pos, mut) 键碰撞 4；对应 18 个唯一变异（每个变异可被多个模型同时漏掉）。"
              "位置越界 = 配对表 pos 超出所加载 AlphaFold 模型长度（编号/构建体不一致，"
              "具体来源未追溯）。野生型不符 = AF 结构与配对表在同一编号上的残基类型不同，"
              "ThermoMPNN 的 seq[i] == wt 断言会跳过；ESM-2 与 MPNN 不做该断言。"
              "键碰撞 = 06_score_plm.py 用 by_pos[pos][mut] 存变异，"
              "同一 (pos, mut) 但不同 wt 的第二个变异会覆盖第一个。"),
    )


# ------------------------------------------------------------------ task 6
def task6a() -> dict:
    rows = list(csv.DictReader(open(RES / "structural_attribution.csv", newline="")))
    sets = ("dual", "topB", "background")
    per = {s: {} for s in sets}
    for r in rows:
        per[r["set"]][r["gene"]] = dict(plddt=float(r["plddt_median"]),
                                        nbr10=float(r["nbr10_median"]),
                                        n=int(r["n"]))
    genes = sorted(set.intersection(*[set(per[s]) for s in sets]))

    def block(field: str) -> dict:
        vals = {s: [per[s][g][field] for g in genes] for s in sets}
        med = {s: statistics.median(vals[s]) for s in sets}
        a, b = vals["dual"], vals["topB"]
        paired_diff = [a[i] - b[i] for i in range(len(genes))]
        return dict(
            group_medians=med,
            n_enzymes={s: len(vals[s]) for s in sets},
            n_positions={s: sum(per[s][g]["n"] for g in genes) for s in sets},
            difference_of_group_medians=med["dual"] - med["topB"],
            difference_of_group_medians_bootstrap_95ci=bootstrap_median_diff_ci(a, b),
            paired_difference=dict(
                median=statistics.median(paired_diff),
                mean=statistics.mean(paired_diff),
                bootstrap_95ci_median=bootstrap_median_ci(paired_diff),
                wilcoxon_p=float(stats.wilcoxon(a, b).pvalue),
            ),
            mann_whitney_p=dict(
                dual_vs_topB=float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
                dual_vs_background=float(stats.mannwhitneyu(
                    vals["dual"], vals["background"], alternative="two-sided").pvalue),
                topB_vs_background=float(stats.mannwhitneyu(
                    vals["topB"], vals["background"], alternative="two-sided").pvalue),
            ),
            per_enzyme_medians={s: {g: per[s][g][field] for g in genes} for s in sets},
        )

    return dict(
        source_file="results/structural_attribution.csv",
        unit_of_observation=("每个酶先在唯一残基位点上取中位数，再让 24 个酶等权；"
                             "因此 group_medians 是 24 个酶中位数的中位数。"),
        bootstrap=dict(n_boot=BOOT_STRUCT, seed=SEED, method="percentile"),
        plddt=block("plddt"),
        nbr10_secondary=block("nbr10"),
        note=("稿件现有的 pLDDT +0.62 / p=0.36 分别对应 paired_difference.median 与 "
              "Wilcoxon p；Mann-Whitney p 是另一个量（0.86），不是稿件数字的替代。"),
    )


def task6b(data: dict[str, dict], struct_info: dict[str, dict]) -> dict:
    groups = {"ESM_only": [], "C2_only": []}
    for g, d in data.items():
        keys = d["keys2"]
        act = {k: d["models"]["esm2_650m"][k] for k in keys}
        stb = {k: d["models"]["thermompnn"][k] for k in keys}
        esm_sel = set(cascades.select("S_act", act, stb, B))
        c2_sel = set(cascades.select("C2", act, stb, B))
        groups["ESM_only"] += [(g, k) for k in esm_sel - c2_sel]
        groups["C2_only"] += [(g, k) for k in c2_sel - esm_sel]

    out = {}
    for name, items in groups.items():
        nbr, pl, hits = [], [], 0
        per_gene_hit, per_gene_nbr = {}, {}
        for g, k in items:
            pos = data[g]["pos"][k]
            nbr.append(struct_info[g]["nbr10"][pos])
            pl.append(struct_info[g]["plddt"][pos])
            hit = int(k in data[g]["dual"])
            hits += hit
            per_gene_hit.setdefault(g, []).append(hit)
            per_gene_nbr.setdefault(g, []).append(struct_info[g]["nbr10"][pos])
        out[name] = dict(
            n_variants=len(items),
            n_genes=len(per_gene_hit),
            nbr10_median=float(statistics.median(nbr)),
            nbr10_mean=float(statistics.mean(nbr)),
            nbr10_median_of_enzyme_medians=float(statistics.median(
                statistics.median(v) for v in per_gene_nbr.values())),
            plddt_median=float(statistics.median(pl)),
            dual_hits=hits,
            dual_hit_rate=hits / len(items),
            per_gene_mean_hit_rate=float(statistics.mean(
                statistics.mean(v) for v in per_gene_hit.values())),
        )
    out["comparison"] = dict(
        nbr10_mann_whitney_p=float(stats.mannwhitneyu(
            [struct_info[g]["nbr10"][data[g]["pos"][k]] for g, k in groups["ESM_only"]],
            [struct_info[g]["nbr10"][data[g]["pos"][k]] for g, k in groups["C2_only"]],
            alternative="two-sided").pvalue),
        n_genes=len(data),
        slot_replacement_fraction=(len(groups["ESM_only"]) + len(groups["C2_only"]))
                                  / (2 * B * len(data)),
    )
    out["definition"] = ("ESM-only = ESM-2 top-24 中不在 C2 top-24 的变异；"
                         "C2-only = C2 top-24 中不在 ESM-2 top-24 的变异；"
                         "Cα 10 Å 邻居数按变异所在残基位点取。")
    return out


def task6c(data: dict[str, dict]) -> dict:
    sd = json.load(open(RES / "site_diversity.json"))
    # 复现 site_diversity.json：池 = paired ∩ ESM（不要求 ThermoMPNN），
    # 双阳 P80 在该池内定义，top-B 按 ESM 分数，one_per_site = 贪心每位点一个。
    reproduced = {}
    for bv in (12, 24, 48):
        free, ops = [], []
        for g, d in data.items():
            pool = [k for k in d["obs"] if k in d["models"]["esm2_650m"]]
            if len(pool) < 500:
                continue
            dual, _, _ = dual_set(d["obs"], pool)
            order = sorted(pool, key=lambda k: -d["models"]["esm2_650m"][k])
            sel = order[:bv]
            free.append(sum(1 for k in sel if k in dual) / len(sel))
            seen, keep = set(), []
            for k in order:
                p = d["pos"][k]
                if p in seen:
                    continue
                seen.add(p)
                keep.append(k)
                if len(keep) == bv:
                    break
            ops.append(sum(1 for k in keep if k in dual) / len(keep))
        rec = dict(free=statistics.mean(free),
                   one_per_site=statistics.mean(ops),
                   delta=statistics.mean(ops) - statistics.mean(free))
        matches = all(abs(rec[f] - sd[str(bv)][f]) < 5e-5 for f in rec)
        reproduced[str(bv)] = dict(computed=rec, file=sd[str(bv)],
                                   reproduced=matches)

    # top-24 唯一残基位点占比（主分析池，三策略 + MPNN）
    genes = sorted(data)
    uniq = {}
    for st in ("S_act", "C2", "C4", "mpnn"):
        fracs, counts = [], []
        for g in genes:
            d = data[g]
            keys = d["keys2"]
            if st == "mpnn":
                mp = d["models"]["mpnn"]
                sel = sorted(keys, key=lambda x: -mp.get(x, -1e9))[:B]
            else:
                act = {k: d["models"]["esm2_650m"][k] for k in keys}
                stb = {k: d["models"]["thermompnn"][k] for k in keys}
                sel = cascades.select(st, act, stb, B)
            u = len({d["pos"][k] for k in sel})
            fracs.append(u / len(sel))
            counts.append(u)
        uniq[st] = dict(
            mean_unique_sites=float(statistics.mean(counts)),
            mean_fraction=float(statistics.mean(fracs)),
            sd_fraction=float(statistics.stdev(fracs)),
            min_fraction=float(min(fracs)),
            max_fraction=float(max(fracs)),
            n_genes_all_distinct=sum(1 for c in counts if c == B),
        )
    return dict(
        file="results/site_diversity.json",
        field_explanation=("键 12/24/48 = 预算 B；free = top-B 不限制同一位点时的 24 酶等权 DP-P@B；"
                           "one_per_site = 贪心每残基位点最多一个变异的 DP-P@B；"
                           "delta = one_per_site − free。"),
        reproduction=reproduced,
        top24_unique_site_fraction=dict(
            definition="top-24 中不同残基位点数 / 24，24 个酶等权",
            by_strategy=uniq,
        ),
        note=("site_diversity.json 不含“唯一位点数占比”字段；它给的是 free 与 one_per_site "
              "两种选择约束下的 DP-P。上面的 top24_unique_site_fraction 是本脚本另算的占比。"
              "复现显示该文件的池是 paired ∩ ESM（不要求 ThermoMPNN），不是主分析池。"),
    )


# ------------------------------------------------------------------ main
def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    data = load_data()
    if len(data) != 24:
        raise SystemExit(f"应有 24 个基因，实际 {len(data)}")
    struct_info = {g: parse_struct(g) for g in data}

    t1 = task1(data)
    t2 = task2(data)
    t3 = task3(data)
    t4 = task4(data)
    t5 = task5(data, struct_info)
    t6a = task6a()
    t6b = task6b(data, struct_info)
    t6c = task6c(data)

    # ---- 与唯一真源 / 既有文件的一致性断言 ----
    canon_json = json.load(open(RES / "canonical_results.json"))
    prim = canon_json["primary"]["cluster14"]
    c4 = canon_json["c4"]["cluster14"]
    k60 = t2["by_k"]["60"]["C2_minus_ESM"]
    assert abs(k60["estimate"] - prim["estimate"]) < 1e-12, (k60, prim)
    assert abs(k60["se"] - prim["se"]) < 1e-12
    assert abs(k60["p_two_sided"] - prim["p_two_sided_t"]) < 1e-12
    assert abs(t4["reference_14cluster"]["C2_minus_ESM"]["estimate"]
               - prim["estimate"]) < 1e-12
    assert abs(t4["reference_14cluster"]["C4_minus_ESM"]["estimate"]
               - c4["estimate"]) < 1e-12
    assert abs(t3["dp_p_enzyme24_equal_weight"]
               - canon_json["models"]["mpnn_alone"]) < 1e-12
    assert t5["grb2"]["n_paired"] == 4072 and t5["grb2"]["n_analysis_pool"] == 4070
    assert t5["grb2"]["dual_positive_full_paired"] == 143
    assert t5["grb2"]["dual_positive_analysis_pool"] == 142
    assert t5["totals"]["sum_paired"] == 173023
    assert t5["totals"]["sum_intersect_three_models"] == 173005
    assert all(v["n_intersect_esm_thermo"] == v["n_intersect_three_models"]
               for v in t5["per_gene"].values())
    for bv, rec in t6c["reproduction"].items():
        assert rec["reproduced"], (bv, rec)

    out = dict(
        meta=dict(
            script="code/33_extra_analyses.py",
            seed=SEED, budget_B=B,
            dual_positive_definition=("丰度与活性均 >= 本酶 P80（numpy linear quantile），"
                                      "P80 在 canonical 分析池内计算"),
            analysis_pool=("paired 行 ∩ ESM-2 ∩ ThermoMPNN；三模型交集逐基因相同"),
            cluster_layout_14={k: sorted(v) for k, v in FAM14.items()},
            cluster_layout_15={k: sorted(v) for k, v in FAM15.items()},
            noncatalytic_proteins=sorted(NONCAT),
            n_genes=len(data),
            genes=sorted(data),
        ),
        task1_subsets=t1,
        task2_rrf_k_14=t2,
        task3_mpnn_single_model=t3,
        task4_15clusters=t4,
        task5_paired_vs_scored=t5,
        task6_structural=dict(
            plddt_attribution=t6a,
            rrf_swap_analysis=t6b,
            site_diversity=t6c,
        ),
    )
    OUT.write_text(json.dumps(clean(out), indent=1, ensure_ascii=False))

    # ---- 控制台摘要 ----
    print("== 1 subset sensitivity ==")
    for key in ("tier1_only", "exclude_noncatalytic"):
        b = t1[key]
        for nm in ("C2_minus_ESM", "C4_minus_ESM"):
            r = b[nm]
            print(f"  {key:22s} {nm:12s} G={r['n_clusters']:2d} "
                  f"D={r['estimate']:+.5f} SE={r['se']:.5f} p={r['p_two_sided']:.4f}")
    for key in ("positive", "negative"):
        b = t1["coupling_sign"][key]
        print(f"  coupling {key:9s} genes={b['n_genes']:2d} clusters={b['n_clusters']:2d}")
        for nm in ("C2_minus_ESM", "C4_minus_ESM"):
            r = b[nm]
            print(f"    {nm:12s} D={r['estimate']:+.5f} SE={r['se']:.5f} "
                  f"p={r['p_two_sided']:.4f}")
    print("== 2 RRF k (14 clusters) ==")
    for k, rec in t2["by_k"].items():
        r = rec["C2_minus_ESM"]
        print(f"  k={k:>3s} D={r['estimate']:+.5f} "
              f"tCI[{r['ci95_t'][0]:+.4f},{r['ci95_t'][1]:+.4f}] p={r['p_two_sided']:.4f}")
    print("== 3 ProteinMPNN ==")
    print(f"  14-cluster={t3['dp_p_cluster14']:.4f}  "
          f"24-enzyme={t3['dp_p_enzyme24_equal_weight']:.4f}")
    print("== 4 15 clusters ==")
    for nm in ("C2_minus_ESM", "C4_minus_ESM"):
        r = t4[nm]
        print(f"  {nm:12s} G={r['n_clusters']} D={r['estimate']:+.5f} "
              f"SE={r['se']:.5f} p={r['p_two_sided']:.4f}")
    print("== 5 paired vs scored ==")
    tt = t5["totals"]
    print(f"  paired={tt['sum_paired']} intersect3={tt['sum_intersect_three_models']} "
          f"missing={tt['paired_minus_three']} genes={tt['n_genes_with_any_missing']}")
    print(f"  GRB2 paired={t5['grb2']['n_paired']} analysis={t5['grb2']['n_analysis_pool']} "
          f"dual={t5['grb2']['dual_positive_full_paired']}/{t5['grb2']['dual_positive_analysis_pool']}")
    print("== 6a pLDDT ==")
    p = t6a["plddt"]
    print(f"  medians dual={p['group_medians']['dual']:.2f} topB={p['group_medians']['topB']:.2f} "
          f"bg={p['group_medians']['background']:.2f}; "
          f"paired d={p['paired_difference']['median']:+.3f} "
          f"CI={p['paired_difference']['bootstrap_95ci_median']}; "
          f"MWU={p['mann_whitney_p']['dual_vs_topB']:.4f}")
    print("== 6b RRF swap ==")
    sw = t6b
    print(f"  ESM-only n={sw['ESM_only']['n_variants']} nbr={sw['ESM_only']['nbr10_median']} "
          f"hit={sw['ESM_only']['dual_hit_rate']:.4f}; "
          f"C2-only n={sw['C2_only']['n_variants']} nbr={sw['C2_only']['nbr10_median']} "
          f"hit={sw['C2_only']['dual_hit_rate']:.4f}")
    print("== 6c site diversity ==")
    for st, rec in t6c["top24_unique_site_fraction"]["by_strategy"].items():
        print(f"  {st:6s} unique fraction={rec['mean_fraction']:.4f} "
              f"({rec['mean_unique_sites']:.2f}/24)")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
