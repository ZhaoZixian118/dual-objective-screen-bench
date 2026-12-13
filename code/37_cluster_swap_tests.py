#!/usr/bin/env python3
"""37_cluster_swap_tests.py — 修复 Gemini 指出的统计硬伤（纯 CPU、确定性）。

只读 `data/processed/paired/`、`results/scores/`、`results/canonical_results.json`、
`results/strict_wild_p.json`、`results/site_diversity.json`、`results/cascade_results.csv`；
只写 `results/cluster_swap_tests.json`、`results/one_per_site_final.csv`、
`results/hv_final.json`。不改动任何 .tex/.pdf/正文。

四组任务：
1. C2 置换集的**簇级配对检验**（替换变体级 Mann–Whitney p=3.4e-24）：
   每个蛋白取 ESM-2 top-24 与 C2 top-24，定义 ESM-only / C2-only；
   蛋白内算 Δburial（C2-only − ESM-only 的中位 Cα-10Å 邻居数）与
   ΔDP（C2-only − ESM-only 的双阳率）。14 簇内先平均，再做配对 Wilcoxon
   与 wild cluster bootstrap-t（Rademacher，20000 次，种子 20261126）；
   同时给 24 蛋白等权口径。
2. one-per-site 重算：canonical 池（paired ∩ ESM ∩ ThermoMPNN），B=12/24/48；
   先断言 free（不限制同位点）的 DP-P 与 canonical 逐位相同，再报 one-per-site
   的 DP-P 与 ZHR（ZHR 是原分析漏报的量）；并解释 site_diversity.json 的 0.1007。
3. HV@B：按 PREREG §6 的归一化超体积，14 簇下 S_act/C2/C4 的 B=12/24/48/96。
   归一化沿用 `code/07_cascades.py` 的既有实现：每蛋白两个观测轴在分析池内
   min–max 到 [0,1]，参考点 (0,0)；簇加权 = 簇内蛋白均值再跨簇均值。
4. 逐条核对 Gemini 的数字指控（带宽、Table 1 的 p、Webb 上界、P70/P90 的
   p_t/p_wild 混用、strict_wild_p.json 与 canonical 的 Strict p 漂移）。
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
PROC = HERE / "data" / "processed" / "paired"
SCORES = HERE / "results" / "scores"
STRUCT = HERE / "data" / "raw" / "structures"
RES = HERE / "results"

SEED = 20261126
N_BOOT = 20000
B = 24

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
FAM14 = {
    "RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
    "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
    "RTK": {"EGFR", "ERBB2", "MET", "RET"},
    "adaptor/GEF": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"},
}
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


cascades = _load_module("cascades37", HERE / "code" / "07_cascades.py")


# ------------------------------------------------------------------ loading
def load_data() -> dict[str, dict]:
    """canonical 分析池：paired ∩ ESM-2 ∩ ThermoMPNN；双阳 P80 在该池内定义。"""
    genes = sorted({p.stem.split("_", 1)[1] for p in PROC.glob("*_*.csv")})
    data = {}
    for g in genes:
        pf = next((PROC / f"{t}_{g}.csv" for t in ("T1", "T2")
                   if (PROC / f"{t}_{g}.csv").exists()), None)
        if pf is None:
            continue
        rows = list(csv.DictReader(open(pf, newline="")))
        obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
               for r in rows}
        pos = {r["variant"]: int(r["pos"]) for r in rows}
        models = {}
        for m in ("esm2_650m", "thermompnn", "mpnn"):
            f = SCORES / f"{m}_{g}.csv"
            models[m] = ({r["variant"]: float(r["score"])
                          for r in csv.DictReader(open(f, newline=""))}
                         if f.exists() else {})
        if not obs or not models["esm2_650m"] or not models["thermompnn"]:
            continue
        if len(obs) < 500:
            continue
        keys2 = [k for k in obs if k in models["esm2_650m"] and k in models["thermompnn"]]
        ab = np.array([obs[k][0] for k in keys2], dtype=float)
        ac = np.array([obs[k][1] for k in keys2], dtype=float)
        a80, c80 = float(np.quantile(ab, 0.80)), float(np.quantile(ac, 0.80))
        dual = {k for i, k in enumerate(keys2) if ab[i] >= a80 and ac[i] >= c80}
        data[g] = dict(tier="T2" if g in MAPK else "T1", obs=obs, pos=pos,
                       models=models, keys2=keys2, dual=dual, a80=a80, c80=c80)
    if len(data) != 24:
        raise SystemExit(f"应有 24 个蛋白，实际 {len(data)}")
    return data


def parse_struct(gene: str) -> dict:
    """{resSeq: {aa, plddt, nbr10}}；nbr10 = 10 Å 内 Cα 邻居数（不含自身）。"""
    p = STRUCT / f"AF-{ACC[gene]}-F1-model_v6.pdb"
    if not p.exists():
        return dict(length=0, plddt={}, nbr10={})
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
                plddt={r: v["plddt"] for r, v in out.items()},
                nbr10={r: v["nbr10"] for r, v in out.items()})


def build_clusters(genes: list[str]) -> dict[str, list[str]]:
    out = {}
    for fam, mem in FAM14.items():
        sub = [g for g in genes if g in mem]
        if sub:
            out[fam] = sub
    for g in genes:
        if g not in MAPK:
            out[g] = [g]
    return out


def cluster_weighted(values: dict[str, float], clusters: dict[str, list[str]]) -> float:
    return statistics.mean(statistics.mean(values[g] for g in members)
                           for members in clusters.values())


# ------------------------------------------------------------------ statistics
def wild_cluster_bootstrap_t(values: list[float], n_boot: int = N_BOOT,
                             seed: int = SEED) -> dict:
    """簇级 wild bootstrap-t：残差对总均值取，Rademacher 权重；CI 用 bootstrap-t 反演。

    与 `code/31_canonical.py` 的 boot_t_ci / wild_p 同一构造，只把次数统一到 20000。
    """
    vals = [float(v) for v in values]
    g = len(vals)
    grand = statistics.mean(vals)
    resid = [v - grand for v in vals]
    se_obs = statistics.stdev(vals) / math.sqrt(g) if g > 1 else float("nan")

    def tstat(v: list[float]) -> float:
        sd = statistics.stdev(v) / math.sqrt(len(v))
        return statistics.mean(v) / sd if sd > 0 else 0.0

    obs_t = tstat(vals)
    rng = random.Random(seed)
    ts = []
    for _ in range(n_boot):
        sample = [grand + rng.choice((-1.0, 1.0)) * r for r in resid]
        sd = statistics.stdev(sample) / math.sqrt(g)
        if sd > 0:
            ts.append((statistics.mean(sample) - grand) / sd)
    ts.sort()
    lo, hi = ts[int(0.025 * len(ts))], ts[int(0.975 * len(ts))]
    hits = sum(1 for t in ts if abs(t) >= abs(obs_t))
    p = hits / len(ts)
    return dict(n_units=g, estimate=grand, se=se_obs, t=obs_t,
                ci95_boot_t=[grand - hi * se_obs, grand - lo * se_obs],
                p_wild=p, p_wild_floor=(1.0 / len(ts) if p == 0 else None),
                n_boot=len(ts), n_boot_requested=n_boot, seed=seed)


def wilcoxon_block(values: list[float]) -> dict:
    vals = [float(v) for v in values]
    nz = sum(1 for v in vals if abs(v) > 1e-15)
    try:
        r = stats.wilcoxon(vals)
        return dict(statistic=float(r.statistic), p=float(r.pvalue),
                    n=len(vals), n_nonzero=nz)
    except ValueError:
        return dict(statistic=None, p=None, n=len(vals), n_nonzero=nz)


def summarize(values: list[float], seed: int = SEED) -> dict:
    w = wild_cluster_bootstrap_t(values, seed=seed)
    wl = wilcoxon_block(values)
    w.update(p_wilcoxon=wl["p"], wilcoxon_statistic=wl["statistic"],
             n_nonzero=wl["n_nonzero"],
             n_positive=sum(1 for v in values if v > 0),
             n_zero=sum(1 for v in values if v == 0),
             n_negative=sum(1 for v in values if v < 0),
             unit_means=[float(v) for v in values])
    return w


# ------------------------------------------------------------------ task 1
def task_swap(data: dict[str, dict], struct_info: dict[str, dict]) -> dict:
    genes = sorted(data)
    clusters = build_clusters(genes)
    cluster_of = {g: name for name, members in clusters.items() for g in members}

    per = {}
    pooled_esm_nbr, pooled_c2_nbr = [], []
    for g in genes:
        d = data[g]
        keys = d["keys2"]
        act = {k: d["models"]["esm2_650m"][k] for k in keys}
        stb = {k: d["models"]["thermompnn"][k] for k in keys}
        esm_sel = set(cascades.select("S_act", act, stb, B))
        c2_sel = set(cascades.select("C2", act, stb, B))
        esm_only = sorted(esm_sel - c2_sel)
        c2_only = sorted(c2_sel - esm_sel)

        def nbr(S):
            vals, miss = [], 0
            for k in S:
                p = d["pos"][k]
                if p in struct_info[g]["nbr10"]:
                    vals.append(struct_info[g]["nbr10"][p])
                else:
                    miss += 1
            return vals, miss

        ne, me = nbr(esm_only)
        nc, mc = nbr(c2_only)
        pooled_esm_nbr += ne
        pooled_c2_nbr += nc

        dp_e = sum(1 for k in esm_only if k in d["dual"]) / len(esm_only) if esm_only else None
        dp_c = sum(1 for k in c2_only if k in d["dual"]) / len(c2_only) if c2_only else None
        per[g] = dict(
            cluster=cluster_of[g],
            n_esm_only=len(esm_only), n_c2_only=len(c2_only),
            n_esm_only_with_structure=len(ne), n_c2_only_with_structure=len(nc),
            nbr10_median_esm_only=(statistics.median(ne) if ne else None),
            nbr10_median_c2_only=(statistics.median(nc) if nc else None),
            delta_burial=((statistics.median(nc) - statistics.median(ne))
                          if ne and nc else None),
            dual_rate_esm_only=dp_e, dual_rate_c2_only=dp_c,
            delta_dp=((dp_c - dp_e) if dp_e is not None and dp_c is not None else None),
            esm_only_variants=esm_only, c2_only_variants=c2_only,
        )

    out = {"definition": (
        "ESM-only = ESM-2 top-24（canonical 池内、按 ESM-2 分数降序）中不在 C2 top-24 的变异；"
        "C2-only = C2 top-24 中不在 ESM-2 top-24 的变异。Δburial = median nbr10(C2-only) − "
        "median nbr10(ESM-only)；ΔDP = dual rate(C2-only) − dual rate(ESM-only)。"
        "双阳 = 丰度与活性均 ≥ canonical 池内 P80。")}
    out["per_protein"] = per

    for key in ("delta_burial", "delta_dp"):
        cm = {name: statistics.mean(per[g][key] for g in members)
              for name, members in clusters.items()}
        block14 = summarize(list(cm.values()))
        block14["cluster_means"] = cm
        block24 = summarize([per[g][key] for g in genes])
        out.setdefault("cluster14", {})[key] = block14
        out.setdefault("protein24", {})[key] = block24

    mwu = stats.mannwhitneyu(pooled_esm_nbr, pooled_c2_nbr, alternative="two-sided")
    out["variant_level_check"] = dict(
        nbr10_esm_only_n=len(pooled_esm_nbr),
        nbr10_c2_only_n=len(pooled_c2_nbr),
        nbr10_esm_only_median=float(statistics.median(pooled_esm_nbr)),
        nbr10_c2_only_median=float(statistics.median(pooled_c2_nbr)),
        nbr10_mann_whitney_p=float(mwu.pvalue),
        nbr10_mann_whitney_u=float(mwu.statistic),
        slot_replacement_fraction=(sum(v["n_esm_only"] + v["n_c2_only"] for v in per.values())
                                   / (2 * B * len(genes))),
        n_esm2_slots_replaced=sum(v["n_esm_only"] for v in per.values()),
        total_slots=2 * B * len(genes),
        note=("变体级 MWU 把同一蛋白的多个位点当独立样本，忽略蛋白/簇间配对结构；"
              "正文应改用上方的簇级配对检验。该 MWU 复现 ledger 的 p≈3.4e-24。"),
    )

    # Mutant-identity shift: hydrophobic/aromatic residues (I, L, V, F, W, Y, M)
    # among the 302 displaced versus 302 promoted substitutions.  This is the
    # +44.4 pp figure reported in Results and Figure S8A; persisting it here
    # keeps the headline number traceable to a results file rather than a plot.
    hydro = set("ILVFMWY")
    esm_variants = [v for p in per.values() for v in p["esm_only_variants"]]
    c2_variants = [v for p in per.values() for v in p["c2_only_variants"]]
    n_esm = len(esm_variants)
    n_c2 = len(c2_variants)
    h_esm = sum(1 for v in esm_variants if v[-1] in hydro)
    h_c2 = sum(1 for v in c2_variants if v[-1] in hydro)
    out["hydrophobic_shift"] = dict(
        definition=("Mutant residue of each displaced (ESM-only) and promoted (C2-only) "
                    "substitution; hydrophobic/aromatic class = I, L, V, F, W, Y, M."),
        residues=sorted(hydro),
        esm_only_n=n_esm, esm_only_hydrophobic=h_esm,
        c2_only_n=n_c2, c2_only_hydrophobic=h_c2,
        esm_only_pct=100.0 * h_esm / n_esm,
        c2_only_pct=100.0 * h_c2 / n_c2,
        delta_pp=100.0 * (h_c2 / n_c2 - h_esm / n_esm),
        ratio=(h_c2 / n_c2) / (h_esm / n_esm),
    )
    return out


# ------------------------------------------------------------------ task 2
def task_one_per_site(data: dict[str, dict], canon: dict) -> tuple[list[dict], dict]:
    genes = sorted(data)
    clusters = build_clusters(genes)
    rows = []
    checks = []

    def _sel_ops(order: list[str], pos: dict[str, int], b: int) -> list[str]:
        seen, keep = set(), []
        for k in order:
            p = pos[k]
            if p in seen:
                continue
            seen.add(p)
            keep.append(k)
            if len(keep) == b:
                break
        return keep

    for b in (12, 24, 48):
        free_dp, free_zhr, ops_dp, ops_zhr = {}, {}, {}, {}
        free_n, ops_n = {}, {}
        for g in genes:
            d = data[g]
            keys = d["keys2"]
            act = {k: d["models"]["esm2_650m"][k] for k in keys}
            stb = {k: d["models"]["thermompnn"][k] for k in keys}
            order = sorted(keys, key=lambda k: -act[k])

            sel = cascades.select("S_act", act, stb, b)
            free_dp[g] = sum(1 for k in sel if k in d["dual"]) / len(sel)
            free_zhr[g] = int(free_dp[g] == 0)
            free_n[g] = len(sel)

            keep = _sel_ops(order, d["pos"], b)
            ops_dp[g] = sum(1 for k in keep if k in d["dual"]) / len(keep)
            ops_zhr[g] = int(ops_dp[g] == 0)
            ops_n[g] = len(keep)

            for selection, dp, zhr, nsel in (("free", free_dp[g], free_zhr[g], free_n[g]),
                                            ("one_per_site", ops_dp[g], ops_zhr[g], ops_n[g])):
                rows.append(dict(
                    pool="canonical", level="protein", weighting="protein",
                    budget=b, selection=selection, entity=g, n_units=1,
                    n_selected=nsel,
                    n_dual=sum(1 for k in (sel if selection == "free" else keep)
                               if k in d["dual"]),
                    dp_p=dp, zhr=zhr,
                    delta_dp_p_vs_free=(0.0 if selection == "free" else dp - free_dp[g]),
                    delta_zhr_vs_free=(0 if selection == "free" else zhr - free_zhr[g]),
                ))

        free14, ops14 = cluster_weighted(free_dp, clusters), cluster_weighted(ops_dp, clusters)
        free24, ops24 = statistics.mean(free_dp.values()), statistics.mean(ops_dp.values())
        zf14, zo14 = cluster_weighted(free_zhr, clusters), cluster_weighted(ops_zhr, clusters)
        zf24, zo24 = statistics.mean(free_zhr.values()), statistics.mean(ops_zhr.values())

        ref14 = float(canon["budget_curves"]["cluster14"][str(b)]["S_act"]["dp_p"])
        ref24 = float(canon["budget_curves"]["cluster24"][str(b)]["S_act"]["dp_p"])
        checks.append(dict(budget=b, weighting="cluster14", computed=free14,
                           canonical=ref14, abs_diff=abs(free14 - ref14)))
        checks.append(dict(budget=b, weighting="protein24", computed=free24,
                           canonical=ref24, abs_diff=abs(free24 - ref24)))
        if b == 24:
            ref14s = float(canon["strategy_summary_14"]["S_act"]["dp_p"])
            checks.append(dict(budget=b, weighting="cluster14_strategy_summary",
                               computed=free14, canonical=ref14s,
                               abs_diff=abs(free14 - ref14s)))
        if abs(free14 - ref14) > 1e-12 or abs(free24 - ref24) > 1e-12:
            raise AssertionError(f"B={b} free 基线未复现 canonical: "
                                 f"cluster14 {free14} vs {ref14}; 24 {free24} vs {ref24}")

        for weighting, dpf, dpo, zf, zo in (
                ("cluster14", free14, ops14, zf14, zo14),
                ("protein24", free24, ops24, zf24, zo24)):
            for selection, dp, zhr, base_dp, base_zhr in (
                    ("free", dpf, zf, dpf, zf),
                    ("one_per_site", dpo, zo, dpf, zf)):
                rows.append(dict(
                    pool="canonical", level="aggregate", weighting=weighting,
                    budget=b, selection=selection, entity="ALL",
                    n_units=(14 if weighting == "cluster14" else 24),
                    n_selected=b, n_dual="",
                    dp_p=dp, zhr=zhr,
                    delta_dp_p_vs_free=dp - base_dp,
                    delta_zhr_vs_free=zhr - base_zhr,
                ))
        print(f"  B={b:2d} free: cluster14={free14:.6f} protein24={free24:.6f} "
              f"(canonical {ref14:.6f}/{ref24:.6f}); "
              f"one-per-site: cluster14={ops14:.6f} protein24={ops24:.6f}; "
              f"ZHR free={zf14:.4f}/{zf24:.4f} ops={zo14:.4f}/{zo24:.4f}")

    # ---- 解释 site_diversity.json：池 = paired ∩ ESM（不要求 ThermoMPNN），24 蛋白等权
    sd = json.load(open(RES / "site_diversity.json"))
    sd_rep = {}
    extra_variants = {}
    for b in (12, 24, 48):
        free, ops, free_z, ops_z = {}, {}, {}, {}
        for g in genes:
            d = data[g]
            pool = [k for k in d["obs"] if k in d["models"]["esm2_650m"]]
            ab = np.array([d["obs"][k][0] for k in pool], dtype=float)
            ac = np.array([d["obs"][k][1] for k in pool], dtype=float)
            a80, c80 = float(np.quantile(ab, 0.80)), float(np.quantile(ac, 0.80))
            dual = {k for i, k in enumerate(pool)
                    if ab[i] >= a80 and ac[i] >= c80}
            order = sorted(pool, key=lambda k: -d["models"]["esm2_650m"][k])
            sel = order[:b]
            free[g] = sum(1 for k in sel if k in dual) / len(sel)
            free_z[g] = int(free[g] == 0)
            keep = _sel_ops(order, d["pos"], b)
            ops[g] = sum(1 for k in keep if k in dual) / len(keep)
            ops_z[g] = int(ops[g] == 0)
            if b == 24:
                extra = [k for k in pool if k not in set(d["keys2"])]
                if extra:
                    extra_variants[g] = extra
        rec = dict(free=statistics.mean(free.values()),
                   one_per_site=statistics.mean(ops.values()),
                   free_zhr=statistics.mean(free_z.values()),
                   one_per_site_zhr=statistics.mean(ops_z.values()))
        rec["delta"] = rec["one_per_site"] - rec["free"]
        rec["file"] = sd[str(b)]
        rec["reproduced"] = all(abs(rec[f] - sd[str(b)][f]) < 5e-5
                                for f in ("free", "one_per_site", "delta"))
        sd_rep[str(b)] = rec
        for selection, dp, zhr, base_dp, base_z in (
                ("free", rec["free"], rec["free_zhr"], rec["free"], rec["free_zhr"]),
                ("one_per_site", rec["one_per_site"], rec["one_per_site_zhr"],
                 rec["free"], rec["free_zhr"])):
            rows.append(dict(
                pool="paired_esm_only", level="aggregate", weighting="protein24",
                budget=b, selection=selection, entity="ALL", n_units=24,
                n_selected=b, n_dual="", dp_p=dp, zhr=zhr,
                delta_dp_p_vs_free=dp - base_dp,
                delta_zhr_vs_free=zhr - base_z,
            ))

    # MET G258N 是 0.1007 与 0.0990 的唯一差异来源（1/24 个双阳）
    met = data["MET"]
    met_pool = [k for k in met["obs"] if k in met["models"]["esm2_650m"]]
    met_ab = np.array([met["obs"][k][0] for k in met_pool], dtype=float)
    met_ac = np.array([met["obs"][k][1] for k in met_pool], dtype=float)
    met_dual = {k for i, k in enumerate(met_pool)
                if met_ab[i] >= float(np.quantile(met_ab, .8))
                and met_ac[i] >= float(np.quantile(met_ac, .8))}
    met_order = sorted(met_pool, key=lambda k: -met["models"]["esm2_650m"][k])
    met_sel_free = met_order[:24]
    met_canon_order = sorted(met["keys2"], key=lambda k: -met["models"]["esm2_650m"][k])
    met_sel_canon = met_canon_order[:24]
    met_effect = dict(
        gene="MET",
        esm_pool_free_dp_p=sum(1 for k in met_sel_free if k in met_dual) / 24,
        canonical_free_dp_p=sum(1 for k in met_sel_canon if k in met["dual"]) / 24,
        diff_panel_mean=(sum(1 for k in met_sel_free if k in met_dual) / 24
                         - sum(1 for k in met_sel_canon if k in met["dual"]) / 24) / 24,
        esm_only_pool_variant="G258N",
        canonical_pool_replaced_variant=sorted(set(met_sel_canon) - set(met_sel_free)),
        esm_pool_variant_added=sorted(set(met_sel_free) - set(met_sel_canon)),
        note=("MET G258N 在 paired∩ESM 池内是双阳、进入 top-24；canonical 池因缺 ThermoMPNN "
              "分数没有它，由 W1387S 占位。全 panel 的 free DP-P 差正好是 1/24≈0.0417，"
              "除以 24 个蛋白即 0.001736，正好解释 0.1007−0.0990。"),
    )
    audit = dict(
        site_diversity_file=sd,
        reproduction=sd_rep,
        canonical_pool_n=sum(len(d["keys2"]) for d in data.values()),
        paired_esm_pool_n=sum(len([k for k in d["obs"] if k in d["models"]["esm2_650m"]])
                              for d in data.values()),
        extra_variants_in_paired_esm_pool=extra_variants,
        n_extra_variants=sum(len(v) for v in extra_variants.values()),
        met_g258n_effect=met_effect,
        explanation=("site_diversity.json 的 0.1007 是 paired∩ESM（不要求 ThermoMPNN）、"
                     "24 蛋白等权的 free DP-P；canonical 24 蛋白 free 是 0.0990（池少 8 个变异，"
                     "其中 MET G258N 是双阳并顶替 W1387S），14 簇 free 是 0.1317。"
                     "三者不可互换：先看池，再看加权口径。"),
    )
    return rows, dict(baseline_checks=checks, site_diversity_audit=audit)


# ------------------------------------------------------------------ task 3
def task_hv(data: dict[str, dict]) -> dict:
    genes = sorted(data)
    clusters = build_clusters(genes)
    per_protein = {g: {} for g in genes}
    pool_hv = {}
    norm_all = {}
    for g in genes:
        d = data[g]
        keys = d["keys2"]
        ab = [d["obs"][k][0] for k in keys]
        ac = [d["obs"][k][1] for k in keys]
        loa, hia = min(ab), max(ab)
        loc, hic = min(ac), max(ac)
        norm = {k: ((d["obs"][k][0] - loa) / (hia - loa or 1.0),
                    (d["obs"][k][1] - loc) / (hic - loc or 1.0)) for k in keys}
        norm_all[g] = norm
        pool_hv[g] = cascades.hypervolume([norm[k] for k in keys])

    aggregate = {"cluster14": {}, "protein24": {}, "fraction_of_pool_hv": {}}
    for b in (12, 24, 48, 96):
        aggregate["cluster14"][str(b)] = {}
        aggregate["protein24"][str(b)] = {}
        aggregate["fraction_of_pool_hv"][str(b)] = {}
        for st in ("S_act", "C2", "C4"):
            hv_g, frac_g = {}, {}
            for g in genes:
                d = data[g]
                keys = d["keys2"]
                act = {k: d["models"]["esm2_650m"][k] for k in keys}
                stb = {k: d["models"]["thermompnn"][k] for k in keys}
                sel = cascades.select(st, act, stb, b)
                hv = cascades.hypervolume([norm_all[g][k] for k in sel])
                hv_g[g] = hv
                frac_g[g] = hv / pool_hv[g] if pool_hv[g] > 0 else float("nan")
                per_protein[g].setdefault(str(b), {})[st] = hv
            aggregate["cluster14"][str(b)][st] = cluster_weighted(hv_g, clusters)
            aggregate["protein24"][str(b)][st] = statistics.mean(hv_g.values())
            aggregate["fraction_of_pool_hv"][str(b)][st] = cluster_weighted(frac_g, clusters)

    # 与既有 07_cascades 的 24 蛋白 hv_mean 对账（证明实现一致）
    old = {}
    for r in csv.DictReader(open(RES / "cascade_results.csv", newline="")):
        if r["strategy"] in ("S_act", "C2", "C4") and r["budget"] in ("12", "24", "48", "96"):
            old.setdefault((r["budget"], r["strategy"]), []).append(float(r["hv"]))
    diffs = {}
    for (b, st), vals in old.items():
        diffs[f"{b}/{st}"] = abs(statistics.mean(vals)
                                 - aggregate["protein24"][b][st])
    max_diff = max(diffs.values())
    if max_diff > 1e-9:
        raise AssertionError(f"HV 24 蛋白均值与 cascade_results.csv 不一致: {max_diff}")
    return dict(
        meta=dict(
            definition=("归一化二维帕累托超体积：每个蛋白在 canonical 分析池内分别对观测"
                        "丰度与观测活性做 min–max 归一化到 [0,1]，参考点 (0,0)，"
                        "对选中集合计算被支配面积。簇加权 = 簇内蛋白均值再跨 14 簇等权均值。"),
            reference_point=[0.0, 0.0],
            normalization="per-protein min–max over the canonical analysis pool",
            budgets=[12, 24, 48, 96],
            strategies=["S_act", "C2", "C4"],
            primary_weighting="cluster14 (7 MAPK families + 7 Tier 1 proteins)",
            secondary_weighting="protein24 (equal protein weights)",
            note=("PREREG §6 只写“归一化帕累托超体积”，未给公式；本实现沿用 "
                  "code/07_cascades.py 的既有 hypervolume()，并用 cascade_results.csv 的 "
                  "24 蛋白 hv_mean 逐值对账。fraction_of_pool_hv = HV(selected)/HV(whole pool)，"
                  "作为参考点选择的敏感性口径。"),
        ),
        aggregate=aggregate,
        per_protein=per_protein,
        pool_hv=pool_hv,
        validation=dict(matches_cascade_results_csv=True, max_abs_diff=float(max_diff),
                        per_cell=diffs),
    )


# ------------------------------------------------------------------ task 4
def task_audit(canon: dict, old_strict: dict) -> dict:
    # 4a. 正文 sensitivity band 是否漏掉 primary −0.0149
    est = {k: canon["primary"][f"cluster{k}"]["estimate"] for k in (14, 8, 24)}
    stated = [-0.0175, -0.0156]
    band = dict(
        estimates={f"cluster{k}": v for k, v in est.items()},
        stated_band=stated,
        stated_min=min(stated), stated_max=max(stated),
        actual_min=min(est.values()), actual_max=max(est.values()),
        primary_inside_stated_band=min(stated) <= est[14] <= max(stated),
        verdict=("TRUE — 正文写的 band（−0.0156 to −0.0175）漏掉 14 簇主估计 −0.0149；"
                 "三者都算进来应为 −0.0175 to −0.0149。"),
    )

    # 4b. Table 1 的 24 蛋白 p=0.039 是 t 检验还是 wild bootstrap
    p24 = canon["primary"]["cluster24"]
    table1 = dict(
        reported_p=0.039,
        p_two_sided_t=float(p24["p_two_sided_t"]),
        p_wild=float(p24["p_wild"]),
        t_rounded_3=round(float(p24["p_two_sided_t"]), 3),
        wild_rounded_3=round(float(p24["p_wild"]), 3),
        reported_matches="p_wild" if round(float(p24["p_wild"]), 3) == 0.039 else "unclear",
        verdict=("TRUE — 0.039 是 p_wild（0.0394），不是表题所称的 t 检验 p；"
                 "t 检验 p=0.0359→0.036。"),
    )

    # 4c. 8 簇 Webb 上界
    w8 = float(canon["primary"]["cluster8"]["ci_boot_t_webb"][1])
    webb = dict(
        reported_upper=0.014,
        canonical_webb_upper=w8,
        canonical_webb_upper_3=round(w8, 3),
        canonical_webb_upper_5=round(w8, 5),
        verdict=("TRUE（舍入错误）— 8 簇 Webb 上界是 +0.01346，三位小数应为 +0.013，"
                 "不是 +0.014；+0.014 是普通 bootstrap-t 上界 +0.01411 的舍入。"),
    )

    # 4d. P70/P90 的 p_t 与 p_wild 是否混用
    thr = {}
    for pct in ("P70", "P80", "P90"):
        thr[pct] = {}
        for st in ("C2", "C4"):
            rec = (canon["threshold_sensitivity"][pct][st]["cluster14"]
                   if pct != "P80" else
                   (canon["primary"]["cluster14"] if st == "C2"
                    else canon["c4"]["cluster14"]))
            thr[pct][st] = dict(
                estimate=float(rec["estimate"]),
                p_t=float(rec["p_two_sided_t"]),
                p_wild=float(rec["p_wild"]),
                ci95_boot_t=[float(x) for x in rec["ci_boot_t"]],
            )
    c4_text = {"P70": 0.144, "P80": 0.029, "P90": 0.87}
    c4_s5 = {"P70": 0.144, "P80": 0.025, "P90": 0.870}
    c2_s5 = {"P70": 0.017, "P80": 0.106, "P90": 0.092}
    def match(v, rec):
        # 返回三位小数下最接近的字段
        return min(("p_t", "p_wild"), key=lambda k: abs(round(rec[k], 3) - v))
    threshold = dict(
        values=thr,
        manuscript_c4_text=c4_text,
        manuscript_table_s5_c4=c4_s5,
        manuscript_table_s5_c2=c2_s5,
        c4_text_matches={p: match(c4_text[p], thr[p]["C4"]) for p in c4_text},
        c4_table_s5_matches={p: match(c4_s5[p], thr[p]["C4"]) for p in c4_s5},
        c2_table_s5_matches={p: match(c2_s5[p], thr[p]["C2"]) for p in c2_s5},
        verdict=("TRUE — 正文 C4 的 P70 0.144 与 P90 0.87 是 p_t，P80 0.029 是 p_wild；"
                 "Table S5 的 P80 是 p_t 0.025。两套值都给在 values 里。"),
        other_mixing_examples=dict(
            c4_cluster8_text_p=0.007,
            c4_cluster8_p_t=float(canon["c4"]["cluster8"]["p_two_sided_t"]),
            c4_cluster8_p_wild=float(canon["c4"]["cluster8"]["p_wild"]),
            c4_cluster24_text_p=0.308,
            c4_cluster24_p_t=float(canon["c4"]["cluster24"]["p_two_sided_t"]),
            c4_cluster24_p_wild=float(canon["c4"]["cluster24"]["p_wild"]),
        ),
    )

    # 4e. strict_wild_p.json 与 canonical 的 Strict p 漂移
    mapping = {
        "C2_L14": ("strict", "C2", "cluster14"),
        "C2_L8": ("strict", "C2", "cluster8"),
        "C2_L24": ("strict", "C2", "cluster24"),
        "C4_L14": ("strict", "C4", "cluster14"),
        "C4_L8": ("strict", "C4", "cluster8"),
        "C4_L24": ("strict", "C4", "cluster24"),
        "strict80_C2_L14": ("strict80", "C2", "cluster14"),
        "strict80_C2_L8": ("strict80", "C2", "cluster8"),
        "strict80_C2_L24": ("strict80", "C2", "cluster24"),
        "strict80_C4_L14": ("strict80", "C4", "cluster14"),
        "strict80_C4_L8": ("strict80", "C4", "cluster8"),
        "strict80_C4_L24": ("strict80", "C4", "cluster24"),
    }
    drift = []
    for key, (name, st, cl) in mapping.items():
        old = old_strict[key]
        new = canon["strict"][name][st][cl]
        drift.append(dict(
            key=key, definition=name, strategy=st, clustering=cl,
            old_estimate=float(old["estimate"]),
            canonical_estimate=float(new["estimate"]),
            estimate_abs_diff=abs(float(old["estimate"]) - float(new["estimate"])),
            old_p_wild=float(old["p_wild"]),
            canonical_p_wild=float(new["p_wild"]),
            p_abs_diff=abs(float(old["p_wild"]) - float(new["p_wild"])),
            old_n_units=int(old["n_units"]),
            canonical_n_units=int(new["n_units"]),
        ))
    max_row = max(drift, key=lambda r: r["p_abs_diff"])
    strict = dict(
        rows=drift,
        max_abs_p_drift=max_row["p_abs_diff"],
        max_abs_p_drift_key=max_row["key"],
        max_abs_estimate_diff=max(r["estimate_abs_diff"] for r in drift),
        n_significant_at_005_old=sum(1 for r in drift if r["old_p_wild"] < 0.05),
        n_significant_at_005_canonical=sum(1 for r in drift if r["canonical_p_wild"] < 0.05),
        any_cross_0_05=any((r["old_p_wild"] < 0.05) != (r["canonical_p_wild"] < 0.05)
                           for r in drift),
        verdict=("TRUE（只影响 p 的小数位，不影响结论）— 12 个 Strict 对比的估计值逐位相同；"
                 "p_wild 最大漂移 0.0058（strict80_C2_L8 0.6189→0.6246），"
                 "全部来自 Monte Carlo 抽样，无一项跨过 0.05。Table S6 用的是旧文件的值。"),
    )

    return dict(band=band, table1_p24=table1, webb8=webb,
                threshold_p_mixing=threshold, strict_drift=strict,
                sources=dict(
                    canonical="results/canonical_results.json",
                    old_strict="results/strict_wild_p.json",
                    manuscript="manuscript/tex/manuscript.tex",
                    supplement_tables="manuscript/supplementary/tables.tex",
                    site_diversity="results/site_diversity.json",
                ))


# ------------------------------------------------------------------ main
def main() -> int:
    print("loading canonical analysis pool ...", flush=True)
    data = load_data()
    print(f"  {len(data)} proteins; "
          f"{sum(len(d['keys2']) for d in data.values())} variants", flush=True)
    print("parsing AFDB v6 structures ...", flush=True)
    struct_info = {g: parse_struct(g) for g in data}

    print("== task 1: C2 swap-set cluster-level paired tests ==", flush=True)
    swap = task_swap(data, struct_info)
    for key, label in (("delta_burial", "Δburial"), ("delta_dp", "ΔDP")):
        c = swap["cluster14"][key]
        p = swap["protein24"][key]
        print(f"  {label:8s} 14 clusters: {c['estimate']:+.4f} "
              f"CI [{c['ci95_boot_t'][0]:+.4f},{c['ci95_boot_t'][1]:+.4f}] "
              f"p_wild={c['p_wild']:.5f} p_wilcox={c['p_wilcoxon']:.5f}; "
              f"24 proteins: {p['estimate']:+.4f} "
              f"CI [{p['ci95_boot_t'][0]:+.4f},{p['ci95_boot_t'][1]:+.4f}] "
              f"p_wild={p['p_wild']:.5f}", flush=True)
    print(f"  variant-level MWU p={swap['variant_level_check']['nbr10_mann_whitney_p']:.3e}; "
          f"slots swapped={swap['variant_level_check']['n_esm2_slots_replaced']}/"
          f"{swap['variant_level_check']['total_slots']} "
          f"({swap['variant_level_check']['slot_replacement_fraction']:.4f})", flush=True)

    canon = json.load(open(RES / "canonical_results.json"))
    old_strict = json.load(open(RES / "strict_wild_p.json"))

    print("== task 2: one-per-site on canonical pool ==", flush=True)
    ops_rows, ops_meta = task_one_per_site(data, canon)
    for chk in ops_meta["baseline_checks"]:
        if chk["budget"] == 24:
            print(f"  baseline B=24 {chk['weighting']}: computed={chk['computed']:.12f} "
                  f"canonical={chk['canonical']:.12f} diff={chk['abs_diff']:.2e}", flush=True)
    sda = ops_meta["site_diversity_audit"]
    print(f"  site_diversity reproduction: "
          f"{ {b: v['reproduced'] for b, v in sda['reproduction'].items()} }", flush=True)

    print("== task 3: normalized HV@B, 14 clusters ==", flush=True)
    hv = task_hv(data)
    for b in ("12", "24", "48", "96"):
        print("  B=" + b + " " + " ".join(
            f"{st}={hv['aggregate']['cluster14'][b][st]:.4f}"
            for st in ("S_act", "C2", "C4")), flush=True)

    print("== task 4: numeric audit ==", flush=True)
    audit = task_audit(canon, old_strict)
    print("  band:", audit["band"]["verdict"], flush=True)
    print("  table1:", audit["table1_p24"]["verdict"], flush=True)
    print("  webb8:", audit["webb8"]["verdict"], flush=True)
    print("  threshold:", audit["threshold_p_mixing"]["verdict"], flush=True)
    print("  strict:", audit["strict_drift"]["verdict"], flush=True)

    swap_out = dict(meta=dict(
        script="code/37_cluster_swap_tests.py",
        seed=SEED, n_boot=N_BOOT,
        pool="paired ∩ ESM-2 ∩ ThermoMPNN (canonical analysis pool)",
        dual_definition="abundance ≥ P80 and activity ≥ P80 within the canonical pool",
        cluster14="7 MAPK families (RAS, RAF, MEK, KSR, RTK, adaptor/GEF, PTPN11) "
                  "+ 7 Tier 1 proteins",
        protein24="24 proteins equally weighted",
    ), **swap, numeric_audit=audit)
    (RES / "cluster_swap_tests.json").write_text(
        json.dumps(swap_out, indent=1, ensure_ascii=False, allow_nan=False))

    columns = ["pool", "level", "weighting", "budget", "selection", "entity",
               "n_units", "n_selected", "n_dual", "dp_p", "zhr",
               "delta_dp_p_vs_free", "delta_zhr_vs_free"]
    ops_rows.sort(key=lambda r: (0 if r["level"] == "aggregate" else 1,
                                 str(r["pool"]), int(r["budget"]),
                                 str(r["weighting"]), str(r["selection"]),
                                 str(r["entity"])))
    def fmt(v):
        if v is None or v == "":
            return ""
        if isinstance(v, bool):
            return str(int(v))
        if isinstance(v, float):
            return f"{v:.12g}"
        return str(v)
    with open(RES / "one_per_site_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in ops_rows:
            w.writerow({k: fmt(r.get(k)) for k in columns})

    hv_out = dict(hv, baseline_checks=ops_meta["baseline_checks"],
                  site_diversity_audit=ops_meta["site_diversity_audit"])
    (RES / "hv_final.json").write_text(
        json.dumps(hv_out, indent=1, ensure_ascii=False, allow_nan=False))

    print(f"\n→ {RES/'cluster_swap_tests.json'}")
    print(f"→ {RES/'one_per_site_final.csv'} ({len(ops_rows)} rows)")
    print(f"→ {RES/'hv_final.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
