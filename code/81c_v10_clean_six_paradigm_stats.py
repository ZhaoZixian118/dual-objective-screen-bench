#!/usr/bin/env python3
"""81c_v10_clean_six_paradigm_stats.py — Clean Six-Paradigm Fusion Stats Suite (v10.0.1 fix).

Fixes the critical contamination bug in `code/81b_v10_partial_and_full_stats.py`:
  In `81b`, once `foldx5` reached 24/24 CSV files via `tierA_hybrid` (each gene only a
  ~1,070-1,235 variant hybrid subsample: top200_union U 500 stratified_ctrl; ~28,268
  benchmark variants total out of ~173,005), `81b` classified `foldx5` as a `full_models`
  member. That triggered:
    1. Global variant-set intersection across ALL 9 models (~173,005 -> ~28,268 variants,
       discarding ~83.7% of the library!).
    2. Biased subsample P80 thresholds computed on the enriched `top200_union` intersection
       rather than the full library `obs` (collapsing SaProt DP-P@14 from 0.15327 -> 0.10640
       and ESM-2 from 0.13170 -> 0.08606).
    3. Disappearance of `partial_panels.foldx5`.

This clean replacement (`81c`) strictly separates:
  - `full_library_panel`: all 8 full-library 24-gene models (`esm2`, `esmc`, `saprot`,
    `gemme`, `vespag`, `mpnn`, `if1`, `thermo` + `if1_hybrid24` sensitivity) evaluated on
    the FULL ~173,005-variant library with `dual80_mode="full_library_p80"`.
  - `foldx5_hybrid24_panel`: all 9 models (8 full-library + `foldx5`) + FoldX fusions
    evaluated head-to-head on the exact 24-gene FoldX hybrid subsample intersection,
    explicitly using `dual80_mode="full_library_p80"` (so the dual-positive label itself
    is never distorted by `top200_union` enrichment!).
  - `partial_panels`: any genuine partial-coverage model (0 < n_genes < 24, e.g.,
    `if1_domain` on the 6 long chains) evaluated strictly paired with `full_library_p80`.

Guardrail: Any model explicitly listed in `SUBSAMPLE_ONLY_MODELS` (currently `{"foldx5"}`)
OR covering < `FULL_LIBRARY_MIN_FRAC` (0.95) of any benchmark gene's paired variants is
automatically excluded from `full_library_panel` and routed to the subsample panel.

Usage:
  python3 code/81c_v10_clean_six_paradigm_stats.py --selftest
  python3 code/81c_v10_clean_six_paradigm_stats.py --require-core6 \
      --out-json results/v10_clean_six_paradigm_fusion_stats.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t

HERE = Path(__file__).resolve().parent.parent
PROC_DIR = HERE / "data" / "processed" / "paired"
SCORES_DIR = HERE / "results" / "scores"

GENES_T1 = ("CYP2C9", "G6PD", "GCK", "NUDT15", "PRKN", "PTEN", "VKORC1")
FAM14_MAPK = {
    "RAS": ("KRAS", "MRAS"),
    "RAF": ("ARAF", "BRAF", "RAF1"),
    "MEK": ("MAP2K1", "MAP2K2"),
    "KSR": ("KSR1", "KSR2"),
    "RTK": ("EGFR", "ERBB2", "MET", "RET"),
    "ADAPTOR_GEF": ("GRB2", "SOS1", "SOS2"),
    "PTPN11": ("PTPN11",),
}
ALL_GENES = list(GENES_T1) + [g for gs in FAM14_MAPK.values() for g in gs]
LONG_CHAINS_6 = ("EGFR", "ERBB2", "MET", "RET", "SOS1", "SOS2")
LONG_CHAINS_6_SET = set(LONG_CHAINS_6)
SHORT_CHAINS_18 = tuple(g for g in ALL_GENES if g not in LONG_CHAINS_6_SET)

# (key, filename_prefix, display_name, paradigm, role)
MODEL_REGISTRY = [
    ("esm2", "esm2_650m", "ESM-2 (650M)", "Sequence MLM", "activity"),
    ("esmc", "esmc_600m", "ESM-C (600M)", "Sequence MLM", "activity"),
    ("saprot", "saprot_650m", "SaProt-650M", "Structure-aware MLM", "activity"),
    ("gemme", "gemme", "GEMME", "MSA / Epistatic", "activity"),
    ("vespag", "vespag", "VespaG", "MSA / Epistatic", "activity"),
    ("mpnn", "mpnn", "ProteinMPNN", "Inverse Folding", "structure"),
    ("if1", "esmif1", "ESM-IF1", "Inverse Folding", "structure"),
    ("if1_domain", "esmif1_domain", "ESM-IF1 (domain)", "Inverse Folding", "structure"),
    ("thermo", "thermompnn", "ThermoMPNN", "ML Stability (ddG)", "stability"),
    ("foldx5", "foldx5", "FoldX 5", "Physics Force Field", "stability"),
]
# Core full-library 24-gene models required for FINAL_CORE6_PRIMARY
CORE_FULL_LIBRARY_REQUIRED = ("esm2", "esmc", "saprot", "gemme", "mpnn", "if1", "thermo")
# Known hybrid-subsample models that MUST NEVER enter `full_library_panel`
SUBSAMPLE_ONLY_MODELS = frozenset({"foldx5"})
FULL_LIBRARY_MIN_FRAC = 0.95
PARTIAL_REF_BASELINES = ("esm2", "saprot", "thermo")

SEED = 20261126
RRF_K = 60
MARGINS_PP = (1.0, 2.0, 3.0, 4.0, 5.0)
VETO_QS = (0.10, 0.20, 0.30)


def cluster_sets(genes: Sequence[str], layout: int) -> Dict[str, List[str]]:
    gset = set(genes)
    if layout == 24:
        return {g: [g] for g in sorted(genes)}
    if layout == 8:
        out = {g: [g] for g in GENES_T1 if g in gset}
        mapk = [g for g in sorted(genes) if g not in GENES_T1]
        if mapk:
            out["MAPK"] = mapk
        return out
    if layout == 14:
        out = {g: [g] for g in GENES_T1 if g in gset}
        for fam, members in FAM14_MAPK.items():
            present = [g for g in members if g in gset]
            if present:
                out[fam] = present
        return out
    raise ValueError(f"Unsupported layout: {layout}")


def wild_cluster_inference(
    delta_by_gene: Dict[str, float],
    clusters: Dict[str, List[str]],
    n_boot: int = 10000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Vectorized NumPy wild cluster bootstrap-t CI + two-sided wild p-value."""
    c_means = np.array(
        [float(np.mean([delta_by_gene[g] for g in members])) for members in clusters.values()],
        dtype=float,
    )
    G = len(c_means)
    est = float(np.mean(c_means))
    se = float(np.std(c_means, ddof=1) / math.sqrt(G)) if G > 1 else 0.0
    weight_scheme = "webb6" if G <= 12 else "rademacher"
    if se < 1e-12 or G < 2:
        return {
            "estimate": est, "se": se, "ci_lo": est, "ci_hi": est,
            "p_wild": 1.0, "G": G, "weights": weight_scheme, "c_means": c_means,
        }

    rng = np.random.default_rng(seed)
    if G <= 12:
        weights_pool = np.array([
            -math.sqrt(1.5), -1.0, -math.sqrt(0.5),
            math.sqrt(0.5), 1.0, math.sqrt(1.5),
        ])
        W = rng.choice(weights_pool, size=(n_boot, G))
    else:
        W = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, G))

    resid = c_means - est
    b_sample = est + W * resid[None, :]
    b_mean = b_sample.mean(axis=1)
    b_se = b_sample.std(axis=1, ddof=1) / math.sqrt(G)
    t_star = np.where(b_se > 1e-12, (b_mean - est) / np.maximum(b_se, 1e-12), 0.0)
    q_lo, q_hi = np.quantile(t_star, [0.025, 0.975])
    ci_lo, ci_hi = float(est - q_hi * se), float(est - q_lo * se)

    t_obs = abs(est / se)
    b0 = W * c_means[None, :]
    b0_se = b0.std(axis=1, ddof=1) / math.sqrt(G)
    t0 = np.abs(np.where(b0_se > 1e-12, b0.mean(axis=1) / np.maximum(b0_se, 1e-12), 0.0))
    p_wild = float((np.sum(t0 >= t_obs) + 1) / (n_boot + 1))

    return {
        "estimate": est, "se": se, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "p_wild": p_wild, "G": G, "weights": weight_scheme, "c_means": c_means,
    }


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def select_rrf(score_mats: List[np.ndarray], B: int) -> np.ndarray:
    comb = np.zeros(len(score_mats[0]), dtype=float)
    for arr in score_mats:
        ranks = rankdata(-arr, method="average")
        comb += 1.0 / (RRF_K + ranks)
    return np.argsort(-comb, kind="mergesort")[:B]


def select_rank_product(score_mats: List[np.ndarray], B: int) -> np.ndarray:
    """Geometric mean of normalized descending ranks (minimized; monotone-transform invariant)."""
    n = len(score_mats[0])
    log_rp = np.zeros(n, dtype=float)
    for arr in score_mats:
        ranks = rankdata(-arr, method="average")
        log_rp += np.log(ranks / n)
    return np.argsort(log_rp, kind="mergesort")[:B]


def select_tail_veto(act: np.ndarray, stb: np.ndarray, q: float, B: int) -> np.ndarray:
    thr = float(np.quantile(stb, q))
    keep = np.where(stb > thr)[0]
    if len(keep) < B:
        keep = np.arange(len(act))
    order = keep[np.argsort(-act[keep], kind="mergesort")]
    return order[:B]


def select_cascade(kind: str, act: np.ndarray, stb: np.ndarray, B: int) -> np.ndarray:
    if kind == "C1":
        def mad_z(x: np.ndarray) -> np.ndarray:
            med = np.median(x)
            mad = np.median(np.abs(x - med)) * 1.4826
            return (x - med) / (mad if mad > 1e-12 else max(float(np.std(x)), 1e-12))
        return np.argsort(-(mad_z(act) + mad_z(stb)), kind="mergesort")[:B]
    if kind == "C2":
        return select_rrf([act, stb], B)
    if kind == "C4":
        keep = np.where(stb >= np.median(stb))[0]
        if len(keep) < B:
            keep = np.arange(len(act))
        return keep[np.argsort(-act[keep], kind="mergesort")[:B]]
    if kind == "C5":
        keep = np.where(act >= np.quantile(act, 0.80))[0]
        if len(keep) < B:
            keep = np.arange(len(act))
        return keep[np.argsort(-stb[keep], kind="mergesort")[:B]]
    ra = 1.0 - (rankdata(-act, method="average") - 1.0) / max(len(act) - 1, 1)
    rs = 1.0 - (rankdata(-stb, method="average") - 1.0) / max(len(stb) - 1, 1)
    cheb = np.minimum(ra, rs)
    return np.argsort(-cheb, kind="mergesort")[:B]


def cluster_mean(vals_by_gene: Dict[str, float], clusters: Dict[str, List[str]]) -> float:
    return float(np.mean([np.mean([vals_by_gene[g] for g in members]) for members in clusters.values()]))


def run_benchmark(
    gene_data: Dict[str, Dict[str, Any]],
    avail_models: List[str],
    B: int,
    n_boot: int,
    seed: int,
    sensitivity_models: Optional[Sequence[str]] = None,
    panel_name: str = "panel",
) -> Dict[str, Any]:
    """Run single-model, fusion, margin-sweep, and LOCO stats on a clean rectangular panel."""
    genes = sorted(gene_data)
    c14 = cluster_sets(genes, 14)
    c8 = cluster_sets(genes, 8)
    c24 = cluster_sets(genes, 24)
    sens_set = set(sensitivity_models or ())

    n_vars_by_gene = {g: int(len(gene_data[g]["dual80"])) for g in genes}
    dual80_modes = sorted({gene_data[g].get("dual80_mode", "unknown") for g in genes})

    single_dp: Dict[str, Dict[str, float]] = {m: {} for m in avail_models}
    single_zhr: Dict[str, Dict[str, float]] = {m: {} for m in avail_models}
    for g, gd in gene_data.items():
        dual = gd["dual80"]
        for m in avail_models:
            picks = np.argsort(-gd["scores"][m], kind="mergesort")[:B]
            hits = int(dual[picks].sum())
            single_dp[m][g] = hits / B
            single_zhr[m][g] = 1.0 if hits == 0 else 0.0

    single_summary = {}
    for m in avail_models:
        single_summary[m] = {
            "dp_p14": round(cluster_mean(single_dp[m], c14), 5),
            "dp_p8": round(cluster_mean(single_dp[m], c8), 5),
            "dp_p24": round(cluster_mean(single_dp[m], c24), 5),
            "zhr14": round(cluster_mean(single_zhr[m], c14), 5),
            "is_sensitivity": m in sens_set,
        }

    mstar_pool = [m for m in avail_models if m not in sens_set] or list(avail_models)
    mstar = max(mstar_pool, key=lambda m: single_summary[m]["dp_p14"])

    fusion_defs: List[Tuple[str, str, Any]] = []
    multi_sets = {
        "E1_esm2_saprot": ["esm2", "saprot"],
        "E2_saprot_thermo": ["saprot", "thermo"],
        "E3_saprot_mpnn": ["saprot", "mpnn"],
        "E4_saprot_if1": ["saprot", "if1"],
        "E4h_saprot_if1_hybrid24": ["saprot", "if1_hybrid24"],
        "E5_4m": ["esm2", "saprot", "mpnn", "thermo"],
        "E6_5m": ["esm2", "saprot", "mpnn", "thermo", "if1"],
        "E6h_5m_hybrid24": ["esm2", "saprot", "mpnn", "thermo", "if1_hybrid24"],
        "E7_6p_core": ["saprot", "esmc", "gemme", "if1_domain", "thermo", "foldx5"],
        "E7h_6p_hybrid24": ["saprot", "esmc", "gemme", "if1_hybrid24", "thermo", "foldx5"],
        "E7_5p_fulllib": ["saprot", "esmc", "gemme", "if1", "thermo"],
        "E7h_5p_fulllib_hybrid24": ["saprot", "esmc", "gemme", "if1_hybrid24", "thermo"],
        "P_saprot_foldx5": ["saprot", "foldx5"],
        "P_esmc_thermo": ["esmc", "thermo"],
        "P_gemme_thermo": ["gemme", "thermo"],
        "P_vespag_thermo": ["vespag", "thermo"],
        "P_saprot_if1_domain": ["saprot", "if1_domain"],
    }
    for name, mlist in multi_sets.items():
        if all(m in avail_models for m in mlist):
            fusion_defs.append((f"RRF_{name}", "rrf", mlist))
            fusion_defs.append((f"RP_{name}", "rp", mlist))

    pairs = [
        ("esm2_thermo", "esm2", "thermo"),
        ("saprot_thermo", "saprot", "thermo"),
        ("saprot_foldx5", "saprot", "foldx5"),
        ("esmc_thermo", "esmc", "thermo"),
        ("gemme_thermo", "gemme", "thermo"),
        ("vespag_thermo", "vespag", "thermo"),
        ("saprot_if1_domain", "saprot", "if1_domain"),
    ]
    for pname, ma, ms in pairs:
        if ma in avail_models and ms in avail_models:
            for q in VETO_QS:
                fusion_defs.append((f"Veto{int(q * 100)}_{pname}", "veto", (ma, ms, q)))
            for ck in ("C1", "C3", "C4", "C5"):
                fusion_defs.append((f"{ck}_{pname}", "cascade", (ck, ma, ms)))

    fusions_out: Dict[str, Any] = {}
    loco_out: Dict[str, Any] = {}
    deltas_by_strat: Dict[str, Dict[str, float]] = {}

    for sname, fam, spec in fusion_defs:
        dp_g, zhr_g = {}, {}
        for g, gd in gene_data.items():
            if fam == "rrf":
                picks = select_rrf([gd["scores"][m] for m in spec], B)
            elif fam == "rp":
                picks = select_rank_product([gd["scores"][m] for m in spec], B)
            elif fam == "veto":
                picks = select_tail_veto(gd["scores"][spec[0]], gd["scores"][spec[1]], spec[2], B)
            else:
                picks = select_cascade(spec[0], gd["scores"][spec[1]], gd["scores"][spec[2]], B)
            hits = int(gd["dual80"][picks].sum())
            dp_g[g] = hits / B
            zhr_g[g] = 1.0 if hits == 0 else 0.0

        delta_g = {g: dp_g[g] - single_dp[mstar][g] for g in genes}
        deltas_by_strat[sname] = delta_g
        inf14 = wild_cluster_inference(delta_g, c14, n_boot=n_boot, seed=seed)
        fusions_out[sname] = {
            "family": fam,
            "dp_p14": round(cluster_mean(dp_g, c14), 5),
            "dp_p8": round(cluster_mean(dp_g, c8), 5),
            "dp_p24": round(cluster_mean(dp_g, c24), 5),
            "zhr14": round(cluster_mean(zhr_g, c14), 5),
            "delta_vs_mstar_pp": round(inf14["estimate"] * 100.0, 4),
            "ci_lo_pp": round(inf14["ci_lo"] * 100.0, 4),
            "ci_hi_pp": round(inf14["ci_hi"] * 100.0, 4),
            "p_wild": round(inf14["p_wild"], 5),
            "weights": inf14["weights"],
        }

        c_names = list(c14.keys())
        cm = inf14["c_means"]
        loo_list = []
        if len(cm) >= 3:
            for idx, cname in enumerate(c_names):
                sub = np.delete(cm, idx)
                loo_est = float(np.mean(sub))
                loo_se = float(np.std(sub, ddof=1) / math.sqrt(len(sub)))
                p_ns_5 = float(student_t.cdf((loo_est - 0.05) / max(loo_se, 1e-12), df=len(sub) - 1))
                loo_list.append({
                    "dropped": cname,
                    "loo_est_pp": round(loo_est * 100.0, 4),
                    "shift_pp": round((loo_est - inf14["estimate"]) * 100.0, 4),
                    "loo_p_H0_ge_5pp": round(p_ns_5, 5),
                })
            loco_out[sname] = {
                "full_est_pp": round(inf14["estimate"] * 100.0, 4),
                "mean_loo_est_pp": round(float(np.mean([x["loo_est_pp"] for x in loo_list])), 4),
                "max_abs_shift_pp": round(max(abs(x["shift_pp"]) for x in loo_list), 4),
                "per_cluster": loo_list,
            }

    margin_sweep: Dict[str, Any] = {}
    strat_names = list(deltas_by_strat.keys())
    for lname, cl in (("cluster14", c14), ("cluster8", c8), ("cluster24", c24)):
        margin_sweep[lname] = {}
        for d_pp in MARGINS_PP:
            d_val = d_pp / 100.0
            raw_ps, recs = [], []
            for sname in strat_names:
                cm = np.array([np.mean([deltas_by_strat[sname][g] for g in ms]) for ms in cl.values()])
                est = float(np.mean(cm))
                se = float(np.std(cm, ddof=1) / math.sqrt(len(cm))) if len(cm) > 1 else 1e-12
                p_raw = float(student_t.cdf((est - d_val) / max(se, 1e-12), df=max(len(cm) - 1, 1)))
                raw_ps.append(p_raw)
                recs.append({
                    "strategy": sname,
                    "est_pp": round(est * 100.0, 4),
                    "se_pp": round(se * 100.0, 4),
                    "p_raw": p_raw,
                })
            holm_ps = holm_adjust(raw_ps)
            for rec, ph in zip(recs, holm_ps):
                rec["p_holm"] = round(ph, 6)
                rec["reject_005"] = bool(ph < 0.05)
            margin_sweep[lname][f"delta_{int(d_pp)}pp"] = recs

    return {
        "meta": {
            "panel_name": panel_name,
            "n_genes": len(genes),
            "genes": genes,
            "n_variants_total": int(sum(n_vars_by_gene.values())),
            "n_variants_per_gene": n_vars_by_gene,
            "dual80_mode": dual80_modes[0] if len(dual80_modes) == 1 else ",".join(dual80_modes),
            "n_clusters_14_layout": len(c14),
            "n_clusters_8_layout": len(c8),
            "budget": B,
            "mstar": mstar,
            "avail_models": avail_models,
            "sensitivity_models": sorted(sens_set),
            "n_strategies": len(strat_names),
        },
        "single_models": single_summary,
        "fusions": fusions_out,
        "margin_sweep": margin_sweep,
        "loco_influence": loco_out,
    }


def _pair_contrasts(
    single_dp: Dict[str, Dict[str, float]],
    model_key: str,
    ref_keys: Sequence[str],
    genes: Sequence[str],
    c_map: Dict[str, List[str]],
    c_gene: Dict[str, List[str]],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    out = {}
    for rk in ref_keys:
        if rk == model_key or rk not in single_dp:
            continue
        delta_g = {g: single_dp[model_key][g] - single_dp[rk][g] for g in genes}
        inf_c = wild_cluster_inference(delta_g, c_map, n_boot=n_boot, seed=seed)
        inf_g = wild_cluster_inference(delta_g, c_gene, n_boot=n_boot, seed=seed)
        out[f"{model_key}_minus_{rk}"] = {
            "cluster_mapped": {
                "G": inf_c["G"], "weights": inf_c["weights"],
                "delta_pp": round(inf_c["estimate"] * 100.0, 4),
                "ci_lo_pp": round(inf_c["ci_lo"] * 100.0, 4),
                "ci_hi_pp": round(inf_c["ci_hi"] * 100.0, 4),
                "p_wild": round(inf_c["p_wild"], 5),
            },
            "per_gene": {
                "G": inf_g["G"], "weights": inf_g["weights"],
                "delta_pp": round(inf_g["estimate"] * 100.0, 4),
                "ci_lo_pp": round(inf_g["ci_lo"] * 100.0, 4),
                "ci_hi_pp": round(inf_g["ci_hi"] * 100.0, 4),
                "p_wild": round(inf_g["p_wild"], 5),
            },
        }
    return out


def run_partial_panel(
    partial_model: str,
    sub_gene_data: Dict[str, Dict[str, Any]],
    ref_models: Sequence[str],
    B: int,
    n_boot: int,
    seed: int,
    note: str = "",
) -> Dict[str, Any]:
    genes = sorted(sub_gene_data)
    panel_models = list(dict.fromkeys([m for m in ref_models if all(m in gd["scores"] for gd in sub_gene_data.values())] + [partial_model]))
    bench = run_benchmark(
        sub_gene_data, panel_models, B=B, n_boot=n_boot, seed=seed, panel_name=f"partial_{partial_model}"
    )

    single_dp: Dict[str, Dict[str, float]] = {m: {} for m in panel_models}
    for g, gd in sub_gene_data.items():
        dual = gd["dual80"]
        for m in panel_models:
            picks = np.argsort(-gd["scores"][m], kind="mergesort")[:B]
            single_dp[m][g] = int(dual[picks].sum()) / B

    c_map = cluster_sets(genes, 14)
    c_gene = cluster_sets(genes, 24)
    pairwise = _pair_contrasts(
        single_dp, partial_model, ref_models, genes, c_map, c_gene, n_boot=n_boot, seed=seed
    )

    concordance = {}
    for rk in ref_models:
        if rk == partial_model or rk not in panel_models:
            continue
        rhos = []
        for g in genes:
            r = float(spearmanr(sub_gene_data[g]["scores"][partial_model], sub_gene_data[g]["scores"][rk]).statistic)
            if math.isfinite(r):
                rhos.append(r)
        if rhos:
            concordance[f"{partial_model}_vs_{rk}"] = {
                "n_genes": len(rhos),
                "median_rho": round(float(np.median(rhos)), 4),
                "min_rho": round(float(min(rhos)), 4),
                "max_rho": round(float(max(rhos)), 4),
            }

    return {
        "model": partial_model,
        "genes": genes,
        "n_genes": len(genes),
        "n_clusters_14_layout": len(c_map),
        "clusters_14_layout": c_map,
        "n_variants_common_total": int(sum(len(gd["dual80"]) for gd in sub_gene_data.values())),
        "n_variants_per_gene": {g: int(len(sub_gene_data[g]["dual80"])) for g in genes},
        "dual80_mode": sub_gene_data[genes[0]].get("dual80_mode", "subset"),
        "note": note,
        "reference_models_paired": [m for m in panel_models if m != partial_model],
        "pairwise_vs_refs": pairwise,
        "spearman_vs_refs": concordance,
        "single_models": bench["single_models"],
        "fusions": bench["fusions"],
        "margin_sweep": bench["margin_sweep"],
        "loco_influence": bench["loco_influence"],
        "mstar_on_subset": bench["meta"]["mstar"],
    }


def load_gene_paired_and_scores(
    genes: Sequence[str],
    model_keys: Sequence[str],
    pref_map: Dict[str, str],
    use_full_library_p80: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Load exact variant intersection across `paired` and `model_keys` for `genes`."""
    out: Dict[str, Dict[str, Any]] = {}
    for g in genes:
        paired_p = next((PROC_DIR / f"{t}_{g}.csv" for t in ("T1", "T2") if (PROC_DIR / f"{t}_{g}.csv").exists()), None)
        if paired_p is None:
            raise FileNotFoundError(f"Missing paired CSV for {g}")
        with open(paired_p, newline="", encoding="utf-8") as fh:
            obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"])) for r in csv.DictReader(fh)}

        sc_dicts: Dict[str, Dict[str, float]] = {}
        for m in model_keys:
            p = SCORES_DIR / f"{pref_map[m]}_{g}.csv"
            with open(p, newline="", encoding="utf-8") as fh:
                sc_dicts[m] = {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}

        common = sorted(set(obs).intersection(*[set(d) for d in sc_dicts.values()]))
        if not common:
            raise RuntimeError(f"Empty variant intersection for {g} across {model_keys}")

        if use_full_library_p80:
            ab_all = np.array([v[0] for v in obs.values()], dtype=float)
            ac_all = np.array([v[1] for v in obs.values()], dtype=float)
            a80, c80 = float(np.quantile(ab_all, 0.80)), float(np.quantile(ac_all, 0.80))
            dual80_mode = "full_library_p80"
        else:
            ab_sub = np.array([obs[v][0] for v in common], dtype=float)
            ac_sub = np.array([obs[v][1] for v in common], dtype=float)
            a80, c80 = float(np.quantile(ab_sub, 0.80)), float(np.quantile(ac_sub, 0.80))
            dual80_mode = "intersection_p80"

        ab = np.array([obs[v][0] for v in common], dtype=float)
        ac = np.array([obs[v][1] for v in common], dtype=float)
        dual = (ab >= a80) & (ac >= c80)
        out[g] = {
            "variants": common,
            "dual80": dual,
            "dual80_mode": dual80_mode,
            "scores": {m: np.array([sc_dicts[m][v] for v in common], dtype=float) for m in model_keys},
        }
    return out


def build_if1_hybrid24_in_memory(
    full_gene_data: Dict[str, Dict[str, Any]],
    pref_map: Dict[str, str],
) -> Tuple[bool, str]:
    """Attach `if1_hybrid24` (18 short `esmif1` + 6 long `esmif1_domain`) onto `full_gene_data`."""
    if "if1" not in next(iter(full_gene_data.values()))["scores"]:
        return False, "base `if1` not in panel"
    dom_pref = pref_map["if1_domain"]
    for g in LONG_CHAINS_6:
        if not (SCORES_DIR / f"{dom_pref}_{g}.csv").exists():
            return False, f"missing {dom_pref}_{g}.csv"

    dom_arrays: Dict[str, np.ndarray] = {}
    for g in LONG_CHAINS_6:
        p = SCORES_DIR / f"{dom_pref}_{g}.csv"
        with open(p, newline="", encoding="utf-8") as fh:
            d = {r["variant"]: float(r["score"]) for r in csv.DictReader(fh)}
        keys = full_gene_data[g].get("variants")
        if keys is None or not all(v in d for v in keys):
            return False, f"{g}: `if1_domain` does not cover all {len(keys or [])} intersected variants"
        dom_arrays[g] = np.array([d[v] for v in keys], dtype=float)

    for g, gd in full_gene_data.items():
        gd["scores"]["if1_hybrid24"] = dom_arrays[g] if g in LONG_CHAINS_6_SET else gd["scores"]["if1"].copy()
    return True, "constructed (18 short chains from `esmif1` + 6 long chains from `esmif1_domain`)"


def classify_model_coverage(
    coverage: Dict[str, List[str]],
    paired_counts: Dict[str, int],
    model_var_counts: Dict[str, Dict[str, int]],
    min_full_frac: float = FULL_LIBRARY_MIN_FRAC,
) -> Tuple[List[str], Dict[str, List[str]], Dict[str, List[str]]]:
    """Strictly separate full-library 24-gene models, hybrid-subsample 24-gene models, and partial models."""
    full_lib, subsample24, partial = [], {}, {}
    n_all = len(ALL_GENES)
    for k, gs in coverage.items():
        if len(gs) == 0:
            continue
        if len(gs) < n_all:
            partial[k] = gs
            continue
        # Has all 24 CSVs: check explicit denylist AND per-gene coverage fraction
        min_frac = min(
            model_var_counts[k][g] / max(paired_counts[g], 1) for g in ALL_GENES
        )
        if k in SUBSAMPLE_ONLY_MODELS or min_frac < min_full_frac:
            subsample24[k] = gs
        else:
            full_lib.append(k)
    return full_lib, subsample24, partial


def run_selftest() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # 1. Verify contamination guardrail routes 24-gene foldx5 hybrid subsample OUT of full_library_panel
    full8 = ["esm2", "esmc", "saprot", "gemme", "vespag", "mpnn", "if1", "thermo"]
    paired_counts = {g: 7000 for g in ALL_GENES}
    paired_counts["VKORC1"] = 727
    coverage = {k: list(ALL_GENES) for k in full8 + ["foldx5"]}
    coverage["if1_domain"] = list(LONG_CHAINS_6)
    model_var_counts = {
        k: {g: paired_counts[g] for g in ALL_GENES} for k in full8
    }
    # foldx5 has 24/24 files, but only ~1,100 variants per gene (~15.7% of 7,000)
    model_var_counts["foldx5"] = {g: (727 if g == "VKORC1" else 1100) for g in ALL_GENES}
    model_var_counts["if1_domain"] = {g: 7000 for g in LONG_CHAINS_6}

    fl_models, sub24_models, partial_models = classify_model_coverage(
        coverage, paired_counts, model_var_counts
    )
    assert fl_models == full8, f"Expected full_lib={full8}, got {fl_models}"
    assert "foldx5" not in fl_models, "BUG: foldx5 leaked into full_library_panel!"
    assert "foldx5" in sub24_models, "foldx5 must be routed to subsample24!"
    assert list(partial_models.keys()) == ["if1_domain"]

    # 2. Simulate full library (N=600/gene) where foldx5 only covers top-100 + 100 random (N=200/gene)
    #    and verify full_library_panel preserves full N=600 and full_library_p80 thresholds,
    #    while foldx5_hybrid24_panel uses N=200 WITH full_library_p80 (not biased intersection_p80)!
    raw_full: Dict[str, Dict[str, Any]] = {}
    raw_fx_sub: Dict[str, Dict[str, Any]] = {}
    raw_fx_biased: Dict[str, Dict[str, Any]] = {}
    for g in ALL_GENES:
        n = 600
        ab, act = rng.normal(size=n), rng.normal(size=n)
        a80_full, c80_full = float(np.quantile(ab, 0.80)), float(np.quantile(act, 0.80))
        dual_full = (ab >= a80_full) & (act >= c80_full)
        sc = {m: 0.45 * act + 0.20 * ab + rng.normal(scale=0.8, size=n) for m in full8}
        raw_full[g] = {
            "dual80": dual_full,
            "dual80_mode": "full_library_p80",
            "scores": sc,
        }
        # Biased hybrid subsample: top-100 by esm2 + 100 random from rest
        top_idx = np.argsort(-sc["esm2"])[:100]
        rest = np.setdiff1d(np.arange(n), top_idx)
        rand_idx = rng.choice(rest, size=100, replace=False)
        sub_idx = np.sort(np.concatenate([top_idx, rand_idx]))
        fx_sc = sc["thermo"][sub_idx] * 0.6 + rng.normal(scale=0.5, size=len(sub_idx))
        sc_sub = {m: sc[m][sub_idx] for m in full8}
        sc_sub["foldx5"] = fx_sc

        raw_fx_sub[g] = {
            "dual80": dual_full[sub_idx],
            "dual80_mode": "full_library_p80",
            "scores": sc_sub,
        }
        # Contrast against buggy 81b intersection_p80
        dual_biased = (ab[sub_idx] >= np.quantile(ab[sub_idx], 0.80)) & (act[sub_idx] >= np.quantile(act[sub_idx], 0.80))
        raw_fx_biased[g] = {
            "dual80": dual_biased,
            "dual80_mode": "intersection_p80",
            "scores": sc_sub,
        }

    # Add synthetic if1_hybrid24 onto full_library_panel
    for g in ALL_GENES:
        raw_full[g]["scores"]["if1_hybrid24"] = (
            raw_full[g]["scores"]["if1"] * 0.8 + 0.2 * rng.normal(size=600)
            if g in LONG_CHAINS_6_SET else raw_full[g]["scores"]["if1"].copy()
        )
    fl_res = run_benchmark(
        raw_full, fl_models + ["if1_hybrid24"], B=24, n_boot=500, seed=SEED,
        sensitivity_models=("if1_hybrid24",), panel_name="full_library_panel",
    )
    assert fl_res["meta"]["n_variants_total"] == 24 * 600
    assert fl_res["meta"]["dual80_mode"] == "full_library_p80"
    assert "foldx5" not in fl_res["single_models"]
    assert "if1_domain" not in fl_res["single_models"]
    assert fl_res["meta"]["mstar"] != "if1_hybrid24"
    assert set(fl_res["loco_influence"]) == set(fl_res["fusions"])

    fx_res = run_benchmark(
        raw_fx_sub, fl_models + ["foldx5"], B=24, n_boot=500, seed=SEED,
        panel_name="foldx5_hybrid24_panel",
    )
    fx_biased = run_benchmark(
        raw_fx_biased, fl_models + ["foldx5"], B=24, n_boot=500, seed=SEED,
        panel_name="biased_81b_control",
    )
    assert fx_res["meta"]["n_variants_total"] == 24 * 200
    assert fx_res["meta"]["dual80_mode"] == "full_library_p80"
    assert "foldx5" in fx_res["single_models"]
    assert "RRF_P_saprot_foldx5" in fx_res["fusions"]
    assert "C4_saprot_foldx5" in fx_res["fusions"]
    assert set(fx_res["loco_influence"]) == set(fx_res["fusions"])

    # Sanity check: biased intersection_p80 strictly lowers DP-P@14 vs full_library_p80 on enriched subsample
    diff_esm2 = fx_res["single_models"]["esm2"]["dp_p14"] - fx_biased["single_models"]["esm2"]["dp_p14"]
    assert diff_esm2 > 0, f"Expected full_library_p80 >= intersection_p80 on enriched top-100 subsample, got {diff_esm2}"

    # 3. Verify partial_panels.if1_domain
    dom6 = {g: {"dual80": raw_full[g]["dual80"], "dual80_mode": "full_library_p80",
                "scores": {m: raw_full[g]["scores"][m] for m in ("esm2", "saprot", "thermo", "if1")} |
                          {"if1_domain": raw_full[g]["scores"]["if1"] * 0.7 + 0.3 * rng.normal(size=600)}}
            for g in LONG_CHAINS_6}
    dom_panel = run_partial_panel("if1_domain", dom6, ("esm2", "saprot", "thermo", "if1"), B=24, n_boot=500, seed=SEED)
    assert dom_panel["n_genes"] == 6
    assert dom_panel["pairwise_vs_refs"]["if1_domain_minus_if1"]["cluster_mapped"]["weights"] == "webb6"

    print(
        f"PASS: 81c guardrail separated full_library_panel (8+1 models, N={fl_res['meta']['n_variants_total']}, "
        f"dual80=full_library_p80, loco={len(fl_res['loco_influence'])}/{len(fl_res['fusions'])}) "
        f"from foldx5_hybrid24_panel (9 models, N={fx_res['meta']['n_variants_total']}, dual80=full_library_p80, "
        f"esm2 full_p80 - biased_p80 = +{diff_esm2*100:.2f} pp) and partial_panels[if1_domain=6g webb6] "
        f"in {time.time() - t0:.2f}s."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean Six-Paradigm Fusion Stats (strict full-library vs FoldX hybrid24 separation).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--require-core6", action="store_true")
    ap.add_argument("--no-hybrid24", action="store_true")
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=HERE / "results" / "v10_clean_six_paradigm_fusion_stats.json")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    t0 = time.time()
    pref_map = {k: pref for k, pref, _, _, _ in MODEL_REGISTRY}

    # Count paired variants per gene
    paired_counts: Dict[str, int] = {}
    for g in ALL_GENES:
        paired_p = next((PROC_DIR / f"{t}_{g}.csv" for t in ("T1", "T2") if (PROC_DIR / f"{t}_{g}.csv").exists()), None)
        if paired_p is None:
            raise FileNotFoundError(f"Missing paired CSV for {g}")
        with open(paired_p, newline="", encoding="utf-8") as fh:
            paired_counts[g] = sum(1 for _ in csv.DictReader(fh))

    coverage: Dict[str, List[str]] = {}
    model_var_counts: Dict[str, Dict[str, int]] = {}
    for k, pref, _, _, _ in MODEL_REGISTRY:
        gs = []
        vc = {}
        for g in ALL_GENES:
            p = SCORES_DIR / f"{pref}_{g}.csv"
            if p.exists():
                gs.append(g)
                with open(p, newline="", encoding="utf-8") as fh:
                    vc[g] = sum(1 for _ in csv.DictReader(fh))
        coverage[k] = gs
        model_var_counts[k] = vc

    full_lib_models, subsample24_models, partial_models = classify_model_coverage(
        coverage, paired_counts, model_var_counts
    )
    if not full_lib_models:
        raise SystemExit("No full-library 24-gene model score sets found under results/scores/.")

    core6_missing = [k for k in CORE_FULL_LIBRARY_REQUIRED if k not in full_lib_models]
    if args.require_core6 and core6_missing:
        raise SystemExit(f"--require-core6 failed; missing full-library 24-gene scores for: {core6_missing}")

    # 1. Clean FULL-LIBRARY 24-gene panel (NEVER intersected with foldx5 or any subsample!)
    full_data = load_gene_paired_and_scores(ALL_GENES, full_lib_models, pref_map, use_full_library_p80=True)
    sens_models: List[str] = []
    hybrid_status = "disabled (--no-hybrid24)"
    if not args.no_hybrid24:
        ok, hybrid_status = build_if1_hybrid24_in_memory(full_data, pref_map)
        if ok:
            full_lib_models.append("if1_hybrid24")
            sens_models.append("if1_hybrid24")

    full_lib_res = run_benchmark(
        full_data, full_lib_models, B=args.budget, n_boot=args.n_boot, seed=SEED,
        sensitivity_models=sens_models, panel_name="full_library_panel",
    )

    # 2. Dedicated 24-gene FoldX hybrid subsample panel (with FULL-LIBRARY P80 labels!)
    foldx_hybrid24_res: Optional[Dict[str, Any]] = None
    if "foldx5" in subsample24_models:
        fx_panel_models = [m for m in full_lib_models if m != "if1_hybrid24"] + ["foldx5"]
        fx_data = load_gene_paired_and_scores(ALL_GENES, fx_panel_models, pref_map, use_full_library_p80=True)
        foldx_hybrid24_res = run_benchmark(
            fx_data, fx_panel_models, B=args.budget, n_boot=args.n_boot, seed=SEED,
            panel_name="foldx5_hybrid24_panel",
        )
        # Also include paired partial-panel-style pairwise contrasts & Spearman vs refs
        single_dp_fx = {
            m: {
                g: int(fx_data[g]["dual80"][np.argsort(-fx_data[g]["scores"][m], kind="mergesort")[:args.budget]].sum()) / args.budget
                for g in ALL_GENES
            }
            for m in fx_panel_models
        }
        c14 = cluster_sets(ALL_GENES, 14)
        c24 = cluster_sets(ALL_GENES, 24)
        foldx_hybrid24_res["pairwise_vs_refs"] = _pair_contrasts(
            single_dp_fx, "foldx5", [m for m in fx_panel_models if m != "foldx5"],
            ALL_GENES, c14, c24, n_boot=args.n_boot, seed=SEED,
        )
        foldx_hybrid24_res["meta"]["note"] = (
            "All 9 models evaluated head-to-head on the exact 24-gene FoldX 5 hybrid subsample intersection "
            "(top200_union U 500 stratified controls/gene). Dual-positive P80 thresholds are computed on the "
            "FULL library (use_full_library_p80=True), never on the enriched subsample."
        )

    # 3. Genuine partial-coverage panels (0 < n_genes < 24, e.g. if1_domain on 6 long chains)
    partial_out: Dict[str, Any] = {}
    for pm, pgenes in sorted(partial_models.items()):
        refs = [r for r in PARTIAL_REF_BASELINES if all(g in coverage.get(r, []) for g in pgenes)]
        if pm == "if1_domain" and all(g in coverage.get("if1", []) for g in pgenes):
            refs.append("if1")
        note = (
            "Long-chain (>1,022 aa) intact-domain ESM-IF1 control paired head-to-head against windowed "
            "ESM-IF1 and 3 reference models on the exact 6 long chains."
            if pm == "if1_domain"
            else f"Partial-coverage model ({len(pgenes)}/24 genes) evaluated strictly paired on its exact gene subset."
        )
        sub_data = load_gene_paired_and_scores(
            pgenes, list(dict.fromkeys(refs + [pm])), pref_map, use_full_library_p80=True
        )
        partial_out[pm] = run_partial_panel(
            pm, sub_data, refs, B=args.budget, n_boot=args.n_boot, seed=SEED, note=note
        )

    status = "FINAL_CORE6_FULL_LIBRARY_CLEAN" if not core6_missing else "DESCRIPTIVE_PARTIAL_CHECKPOINT"
    payload = {
        "meta": {
            "generated_by": "code/81c_v10_clean_six_paradigm_stats.py",
            "status": status,
            "core6_missing": core6_missing,
            "full_library_24gene_models": full_lib_models,
            "subsample_24gene_models": sorted(subsample24_models.keys()),
            "sensitivity_models": sens_models,
            "if1_hybrid24_status": hybrid_status,
            "partial_models_detected": {k: len(v) for k, v in sorted(partial_models.items())},
            "full_library_n_variants_total": full_lib_res["meta"]["n_variants_total"],
            "foldx5_hybrid24_n_variants_total": (
                foldx_hybrid24_res["meta"]["n_variants_total"] if foldx_hybrid24_res else 0
            ),
            "budget": args.budget,
            "n_boot": args.n_boot,
            "runtime_s": round(time.time() - t0, 2),
        },
        "full_library_panel": full_lib_res,
        "foldx5_hybrid24_panel": foldx_hybrid24_res,
        "partial_panels": partial_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[DONE] {status} in {payload['meta']['runtime_s']}s "
        f"(full_lib={len(full_lib_models)} models, N={full_lib_res['meta']['n_variants_total']}, "
        f"M*={full_lib_res['meta']['mstar']}; "
        f"foldx5_hybrid24 N={payload['meta']['foldx5_hybrid24_n_variants_total']}; "
        f"partial_panels={list(partial_out)}) -> {args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
