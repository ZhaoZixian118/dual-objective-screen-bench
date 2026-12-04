#!/usr/bin/env python3
"""52_extension_stats.py — reviewer-requested extension statistics (CPU only).

Computes, from the stored model scores and paired readouts only:
  1. Fusion pairs at B=24 under the canonical 14-cluster weighting:
       a. RRF (k=60) of ESM-2 + ProteinMPNN (two ranks)
       b. RRF (k=60) of ESM-2 + ProteinMPNN + ThermoMPNN (three ranks)
       c. LOCO linear weights on within-protein percentiles for
          ESM-2 + ProteinMPNN (alpha grid 0.00:0.05:1.00) and for all three
          (simplex grid, step 0.05, weights on ESM-2 / ProteinMPNN / ThermoMPNN).
     Paired difference vs the ESM-2 single model (S_act) with cluster-level
     t CI, wild bootstrap p, exact sign-flip p and a percentile cluster bootstrap.
  2. ProteinMPNN single-model DP-P / ZHR / EF at B=24 under 14-cluster weighting
     (Table 2 row).
  3. Oracle winner's curse for S_alpha = (1-a) u + a v, u = ESM-2 within-protein
     percentile, v = ThermoMPNN within-protein percentile, alpha = 0:0.05:1.00:
       (a) in-sample max over the 21 alphas per protein;
       (b) split-half cross-fitting (R=200 random 50/50 splits per protein,
           alpha chosen on one half, DP-P@24 evaluated on the other, both
           directions averaged). Percentiles are recomputed within each half,
           so the selection rule sees only that half's score distribution;
           dual-positive labels are the fixed full-protein P80 labels.
     Bias = in-sample oracle - cross-fitted oracle.
  4. MDE from the canonical 14-cluster and 8-cluster CI half-widths using a
     noncentral t (df = 13 and 7), two-sided alpha = 0.05, 80% power.
  5. Random-plate base at B=24 under 14-cluster weighting: cluster-weighted
     dual-positive base rate (DP-P) and cluster-weighted (1-base_cluster)^24
     (ZHR), compared with the 0.0342 used in the current figure.

All definitions (keys, dual-positive labels, cluster sets, percentile ranks,
B, alpha grid, RRF k) follow code/31_canonical.py exactly and are validated
against results/canonical_results.json at run time.

Outputs (written under results/):
  extension_pairs.json, oracle_crossfit.json, mde.json, random_plate_14.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"

SEED = 20261126
B = 24
RRF_K = 60
ALPHAS = [i / 20 for i in range(21)]
SIMPLEX_STEPS = 20
# (w_esm2, w_mpnn, w_thermompnn), non-negative, sum = 1
W3 = []
for _i in range(SIMPLEX_STEPS + 1):
    for _j in range(SIMPLEX_STEPS + 1 - _i):
        _k = SIMPLEX_STEPS - _i - _j
        W3.append((_i / SIMPLEX_STEPS, _j / SIMPLEX_STEPS, _k / SIMPLEX_STEPS))
N_SPLITS = 200
N_BOOT = 20000

spec = importlib.util.spec_from_file_location(
    "canonical31", HERE / "code" / "31_canonical.py")
can = importlib.util.module_from_spec(spec)
spec.loader.exec_module(can)


# ------------------------------------------------------------------ helpers
def pct_rank(vals) -> np.ndarray:
    """Canonical within-protein percentile: rank/(n-1), ties broken by index.

    Identical to pct() in 31_canonical.py (stable ascending sort, ordinal ranks).
    """
    vals = np.asarray(vals, dtype=float)
    n = vals.size
    if n < 2:
        raise ValueError("percentile rank needs at least two values")
    order = np.argsort(vals, kind="stable")
    r = np.empty(n, dtype=float)
    r[order] = np.arange(n, dtype=float) / (n - 1)
    return r


def rank_desc(scores) -> np.ndarray:
    """0-based descending rank, ties broken by original index (cascades.rank_desc)."""
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    order = np.argsort(-scores, kind="stable")
    r = np.empty(n, dtype=float)
    r[order] = np.arange(n, dtype=float)
    return r


def top_idx(fused, b: int = B) -> np.ndarray:
    """Top-b indices; stable descending order, exactly like sorted(key=-fused)."""
    return np.argsort(-np.asarray(fused, dtype=float), kind="stable")[:b]


def dp_of(fused, dual: np.ndarray, b: int = B) -> float:
    idx = top_idx(fused, b)
    return float(np.asarray(dual, dtype=bool)[idx].sum() / b)


def build_data():
    plan = json.load(open(can.PLAN))["rows"]
    genes_all = sorted({r["gene"] for r in plan})
    data = {}
    for g in genes_all:
        tier, obs, models = can.load_gene(g)
        if not (obs and models["esm2_650m"] and models["thermompnn"] and len(obs) >= 500):
            continue
        keys = [k for k in obs
                if k in models["esm2_650m"] and k in models["thermompnn"]]
        missing_mpnn = [k for k in keys if k not in models["mpnn"]]
        if missing_mpnn:
            raise SystemExit(f"{g}: {len(missing_mpnn)} keys lack ProteinMPNN scores")
        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, .8), np.quantile(ac, .8)
        dual = (ab >= a80) & (ac >= c80)
        esm = np.array([models["esm2_650m"][k] for k in keys])
        the = np.array([models["thermompnn"][k] for k in keys])
        mpn = np.array([models["mpnn"][k] for k in keys])
        for name, arr in (("ESM-2", esm), ("ThermoMPNN", the), ("ProteinMPNN", mpn)):
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f"{g}: non-finite {name} score")
        data[g] = dict(tier=tier, keys=keys, dual=dual, esm=esm, the=the, mpn=mpn,
                       u=pct_rank(esm), v=pct_rank(the), w=pct_rank(mpn))
    return genes_all, data


def cw(fn, cl) -> float:
    """Cluster-weighted mean: equal weight per cluster, equal weight per gene within."""
    return statistics.mean(statistics.mean(fn(g) for g in members)
                           for members in cl.values())


def per_cluster_values(values: dict, cl) -> dict:
    return {c: {"members": list(mem),
                "value": statistics.mean(values[g] for g in mem)}
            for c, mem in cl.items()}


def cluster_bootstrap(delta: dict, cl, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile cluster bootstrap: resample clusters with replacement, paired genes.

    p is the two-sided percentile-bootstrap p, 2*min(P(boot<=0), P(boot>=0)),
    capped at 1; it is descriptive, not exact.
    """
    means = [statistics.mean(delta[g] for g in mem) for mem in cl.values()]
    rng = random.Random(seed)
    k = len(means)
    boots = []
    for _ in range(n_boot):
        s = [means[rng.randrange(k)] for _ in range(k)]
        boots.append(statistics.mean(s))
    boots.sort()
    lo = boots[int(.025 * n_boot)]
    hi = boots[int(.975 * n_boot)]
    frac_le = sum(1 for x in boots if x <= 0.0) / n_boot
    frac_ge = sum(1 for x in boots if x >= 0.0) / n_boot
    return dict(ci_percentile=[lo, hi], p_two_sided=min(1.0, 2 * min(frac_le, frac_ge)),
                n_boot=n_boot, note="percentile cluster bootstrap; p floor 1/n_boot")


def contrast_block(delta: dict, cl, seed: int) -> dict:
    out = can.contrast(delta, cl)
    out["estimate_pp"] = 100.0 * out["estimate"]
    out["ci_t_pp"] = [100.0 * x for x in out["ci_t"]]
    out["cluster_bootstrap"] = cluster_bootstrap(delta, cl, seed=seed)
    return out


def loco_fit(dp_map: dict, candidates, cl, genes, layout: int = 14) -> dict:
    """Leave-one-cluster-out choice of a fusion weight from `candidates`.

    Same logic as 31_canonical.py: for each held-out cluster, choose the
    candidate maximising the cluster-weighted DP-P on the other clusters
    (cluster_sets recomputed on the training genes), then report its DP-P on
    the held-out cluster. Ties go to the first candidate in grid order.
    """
    out = {}
    for c, members in cl.items():
        train = [g for g in genes if g not in members]
        train_cl = can.cluster_sets(train, layout)

        def train_score(cand):
            return statistics.mean(
                statistics.mean(dp_map[g][cand] for g in m)
                for m in train_cl.values())

        best = max(candidates, key=train_score)
        out[c] = dict(candidate=best,
                      heldout_dp_p=statistics.mean(dp_map[g][best] for g in members),
                      train_score=train_score(best),
                      members=list(members))
    return out


def train_global(dp_map: dict, candidates, cl) -> dict:
    best = max(candidates, key=lambda cand: cw(lambda g: dp_map[g][cand], cl))
    return dict(candidate=best, dp_p_14=cw(lambda g: dp_map[g][best], cl))


def gene_cluster_map(cl) -> dict:
    return {g: c for c, members in cl.items() for g in members}


def fmt_candidate(cand):
    if isinstance(cand, tuple):
        return [float(x) for x in cand]
    return float(cand)


# ------------------------------------------------------------------ main
def main() -> int:
    genes_all, data = build_data()
    genes = sorted(data)
    if len(genes) != 24:
        raise SystemExit(f"expected 24 genes, got {len(genes)}")
    cl14 = can.cluster_sets(genes, 14)
    g2c = gene_cluster_map(cl14)
    canon = json.load(open(RES / "canonical_results.json"))

    # ---- per-gene predictions -------------------------------------------
    pred = {}
    for g in genes:
        d = data[g]
        u, v, w, dual = d["u"], d["v"], d["w"], d["dual"]
        ra = rank_desc(d["esm"])
        rm = rank_desc(d["mpn"])
        rt = rank_desc(d["the"])
        row = {
            "esm2": dp_of(u, dual),
            "mpnn": dp_of(w, dual),
            "rrf2": dp_of(1.0 / (RRF_K + ra) + 1.0 / (RRF_K + rm), dual),
            "rrf3": dp_of(1.0 / (RRF_K + ra) + 1.0 / (RRF_K + rm)
                          + 1.0 / (RRF_K + rt), dual),
        }
        row["linear2_mpnn"] = {a: dp_of((1 - a) * u + a * w, dual) for a in ALPHAS}
        row["linear2_thermo"] = {a: dp_of((1 - a) * u + a * v, dual) for a in ALPHAS}
        row["linear3"] = {wt: dp_of(wt[0] * u + wt[1] * w + wt[2] * v, dual)
                          for wt in W3}
        pred[g] = row

    # canonical C2 (ESM-2 + ThermoMPNN RRF) for machinery validation only
    rrf_thermo = {g: dp_of(1.0 / (RRF_K + rank_desc(data[g]["esm"]))
                           + 1.0 / (RRF_K + rank_desc(data[g]["the"])),
                           data[g]["dual"]) for g in genes}

    # Task 1c family: ESM-2 + ProteinMPNN (w = MPNN percentile).
    dp2 = {g: pred[g]["linear2_mpnn"] for g in genes}
    # Validation/task-3 family: ESM-2 + ThermoMPNN (v = ThermoMPNN percentile),
    # which is the family in code/31 and in the +5.8 pp oracle claim.
    dp_thermo = {g: pred[g]["linear2_thermo"] for g in genes}
    dp3 = {g: pred[g]["linear3"] for g in genes}

    # ---- validation against canonical_results.json ----------------------
    checks = {}

    def check(name, ours, ref):
        checks[name] = dict(ours=ours, canonical=ref, abs_diff=abs(ours - ref))

    check("linear_thermo_cluster14_alpha0", cw(lambda g: dp_thermo[g][0.0], cl14),
          canon["linear"]["cluster14"]["alpha0"])
    best_alpha_ref = canon["linear"]["cluster14"]["best_global_alpha"]
    check("linear_thermo_cluster14_best_global_alpha_value",
          cw(lambda g: dp_thermo[g][best_alpha_ref], cl14),
          canon["linear"]["cluster14"]["best_global"])
    check("linear_thermo_cluster14_oracle",
          cw(lambda g: max(dp_thermo[g].values()), cl14),
          canon["linear"]["cluster14"]["oracle"])
    loco2_thermo = loco_fit(dp_thermo, ALPHAS, cl14, genes)
    check("linear_thermo_cluster14_loco",
          statistics.mean(v["heldout_dp_p"] for v in loco2_thermo.values()),
          canon["linear"]["cluster14"]["loco"])
    check("models_mpnn_alone_unweighted",
          statistics.mean(pred[g]["mpnn"] for g in genes),
          canon["models"]["mpnn_alone"])
    check("strategy14_S_act_dp_p", cw(lambda g: pred[g]["esm2"], cl14),
          canon["strategy_summary_14"]["S_act"]["dp_p"])
    d_c2 = {g: rrf_thermo[g] - pred[g]["esm2"] for g in genes}
    check("primary_cluster14_estimate_C2_minus_S_act",
          cw(lambda g: d_c2[g], cl14), canon["primary"]["cluster14"]["estimate"])
    max_diff = max(v["abs_diff"] for v in checks.values())
    if max_diff > 1e-12:
        raise SystemExit(f"canonical validation failed: max abs diff {max_diff:.3e}")
    checks["max_abs_diff"] = max_diff

    # ---- 1. fusion pairs -----------------------------------------------
    esm_dp = {g: pred[g]["esm2"] for g in genes}

    fusions = {}
    fusion_specs = [
        ("rrf2_esm2_mpnn", "rrf2",
         f"RRF k={RRF_K}, two ranks (ESM-2, ProteinMPNN), top {B}"),
        ("rrf3_esm2_mpnn_thermompnn", "rrf3",
         f"RRF k={RRF_K}, three ranks (ESM-2, ProteinMPNN, ThermoMPNN), top {B}"),
    ]
    for name, key, desc in fusion_specs:
        dp = {g: pred[g][key] for g in genes}
        delta = {g: dp[g] - esm_dp[g] for g in genes}
        fusions[name] = dict(
            definition=desc,
            dp_p_14=cw(lambda g: dp[g], cl14),
            delta_vs_esm2=contrast_block(delta, cl14, SEED + 11 + len(fusions)),
            per_cluster={c: {"members": list(mem),
                             "dp_p": statistics.mean(dp[g] for g in mem),
                             "delta_vs_esm2": statistics.mean(delta[g] for g in mem)}
                         for c, mem in cl14.items()},
            per_gene=dict(dp),
        )

    # LOCO linear, two models (ESM-2 + ProteinMPNN)
    loco2 = loco_fit(dp2, ALPHAS, cl14, genes)
    loco2_dp = {g: dp2[g][loco2[g2c[g]]["candidate"]] for g in genes}
    delta2 = {g: loco2_dp[g] - esm_dp[g] for g in genes}
    global2 = train_global(dp2, ALPHAS, cl14)
    fusions["loco2_esm2_mpnn"] = dict(
        definition=(f"LOCO linear weights, alpha grid 0.00:0.05:1.00 on "
                    f"within-protein percentiles, alpha = weight on ProteinMPNN "
                    f"(0 = ESM-2 only), top {B}; alpha chosen on the other clusters"),
        dp_p_14=cw(lambda g: loco2_dp[g], cl14),
        delta_vs_esm2=contrast_block(delta2, cl14, SEED + 20),
        loco_by_cluster={c: dict(candidate_alpha=fmt_candidate(v["candidate"]),
                                 heldout_dp_p=v["heldout_dp_p"],
                                 train_score=v["train_score"],
                                 members=v["members"])
                         for c, v in loco2.items()},
        best_global=dict(alpha=fmt_candidate(global2["candidate"]),
                         dp_p_14=global2["dp_p_14"]),
        in_sample_oracle_dp_p_14=cw(lambda g: max(dp2[g].values()), cl14),
        per_cluster={c: {"members": list(mem),
                         "dp_p": statistics.mean(loco2_dp[g] for g in mem),
                         "delta_vs_esm2": statistics.mean(delta2[g] for g in mem)}
                     for c, mem in cl14.items()},
        per_gene=dict(loco2_dp),
    )

    # LOCO linear, three models (ESM-2 + ProteinMPNN + ThermoMPNN)
    loco3 = loco_fit(dp3, W3, cl14, genes)
    loco3_dp = {g: dp3[g][loco3[g2c[g]]["candidate"]] for g in genes}
    delta3 = {g: loco3_dp[g] - esm_dp[g] for g in genes}
    global3 = train_global(dp3, W3, cl14)
    fusions["loco3_esm2_mpnn_thermompnn"] = dict(
        definition=(f"LOCO linear weights, simplex grid step 0.05 "
                    f"({len(W3)} weight vectors, order ESM-2 / ProteinMPNN / "
                    f"ThermoMPNN) on within-protein percentiles, top {B}; "
                    f"weights chosen on the other clusters"),
        dp_p_14=cw(lambda g: loco3_dp[g], cl14),
        delta_vs_esm2=contrast_block(delta3, cl14, SEED + 30),
        loco_by_cluster={c: dict(candidate_weights=fmt_candidate(v["candidate"]),
                                 heldout_dp_p=v["heldout_dp_p"],
                                 train_score=v["train_score"],
                                 members=v["members"])
                         for c, v in loco3.items()},
        best_global=dict(weights=fmt_candidate(global3["candidate"]),
                         dp_p_14=global3["dp_p_14"]),
        in_sample_oracle_dp_p_14=cw(lambda g: max(dp3[g].values()), cl14),
        per_cluster={c: {"members": list(mem),
                         "dp_p": statistics.mean(loco3_dp[g] for g in mem),
                         "delta_vs_esm2": statistics.mean(delta3[g] for g in mem)}
                     for c, mem in cl14.items()},
        per_gene=dict(loco3_dp),
    )

    # ---- 2. Table 2 ProteinMPNN row ------------------------------------
    base_g = {g: float(data[g]["dual"].sum() / len(data[g]["keys"])) for g in genes}
    mp_dp = {g: pred[g]["mpnn"] for g in genes}
    mp_zhr = {g: int(pred[g]["mpnn"] == 0.0) for g in genes}
    mp_ef = {g: mp_dp[g] / base_g[g] for g in genes}
    table2 = dict(
        definition=("ProteinMPNN single model: top-24 variants by raw ProteinMPNN "
                    "score (equivalent to descending within-protein percentile); "
                    "DP-P = dual-positive hits / 24; ZHR = 1 if zero hits; "
                    "EF = DP-P / per-protein dual-positive base rate. "
                    "14-cluster weighting = equal weight per cluster, equal weight "
                    "per protein within cluster; EF is the cluster-weighted mean of "
                    "per-protein EF (same convention as canonical strategy_summary_14)."),
        dp_p_14=cw(lambda g: mp_dp[g], cl14),
        zhr_14=cw(lambda g: mp_zhr[g], cl14),
        ef_14=cw(lambda g: mp_ef[g], cl14),
        ef_ratio_of_weighted_means=(cw(lambda g: mp_dp[g], cl14)
                                    / cw(lambda g: base_g[g], cl14)),
        per_cluster={c: {"members": list(mem),
                         "dp_p": statistics.mean(mp_dp[g] for g in mem),
                         "zhr": statistics.mean(mp_zhr[g] for g in mem),
                         "ef": statistics.mean(mp_ef[g] for g in mem),
                         "base": statistics.mean(base_g[g] for g in mem)}
                     for c, mem in cl14.items()},
        per_gene={g: dict(dp_p=mp_dp[g], zhr=mp_zhr[g], ef=mp_ef[g], base=base_g[g])
                  for g in genes},
        unweighted=dict(dp_p=statistics.mean(mp_dp.values()),
                        zhr=statistics.mean(mp_zhr.values()),
                        ef=statistics.mean(mp_ef.values())),
        canonical_models_mpnn_alone=canon["models"]["mpnn_alone"],
        expected_approx=0.107,
        confirmed=abs(cw(lambda g: mp_dp[g], cl14) - 0.107) < 5e-4,
    )

    extension = dict(
        generated_by="code/52_extension_stats.py",
        seed=SEED, B=B, n_genes=len(genes), n_clusters=len(cl14),
        methods=dict(
            data=("paired readouts data/processed/paired/{T1_,T2_}<GENE>.csv; "
                  "model scores results/scores/{esm2_650m,mpnn,thermompnn}_<GENE>.csv; "
                  "keys = variants present in paired data and all three score files"),
            dual_positive=("both readouts >= within-protein P80 (numpy linear "
                           "quantile, method='linear' default, exactly as code/31)"),
            dp_p=f"dual-positive hits among the top {B} selected variants, divided by {B}",
            cluster_weighting=("14 clusters = 7 MAPK families (RAS, RAF, MEK, KSR, "
                               "RTK, adaptor/GEF, PTPN11) + 7 Tier-1 singletons; "
                               "mean of cluster means"),
            rrf=(f"fused = sum_r 1/({RRF_K} + rank_r), rank 0 = best, "
                 f"ties broken by variant order; top {B}"),
            linear=("within-protein percentile rank/(n-1); "
                    "S = w_esm2*u + w_mpnn*w + w_thermo*v; top B; "
                    "LOCO chooses weights on the other 13 clusters"),
            contrast=("paired per-protein delta vs ESM-2 top-24; cluster means; "
                      "t CI df=13; wild bootstrap p (10000); exact sign-flip p "
                      "(2^14); percentile cluster bootstrap (20000)"),
        ),
        validation_against_canonical=checks,
        validation_note=("the validation checks use the ESM-2 + ThermoMPNN alpha "
                         "family (S_alpha with v = ThermoMPNN percentile), which is "
                         "the family stored in canonical_results.json; the task-1c "
                         "ESM-2 + ProteinMPNN LOCO family is reported separately "
                         "under fusions.loco2_esm2_mpnn"),
        esm2_baseline=dict(
            dp_p_14=cw(lambda g: esm_dp[g], cl14),
            per_cluster={c: {"members": list(mem),
                             "dp_p": statistics.mean(esm_dp[g] for g in mem)}
                         for c, mem in cl14.items()},
            per_gene=dict(esm_dp),
        ),
        fusions=fusions,
        table2_mpnn=table2,
    )
    (RES / "extension_pairs.json").write_text(
        json.dumps(extension, indent=1, ensure_ascii=False))

    # ---- 3. Oracle winner's curse --------------------------------------
    alpha0 = cw(lambda g: dp_thermo[g][0.0], cl14)
    in_sample = {g: max(dp_thermo[g].values()) for g in genes}
    oracle_alpha = {g: max(ALPHAS, key=lambda a: dp_thermo[g][a]) for g in genes}

    cf_value = {}
    cf_alpha0 = {}
    cf_alpha_mean = {}
    cf_alpha_sd = {}
    alpha_counts = {a: 0 for a in ALPHAS}
    for gi, g in enumerate(genes):
        d = data[g]
        esm, the, dual = d["esm"], d["the"], d["dual"]
        n = esm.size
        rng = np.random.default_rng(SEED + 1000 + gi)
        evals = []
        evals_a0 = []
        chosen = []
        for _ in range(N_SPLITS):
            perm = rng.permutation(n)
            h1 = perm[:n // 2]
            h2 = perm[n // 2:]
            half_dp = []
            for h in (h1, h2):
                u_h = pct_rank(esm[h])
                v_h = pct_rank(the[h])
                half_dp.append([float(dual[h][top_idx((1 - a) * u_h + a * v_h)].sum() / B)
                                for a in ALPHAS])
            # choose on half 1, evaluate on half 2
            i1 = int(np.argmax(half_dp[0]))
            evals.append(half_dp[1][i1])
            evals_a0.append(half_dp[1][0])       # fixed alpha=0 control on the same half
            chosen.append(ALPHAS[i1])
            # choose on half 2, evaluate on half 1
            i2 = int(np.argmax(half_dp[1]))
            evals.append(half_dp[0][i2])
            evals_a0.append(half_dp[0][0])
            chosen.append(ALPHAS[i2])
        cf_value[g] = statistics.mean(evals)
        cf_alpha0[g] = statistics.mean(evals_a0)
        cf_alpha_mean[g] = statistics.mean(chosen)
        cf_alpha_sd[g] = statistics.stdev(chosen)
        for a in chosen:
            alpha_counts[a] += 1

    bias = {g: in_sample[g] - cf_value[g] for g in genes}
    in_sample_14 = cw(lambda g: in_sample[g], cl14)
    cf_14 = cw(lambda g: cf_value[g], cl14)
    cf_alpha0_14 = cw(lambda g: cf_alpha0[g], cl14)
    bias_14 = in_sample_14 - cf_14
    bias_contrast = can.contrast(bias, cl14)
    bias_contrast["estimate_pp"] = 100.0 * bias_contrast["estimate"]
    bias_contrast["ci_t_pp"] = [100.0 * x for x in bias_contrast["ci_t"]]

    oracle = dict(
        generated_by="code/52_extension_stats.py",
        seed=SEED, B=B, R_splits=N_SPLITS, n_genes=len(genes),
        methods=dict(
            score=("S_alpha = (1-alpha)*u + alpha*v; u, v are within-protein "
                   "percentile ranks (rank/(n-1)) of ESM-2 and ThermoMPNN scores"),
            alpha_grid=[float(a) for a in ALPHAS],
            in_sample=("per protein, max DP-P@24 over the 21 alphas, evaluated on "
                       "all variants with full-protein percentiles"),
            crossfit=("per protein, R=200 random 50/50 variant splits; percentiles "
                      "are recomputed within each half; alpha chosen by DP-P@24 on "
                      "one half and evaluated on the other; both directions averaged "
                      "(400 evaluations per protein); dual-positive labels are the "
                      "fixed full-protein P80 labels. A fixed alpha=0 (ESM-2 only) "
                      "rule is evaluated on the identical halves as a control for "
                      "the lower selectivity of top-24 from half the variants"),
            bias="in-sample oracle minus cross-fitted oracle, cluster-weighted",
            decomposition=("in-sample oracle gain over alpha0 = bias (in-sample minus "
                           "cross-fit) + out-of-sample selection premium (cross-fit "
                           "oracle minus cross-fit fixed alpha0) - half-batch "
                           "attenuation (in-sample alpha0 minus cross-fit alpha0)"),
            tie_break="first alpha in ascending order",
        ),
        validation=dict(canonical_linear_cluster14_oracle=
                        canon["linear"]["cluster14"]["oracle"],
                        ours=in_sample_14,
                        abs_diff=abs(in_sample_14
                                     - canon["linear"]["cluster14"]["oracle"])),
        alpha0_dp_p_14=alpha0,
        in_sample_oracle_dp_p_14=in_sample_14,
        crossfit_oracle_dp_p_14=cf_14,
        crossfit_fixed_alpha0_dp_p_14=cf_alpha0_14,
        bias_dp_p_14=bias_14,
        bias_pp=100.0 * bias_14,
        in_sample_oracle_minus_alpha0_pp=100.0 * (in_sample_14 - alpha0),
        crossfit_minus_alpha0_pp=100.0 * (cf_14 - alpha0),
        crossfit_selection_premium_over_fixed_alpha0_pp=100.0 * (cf_14 - cf_alpha0_14),
        half_batch_attenuation_alpha0_pp=100.0 * (alpha0 - cf_alpha0_14),
        decomposition_check_pp=100.0 * (in_sample_14 - alpha0) - (
            bias_14 + (cf_14 - cf_alpha0_14) - (alpha0 - cf_alpha0_14)) * 100.0,
        bias_contrast_cluster14=bias_contrast,
        per_cluster={c: {"members": list(mem),
                         "in_sample_oracle": statistics.mean(in_sample[g] for g in mem),
                         "crossfit_oracle": statistics.mean(cf_value[g] for g in mem),
                         "crossfit_fixed_alpha0": statistics.mean(cf_alpha0[g] for g in mem),
                         "bias": statistics.mean(bias[g] for g in mem),
                         "mean_selected_alpha": statistics.mean(cf_alpha_mean[g] for g in mem)}
                     for c, mem in cl14.items()},
        per_gene={g: dict(in_sample_oracle=in_sample[g],
                          oracle_alpha=float(oracle_alpha[g]),
                          crossfit_oracle=cf_value[g],
                          crossfit_fixed_alpha0=cf_alpha0[g],
                          bias=bias[g],
                          mean_selected_alpha=cf_alpha_mean[g],
                          sd_selected_alpha=cf_alpha_sd[g]) for g in genes},
        selected_alpha_histogram={str(a): alpha_counts[a] for a in ALPHAS},
        selected_alpha_histogram_fraction={str(a): alpha_counts[a] / (2 * N_SPLITS * len(genes))
                                           for a in ALPHAS},
        mean_selected_alpha_overall=statistics.mean(
            [a for a in ALPHAS for _ in range(alpha_counts[a])]),
    )
    (RES / "oracle_crossfit.json").write_text(
        json.dumps(oracle, indent=1, ensure_ascii=False))

    # ---- 4. MDE ---------------------------------------------------------
    def mde_block(block: dict, df: int) -> dict:
        lo, hi = block["ci_t"]
        hw = (hi - lo) / 2.0
        tcrit = float(stats.t.ppf(.975, df))
        se_hw = hw / tcrit

        def power(delta: float) -> float:
            nc = delta / se_hw
            return float(stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc))

        # scipy.stats.nct returns NaN for very large ncp (>=10 at df=7), so
        # bracket at 6 SE (power > 0.999) well beyond the 80% crossing.
        hi_x = 6.0 * se_hw
        if not (math.isfinite(power(0.0)) and math.isfinite(power(hi_x))):
            raise SystemExit("noncentral-t power not finite on the MDE bracket")
        mde = float(optimize.brentq(lambda x: power(x) - 0.80, 0.0, hi_x))
        return dict(
            df=df,
            n_clusters=df + 1,
            estimate=float(block["estimate"]),
            estimate_pp=100.0 * float(block["estimate"]),
            ci_t=[float(lo), float(hi)],
            ci_t_pp=[100.0 * float(lo), 100.0 * float(hi)],
            half_width=float(hw),
            half_width_pp=100.0 * float(hw),
            se_from_half_width=float(se_hw),
            se_reported=float(block["se"]),
            t_crit_975=tcrit,
            mde_absolute=mde,
            mde_pp=100.0 * mde,
            power_at_4pp=power(0.04),
            power_at_5pp=power(0.05),
            ncp_at_4pp=0.04 / se_hw,
            ncp_at_5pp=0.05 / se_hw,
        )

    mde = dict(
        generated_by="code/52_extension_stats.py",
        source="results/canonical_results.json",
        method=("half-width = (CI upper - CI lower)/2 from the canonical t interval; "
                "SE = half-width / t_{0.975,df}; MDE solves power = 0.80 for a "
                "two-sided alpha = 0.05 test under a noncentral t with df = n_clusters-1 "
                "(scipy.stats.nct); power(delta) = P(T' > t_crit) + P(T' < -t_crit), "
                "ncp = delta/SE"),
        alpha_two_sided=0.05,
        power_target=0.80,
        primary_C2_minus_S_act=dict(
            cluster14=mde_block(canon["primary"]["cluster14"], 13),
            cluster8=mde_block(canon["primary"]["cluster8"], 7),
        ),
        secondary_C4_minus_S_act=dict(
            cluster14=mde_block(canon["c4"]["cluster14"], 13),
            cluster8=mde_block(canon["c4"]["cluster8"], 7),
        ),
    )
    (RES / "mde.json").write_text(json.dumps(mde, indent=1, ensure_ascii=False))

    # ---- 5. Random-plate base ------------------------------------------
    base_unweighted = statistics.mean(base_g.values())
    zhr_gene = {g: (1.0 - base_g[g]) ** B for g in genes}
    exact_p0 = {}
    for g in genes:
        n = len(data[g]["keys"])
        k = int(data[g]["dual"].sum())
        exact_p0[g] = (math.comb(n - k, B) / math.comb(n, B)) if n - k >= B else 0.0

    rp_per_cluster = {}
    for c, mem in cl14.items():
        b = statistics.mean(base_g[g] for g in mem)
        rp_per_cluster[c] = dict(
            members=list(mem),
            base=b,
            dp_p=b,                      # expected DP-P of a random plate = base rate
            zhr_independent=(1.0 - b) ** B,
            zhr_exact_hypergeometric=statistics.mean(exact_p0[g] for g in mem),
        )

    random_plate = dict(
        generated_by="code/52_extension_stats.py",
        B=B,
        method=dict(
            base=("per protein, fraction of variants with both readouts >= within-protein "
                  "P80 among the analysis keys"),
            dp_p=("random plate of B variants: expected DP-P = base rate "
                  "(hypergeometric expectation)"),
            zhr=("(1 - base)^B, the independent-draw/with-replacement approximation "
                 "used in the current figure; exact without-replacement value "
                 "C(N-K,B)/C(N,B) also reported"),
            cluster_weighting=("14 clusters, equal weight per cluster; the cluster ZHR "
                               "uses the cluster mean base rate"),
        ),
        unweighted=dict(
            n_genes=len(genes),
            mean_base=base_unweighted,
            dp_p=base_unweighted,
            zhr_mean_of_per_gene=(statistics.mean(zhr_gene.values())),
            zhr_at_mean_base=(1.0 - base_unweighted) ** B,
            zhr_exact_mean=statistics.mean(exact_p0.values()),
            figure_base_used=0.0342,
            figure_zhr_coordinate=(1.0 - 0.0342) ** B,
        ),
        cluster14=dict(
            dp_p=cw(lambda g: base_g[g], cl14),
            zhr=statistics.mean(v["zhr_independent"] for v in rp_per_cluster.values()),
            zhr_note=("cluster-weighted mean of (1 - base_cluster)^24, with "
                      "base_cluster the unweighted mean base over the cluster's proteins"),
            zhr_per_gene_mean_within_cluster=cw(lambda g: (1.0 - base_g[g]) ** B, cl14),
            zhr_exact_hypergeometric=statistics.mean(
                v["zhr_exact_hypergeometric"] for v in rp_per_cluster.values()),
            zhr_exact_note=("cluster-weighted mean of the per-protein exact "
                            "without-replacement P(0) = C(N-K,24)/C(N,24), averaged "
                            "within cluster and then across clusters"),
            per_cluster=rp_per_cluster,
        ),
        comparison=dict(
            figure_random_plate_dp_p=0.0342,
            delta_dp_p_vs_figure_pp=100.0 * (cw(lambda g: base_g[g], cl14) - 0.0342),
            figure_random_plate_zhr=(1.0 - 0.0342) ** B,
            delta_zhr_vs_figure=(
                statistics.mean(v["zhr_independent"] for v in rp_per_cluster.values())
                - (1.0 - 0.0342) ** B),
            note=("the 0.0342 in the current figure is the DP-P (base rate) "
                  "coordinate; the figure's ZHR coordinate is (1-0.0342)^24. "
                  "With 14-cluster weighting the random-plate DP-P is the "
                  "cluster-weighted mean base rate and ZHR uses the cluster "
                  "mean base rate, as requested"),
        ),
    )
    (RES / "random_plate_14.json").write_text(
        json.dumps(random_plate, indent=1, ensure_ascii=False))

    # ---- console summary ------------------------------------------------
    print("== VALIDATION vs canonical ==")
    for k in sorted(checks):
        if k != "max_abs_diff":
            print(f"  {k}: diff {checks[k]['abs_diff']:.2e}")
    print(f"  max_abs_diff {max_diff:.2e}")
    print("== 1. fusion pairs (14-cluster DP-P@24, delta vs ESM-2) ==")
    print(f"  ESM-2 baseline: {cw(lambda g: esm_dp[g], cl14):.6f}")
    for name in ("rrf2_esm2_mpnn", "rrf3_esm2_mpnn_thermompnn",
                 "loco2_esm2_mpnn", "loco3_esm2_mpnn_thermompnn"):
        f = fusions[name]
        d = f["delta_vs_esm2"]
        print(f"  {name:32s} {f['dp_p_14']:.6f}  "
              f"delta {d['estimate']:+.6f} ({d['estimate_pp']:+.2f} pp)  "
              f"p_t {d['p_two_sided_t']:.4f}  p_sf {d['signflip_p_two']:.4f}  "
              f"p_boot {d['cluster_bootstrap']['p_two_sided']:.4f}")
    print("== 2. Table 2 ProteinMPNN row ==")
    print(f"  DP-P {table2['dp_p_14']:.6f}  ZHR {table2['zhr_14']:.6f}  "
          f"EF {table2['ef_14']:.4f}  (unweighted DP-P {table2['unweighted']['dp_p']:.6f})")
    print("== 3. oracle winner's curse ==")
    print(f"  alpha0 {alpha0:.6f}  in-sample {in_sample_14:.6f}  "
          f"crossfit {cf_14:.6f}  bias {bias_14:.6f} ({100*bias_14:+.2f} pp)")
    print(f"  in-sample gain {100*(in_sample_14-alpha0):+.2f} pp, "
          f"crossfit gain {100*(cf_14-alpha0):+.2f} pp")
    print(f"  crossfit fixed alpha0 {cf_alpha0_14:.6f}; "
          f"selection premium {100*(cf_14-cf_alpha0_14):+.2f} pp; "
          f"half-batch attenuation {100*(alpha0-cf_alpha0_14):+.2f} pp")
    print("== 4. MDE ==")
    for k in ("cluster14", "cluster8"):
        m = mde["primary_C2_minus_S_act"][k]
        print(f"  {k}: half-width {m['half_width_pp']:.2f} pp  SE {m['se_from_half_width']:.5f}  "
              f"MDE {m['mde_pp']:.2f} pp  power@4 {m['power_at_4pp']:.3f}  "
              f"power@5 {m['power_at_5pp']:.3f}")
    print("== 5. random plate ==")
    rp_zhr14 = statistics.mean(v["zhr_independent"] for v in rp_per_cluster.values())
    print(f"  unweighted base {base_unweighted:.6f} (figure 0.0342), "
          f"cluster14 DP-P {cw(lambda g: base_g[g], cl14):.6f}, "
          f"ZHR {rp_zhr14:.6f} "
          f"vs figure (1-0.0342)^24 {(1.0-0.0342)**B:.6f}")
    print("wrote extension_pairs.json, oracle_crossfit.json, mde.json, random_plate_14.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
