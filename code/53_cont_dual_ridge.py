#!/usr/bin/env python3
"""53_cont_dual_ridge.py — "Continuous dual-output Ridge" control for Table S12.

Design (fixed before running; nothing tuned on results):

  This control reuses exactly the Round-1 split and the five features of
  code/51_fewshot_rerank.py, but replaces the binary dual-positive
  logistic/ridge fits by two independent continuous-output RidgeCV models.

  For each protein and each B in {24, 48, 96}:
    - Round 1 = top-B variants by ESM-2 (ties by variant name), exactly as in
      code/51 (rr.pick_top / the sorted order used there).
    - Features = the same five raw columns: ESM-2, ProteinMPNN, ThermoMPNN,
      C-alpha burial (nbr10), pLDDT, loaded/parsed exactly as in code/51.
    - A StandardScaler is fitted on Round-1 features ONLY and used to
      transform Round-1 and the remaining pool.  Constant (zero-variance)
      feature columns standardise to 0 (sklearn behaviour); counts recorded.
      Non-finite structural values (none in this dataset; QC re-checked) are
      imputed with the Round-1 column mean, i.e. standardised value 0.
    - Targets: continuous abundance score y_ab and activity score y_act,
      each z-scored with Round-1 mean/std only (population SD, ddof=0).
      If std < 1e-12, that target takes the all-zero branch (predictions set
      to 0, no fit; recorded).
    - Two independent RidgeCV(alphas=np.logspace(-2,4,13), cv=None) fits
      (cv=None = analytic leave-one-out) predict the remaining pool.
    - Remaining-pool predictions are converted to descending percentile
      ranks (scipy average ties), the two ranks are averaged equally, and
      the top 24 are selected (ties: ESM-2 descending, then variant name).

  DP-P@24 uses the same dual-positive definition as code/51 (abundance >=
  within-protein P80 AND activity >= P80) and the same 14-cluster weighting
  (mean within each canonical cluster, then mean over the 14 clusters); the
  24-protein unweighted value is also reported.

  Regression gate: before any new computation, the script reproduces the
  existing Table S12 values of code/51 for B in {24,48,96} — logistic, ridge,
  ESM-2 next-24, C2 next-24, 14-cluster DP-P@24 — and asserts max absolute
  difference < 1e-6 against results/fewshot_rerank.json.  If the gate fails,
  the script exits without writing results.

Output: results/cont_dual_ridge.json
Usage: python code/53_cont_dual_ridge.py
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
PROC = HERE / "data" / "processed" / "paired"
OUT = RES / "cont_dual_ridge.json"
REF = RES / "fewshot_rerank.json"

SEED = 20261128
B_LIST = (24, 48, 96)
TOP_K = 24
PCT = 0.80
ALPHAS = np.logspace(-2, 4, 13)
GATE_TOL = 1e-6
ZERO_STD = 1e-12
ZERO_VAR = 1e-24

FEATURE_NAMES = ("ESM-2", "ProteinMPNN", "ThermoMPNN",
                 "C-alpha burial (nbr10)", "pLDDT")


def load_rr51():
    spec = importlib.util.spec_from_file_location(
        "fewshot51", HERE / "code" / "51_fewshot_rerank.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rr = load_rr51()


# ------------------------------------------------------------------ records
def build_records():
    """Exactly code/51's record construction (same filter, keys, features)."""
    genes_all, records, skipped = [], {}, []
    for p in sorted(PROC.glob("*.csv")):
        gene = p.stem[3:]
        tier, obs, models = rr.load_gene(gene)
        if not obs or not models["esm2_650m"] or not models["thermompnn"] \
                or len(obs) < 500:
            skipped.append(gene)
            continue
        keys = sorted(k for k in obs
                      if all(k in models[m] for m in rr.MODELS))
        if len(keys) < 500:
            skipped.append(gene)
            continue
        st = rr.parse_struct(gene)
        if not st:
            skipped.append(gene)
            continue

        pos = [obs[k][2] for k in keys]
        nbr = np.array([st[q]["nbr10"] if q in st else np.nan for q in pos],
                       dtype=float)
        pld = np.array([st[q]["plddt"] if q in st else np.nan for q in pos],
                       dtype=float)

        raw = np.column_stack([
            np.array([models["esm2_650m"][k] for k in keys]),
            np.array([models["mpnn"][k] for k in keys]),
            np.array([models["thermompnn"][k] for k in keys]),
            nbr, pld,
        ])
        X = rr.zscore_columns(raw)          # full-pool z, as used by code/51

        ab = np.array([obs[k][0] for k in keys])
        ac = np.array([obs[k][1] for k in keys])
        a80, c80 = np.quantile(ab, PCT), np.quantile(ac, PCT)
        dual = {keys[i] for i in range(len(keys))
                if ab[i] >= a80 and ac[i] >= c80}
        y = np.array([1 if k in dual else 0 for k in keys])

        records[gene] = dict(obs=obs, models=models, keys=keys,
                             raw=raw, X=X, y=y, dual=dual,
                             n_pos=int(y.sum()),
                             n_unmodeled=sum(1 for q in pos if q not in st))
        genes_all.append(gene)
    return sorted(genes_all), records, skipped


# ------------------------------------------------------------------ gate
def regression_gate(records, genes, clusters, ref):
    """Reproduce code/51's Table S12 values; return validation block."""
    idx = {g: {k: i for i, k in enumerate(r["keys"])}
           for g, r in records.items()}
    val = {}
    max_diff = 0.0

    for B in B_LIST:
        per = {m: {} for m in
               ("logistic", "ridge", "esm2_next24", "c2_next24")}
        for g in genes:
            r = records[g]
            keys, y, X = r["keys"], r["y"], r["X"]
            esm = r["models"]["esm2_650m"]
            th = r["models"]["thermompnn"]
            dual = r["dual"]

            order = sorted(keys, key=lambda k: (-esm[k], k))
            lab, rem = order[:B], order[B:]
            assert len(rem) >= TOP_K, (g, B, len(rem))
            lab_ix = [idx[g][k] for k in lab]
            rem_ix = [idx[g][k] for k in rem]
            y_lab = y[lab_ix]
            X_lab, X_rem = X[lab_ix], X[rem_ix]

            npos = int(y_lab.sum())
            if 0 < npos < len(lab):
                clf = LogisticRegression(penalty="l2", C=1.0,
                                         class_weight="balanced",
                                         solver="lbfgs", max_iter=10000,
                                         random_state=SEED)
                clf.fit(X_lab, y_lab)
                p_lr = clf.predict_proba(X_rem)[:, 1]
            else:
                p_lr = np.array([esm[k] for k in rem])   # one-class fallback

            rg = Ridge(alpha=1.0).fit(X_lab, y_lab)
            p_rg = rg.predict(X_rem)

            sel_lr = rr.pick_top(rem, dict(zip(rem, p_lr)), esm)
            sel_rg = rr.pick_top(rem, dict(zip(rem, p_rg)), esm)
            sel_e = sorted(rem, key=lambda k: (-esm[k], k))[:TOP_K]
            sel_c = rr.rrf_select(rem, esm, th)

            per["logistic"][g] = sum(1 for k in sel_lr if k in dual) / len(sel_lr)
            per["ridge"][g] = sum(1 for k in sel_rg if k in dual) / len(sel_rg)
            per["esm2_next24"][g] = sum(1 for k in sel_e if k in dual) / len(sel_e)
            per["c2_next24"][g] = sum(1 for k in sel_c if k in dual) / len(sel_c)

        block = {}
        for m, vals in per.items():
            cw, pc = rr.cluster_weighted(vals, clusters)
            ref_v = ref["results"][str(B)][m]["cluster_weighted_dp_p24"]
            d = abs(cw - ref_v)
            max_diff = max(max_diff, d)
            block[m] = {"reproduced": float(cw),
                        "reference": float(ref_v),
                        "abs_diff": float(d)}
        block["n_proteins"] = len(genes)
        val[str(B)] = block

    # Extra B=0 sanity (ESM-2 top-24 / C2 top-24 on the full canonical pool).
    b0 = {}
    for m, fn in (("esm2_top24", None), ("c2_top24", None)):
        per = {}
        for g in genes:
            r = records[g]
            keys = r["keys"]
            esm = r["models"]["esm2_650m"]
            th = r["models"]["thermompnn"]
            dual = r["dual"]
            if m == "esm2_top24":
                sel = sorted(keys, key=lambda k: (-esm[k], k))[:TOP_K]
            else:
                sel = rr.rrf_select(keys, esm, th)
            per[g] = sum(1 for k in sel if k in dual) / len(sel)
        cw, pc = rr.cluster_weighted(per, clusters)
        ref_v = ref["results"]["0"][m]["cluster_weighted_dp_p24"]
        d = abs(cw - ref_v)
        max_diff = max(max_diff, d)
        b0[m] = {"reproduced": float(cw), "reference": float(ref_v),
                 "abs_diff": float(d)}

    return {
        "reference": "results/fewshot_rerank.json",
        "gate_tolerance": GATE_TOL,
        "gate_max_abs_diff": float(max_diff),
        "gate_passed": bool(max_diff < GATE_TOL),
        "table_s12_14cluster": val,
        "b0_extra_sanity": b0,
    }


# ------------------------------------------------------------------ helpers
def zscore_round1(vals: np.ndarray):
    """Z-score with Round-1 mean/std (ddof=0); std<1e-12 -> all-zero branch."""
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=0))
    if (not np.isfinite(sd)) or sd < ZERO_STD:
        return np.zeros_like(vals, dtype=float), True, mu, sd
    return (vals - mu) / sd, False, mu, sd


def standardise_round1(raw_lab: np.ndarray, raw_rem: np.ndarray):
    """StandardScaler fitted on Round-1 rows only; NaNs imputed to Round-1 mean."""
    col_mu = np.nanmean(raw_lab, axis=0)
    fill = np.where(np.isfinite(col_mu), col_mu, 0.0)
    lab_f = np.where(np.isfinite(raw_lab), raw_lab, fill)
    rem_f = np.where(np.isfinite(raw_rem), raw_rem, fill)
    sc = StandardScaler().fit(lab_f)
    return sc.transform(lab_f), sc.transform(rem_f), sc


def desc_percentile(pred: np.ndarray) -> np.ndarray:
    """Descending percentile rank (largest prediction -> 1), average ties."""
    n = pred.size
    return 1.0 - (rankdata(-pred, method="average") - 1.0) / n


def alpha_key(a) -> str:
    return "none" if a is None else f"{a:.10g}"


# ------------------------------------------------------------------ continuous control
def run_continuous(records, genes, clusters, ref):
    idx = {g: {k: i for i, k in enumerate(r["keys"])}
           for g, r in records.items()}
    branch_totals = {
        "zero_variance_feature_instances": 0,       # (gene, B, feature)
        "zero_target_ab_instances": 0,              # (gene, B)
        "zero_target_act_instances": 0,             # (gene, B)
        "both_targets_zero_instances": 0,           # (gene, B)
    }
    results = {}

    for B in B_LIST:
        per_gene, vals = {}, {}
        alpha_ab_counts, alpha_act_counts = {}, {}
        zv_proteins, zt_ab_proteins, zt_ac_proteins = set(), set(), set()
        n_dual_total = 0
        sel_total = 0

        for g in genes:
            r = records[g]
            keys, raw = r["keys"], r["raw"]
            esm = r["models"]["esm2_650m"]
            dual = r["dual"]

            order = sorted(keys, key=lambda k: (-esm[k], k))
            lab, rem = order[:B], order[B:]
            lab_ix = [idx[g][k] for k in lab]
            rem_ix = [idx[g][k] for k in rem]

            # --- Round-1-only feature standardisation
            X_lab, X_rem, sc = standardise_round1(raw[lab_ix], raw[rem_ix])
            zero_var = [FEATURE_NAMES[j] for j in range(len(FEATURE_NAMES))
                        if sc.var_[j] <= ZERO_VAR]
            branch_totals["zero_variance_feature_instances"] += len(zero_var)
            if zero_var:
                zv_proteins.add(g)

            # --- Round-1-only target z-scoring (continuous scores)
            ab_lab = np.array([r["obs"][k][0] for k in lab], dtype=float)
            ac_lab = np.array([r["obs"][k][1] for k in lab], dtype=float)
            y_ab, zero_ab, mu_ab, sd_ab = zscore_round1(ab_lab)
            y_ac, zero_ac, mu_ac, sd_ac = zscore_round1(ac_lab)

            if zero_ab:
                branch_totals["zero_target_ab_instances"] += 1
                zt_ab_proteins.add(g)
            if zero_ac:
                branch_totals["zero_target_act_instances"] += 1
                zt_ac_proteins.add(g)
            if zero_ab and zero_ac:
                branch_totals["both_targets_zero_instances"] += 1

            # --- two independent RidgeCV (analytic LOOCV)
            if zero_ab:
                m_ab, p_ab, a_ab = None, np.zeros(len(rem)), None
            else:
                m_ab = RidgeCV(alphas=ALPHAS, cv=None).fit(X_lab, y_ab)
                p_ab, a_ab = m_ab.predict(X_rem), float(m_ab.alpha_)
            if zero_ac:
                m_ac, p_ac, a_ac = None, np.zeros(len(rem)), None
            else:
                m_ac = RidgeCV(alphas=ALPHAS, cv=None).fit(X_lab, y_ac)
                p_ac, a_ac = m_ac.predict(X_rem), float(m_ac.alpha_)

            alpha_ab_counts[alpha_key(a_ab)] = \
                alpha_ab_counts.get(alpha_key(a_ab), 0) + 1
            alpha_act_counts[alpha_key(a_ac)] = \
                alpha_act_counts.get(alpha_key(a_ac), 0) + 1

            # --- equal average of descending percentile ranks, top-24
            fused = 0.5 * (desc_percentile(p_ab) + desc_percentile(p_ac))
            fmap = dict(zip(rem, fused))
            sel = sorted(rem, key=lambda k: (-fmap[k], -esm[k], k))[:TOP_K]

            n_dual = sum(1 for k in sel if k in dual)
            frac = n_dual / len(sel)
            vals[g] = frac
            n_dual_total += n_dual
            sel_total += len(sel)

            per_gene[g] = {
                "n_selected": len(sel),
                "n_selected_dual_positive": int(n_dual),
                "dp_p24": float(frac),
                "alpha_ab": None if a_ab is None else float(a_ab),
                "alpha_act": None if a_ac is None else float(a_ac),
                "zero_variance_features": zero_var,
                "zero_target_ab": bool(zero_ab),
                "zero_target_act": bool(zero_ac),
                "round1_target_stats": {
                    "ab_mean": float(mu_ab), "ab_std_ddof0": float(sd_ab),
                    "act_mean": float(mu_ac), "act_std_ddof0": float(sd_ac),
                },
                "selected_variants": sel,
            }

        cw, pc = rr.cluster_weighted(vals, clusters)
        unweighted = statistics.mean(vals.values())
        esm_ref = ref["results"][str(B)]["esm2_next24"]["cluster_weighted_dp_p24"]
        ridge_ref = ref["results"][str(B)]["ridge"]["cluster_weighted_dp_p24"]

        results[str(B)] = {
            "n_proteins": len(genes),
            "dp_p24_14cluster": float(cw),
            "dp_p24_24protein": float(unweighted),
            "per_cluster": {k: float(v) for k, v in pc.items()},
            "delta_vs_esm2_next24": float(cw - esm_ref),
            "delta_vs_binary_ridge": float(cw - ridge_ref),
            "esm2_next24_14cluster_reference": float(esm_ref),
            "binary_ridge_14cluster_reference": float(ridge_ref),
            "n_selected_dual_positive_total": int(n_dual_total),
            "n_selected_total": int(sel_total),
            "n_proteins_with_zero_variance_features": len(zv_proteins),
            "proteins_with_zero_variance_features": sorted(zv_proteins),
            "n_zero_target_ab_proteins": len(zt_ab_proteins),
            "proteins_with_zero_target_ab": sorted(zt_ab_proteins),
            "n_zero_target_act_proteins": len(zt_ac_proteins),
            "proteins_with_zero_target_act": sorted(zt_ac_proteins),
            "alpha_ab_counts": alpha_ab_counts,
            "alpha_act_counts": alpha_act_counts,
            "per_protein": per_gene,
        }

    return results, branch_totals


# ------------------------------------------------------------------ main
def main() -> int:
    ref = json.load(open(REF))
    genes, records, skipped = build_records()
    clusters = rr.cluster_sets(genes)
    assert len(clusters) == 14, f"expected 14 clusters, got {len(clusters)}"
    assert len(genes) == len(ref["proteins"]), \
        (len(genes), len(ref["proteins"]))

    # ---- gate first
    gate = regression_gate(records, genes, clusters, ref)
    print(f"proteins: {len(genes)}  clusters: {len(clusters)}  "
          f"skipped: {skipped or 'none'}")
    print(f"GATE vs results/fewshot_rerank.json: max abs diff = "
          f"{gate['gate_max_abs_diff']:.3e}  "
          f"(tol {GATE_TOL:g})  passed = {gate['gate_passed']}")
    for B in B_LIST:
        row = gate["table_s12_14cluster"][str(B)]
        print(f"  B={B:>3d}  " + "  ".join(
            f"{m}={row[m]['reproduced']:.6f} (d={row[m]['abs_diff']:.2e})"
            for m in ("logistic", "ridge", "esm2_next24", "c2_next24")))
    if not gate["gate_passed"]:
        print("GATE FAILED — refusing to compute/write new values.", file=sys.stderr)
        return 1

    # ---- new control
    results, branches = run_continuous(records, genes, clusters, ref)

    out = {
        "method": (
            "Continuous dual-output Ridge control (new Table S12 column). Per "
            "protein (n=24 canonical-pool proteins). Round 1 = top-B variants "
            "by ESM-2 (ties by variant name), exactly the split of "
            "code/51_fewshot_rerank.py. Features = the same five raw features: "
            "ESM-2, ProteinMPNN, ThermoMPNN, C-alpha burial (nbr10), pLDDT. A "
            "StandardScaler is fitted on Round-1 features only and applied to "
            "Round 1 and the remaining pool; zero-variance columns become 0. "
            "Targets = continuous abundance and activity scores, each z-scored "
            "with Round-1 mean/std only (std<1e-12 -> all-zero branch). Two "
            "independent RidgeCV(alphas=logspace(-2,4,13), cv=None = analytic "
            "LOOCV) models predict the remaining pool. Predictions are mapped "
            "to descending percentile ranks (average ties), the two ranks are "
            "averaged equally, and the top 24 are selected (ties: ESM-2 then "
            "variant). DP-P@24 uses abundance>=P80 AND activity>=P80 within "
            "protein (same label as code/51); aggregation = mean within each "
            "of the 14 canonical clusters, then mean over clusters; the "
            "24-protein unweighted value is also reported."
        ),
        "method_short": (
            "Continuous dual-output Ridge: Round-1-only StandardScaler and "
            "target z-scores, RidgeCV on abundance and activity, equal average "
            "of descending percentile ranks, top-24, 14-cluster DP-P@24."
        ),
        "software": {"python": sys.version.split()[0],
                     "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
        "seed": SEED,
        "n_proteins": len(genes),
        "proteins": genes,
        "clusters": clusters,
        "skipped_proteins": skipped,
        "n_variants_at_unmodeled_structural_positions": int(
            sum(r["n_unmodeled"] for r in records.values())),
        "features": list(FEATURE_NAMES),
        "alphas": [float(a) for a in ALPHAS],
        "validation": gate,
        "branches": {
            **{k: int(v) for k, v in branches.items()},
            "note": (
                "Counts are over (protein, B) instances unless labelled "
                "'feature_instances' (protein, B, feature). Zero-variance "
                "features are standardised to 0. A zero-target branch sets that "
                "target's predictions to 0; if both targets take that branch, "
                "the averaged percentile rank is constant and top-24 selection "
                "reduces to the ESM-2 next-24 ordering via the ESM-2 tie-break."
            ),
        },
        "results": results,
        "notes": (
            "This is a control, not a tuned method: no hyper-parameter other "
            "than RidgeCV's alpha (chosen by analytic LOOCV on Round 1) is "
            "fitted, and Round-1 selection stays ESM-2 top-B. Continuous "
            "targets are the raw abundance/activity scores z-scored on Round 1; "
            "DP-P@24 is still evaluated with the binary dual-positive label."
        ),
    }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    # ---- console summary
    print()
    print("continuous dual-output Ridge (14-cluster DP-P@24)")
    print(f"{'B':>4s} {'cont_dual':>10s} {'24prot':>8s} {'ESM next24':>11s} "
          f"{'bin ridge':>10s} {'dESM':>8s} {'dRidge':>8s} "
          f"{'zT ab/ac':>9s} {'zVar':>5s}")
    for B in B_LIST:
        r = results[str(B)]
        print(f"{B:>4d} {r['dp_p24_14cluster']:>10.4f} "
              f"{r['dp_p24_24protein']:>8.4f} "
              f"{r['esm2_next24_14cluster_reference']:>11.4f} "
              f"{r['binary_ridge_14cluster_reference']:>10.4f} "
              f"{r['delta_vs_esm2_next24']:>+8.4f} "
              f"{r['delta_vs_binary_ridge']:>+8.4f} "
              f"{r['n_zero_target_ab_proteins']:>3d}/{r['n_zero_target_act_proteins']:<5d} "
              f"{r['n_proteins_with_zero_variance_features']:>5d}")
    print(f"\nbranches: {json.dumps({k: v for k, v in out['branches'].items() if k != 'note'})}")
    print(f"→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
