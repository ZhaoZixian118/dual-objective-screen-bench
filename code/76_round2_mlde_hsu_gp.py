#!/usr/bin/env python3
"""76_round2_mlde_hsu_gp.py — Track 03B (Pure CPU): Strictly leak-free Round-2 MLDE benchmark.

Compares zero-shot continuation (`zero_shot_saprot`, `zero_shot_esm2`, `c2_next24`), existing 5-feature
linear re-ranker (`five_feat_linear`), Hsu-2022 augmented/residual Ridge (`hsu_ridge_joint`,
`hsu_ridge_resid` with analytic SVD LOOCV over 13 alphas in [1e-2, 1e4]), and exact Matérn-5/2
2-target Gaussian Process acquisitions (`gp_ehvi`, `gp_joint_p`, `gp_ucb`) across:
  - Round-1 starts: `greedy_topB` and `diverse_one_per_site`
  - Round-1 budgets: B in {24, 48, 96} (evaluating next-24 Round-2 picks)
  - Cluster layouts: 14c / 8c / 24p via repo `code/31_canonical.py`

Strict anti-leakage: ALL feature imputation, scaling, optional PCA, target z-scoring, residual OLS prior,
SVD LOOCV Ridge, and GP MLL optimization see Round-1 `lab_ix` ONLY.

Usage:
  python code/76_round2_mlde_hsu_gp.py --self-test
  python code/76_round2_mlde_hsu_gp.py --emb-dir results/embeddings --emb-prefix esm2_650m_ --emb-key mut_pos
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent.parent
CANONICAL_PATH = HERE / "code" / "31_canonical.py"
CLUSTER_SWAP_PATH = HERE / "code" / "37_cluster_swap_tests.py"
SCORES_DIR = HERE / "results" / "scores"

SEED_DEFAULT = 20261126
B_LIST_DEFAULT = (24, 48, 96)
TOP_K = 24
PCT = 0.80
RRF_K = 60
ALPHAS = np.logspace(-2, 4, 13)
ZERO_STD = 1e-12
ZERO_VAR = 1e-24
LAYOUTS = (14, 8, 24)
STARTS = ("greedy_topB", "diverse_one_per_site")
METHODS = (
    "zero_shot_saprot",
    "zero_shot_esm2",
    "c2_next24",
    "five_feat_linear",
    "hsu_ridge_joint",
    "hsu_ridge_resid",
    "gp_ehvi",
    "gp_joint_p",
    "gp_ucb",
)
POS_RE = re.compile(r"([A-Za-z*])(\d+)([A-Za-z*])")
SQRT5 = math.sqrt(5.0)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_variant_pos(variant: str) -> int:
    m = POS_RE.search(variant)
    if not m:
        raise ValueError(f"Cannot parse position from variant '{variant}'")
    return int(m.group(2))


def load_score_csv(path: Path) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path.exists():
        return out
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            v = (row.get("variant") or "").strip()
            s = row.get("score")
            if v and s not in (None, ""):
                val = float(s)
                if math.isfinite(val):
                    out[v] = val
    return out


def load_embeddings(emb_dir: Path, gene: str, emb_prefix: str, emb_key: str) -> Tuple[List[str], np.ndarray]:
    npz_path = emb_dir / f"{emb_prefix}{gene}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing Track 03A embedding: {npz_path}")
    data = np.load(npz_path, allow_pickle=False)
    key = emb_key if emb_key in data else "embeddings"
    variants = [str(v) for v in data["variants"].tolist()]
    emb = np.asarray(data[key], dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != len(variants):
        raise ValueError(f"Shape mismatch in {npz_path}: {emb.shape} vs {len(variants)}")
    return variants, emb


@dataclass(frozen=True)
class Round1Scaler:
    col_mean: np.ndarray
    col_std: np.ndarray
    valid_mask: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.where(np.isfinite(x), x, self.col_mean[None, :])
        out = (out - self.col_mean[None, :]) / self.col_std[None, :]
        out[:, ~self.valid_mask] = 0.0
        return out


def fit_standardise_round1(x_lab: np.ndarray) -> Round1Scaler:
    x_lab = np.asarray(x_lab, dtype=np.float64)
    _, d = x_lab.shape
    finite = np.isfinite(x_lab)
    counts = finite.sum(axis=0)
    col_mean = np.zeros(d, dtype=np.float64)
    nz = counts > 0
    if np.any(nz):
        col_mean[nz] = np.where(finite, x_lab, 0.0).sum(axis=0)[nz] / counts[nz]
    filled = np.where(finite, x_lab, col_mean[None, :])
    col_std = filled.std(axis=0, ddof=0)
    valid = (counts > 0) & (col_std >= ZERO_STD)
    return Round1Scaler(col_mean=col_mean, col_std=np.where(valid, col_std, 1.0), valid_mask=valid)


def zscore_round1(y_lab: np.ndarray) -> Tuple[np.ndarray, float, float, bool]:
    y = np.asarray(y_lab, dtype=np.float64)
    mu, sd = float(np.mean(y)), float(np.std(y, ddof=0))
    if sd < ZERO_STD:
        return np.zeros_like(y), mu, 1.0, True
    return (y - mu) / sd, mu, sd, False


@dataclass(frozen=True)
class SVDRidgeResult:
    alpha: float
    intercept: float
    coef: np.ndarray
    loocv_mse: float
    degenerate: bool


def fit_ridge_svd_loocv(x_lab: np.ndarray, y_lab: np.ndarray, alphas: np.ndarray = ALPHAS) -> SVDRidgeResult:
    x = np.asarray(x_lab, dtype=np.float64)
    y = np.asarray(y_lab, dtype=np.float64)
    n, d = x.shape
    y_mean = float(np.mean(y))
    yc = y - y_mean
    if n < 2 or float(np.var(yc, ddof=0)) < ZERO_VAR:
        return SVDRidgeResult(float(alphas[-1]), y_mean, np.zeros(d), 0.0, True)

    x_mean = x.mean(axis=0)
    xc = x - x_mean
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    s2 = s * s
    uty = u.T @ yc
    u2 = u * u

    best_mse, best_alpha = float("inf"), float(alphas[0])
    for a in alphas:
        af = float(a)
        filt = s2 / (s2 + af)
        resid = yc - u @ (filt * uty)
        denom = 1.0 - ((1.0 / n) + (u2 @ filt))
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        mse = float(np.mean((resid / denom) ** 2))
        if mse < best_mse:
            best_mse, best_alpha = mse, af

    coef = vt.T @ ((s / (s2 + best_alpha)) * uty)
    return SVDRidgeResult(best_alpha, float(y_mean - x_mean @ coef), coef, best_mse, False)


def predict_ridge(m: SVDRidgeResult, x: np.ndarray) -> np.ndarray:
    return m.intercept + np.asarray(x, dtype=np.float64) @ m.coef


def matern52_kernel(x1: np.ndarray, x2: np.ndarray, ell: float, sf: float) -> np.ndarray:
    d = cdist(x1, x2, metric="euclidean") / max(ell, 1e-6)
    s5 = SQRT5 * d
    return (sf ** 2) * (1.0 + s5 + (5.0 / 3.0) * (d ** 2)) * np.exp(-s5)


def _chol(k: np.ndarray) -> np.ndarray:
    n = k.shape[0]
    eye = np.eye(n, dtype=np.float64)
    jitter = 1e-8
    for _ in range(6):
        try:
            return np.linalg.cholesky(k + jitter * eye)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    ev, evec = np.linalg.eigh(k)
    return np.linalg.cholesky(evec @ np.diag(np.maximum(ev, 1e-6)) @ evec.T)


@dataclass(frozen=True)
class Matern52GP:
    x_train: np.ndarray
    lengthscale: float
    signal_std: float
    noise_std: float
    chol: np.ndarray
    alpha_vec: np.ndarray
    degenerate: bool


def fit_matern52_gp(x_lab: np.ndarray, y_lab: np.ndarray) -> Matern52GP:
    x = np.asarray(x_lab, dtype=np.float64)
    y_z, _, _, degen = zscore_round1(y_lab)
    n, d = x.shape
    if degen or n < 3:
        return Matern52GP(x, 1.0, 1.0, 1.0, np.eye(n), np.zeros(n), True)

    pd = cdist(x, x, metric="euclidean")
    tri = pd[np.triu_indices(n, k=1)]
    med_d = float(np.median(tri)) if tri.size > 0 and np.median(tri) > 1e-4 else math.sqrt(max(d, 1))
    bounds = [(math.log(0.1), math.log(100.0)), (math.log(1e-2), math.log(10.0)), (math.log(1e-3), math.log(10.0))]
    starts = [
        (math.log(np.clip(med_d, 0.2, 50.0)), 0.0, math.log(0.3)),
        (math.log(np.clip(0.5 * med_d, 0.2, 50.0)), math.log(0.8), math.log(0.1)),
        (math.log(np.clip(2.0 * med_d, 0.2, 50.0)), math.log(1.2), math.log(0.5)),
    ]

    def nlml(theta):
        ell, sf, sn = math.exp(theta[0]), math.exp(theta[1]), math.exp(theta[2])
        k = matern52_kernel(x, x, ell, sf)
        k[np.diag_indices(n)] += sn ** 2
        L = _chol(k)
        v = np.linalg.solve(L, y_z)
        return 0.5 * float(np.dot(v, v)) + float(np.sum(np.log(np.diag(L)))) + 0.5 * n * math.log(2.0 * math.pi)

    best_f, best_t = float("inf"), starts[0]
    for s0 in starts:
        res = minimize(nlml, np.array(s0), method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and res.fun < best_f:
            best_f, best_t = float(res.fun), tuple(float(v) for v in res.x)

    ell, sf, sn = math.exp(best_t[0]), math.exp(best_t[1]), math.exp(best_t[2])
    k = matern52_kernel(x, x, ell, sf)
    k[np.diag_indices(n)] += sn ** 2
    L = _chol(k)
    alpha_vec = np.linalg.solve(L.T, np.linalg.solve(L, y_z))
    return Matern52GP(x, ell, sf, sn, L, alpha_vec, False)


def predict_gp(m: Matern52GP, x_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if m.degenerate:
        n = x_test.shape[0]
        return np.zeros(n), np.ones(n)
    ks = matern52_kernel(m.x_train, x_test, m.lengthscale, m.signal_std)
    mu = ks.T @ m.alpha_vec
    v = np.linalg.solve(m.chol, ks)
    var = np.maximum((m.signal_std ** 2) - np.sum(v * v, axis=0), 1e-12)
    return mu, np.sqrt(var)


def pareto_front_2d_max(pts: np.ndarray) -> np.ndarray:
    order = np.lexsort((-pts[:, 1], -pts[:, 0]))
    front, best_y = [], -float("inf")
    for p in pts[order]:
        if p[1] > best_y:
            front.append(p)
            best_y = float(p[1])
    return np.array(front[::-1], dtype=np.float64)


def _psi(a: float, b: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (b - mu) / sd
    return sd * norm.pdf(z) + (mu - a) * norm.sf(z)


def exact_2d_ehvi(mu1: np.ndarray, sd1: np.ndarray, mu2: np.ndarray, sd2: np.ndarray,
                  y1_lab: np.ndarray, y2_lab: np.ndarray) -> np.ndarray:
    sd1 = np.maximum(sd1, 1e-12)
    sd2 = np.maximum(sd2, 1e-12)
    r1 = float(np.min(y1_lab) - 0.1 * max(float(np.ptp(y1_lab)), 1.0))
    r2 = float(np.min(y2_lab) - 0.1 * max(float(np.ptp(y2_lab)), 1.0))
    front = pareto_front_2d_max(np.column_stack([y1_lab, y2_lab]))
    p = np.concatenate([[r1], front[:, 0], [float("inf")]])
    q = np.concatenate([front[:, 1], [r2]])
    ehvi = np.zeros_like(mu1)
    for i in range(len(front) + 1):
        ex_x = _psi(float(p[i]), np.full_like(mu1, float(p[i])), mu1, sd1)
        if math.isfinite(p[i + 1]):
            ex_x = ex_x - _psi(float(p[i + 1]), np.full_like(mu1, float(p[i + 1])), mu1, sd1)
        ex_y = _psi(float(q[i]), np.full_like(mu2, float(q[i])), mu2, sd2)
        ehvi += np.maximum(ex_x, 0.0) * np.maximum(ex_y, 0.0)
    return np.maximum(ehvi, 0.0)


def pct_rank_desc(v: np.ndarray) -> np.ndarray:
    n = len(v)
    return np.ones(n) if n <= 1 else 1.0 - (rankdata(-v, method="average") - 1.0) / (n - 1.0)


def select_round1(strategy: str, score: np.ndarray, pos: np.ndarray, variants: Sequence[str], B: int) -> np.ndarray:
    order = sorted(range(len(variants)), key=lambda i: (-float(score[i]), variants[i]))
    if strategy == "greedy_topB":
        return np.array(order[:B], dtype=np.int64)
    seen, keep, rest = set(), [], []
    for idx in order:
        p = int(pos[idx])
        if p not in seen and len(keep) < B:
            seen.add(p)
            keep.append(idx)
        else:
            rest.append(idx)
    if len(keep) < B:
        keep.extend(rest[:B - len(keep)])
    return np.array(keep, dtype=np.int64)


def pick_topk(rem_ix: np.ndarray, acq: np.ndarray, tie: np.ndarray, variants: Sequence[str], k: int = TOP_K) -> np.ndarray:
    order = sorted(range(len(rem_ix)), key=lambda j: (-float(acq[j]), -float(tie[j]), variants[int(rem_ix[j])]))
    return rem_ix[np.array(order[:k], dtype=np.int64)]


def evaluate_gene_condition(
    variants: Sequence[str], pos: np.ndarray,
    ab: np.ndarray, act: np.ndarray, dual80: np.ndarray,
    saprot: np.ndarray, esm2: np.ndarray, mpnn: np.ndarray, thermo: np.ndarray,
    nbr10: np.ndarray, plddt: np.ndarray, emb: np.ndarray,
    start_strategy: str, B: int, pca_k: int = 32, ucb_beta: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    n = len(variants)
    lab_ix = select_round1(start_strategy, saprot, pos, variants, B)
    lab_mask = np.zeros(n, dtype=bool)
    lab_mask[lab_ix] = True
    rem_ix = np.where(~lab_mask)[0]

    y_ab_lab, y_act_lab = ab[lab_ix], act[lab_ix]
    y_ab_z, _, _, _ = zscore_round1(y_ab_lab)
    y_act_z, _, _, _ = zscore_round1(y_act_lab)

    # 1. Zero-shot continuations
    zs_saprot = saprot[rem_ix]
    zs_esm2 = esm2[rem_ix]
    c2_rem = (1.0 / (RRF_K + rankdata(-esm2[rem_ix], method="average"))
              + 1.0 / (RRF_K + rankdata(-thermo[rem_ix], method="average")))

    # 2. Existing 5-feature linear re-ranker (strictly leak-free Round-1 scaling!)
    x5 = np.column_stack([esm2, mpnn, thermo, nbr10, plddt])
    sc5 = fit_standardise_round1(x5[lab_ix])
    x5_lab, x5_rem = sc5.transform(x5[lab_ix]), sc5.transform(x5[rem_ix])
    p5_ab = predict_ridge(fit_ridge_svd_loocv(x5_lab, y_ab_z), x5_rem)
    p5_act = predict_ridge(fit_ridge_svd_loocv(x5_lab, y_act_z), x5_rem)
    acq_5f = 0.5 * (pct_rank_desc(p5_ab) + pct_rank_desc(p5_act))

    # 3. Hsu-2022 augmented embedding Ridge (`hsu_ridge_joint`: [emb, saprot, thermo])
    x_hsu = np.column_stack([emb, saprot[:, None], thermo[:, None]])
    sc_hsu = fit_standardise_round1(x_hsu[lab_ix])
    xh_lab, xh_rem = sc_hsu.transform(x_hsu[lab_ix]), sc_hsu.transform(x_hsu[rem_ix])
    ph_ab = predict_ridge(fit_ridge_svd_loocv(xh_lab, y_ab_z), xh_rem)
    ph_act = predict_ridge(fit_ridge_svd_loocv(xh_lab, y_act_z), xh_rem)
    acq_hsu_joint = 0.5 * (pct_rank_desc(ph_ab) + pct_rank_desc(ph_act))

    # 4. Hsu-2022 residual Ridge (`hsu_ridge_resid`: prior OLS on [saprot, thermo] + Ridge on emb residuals)
    x_pri = np.column_stack([saprot, thermo])
    sc_pri = fit_standardise_round1(x_pri[lab_ix])
    xp_lab, xp_rem = sc_pri.transform(x_pri[lab_ix]), sc_pri.transform(x_pri[rem_ix])
    pri_ab = fit_ridge_svd_loocv(xp_lab, y_ab_z, alphas=np.array([1e-3, 1e-1, 1.0, 10.0]))
    pri_act = fit_ridge_svd_loocv(xp_lab, y_act_z, alphas=np.array([1e-3, 1e-1, 1.0, 10.0]))
    res_ab = y_ab_z - predict_ridge(pri_ab, xp_lab)
    res_act = y_act_z - predict_ridge(pri_act, xp_lab)
    sc_emb = fit_standardise_round1(emb[lab_ix])
    xe_lab, xe_rem = sc_emb.transform(emb[lab_ix]), sc_emb.transform(emb[rem_ix])
    pr_ab = predict_ridge(pri_ab, xp_rem) + predict_ridge(fit_ridge_svd_loocv(xe_lab, res_ab), xe_rem)
    pr_act = predict_ridge(pri_act, xp_rem) + predict_ridge(fit_ridge_svd_loocv(xe_lab, res_act), xe_rem)
    acq_hsu_resid = 0.5 * (pct_rank_desc(pr_ab) + pct_rank_desc(pr_act))

    # 5. Matérn-5/2 2-target GP on Round-1-only SVD PCA(emb) + [saprot, thermo]
    mu_e = xe_lab.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xe_lab - mu_e, full_matrices=False)
    k_eff = min(pca_k, vt.shape[0])
    proj = vt[:k_eff].T
    xg_lab = np.column_stack([(xe_lab - mu_e) @ proj, xp_lab])
    xg_rem = np.column_stack([(xe_rem - mu_e) @ proj, xp_rem])
    gp_ab = fit_matern52_gp(xg_lab, y_ab_z)
    gp_act = fit_matern52_gp(xg_lab, y_act_z)
    mu_ab, sd_ab = predict_gp(gp_ab, xg_rem)
    mu_act, sd_act = predict_gp(gp_act, xg_rem)

    acq_ehvi = exact_2d_ehvi(mu_ab, sd_ab, mu_act, sd_act, y_ab_z, y_act_z)
    tau_ab = float(np.quantile(y_ab_z, PCT))
    tau_act = float(np.quantile(y_act_z, PCT))
    acq_joint_p = norm.sf((tau_ab - mu_ab) / sd_ab) * norm.sf((tau_act - mu_act) / sd_act)
    acq_ucb = 0.5 * ((mu_ab + ucb_beta * sd_ab) + (mu_act + ucb_beta * sd_act))

    acqs = {
        "zero_shot_saprot": zs_saprot,
        "zero_shot_esm2": zs_esm2,
        "c2_next24": c2_rem,
        "five_feat_linear": acq_5f,
        "hsu_ridge_joint": acq_hsu_joint,
        "hsu_ridge_resid": acq_hsu_resid,
        "gp_ehvi": acq_ehvi,
        "gp_joint_p": acq_joint_p,
        "gp_ucb": acq_ucb,
    }
    out: Dict[str, Dict[str, float]] = {}
    for m, a in acqs.items():
        picks = pick_topk(rem_ix, a, saprot[rem_ix], variants, TOP_K)
        hits = int(dual80[picks].sum())
        out[m] = {"dp_p24": hits / TOP_K, "zhr24": 1.0 if hits == 0 else 0.0}
    return out


def run_self_test() -> int:
    print("Running Track 03B anti-leakage + determinism + math verification suite...")
    rng = np.random.default_rng(42)
    N, D = 300, 64
    variants = [f"A{i+1}V" for i in range(N)]
    pos = np.arange(1, N + 1)
    emb = rng.normal(size=(N, D))
    saprot = rng.normal(size=N)
    esm2 = rng.normal(size=N)
    mpnn = rng.normal(size=N)
    thermo = rng.normal(size=N)
    nbr10 = rng.uniform(0, 20, size=N)
    plddt = rng.uniform(50, 98, size=N)
    ab = 0.6 * thermo + 0.4 * emb[:, 0] + rng.normal(scale=0.3, size=N)
    act = 0.6 * saprot + 0.4 * emb[:, 1] + rng.normal(scale=0.3, size=N)
    dual80 = (ab >= np.quantile(ab, 0.8)) & (act >= np.quantile(act, 0.8))

    # 1. Determinism check
    r1 = evaluate_gene_condition(variants, pos, ab, act, dual80, saprot, esm2, mpnn, thermo, nbr10, plddt, emb, "greedy_topB", 24)
    r2 = evaluate_gene_condition(variants, pos, ab, act, dual80, saprot, esm2, mpnn, thermo, nbr10, plddt, emb, "greedy_topB", 24)
    assert r1 == r2, "Non-deterministic output!"

    # 2. Zero-leakage check: corrupting unlabeled targets MUST NOT change predictions or picks
    lab_ix = select_round1("greedy_topB", saprot, pos, variants, 24)
    ab_corrupt = ab.copy()
    act_corrupt = act.copy()
    unlab = np.ones(N, dtype=bool)
    unlab[lab_ix] = False
    ab_corrupt[unlab] = 9999.0
    act_corrupt[unlab] = -9999.0
    r_leak = evaluate_gene_condition(variants, pos, ab_corrupt, act_corrupt, dual80, saprot, esm2, mpnn, thermo, nbr10, plddt, emb, "greedy_topB", 24)
    assert r1 == r_leak, "DATA LEAKAGE DETECTED: unlabeled targets affected Round-2 selection!"

    # 3. Analytic SVD LOOCV Ridge vs brute-force LOO
    X_t, y_t = rng.normal(size=(18, 10)), rng.normal(size=18)
    res_svd = fit_ridge_svd_loocv(X_t, y_t, alphas=np.array([1.0]))
    errs = []
    for i in range(18):
        m = np.arange(18) != i
        xm, ym = X_t[m], y_t[m]
        xc, yc = xm - xm.mean(0), ym - ym.mean()
        w = np.linalg.solve(xc.T @ xc + np.eye(10), xc.T @ yc)
        b = ym.mean() - xm.mean(0) @ w
        errs.append((y_t[i] - (b + X_t[i] @ w)) ** 2)
    assert abs(res_svd.loocv_mse - float(np.mean(errs))) < 1e-10, "SVD LOOCV mismatch!"

    print("PASS: determinism, zero-leakage (unlabeled target corruption), and analytic SVD LOOCV verified!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Track 03B: Leak-free Round-2 MLDE (Hsu Ridge + Matérn-5/2 GP).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--emb-dir", type=Path, default=HERE / "results" / "embeddings")
    ap.add_argument("--emb-prefix", default="esm2_650m_")
    ap.add_argument("--emb-key", default="mut_pos", choices=["mut_pos", "mut_delta", "mean_pool", "embeddings"])
    ap.add_argument("--budgets", type=int, nargs="+", default=list(B_LIST_DEFAULT))
    ap.add_argument("--out-json", type=Path, default=HERE / "results" / "round2_mlde_hsu_gp.json")
    ap.add_argument("--out-csv", type=Path, default=HERE / "results" / "round2_mlde_hsu_gp.csv")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    t0 = time.time()
    canon = _load_module("canonical31", CANONICAL_PATH)
    swap = _load_module("swap37", CLUSTER_SWAP_PATH) if CLUSTER_SWAP_PATH.exists() else None
    # Repo-native gene list (31_canonical.py exposes PROC/MAPK/FAM14, not ALL_GENES).
    genes = sorted({p.stem.split("_", 1)[1] for p in canon.PROC.glob("T*_*.csv")})

    per_gene: Dict[str, Any] = {}
    for g in genes:
        # 31_canonical.load_gene returns (tier, obs, models); adapt locally.
        tier, obs, models = canon.load_gene(g)
        if not obs:
            continue
        v_emb, emb_mat = load_embeddings(args.emb_dir, g, args.emb_prefix, args.emb_key)
        emb_map = {v: i for i, v in enumerate(v_emb)}
        saprot_d = load_score_csv(SCORES_DIR / f"saprot_650m_{g}.csv")
        mpnn_d = models.get("mpnn", {})
        esm2_d = models.get("esm2_650m", {})
        thermo_d = models.get("thermompnn", {})

        paired_p = canon.PROC / f"{tier}_{g}.csv"
        pos_map: Dict[str, int] = {}
        with open(paired_p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    pos_map[r["variant"]] = int(r["pos"])
                except (KeyError, TypeError, ValueError):
                    pos_map[r["variant"]] = parse_variant_pos(r["variant"])

        keep_v = [v for v in sorted(obs) if v in emb_map and v in saprot_d
                  and v in mpnn_d and v in esm2_d and v in thermo_d]
        ab = np.array([obs[v][0] for v in keep_v], dtype=float)
        act = np.array([obs[v][1] for v in keep_v], dtype=float)
        esm2 = np.array([esm2_d[v] for v in keep_v], dtype=float)
        thermo = np.array([thermo_d[v] for v in keep_v], dtype=float)
        saprot = np.array([saprot_d[v] for v in keep_v], dtype=float)
        mpnn = np.array([mpnn_d[v] for v in keep_v], dtype=float)
        emb = emb_mat[[emb_map[v] for v in keep_v]]
        pos = np.array([pos_map.get(v, parse_variant_pos(v)) for v in keep_v], dtype=int)
        dual80 = (ab >= np.quantile(ab, PCT)) & (act >= np.quantile(act, PCT))

        nbr10 = np.full(len(keep_v), np.nan)
        plddt = np.full(len(keep_v), np.nan)
        if swap and hasattr(swap, "parse_struct"):
            try:
                st = swap.parse_struct(g)
                if isinstance(st, dict):
                    nb = st.get("nbr10", {}) or {}
                    pl = st.get("plddt", {}) or {}
                    nbr10 = np.array([float(nb.get(int(p), np.nan)) for p in pos])
                    plddt = np.array([float(pl.get(int(p), np.nan)) for p in pos])
            except Exception:
                pass

        per_gene[g] = {}
        for st_name in STARTS:
            for B in args.budgets:
                per_gene[g][f"{st_name}_B{B}"] = evaluate_gene_condition(
                    keep_v, pos, ab, act, dual80, saprot, esm2, mpnn, thermo, nbr10, plddt, emb, st_name, B
                )
        print(f"[MLDE] {g}: n={len(keep_v)} done", flush=True)

    # Cluster-weighted summary across 14c / 8c / 24p
    summary_rows = []
    summary_json: Dict[str, Any] = {"meta": {"emb_key": args.emb_key, "budgets": args.budgets, "seconds": round(time.time() - t0, 1)}, "conditions": {}}
    for st_name in STARTS:
        for B in args.budgets:
            ckey = f"{st_name}_B{B}"
            summary_json["conditions"][ckey] = {}
            for layout in LAYOUTS:
                clusters = canon.cluster_sets(genes, layout)
                summary_json["conditions"][ckey][f"cluster{layout}"] = {}
                for m in METHODS:
                    vals = {g: per_gene[g][ckey][m]["dp_p24"] for g in genes}
                    base = {g: per_gene[g][ckey]["zero_shot_saprot"]["dp_p24"] for g in genes}
                    delta = {g: vals[g] - base[g] for g in genes}
                    c_means = [float(np.mean([vals[g] for g in cl])) for cl in clusters.values()]
                    mean_dp = float(np.mean(c_means))
                    ctr = canon.contrast(delta, clusters) if m != "zero_shot_saprot" else {"estimate": 0.0, "p_wild": 1.0}
                    rec = {"dp_p24": round(mean_dp, 5), "delta_vs_saprot": round(float(ctr.get("estimate", 0.0)), 5), "p_wild": ctr.get("p_wild")}
                    summary_json["conditions"][ckey][f"cluster{layout}"][m] = rec
                    summary_rows.append({"start": st_name, "B": B, "layout": layout, "method": m, **rec})

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["start", "B", "layout", "method", "dp_p24", "delta_vs_saprot", "p_wild"])
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[DONE] Track 03B written -> {args.out_json} & {args.out_csv} ({time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
