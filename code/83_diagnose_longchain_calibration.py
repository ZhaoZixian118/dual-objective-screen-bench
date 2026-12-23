#!/usr/bin/env python3
"""
83_diagnose_longchain_calibration.py
Pure-CPU (<10 s) diagnostic for cross-domain score offset and tail calibration
in intact-domain ESM-IF1 scores across the 6 long chains (>1,022 aa).

Usage (from project root):
    python3 code/83_diagnose_longchain_calibration.py \
        --plan results/aggregate/longchain_domain_plan.json \
        --scores-dir results/scores \
        --paired-dir data/paired
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GENES = ["EGFR", "ERBB2", "MET", "RET", "SOS1", "SOS2"]


def eval_col(df: pd.DataFrame, col: str, cut: int, B: int = 24) -> dict:
    sub = df.dropna(subset=[col, "score_abundance", "score_activity"])
    rho_ab = float(spearmanr(sub[col], sub["score_abundance"]).statistic)
    rho_act = float(spearmanr(sub[col], sub["score_activity"]).statistic)
    top = sub.nlargest(B, col)
    return {
        "rho_ab": round(rho_ab, 4),
        "rho_act": round(rho_act, 4),
        "dp_p24": round(float(top["dp"].mean()), 4),
        "dp_hits": int(top["dp"].sum()),
        "top24_dom0": int((top["pos"] <= cut).sum()),
        "top24_dom1": int((top["pos"] > cut).sum()),
        "ab_p80_hits": int(top["ab_hi"].sum()),
        "act_p80_hits": int(top["act_hi"].sum()),
        "mean_ab_pct": round(float(top["ab_pct"].mean()), 3),
        "mean_act_pct": round(float(top["act_pct"].mean()), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="results/aggregate/longchain_domain_plan.json")
    ap.add_argument("--scores-dir", default="results/scores")
    ap.add_argument("--paired-dir", default="data/paired")
    ap.add_argument("--out", default="results/aggregate/longchain_calibration_diag.json")
    ap.add_argument("--budget", type=int, default=24)
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    scores_dir = Path(args.scores_dir)
    paired_dir = Path(args.paired_dir)
    out = {}

    for g in GENES:
        cut = int(plan[g]["domains"][0]["end"])
        sc = pd.read_csv(scores_dir / f"esmif1_domain_{g}.csv")
        pr = pd.read_csv(paired_dir / f"T2_{g}.csv")
        # Full-library P80 thresholds (same convention as code/80 and 81c):
        # compute before merging with ESM-IF1 domain scores and dropping synonymous rows.
        ab_q80 = float(np.quantile(pr["score_abundance"].to_numpy(dtype=float), 0.80))
        act_q80 = float(np.quantile(pr["score_activity"].to_numpy(dtype=float), 0.80))
        df = pr.merge(sc[["variant", "score"]], on="variant", how="inner")
        df = df[df["wt"] != df["mut"]].copy()

        df["dom"] = np.where(df["pos"] <= cut, "dom0", "dom1")
        df["ab_hi"] = df["score_abundance"] >= ab_q80
        df["act_hi"] = df["score_activity"] >= act_q80
        df["dp"] = df["ab_hi"] & df["act_hi"]
        df["ab_pct"] = df["score_abundance"].rank(pct=True)
        df["act_pct"] = df["score_activity"].rank(pct=True)

        # Calibration transforms
        df["raw"] = df["score"]
        df["z_dom"] = np.nan
        df["rz_dom"] = np.nan
        df["pct_dom"] = np.nan
        for _, idx in df.groupby("dom").groups.items():
            s = df.loc[idx, "score"]
            if len(s) > 1 and s.std(ddof=1) > 0:
                df.loc[idx, "z_dom"] = (s - s.mean()) / s.std(ddof=1)
            med = s.median()
            mad = (s - med).abs().median()
            df.loc[idx, "rz_dom"] = (s - med) / (1.4826 * mad) if mad > 0 else 0.0
            df.loc[idx, "pct_dom"] = s.rank(pct=True, method="average")

        dom_stats = {}
        for d in ["dom0", "dom1"]:
            sub = df[df["dom"] == d]
            if len(sub) == 0:
                dom_stats[d] = {"n": 0}
                continue
            top_d = sub.nlargest(args.budget, "score") if len(sub) >= args.budget else sub
            dom_stats[d] = {
                "n": int(len(sub)),
                "pos_min": int(sub["pos"].min()),
                "pos_max": int(sub["pos"].max()),
                "score_mean": round(float(sub["score"].mean()), 3),
                "score_sd": round(float(sub["score"].std(ddof=1)), 3),
                "score_median": round(float(sub["score"].median()), 3),
                "ab_mean": round(float(sub["score_abundance"].mean()), 4),
                "act_mean": round(float(sub["score_activity"].mean()), 4),
                "dp_n": int(sub["dp"].sum()),
                "dp_rate": round(float(sub["dp"].mean()), 4),
                "rho_ab_act": round(float(spearmanr(sub["score_abundance"], sub["score_activity"]).statistic), 3),
                "rho_ab": round(float(spearmanr(sub["score"], sub["score_abundance"]).statistic), 3),
                "rho_act": round(float(spearmanr(sub["score"], sub["score_activity"]).statistic), 3),
                "within_dom_dp_p24": round(float(top_d["dp"].mean()), 4),
            }

        methods = {m: eval_col(df, m, cut, args.budget) for m in ["raw", "z_dom", "rz_dom", "pct_dom"]}
        out[g] = {"n": int(len(df)), "cut": cut, "dp_total": int(df["dp"].sum()),
                  "expected_random_hits": round(args.budget * float(df["dp"].mean()), 2),
                  "domains": dom_stats, "methods": methods}

        print(f"\n=== {g} (n={len(df)}, cut={cut}, E[hits@{args.budget}]={out[g]['expected_random_hits']:.2f}) ===")
        for d, st in dom_stats.items():
            if st["n"] == 0:
                print(f"  {d}: n=0")
            else:
                print(f"  {d}: n={st['n']:4d} pos=[{st['pos_min']},{st['pos_max']}] "
                      f"mu={st['score_mean']:+.3f} sd={st['score_sd']:.3f} "
                      f"ab_mu={st['ab_mean']:+.3f} act_mu={st['act_mean']:+.3f} "
                      f"rho_ab={st['rho_ab']:+.3f} rho_act={st['rho_act']:+.3f} "
                      f"w/in_DP@24={st['within_dom_dp_p24']:.4f}")
        for m, r in methods.items():
            print(f"  [{m:7s}] rho_ab={r['rho_ab']:+.4f} rho_act={r['rho_act']:+.4f} "
                  f"DP-P@24={r['dp_p24']:.4f} ({r['dp_hits']}/24) "
                  f"top24=({r['top24_dom0']:2d},{r['top24_dom1']:2d}) "
                  f"P80=({r['ab_p80_hits']:2d},{r['act_p80_hits']:2d})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
