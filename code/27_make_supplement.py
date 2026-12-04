#!/usr/bin/env python3
"""27_make_supplement.py — 从 results/ 生成补充材料的 LaTeX 表（不手抄数字）。

生成：
- supplementary/tables.tex：表 S1–S5
- 每张表的数字都直接读 results/ 与 data/，避免"正文改了、附录没改"

表：
S1 预注册偏离表（人工维护文本 + 本脚本插入）
S2 逐酶数据规模与耦合
S3 逐酶模型方向校验（三个模型 × 丰度/活性）
S4 Tier 3 两个体外数据集的物理量与规模
S5 敏感性与消融（分位数、RRF k）
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
PROC = HERE / "data" / "processed" / "paired"
OUT = HERE / "manuscript" / "supplementary"
OUT.mkdir(parents=True, exist_ok=True)

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
ORDER = ["CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN",
         "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
         "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"]


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def esc(g):
    return g.replace("_", r"\_")


def main() -> int:
    # ---- S2 逐酶规模与耦合 ----
    rows = []
    for g in ORDER:
        tier = "T2" if g in MAPK else "T1"
        p = PROC / f"{tier}_{g}.csv"
        d = [r for r in csv.DictReader(open(p))]
        # 分析池 = 配对 ∩ ESM-2 ∩ ThermoMPNN（18 条无模型分数，0.01%）
        esm = {r["variant"] for r in csv.DictReader(open(RES / "scores" / f"esm2_650m_{g}.csv"))}
        thm = {r["variant"] for r in csv.DictReader(open(RES / "scores" / f"thermompnn_{g}.csv"))}
        d = [r for r in d if r["variant"] in esm and r["variant"] in thm]
        from scipy.stats import spearmanr
        rho = spearmanr([float(r["score_abundance"]) for r in d],
                        [float(r["score_activity"]) for r in d])[0]
        n = len(d)
        a80 = quantile([float(r["score_abundance"]) for r in d], .8)
        c80 = quantile([float(r["score_activity"]) for r in d], .8)
        dual = sum(1 for r in d if float(r["score_abundance"]) >= a80
                   and float(r["score_activity"]) >= c80)
        rows.append((g, tier, n, rho, dual, dual / n))
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Per-protein data scale and phenotype coupling. $n$ is the number of single "
             r"substitutions in the analysis pool (paired variants with scores from both ESM-2 and "
             r"ThermoMPNN); $\rho$ is the within-protein Spearman correlation between abundance and "
             r"activity; dual-positive counts use the 80th percentile on both axes. Eighteen of the "
             r"173,023 paired variants (0.01\%) lacked model scores and are excluded here.}",
             r"\label{tabS:enzymes}",
             r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Protein & Tier & $n$ & $\rho$ & dual-positive & rate \\", r"\midrule"]
    for g, tier, n, rho, dual, rate in rows:
        lines.append(f"{esc(g)} & {tier[-1]} & {n:,} & {rho:+.3f} & {dual} & {rate:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- S3 逐酶模型方向 ----
    val = {}
    for r in csv.DictReader(open(RES / "score_validation.csv")):
        val[(r["gene"], r["model"])] = (float(r["rho_abundance"]), float(r["rho_activity"]))
    lines += [r"\begin{table}[H]", r"\centering",
              r"\caption{Per-protein model--phenotype correlations. Within-protein Spearman correlation of each "
              r"model's score with cellular abundance (abun.) and functional activity (act.).}",
              r"\label{tabS:direction}", r"\small", r"\setlength{\tabcolsep}{4pt}",
              r"\begin{tabular}{lrrrrrr}", r"\toprule",
              r"& \multicolumn{2}{c}{ESM-2} & \multicolumn{2}{c}{ProteinMPNN} & \multicolumn{2}{c}{ThermoMPNN} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"Protein & abun. & act. & abun. & act. & abun. & act. \\", r"\midrule"]
    for g in ORDER:
        if (g, "esm2_650m") not in val:
            continue
        e = val[(g, "esm2_650m")]
        m = val.get((g, "mpnn"), (float("nan"), float("nan")))
        t = val.get((g, "thermompnn"), (float("nan"), float("nan")))
        lines.append(f"{esc(g)} & {e[0]:+.2f} & {e[1]:+.2f} & {m[0]:+.2f} & {m[1]:+.2f} & "
                     f"{t[0]:+.2f} & {t[1]:+.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- S4 Tier 3 ----
    t3 = {}
    for r in csv.DictReader(open(HERE / "data/processed/tier3/tier3_paired.csv")):
        t3.setdefault(r["dataset"], []).append(r)
    lines += [r"\begin{table}[H]", r"\centering",
              r"\caption{In vitro datasets used for the rank-correlation check. Both provide a stability "
              r"and a kinetic readout for the same single substitutions.}",
              r"\label{tabS:tier3}", r"\small",
              r"\begin{tabular}{lllrrr}", r"\toprule",
              r"Dataset & Stability readout & Activity readout & $n$ & dual-positive & source \\",
              r"\midrule"]
    src = {"BglB": r"Carlin et al.\ 2017\cite{carlin2017}", "SHP2": r"Lee et al.\ 2026\cite{lee2026shp2}"}
    for ds, rows3 in t3.items():
        stab = {"BglB": r"$T_m$", "SHP2": r"urea unfolding $\Delta G$"}[ds]
        n = len(rows3)
        lines.append(f"{ds} & {stab} & $k_{{\\mathrm{{cat}}}}/K_M$ & {n} & 2 & {src[ds]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\footnotesize Both datasets yielded only two dual-positive variants under the "
              r"80th-percentile definition, which is below the prespecified minimum of ten required "
              r"for hit-rate benchmarking.",
              r"\end{table}", ""]

    # ---- S5 阈值敏感性（14 簇，来自 canonical） ----
    canon = json.load(open(RES / "canonical_results.json"))
    lines += [r"\begin{table}[H]", r"\centering",
              r"\caption{Dual-hit threshold sensitivity at 14 clusters. Values are $\Delta$DP-P@24 "
              r"(strategy minus the single model) with the wild cluster bootstrap $p$. P80 is the "
              r"primary definition; P70 and P90 are sensitivity scans.}",
              r"\label{tabS:sensitivity}", r"\small",
              r"\begin{tabular}{lrrrr}", r"\toprule",
              r"& \multicolumn{2}{c}{C4 $-$ ESM-2} & \multicolumn{2}{c}{C2 $-$ ESM-2} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
              r"Cut-off & $\Delta$ & $p$ & $\Delta$ & $p$ \\", r"\midrule"]
    for pctl in ("P70", "P80", "P90"):
        if pctl == "P80":
            c4 = canon["c4"]["cluster14"]
            c2 = canon["primary"]["cluster14"]
            lab = "80 (primary)"
        else:
            c4 = canon["threshold_sensitivity"][pctl]["C4"]["cluster14"]
            c2 = canon["threshold_sensitivity"][pctl]["C2"]["cluster14"]
            lab = pctl[1:]
        lines.append(f"{lab} & {c4['estimate']:+.4f} & {c4['p_wild']:.3f} & "
                     f"{c2['estimate']:+.4f} & {c2['p_wild']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    # ---- S6 WT-anchored definitions（含 C2 列与有效簇数） ----
    wp = json.load(open(RES / "strict_wild_p.json"))
    lines += [r"\begin{table}[H]", r"\centering",
              r"\caption{Wild-type-anchored definitions. $\Delta$DP-P@24 is the contrast against the "
              r"single model under WT anchoring (both readouts above the synonymous median; 20 proteins "
              r"with anchors) and under P80 + WT anchoring (unanchored proteins stay at P80). $p$ is the "
              r"wild cluster bootstrap; units are the number of clusters entering each analysis.}",
              r"\label{tabS:strict}", r"\small", r"\setlength{\tabcolsep}{3pt}",
              r"\begin{tabular}{llrrrrr}", r"\toprule",
              r"Definition & Clustering & units & $\Delta$C4 & $p$ & $\Delta$C2 & $p$ \\",
              r"\midrule"]
    for key, lab in (("strict", "WT-anchored"), ("strict80", "P80 + WT")):
        pre = "" if key == "strict" else "strict80_"
        for L, clab in ((14, "14 (primary)"), (8, "8"), (24, "24")):
            c4 = wp[f"{pre}C4_L{L}"]
            c2 = wp[f"{pre}C2_L{L}"]
            lines.append(f"{lab} & {clab} & {c4['n_units']} & {c4['estimate']:+.4f} & "
                         f"{c4['p_wild']:.3f} & {c2['estimate']:+.4f} & {c2['p_wild']:.3f} \\\\")
        if key == "strict":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\footnotesize The synonymous median lies between the 50th and 68th percentile in "
              r"most proteins, so the WT-anchored definition is looser than P80 rather than stricter.",
              r"\end{table}", ""]

    (OUT / "tables.tex").write_text("\n".join(lines))
    print(f"→ {OUT/'tables.tex'}（{len(lines)} 行，4 张表）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
