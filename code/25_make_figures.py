#!/usr/bin/env python3
"""25_make_figures.py — 生成正文四张主图（ACS 版面，Okabe–Ito 配色）。

Fig 1 数据全景与表型解耦：每酶配对规模 + 丰度-活性耦合按层
Fig 2 预算-风险：DP-P@B 与 ZHR@B
Fig 3 融合上限：oracle / LOCO / 单模型 + 逐酶 Δ 森林图
Fig 4 机制：活性轴诊断（ρ_act vs 双阳分位）+ 结构归因

用法：python3 code/25_make_figures.py [--journal acs_jcim]
输出：figures/fig1..fig4.{pdf,png}
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# PDF 里必须嵌入 TrueType（Type 42），否则 pdffonts 会报 Type 3，投稿被退
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
FIG = HERE / "figures"
PROC = HERE / "data" / "processed" / "paired"
FIG.mkdir(exist_ok=True)

OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00",
          purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", grey="#999999")
MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2", "MAP2K1",
        "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}
JOURNAL = {"acs_jcim": dict(single=82.5, double=177.8, pt=7.0),
           "elsevier": dict(single=90.0, double=180.1, pt=7.0)}


def style(ax, pt):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=pt)


def quantile(v, q):
    s = sorted(v)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", default="acs_jcim", choices=list(JOURNAL))
    args = ap.parse_args()
    prof = JOURNAL[args.journal]
    pt = prof["pt"]
    mm = 1 / 25.4
    W2 = prof["double"] * mm
    W1 = prof["single"] * mm

    # ---------- 数据 ----------
    coupling, size = {}, {}
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        g = os.path.basename(f)[3:-4]
        d = list(csv.DictReader(open(f)))
        coupling[g] = spearmanr([float(r["score_abundance"]) for r in d],
                                [float(r["score_activity"]) for r in d])[0]
        size[g] = len(d)
    canon = json.load(open(RES / "canonical_results.json"))
    curve = {b: {k: dict(v) for k, v in d.items()} for b, d in canon["budget_curves"]["cluster14"].items()}
    # add ThermoMPNN curves from cascade_results (not stored in canonical budget_curves)
    _rows = [r for r in csv.DictReader(open(RES / "cascade_results.csv")) if r["strategy"] == "S_stb"]
    _fam = {"RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
            "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
            "RTK": {"EGFR", "ERBB2", "MET", "RET"}, "AG": {"GRB2", "SOS1", "SOS2"},
            "PTPN11": {"PTPN11"}}
    for b in ("12", "24", "48", "96"):
        _d = {r["gene"]: r for r in _rows if r["budget"] == b}
        _cl = {}
        for f, mem in _fam.items():
            _cl[f] = [_d[g] for g in mem if g in _d]
        for g in _d:
            if g not in MAPK:
                _cl[g] = [_d[g]]
        curve[b]["S_stb"] = dict(
            dp_p=statistics.mean(statistics.mean(float(x["dp_p"]) for x in v) for v in _cl.values()),
            zhr=statistics.mean(statistics.mean(float(x["zhr"]) for x in v) for v in _cl.values()))
    head = json.load(open(RES / "fusion_headroom.json"))
    mech = canon["mechanical"]
    struct = list(csv.DictReader(open(RES / "structural_attribution.csv")))

    # ---------- Fig 1 ----------
    fig, axes = plt.subplots(1, 2, figsize=(W2, 118 * mm), sharey=True)
    # y=0 is at the bottom in barh, so list Tier 2 first: Tier 1 then ends up on top.
    t2 = sorted([g for g in coupling if g in MAPK], key=lambda g: coupling[g])
    t1 = sorted([g for g in coupling if g not in MAPK], key=lambda g: coupling[g])
    order = t2 + t1
    ycols = [OI["blue"] if g not in MAPK else OI["orange"] for g in order]
    ax = axes[0]
    ax.barh(range(len(order)), [size[g] for g in order], color=ycols, height=0.75)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=pt - 1)
    ax.set_xlabel("paired single substitutions", fontsize=pt)
    ax.set_title("A  Benchmark size (paired variants)", fontsize=pt, loc="left")
    ax.set_xlim(0, 14000)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    style(ax, pt - 1)

    ax = axes[1]
    ax.barh(range(len(order)), [coupling[g] for g in order], color=ycols, height=0.75)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("Spearman(abundance, activity)", fontsize=pt)
    ax.set_title("B  Abundance–activity correlation by tier", fontsize=pt, loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=OI["blue"], label="Tier 1"),
                       Patch(facecolor=OI["orange"], label="Tier 2")],
              fontsize=pt - 1, frameon=False, loc="lower right")
    style(ax, pt - 1)
    for a in axes:
        a.axhline(len(t2) - 0.5, ls=":", lw=0.7, color="grey")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_benchmark.pdf")
    fig.savefig(FIG / "fig1_benchmark.png", dpi=300)
    plt.close(fig)

    # ---------- Fig 2 ----------
    fig, axes = plt.subplots(1, 2, figsize=(W2, 62 * mm))
    Bs = ["12", "24", "48", "96"]
    xb = [12, 24, 48, 96]
    for st, c, lab, mk in (("S_act", OI["blue"], "ESM-2", "o"), ("S_stb", OI["orange"], "ThermoMPNN", "^"),
                           ("C4", OI["green"], "C4 stability-first", "*"), ("C2", OI["vermillion"], "C2 RRF", "X")):
        # C4 is exploratory: hollow marker, matching Fig 5
        extra = (dict(markerfacecolor="white", markeredgecolor=c, markeredgewidth=0.8)
                 if st == "C4" else {})
        ax = axes[0]
        ax.semilogx(xb, [curve[b][st]["dp_p"] for b in Bs], marker=mk, color=c, ms=4, lw=1.1,
                    label=lab, **extra)
        ax = axes[1]
        ax.semilogx(xb, [curve[b][st]["zhr"] for b in Bs], marker=mk, color=c, ms=4, lw=1.1,
                    label=lab, **extra)
    axes[0].set_ylabel("dual-positive precision", fontsize=pt)
    axes[1].set_ylabel("zero-hit risk", fontsize=pt)
    for i, t in enumerate(("A  Dual-positive precision", "B  Zero-hit risk")):
        axes[i].set_xlabel("budget B (log2 scale)", fontsize=pt)
        axes[i].set_xticks(xb)
        axes[i].set_xticklabels([str(b) for b in xb])
        axes[i].minorticks_off()
        axes[i].set_title(t, fontsize=pt, loc="left")
        style(axes[i], pt)
    # Shared legend above both panels: the old lower-left placement collided with the
    # ThermoMPNN curve at B=12 and the C4 line, so hoist it into reserved headroom.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    fig.legend(handles, labels, fontsize=pt - 1, frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.995),
               handlelength=1.6, columnspacing=1.6, handletextpad=0.5)
    fig.savefig(FIG / "fig2_budget_risk.pdf")
    fig.savefig(FIG / "fig2_budget_risk.png", dpi=300)
    plt.close(fig)

    # ---------- Fig 3 ----------
    fig, axes = plt.subplots(1, 2, figsize=(W2, 118 * mm))
    ax = axes[0]
    names = ["single\n(α=0)", "best α\n(global)", "in-sample\nmax\n(per protein)",
             "LOCO\n(transfer-\nable)", "50/50\ncross-fit\n(R=200)"]
    lin = canon["linear"]["cluster14"]
    xfit = json.load(open(RES / "oracle_crossfit.json"))
    cfit = xfit["crossfit_oracle_dp_p_14"]
    cfit0 = xfit["crossfit_fixed_alpha0_dp_p_14"]
    vals = [lin["alpha0"], lin["best_global"], lin["oracle"], lin["loco"], cfit]
    # cluster-level 95% CI for each bar
    rows24 = [r for r in csv.DictReader(open(RES / "cascade_results.csv")) if r["budget"] == "24"]
    fam = {"RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
           "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
           "RTK": {"EGFR", "ERBB2", "MET", "RET"}, "AG": {"GRB2", "SOS1", "SOS2"},
           "PTPN11": {"PTPN11"}}
    cl = {f: [r for r in rows24 if r["gene"] in m] for f, m in fam.items()}
    for g in rows24:
        if g["gene"] not in MAPK:
            cl[g["gene"]] = [g]
    def dp_of(strategy):
        d = {r["gene"]: float(r["dp_p"]) for r in rows24 if r["strategy"] == strategy}
        means = [statistics.mean(d[g["gene"]] for g in v) for v in cl.values()]
        return means
    # Fig 3A bars are the alpha-family values, not raw strategies; approximate CI from the
    # corresponding strategy (alpha=0 -> S_act; LOCO has no per-protein counterpart), so only
    # the alpha=0 bar gets an empirical cluster CI.
    bars = ax.bar(names, vals, color=[OI["blue"], OI["sky"], OI["grey"], OI["green"], OI["purple"]],
                  width=0.62)
    ax.axhline(0.05 + lin["alpha0"], ls="--", lw=0.8, color="black")
    ax.text(0.5, 0.05 + lin["alpha0"] + 0.002, "preregistered +5 pp", fontsize=pt - 1,
            va="bottom", ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for xi, vi in enumerate(vals):
        ax.text(xi, vi + 0.004, f"{vi:.3f}", ha="center", va="bottom", fontsize=pt - 1)
    # cross-fit bar: fixed alpha=0 baseline on the identical held-out halves
    ax.plot([3.79, 4.21], [cfit0, cfit0], color="#2B2B2B", lw=1.4, solid_capstyle="butt", zorder=5)
    ax.text(4.0, cfit0 - 0.007, "split α=0", fontsize=6.0, ha="center", va="top", zorder=6)
    ax.text(4.0, cfit + 0.015, "+0.3 pp vs\nsplit α=0", fontsize=6.0,
            ha="center", va="bottom", linespacing=1.05, zorder=6)
    ax.set_ylabel("DP-P@24", fontsize=pt)
    ax.set_ylim(0, 0.24)
    ax.set_title("A  Ceiling of the linear weight family", fontsize=pt, loc="left")
    style(ax, pt)

    ax = axes[1]
    pe = sorted(head["per_enzyme"], key=lambda x: -(x["dp_best_alpha"] - x["dp_alpha0"]))
    y = np.arange(len(pe))
    d = [p["dp_best_alpha"] - p["dp_alpha0"] for p in pe]
    ax.barh(y, d, color=[OI["orange"] if p["tier"] == "T2" else OI["blue"] for p in pe], height=0.75)
    ax.axvline(0, color="black", lw=0.7)
    ax.axvline(0.05, ls="--", lw=0.7, color=OI["vermillion"])
    ax.text(0.055, 0.97, "+5 pp", transform=ax.transAxes, color=OI["vermillion"],
            fontsize=pt - 1, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([p["gene"] for p in pe], fontsize=pt - 1)
    ax.set_xlabel("in-sample max gain over ESM-2", fontsize=pt)
    ax.set_title("B  In-sample max gain over ESM-2 (uncorrected)", fontsize=pt, loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=OI["blue"], label="Tier 1"),
                       Patch(facecolor=OI["orange"], label="Tier 2")],
              fontsize=pt - 1, frameon=False, loc="upper right")
    style(ax, pt - 1)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_fusion_ceiling.pdf")
    fig.savefig(FIG / "fig3_fusion_ceiling.png", dpi=300)
    plt.close(fig)

    # ---------- Fig 4 ----------
    swap = json.load(open(RES / "cluster_swap_tests.json"))
    # taller canvas: 10 pt bold A/B header strip on top, 10 pt C label strip at the
    # bottom (panel C itself is assembled in LaTeX from two PNG views)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 68 * mm))
    ax = axes[0]
    rec = mech["per_gene"]
    for t, c in (("T1", OI["blue"]), ("T2", OI["orange"])):
        sub = [r for r in rec if (("T2" if r["gene"] in MAPK else "T1") == t)]
        ax.scatter([r["rho_act"] for r in sub], [r["observed"] for r in sub], s=24, color=c,
                   edgecolor="white", linewidth=0.4, label=f"Tier {t[-1]}", zorder=3)
    order = sorted(rec, key=lambda r: r["rho_act"])
    ax.plot([r["rho_act"] for r in order], [r["mechanical"] for r in order], color=OI["grey"],
            lw=1.2, ls="--", label="correlation-only null", zorder=2)
    for r in rec:
        if r["gene"] in ("KSR1", "KSR2", "GRB2"):
            off = (4, -4) if r["gene"] in ("KSR1", "KSR2") else (5, 0)
            ax.annotate(r["gene"], (r["rho_act"], r["observed"]), xytext=off,
                        textcoords="offset points", fontsize=pt - 2, color="black",
                        ha="left", va="center")
    ax.axhline(0.5, ls=":", lw=0.7, color="grey")
    ax.set_ylim(bottom=0.15)
    ax.set_xlabel(r"model–activity correlation ($\rho_{\mathrm{act}}$)", fontsize=pt)
    ax.set_ylabel("median percentile of dual hits", fontsize=pt)
    ax.set_title(f"Activity diagnostic matches null ($r={mech['r_mech_vs_obs']:.2f}$)",
                 fontsize=pt, loc="left")
    ax.legend(fontsize=pt - 1, frameon=False)
    style(ax, pt)

    ax = axes[1]
    pp = swap["per_protein"]
    for g, r in pp.items():
        ax.plot([0, 1], [r["nbr10_median_esm_only"], r["nbr10_median_c2_only"]],
                color="#B0B0B0", lw=0.6, alpha=0.45, zorder=1)
    ax.scatter([0] * len(pp), [r["nbr10_median_esm_only"] for r in pp.values()],
               s=7, color=OI["blue"], zorder=3)
    ax.scatter([1] * len(pp), [r["nbr10_median_c2_only"] for r in pp.values()],
               s=7, color=OI["orange"], zorder=3)
    esm_med = statistics.median([r["nbr10_median_esm_only"] for r in pp.values()])
    c2_med = statistics.median([r["nbr10_median_c2_only"] for r in pp.values()])
    ax.plot([0, 1], [esm_med, c2_med], color="black", lw=1.0, zorder=4,
            solid_capstyle="round")
    ax.scatter([0, 1], [esm_med, c2_med], marker="D", s=30, color="black", zorder=5)
    ax.text(0.54, 0.5 * (esm_med + c2_med) + 1.3, f"{esm_med:.1f} → {c2_med:.1f}",
            fontsize=8.0, va="center", ha="left", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["displaced\n(ESM-2 only)", "promoted\n(C2 only)"], fontsize=pt - 1)
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(5, 30)
    ax.set_ylabel("Cα neighbors within 10 Å", fontsize=pt)
    ax.set_title("Fusion promotes buried variants", fontsize=pt, loc="left")
    cb = swap["cluster14"]
    # dual-positive rates weighted equally over the 14 clusters (macro-average),
    # so the difference matches the cluster-level -2.8 pp in the text
    clusters = defaultdict(list)
    for r in pp.values():
        clusters[r["cluster"]].append(r)
    dp_esm14 = statistics.mean(
        statistics.mean(x["dual_rate_esm_only"] for x in v) for v in clusters.values())
    dp_c2_14 = statistics.mean(
        statistics.mean(x["dual_rate_c2_only"] for x in v) for v in clusters.values())
    dpp = 100 * (dp_c2_14 - dp_esm14)
    dpp_txt = f"{dpp:+.1f}".replace("-", "−")
    ax.text(0.02, 0.98,
            f"$\\Delta$ = +{cb['delta_burial']['estimate']:.1f} "
            f"(95% CI 2.6–6.4), $p = 4.5 \\times 10^{{-4}}$\n"
            f"dual-positive {100 * dp_esm14:.2f}% vs {100 * dp_c2_14:.2f}%\n"
            f"$\\Delta$DP-P = {dpp_txt} pp ($p$ = 0.12, n.s.)",
            transform=ax.transAxes, va="top", fontsize=8.0)
    style(ax, pt)
    fig.tight_layout()
    # Open a strip above the titles for the 10 pt panel letters.
    fig.subplots_adjust(top=axes[0].get_position().y1 - 0.05)
    # Panel letters: DejaVu Sans Bold 10 pt at the outer top-left of each panel.
    for a, letter in zip(axes, "AB"):
        p = a.get_position()
        fig.text(p.x0, 0.982, letter, fontsize=10, fontweight="bold", family="DejaVu Sans",
                 va="top", ha="left", color="#111111")
    # Bold 10 pt sans "C" for the structure views placed below in LaTeX; it sits at
    # the bottom-left margin, exactly where the LaTeX \flushleft C currently is.
    fig.text(0.0, 0.02, "C", fontsize=10, fontweight="bold", family="DejaVu Sans",
             va="bottom", ha="left", color="#111111")
    fig.savefig(FIG / "fig4_mechanism.pdf")
    fig.savefig(FIG / "fig4_mechanism.png", dpi=300)
    plt.close(fig)

    print("→ figures/fig1..fig4 (.pdf + .png, 300 dpi)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
