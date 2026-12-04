#!/usr/bin/env python3
"""17_fig_rho_vs_gain.py — 检验 H-a：级联增益是否随模型间共线性升高而下降。

横轴：逐酶的 ρ12（两个模型在同一批突变上的 Spearman）
纵轴：Δ = DP-P(C2) − DP-P(S_act)（B 固定）
每点一个酶，按 Tier 着色，标注 Spearman ρ 与 p。

为什么这张图重要：
  §7b 的 0.85 阈值是在看到 ρ=0.717 之后定的、且一个酶都没排除，**不能当证据**。
  真正可失败的判据是 H-a（增益与 ρ12 负相关），而本次 ρ12 有 0.58–0.79 的变化空间。
  如果这张图是平的，就如实写"共线性不解释增益差异"。

用法：
  python3 code/17_fig_rho_vs_gain.py --budget 24 --cascade C2 --baseline S_act \
      --out figures/figS_rho_vs_gain
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"

OI_BLUE, OI_ORANGE = "#0072B2", "#E69F00"
JOURNAL = {
    "elsevier": {"double_mm": 180.1, "single_mm": 90.0},
    "acs_jcim": {"double_mm": 177.8, "single_mm": 82.5},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--cascade", default="C2")
    ap.add_argument("--baseline", default="S_act")
    ap.add_argument("--pair", default=None, help="模型对，形如 'mpnn|thermompnn'；默认取该图第一对")
    ap.add_argument("--journal", default="elsevier", choices=list(JOURNAL))
    ap.add_argument("--columns", type=int, default=1, choices=(1, 2))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ρ12 逐酶
    rho = {}
    pairs = defaultdict(dict)
    for r in csv.DictReader(open(RES / "model_correlation.csv")):
        pairs[r["pair"]][r["gene"]] = float(r["rho"])
    # 默认用主融合的固定跨轴配对（活性轴 × 稳定性轴）；
    # 同轴配对（mpnn|thermompnn）留给"同轴冗余负对照"那张图用 --pair 指定。
    if args.pair:
        pair = args.pair
    elif "esm2_650m|thermompnn" in pairs:
        pair = "esm2_650m|thermompnn"
    elif "mpnn|thermompnn" in pairs:
        pair = "mpnn|thermompnn"
    else:
        pair = sorted(pairs)[0]
    rho = pairs.get(pair, {})

    # 级联增益逐酶
    delta, tier = {}, {}
    rows = list(csv.DictReader(open(RES / "cascade_results.csv")))
    a = {r["gene"]: float(r["dp_p"]) for r in rows
         if int(r["budget"]) == args.budget and r["strategy"] == args.cascade}
    b = {r["gene"]: float(r["dp_p"]) for r in rows
         if int(r["budget"]) == args.budget and r["strategy"] == args.baseline}
    for g in set(a) & set(b):
        delta[g] = a[g] - b[g]
    for r in rows:
        tier.setdefault(r["gene"], r["tier"])

    genes = sorted(set(rho) & set(delta))
    if len(genes) < 5:
        raise SystemExit(f"可用酶太少（{len(genes)}），先跑级联")
    xs = [rho[g] for g in genes]
    ys = [delta[g] for g in genes]
    rr, pp = spearmanr(xs, ys)

    prof = JOURNAL[args.journal]
    width = (prof["double_mm"] if args.columns == 2 else prof["single_mm"]) / 25.4
    fig, ax = plt.subplots(figsize=(width, width * 0.78))
    for t, c in (("T1", OI_BLUE), ("T2", OI_ORANGE)):
        sel = [(x, y) for x, y, g in zip(xs, ys, genes) if tier[g] == t]
        if sel:
            ax.scatter([p[0] for p in sel], [p[1] for p in sel], s=22, color=c,
                       label=f"Tier {t[-1]}", edgecolor="white", linewidth=0.4, zorder=3)
    ax.axhline(0, color="black", lw=0.7, zorder=1)
    short = pair.replace("esm2_650m", "ESM-2").replace("thermompnn", "ThermoMPNN").replace("mpnn", "ProteinMPNN").replace("|", " × ")
    ax.set_xlabel(f"$\\rho_{{12}}$ = Spearman({short.replace(' × ', ', ')})", fontsize=8)
    ax.set_ylabel("ΔDP-P (C2 RRF − ESM-2)", fontsize=8)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=True, facecolor="white", edgecolor="#CCCCCC",
              framealpha=0.9, loc="upper left")
    fig.tight_layout()
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp.with_suffix(".pdf"))
    fig.savefig(outp.with_suffix(".png"), dpi=300)
    print(f"→ {outp}.pdf / .png  | ρ={rr:+.3f} p={pp:.3f} n={len(genes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
