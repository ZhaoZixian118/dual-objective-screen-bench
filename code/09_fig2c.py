#!/usr/bin/env python3
"""09_fig2c.py — Fig 2C：逐酶配对差值图（级联 − 单模型）。

读 `results/per_enzyme_delta.csv`（由 08_stats.py 产出），按 Tier 与同源簇分组着色，
画出每个酶在指定预算下的 ΔHitRate，并标出跨酶胜率。

约束（STANDARD §4.2）：
- 宽 180.1 mm；PDF + 300 dpi PNG；DejaVu Sans；Okabe–Ito 配色；正文 ≥7 pt
- **图上不出现任何模型尺寸标记**（如 35M/650M），数据源变化只体现在输入路径上
- 不硬编码任何数值：所有点都从输入 CSV 读

用法：
  python3 code/09_fig2c.py --input results/per_enzyme_delta.csv --budget 24 \
      --out figures/fig2c_paired_delta
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent

# Okabe–Ito 色盲友好配色
OI = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    " vermillion": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "grey": "#999999",
}

MAPK = {"ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
        "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1", "SOS2"}

# 期刊版面配置：换刊只改这里，不重画。
# 依据 manuscript/TYPESETTING_PLAYBOOK.md：
#   Elsevier（CBC/JMGM/FCT）：双栏 180.1 mm / 单栏 90 mm
#   ACS（JCIM, achemso）：双栏 17.78 cm / 单栏 8.25 cm —— 与 Elsevier 不同
JOURNAL = {
    "elsevier": {"double_mm": 180.1, "single_mm": 90.0, "dpi": 300, "base_pt": 7.0},
    "acs_jcim": {"double_mm": 177.8, "single_mm": 82.5, "dpi": 300, "base_pt": 7.0},
    "nature":   {"double_mm": 180.0, "single_mm": 89.0, "dpi": 300, "base_pt": 7.0},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, default=24)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--journal", default="elsevier", choices=list(JOURNAL),
                    help="版面配置；JCIM 投稿必须用 acs_jcim（宽度与 Elsevier 不同）")
    ap.add_argument("--columns", type=int, default=1, choices=(1, 2),
                    help="1=单栏图（用 single_mm），2=整栏跨栏图（用 double_mm）")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.input)) if int(r["budget"]) == args.budget]
    if not rows:
        raise SystemExit("没有该预算的行")

    def ksort(r):
        return (0 if r["tier"] == "T1" else 1, r["gene"])

    rows.sort(key=ksort)
    genes = [r["gene"] for r in rows]
    d = [float(r["delta"]) for r in rows]
    tier = [r["tier"] for r in rows]
    colors = [OI["blue"] if t == "T1" else OI["orange"] for t in tier]

    mm = 1 / 25.4
    prof = JOURNAL[args.journal]
    width_mm = prof["double_mm"] if args.columns == 2 else prof["single_mm"]
    # 高度随酶数增长，否则 24 个刻度会挤成一团（第一版就是 70 mm 硬编码，标签全部重叠）
    height_mm = max(70.0, 14.0 + 4.6 * len(genes))
    fig, ax = plt.subplots(figsize=(width_mm * mm, height_mm * mm))
    y = range(len(genes))
    ax.barh(list(y), d, color=colors, height=0.72, edgecolor="none")
    ax.axvline(0, color="black", lw=0.8)
    # 差值为 0 的酶画成线上的小刻度，否则会被误读成"缺数据"
    for i, di in enumerate(d):
        if abs(di) < 1e-12:
            ax.plot([0], [i], marker="|", ms=6, color="black", mew=1.2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(genes, fontsize=prof["base_pt"])
    ax.invert_yaxis()
    ax.set_xlabel(f"ΔHitRate = cascade − single model  (B = {args.budget})",
                  fontsize=prof["base_pt"] + 1)
    ax.tick_params(axis="x", labelsize=prof["base_pt"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    n_t1 = sum(1 for t in tier if t == "T1")
    win_t1 = sum(1 for i, t in enumerate(tier) if t == "T1" and d[i] > 0)
    win_t2 = sum(1 for i, t in enumerate(tier) if t == "T2" and d[i] > 0)
    # 图内不放标题（标题属于 LaTeX 图注）；胜率作为角标，窄栏下也不会被截断
    ax.text(0.02, 0.02,
            f"Tier 1 {win_t1}/{n_t1}  ·  MAPK {win_t2}/{len(tier) - n_t1}",
            transform=ax.transAxes, fontsize=prof["base_pt"], va="bottom", ha="left")

    from matplotlib.patches import Patch
    # 图例放到坐标轴上方，避免窄栏下压在柱子上
    # 图例用短标签：单栏 82.5 mm 放不下长句，Tier 的具体含义交给图注
    ax.legend(handles=[Patch(color=OI["blue"], label="Tier 1"),
                       Patch(color=OI["orange"], label="Tier 2")],
              fontsize=prof["base_pt"], frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              handlelength=1.2, columnspacing=1.0)

    if args.title:
        fig.suptitle(args.title, fontsize=8)
    fig.tight_layout()
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp.with_suffix(".pdf"))
    fig.savefig(outp.with_suffix(".png"), dpi=prof["dpi"])
    print(f"→ {outp}.pdf / {outp}.png（Tier 1 胜率 {win_t1}/{n_t1}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
