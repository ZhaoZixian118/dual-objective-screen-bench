#!/usr/bin/env python3
"""32_fig_clusterings.py — 图 S2：三种聚类口径下的主对比（敏感性带）。

点估计几乎不动、区间随有效单元数变宽，是"同源依赖"而非"三个可选答案"的一眼证据。
数字全部来自 results/canonical_results.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
FIG = HERE / "figures"
OI = dict(blue="#0072B2", orange="#E69F00", grey="#999999", vermillion="#D55E00")


def main() -> int:
    c = json.load(open(RES / "canonical_results.json"))["primary"]
    rows = [("14 clusters\n(primary; preregistered sensitivity)", "cluster14", OI["blue"]),
            ("8 clusters\n(conservative platform)", "cluster8", OI["orange"]),
            ("24 proteins\n(naive, independence assumed)", "cluster24", OI["grey"])]
    fig, ax = plt.subplots(figsize=(170 / 25.4, 62 / 25.4))
    for i, (lab, key, col) in enumerate(rows):
        r = c[key]
        # cluster14/8: bootstrap-t interval; 24 proteins: t interval (caption convention)
        lo, hi = (r["ci_boot_t"] if key != "cluster24" else r["ci_t"])
        ax.plot([lo, hi], [i, i], color=col, lw=2.0, solid_capstyle="round")
        ax.plot(r["estimate"], i, "o", color=col, ms=6, zorder=3)
        # all displayed p values are the wild cluster bootstrap-t
        ax.text(hi + 0.002, i, f"p = {r['p_wild']:.3f}", va="center", fontsize=7)
    ax.axvline(0, color="black", lw=0.7)
    ax.axvline(0.05, color=OI["vermillion"], lw=0.8, ls="--")
    ax.text(0.052, 2.55, "preregistered +5 pp", color=OI["vermillion"], fontsize=7,
            ha="left", va="bottom", zorder=5)
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlabel("ΔDP-P@24 (fusion − single model)", fontsize=8)
    ax.set_xlim(-0.06, 0.088)
    ax.set_ylim(-0.6, 2.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "figS2_clusterings.pdf")
    fig.savefig(FIG / "figS2_clusterings.png", dpi=300)
    print("→ figures/figS2_clusterings.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
