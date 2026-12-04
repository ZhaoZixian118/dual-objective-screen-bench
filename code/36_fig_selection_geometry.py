#!/usr/bin/env python3
"""36_fig_selection_geometry.py — Figure 1 panels B/C：真实双酶选点几何。

G6PD（正耦合 Tier 1）与 BRAF（负耦合 Tier 2）；每个点是一个配对单突变，
坐标为本酶内的百分位。叠加 P80×P80 双阳框、经验 Pareto 前沿、三个策略的 Top-24。
"""
from __future__ import annotations

import os

import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
FIG = HERE / "figures"
PROC = HERE / "data" / "processed" / "paired"
SKILL = Path(os.environ.get("FIG_SKILL_SCRIPTS", "."))
sys.path.insert(0, str(SKILL))
try:
    from setup_style import setup_style  # noqa: E402
except ImportError:
    def setup_style(**_kw):
        pass

spec = importlib.util.spec_from_file_location("cascades", HERE / "code" / "07_cascades.py")
cascades = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cascades)

setup_style(journal="science", lang="en")
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00", grey="#B0B0B0")


def load(gene, tier):
    obs = {r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
           for r in csv.DictReader(open(PROC / f"{tier}_{gene}.csv"))}
    esm = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(RES / "scores" / f"esm2_650m_{gene}.csv"))}
    thm = {r["variant"]: float(r["score"]) for r in csv.DictReader(open(RES / "scores" / f"thermompnn_{gene}.csv"))}
    keys = [k for k in obs if k in esm and k in thm]
    ab = np.array([obs[k][0] for k in keys])
    ac = np.array([obs[k][1] for k in keys])
    a80, c80 = np.quantile(ab, .8), np.quantile(ac, .8)
    dual = {k for k in keys if obs[k][0] >= a80 and obs[k][1] >= c80}
    pa = {k: i / (len(keys) - 1) for i, k in enumerate(sorted(keys, key=lambda x: obs[x][0]))}
    pc = {k: i / (len(keys) - 1) for i, k in enumerate(sorted(keys, key=lambda x: obs[x][1]))}
    # empirical P80 position in percentile coordinates
    pa80 = sum(1 for k in keys if obs[k][0] < a80) / len(keys)
    pc80 = sum(1 for k in keys if obs[k][1] < c80) / len(keys)
    A = {k: esm[k] for k in keys}
    S = {k: thm[k] for k in keys}
    sels = {st: set(cascades.select(st, A, S, 24)) for st in ("S_act", "S_stb", "C2")}
    return dict(keys=keys, pa=pa, pc=pc, dual=dual, pa80=pa80, pc80=pc80, sels=sels, obs=obs)


def pareto(keys, obs):
    order = sorted(keys, key=lambda k: -obs[k][0])
    best, front = -1.0, []
    for k in order:
        if obs[k][1] > best:
            front.append(k); best = obs[k][1]
    return front


STYLE = {"S_act": dict(marker="o", color=OI["blue"]),
         "S_stb": dict(marker="^", facecolor="none", edgecolor=OI["orange"], linewidth=0.8),
         "C2": dict(marker="X", color=OI["vermillion"])}


HIT_SPEC = (("S_act", dict(marker="o", s=60, facecolor=OI["blue"], zorder=4)),
            ("S_stb", dict(marker="^", s=52, facecolor=OI["orange"], zorder=5)),
            ("C2", dict(marker="X", s=26, facecolor=OI["vermillion"], zorder=6)))


def draw_layers(a, d, ms, hit_scale, hit_lw, gray_s, gray_alpha):
    """Grey cloud + P80 box + Pareto front + top-24 markers + dual-positive hits."""
    keys = d["keys"]
    a.scatter([d["pa"][k] for k in keys], [d["pc"][k] for k in keys],
              s=gray_s, color=OI["grey"], alpha=gray_alpha, linewidth=0, zorder=1)
    a.add_patch(plt.Rectangle((d["pa80"], d["pc80"]),
                              1.02 - d["pa80"], 1.02 - d["pc80"],
                              facecolor=OI["green"], alpha=0.10, edgecolor=OI["green"],
                              ls="--", lw=0.8, zorder=0))
    fr = sorted(pareto(keys, d["obs"]), key=lambda k: d["pa"][k])
    a.step([d["pa"][k] for k in fr], [d["pc"][k] for k in fr], where="post",
           color="black", lw=0.7, alpha=0.6, zorder=2)
    for st, kw in STYLE.items():
        sel = d["sels"][st]
        a.scatter([d["pa"][k] for k in sel], [d["pc"][k] for k in sel],
                  s=ms, zorder=4, **kw)
    # dual-positive hits keep each strategy's own shape, drawn small-to-large so
    # that shared hits show every layer (blue circle behind, triangle, cross on top)
    for st, kw in HIT_SPEC:
        hits = sorted(d["sels"][st] & d["dual"])
        if not hits:
            continue
        kw = dict(kw, s=kw["s"] * hit_scale, edgecolor="black", linewidth=hit_lw)
        a.scatter([d["pa"][k] for k in hits], [d["pc"][k] for k in hits], **kw)


def panel(ax, d, title, show_y):
    draw_layers(ax, d, ms=11, hit_scale=1.0, hit_lw=0.45, gray_s=2.0, gray_alpha=0.30)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("abundance percentile", fontsize=7)
    if show_y:
        ax.set_ylabel("activity percentile", fontsize=7)
    ax.set_title(title, loc="left", fontsize=7.5)
    ax.tick_params(labelsize=6)


def zoom_inset(ax, d, bounds):
    """Magnify the crowded P80 x P80 corner in the empty upper-left area."""
    iax = ax.inset_axes(bounds)
    draw_layers(iax, d, ms=7.5, hit_scale=0.55, hit_lw=0.40, gray_s=1.6, gray_alpha=0.35)
    iax.set_xlim(0.77, 1.07)
    iax.set_ylim(0.77, 1.07)
    iax.set_xticks([0.8, 0.9, 1.0])
    iax.set_yticks([0.8, 0.9, 1.0])
    iax.set_yticklabels([])  # avoid interleaving with the main-panel y labels
    iax.tick_params(labelsize=5.5, length=1.5, width=0.4, pad=1)
    iax.set_facecolor("white")
    for s in iax.spines.values():
        s.set_linewidth(0.5)
        s.set_color("0.35")
    iax.text(0.03, 0.97, "zoom (0.8–1.0)", transform=iax.transAxes, fontsize=4.6,
             va="top", ha="left", zorder=10,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    return iax
def main() -> int:
    g6 = load("G6PD", "T1")
    braf = load("BRAF", "T2")
    fig, axes = plt.subplots(1, 2, figsize=(4.7, 2.45), sharey=True)
    panel(axes[0], g6, "B  G6PD (positive coupling)", True)
    zoom_inset(axes[0], g6, [0.05, 0.50, 0.33, 0.33])
    panel(axes[1], braf, "C  BRAF (negative coupling)", False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=OI["blue"], ms=4, label="ESM-2 top-24"),
        plt.Line2D([], [], marker="^", ls="", markerfacecolor="none", markeredgecolor=OI["orange"],
                   ms=4, label="ThermoMPNN top-24"),
        plt.Line2D([], [], marker="X", ls="", color=OI["vermillion"], ms=4, label="C2 RRF top-24"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=OI["blue"], markeredgecolor="black",
                   ms=4, label="black edge: dual-positive hit"),
        plt.Rectangle((0, 0), 1, 1, facecolor=OI["green"], alpha=0.15, edgecolor=OI["green"],
                      ls="--", lw=0.7, label="dual-positive region (P80 × P80)"),
        plt.Line2D([], [], color="black", lw=0.7, alpha=0.6, label="Pareto front"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.0, frameon=False,
               bbox_to_anchor=(0.5, -0.05), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG / "fig_selection_geometry.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_selection_geometry_preview.png", dpi=220, bbox_inches="tight")
    print("→ figures/fig_selection_geometry.pdf")
    print("G6PD", {st: sum(1 for k in g6['sels'][st] if k in g6['dual']) for st in ('S_act','S_stb','C2')})
    print("BRAF", {st: sum(1 for k in braf['sels'][st] if k in braf['dual']) for st in ('S_act','S_stb','C2')})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
