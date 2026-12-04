#!/usr/bin/env python3
"""35_fig_risk_return.py — Figure 5: risk–return plane (replaces the old budget figure)."""
from __future__ import annotations

import os

import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
FIG = HERE / "figures"
SKILL = Path(os.environ.get("FIG_SKILL_SCRIPTS", "."))
sys.path.insert(0, str(SKILL))
try:
    from setup_style import setup_style  # noqa: E402
except ImportError:
    def setup_style(**_kw):
        pass

setup_style(journal="science", lang="en")
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = True

OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", vermillion="#D55E00",
          purple="#CC79A7", sky="#56B4E9", grey="#7F7F7F")


def main() -> int:
    c = json.load(open(RES / "canonical_results.json"))
    s24 = c["strategy_summary_14"]
    curves = c["budget_curves"]["cluster14"]
    names = {"S_act": "ESM-2", "S_stb": "ThermoMPNN", "C1": "C1 z-score",
             "C2": "C2 RRF", "C3": "C3 Pareto", "C4": "C4 stability-first", "C5": "C5 ESM-2-first"}
    colors = {"S_act": OI["blue"], "S_stb": OI["orange"], "C1": OI["purple"],
              "C2": OI["vermillion"], "C3": "#7B3294", "C4": OI["green"], "C5": OI["grey"]}
    markers = {"S_act": "o", "S_stb": "^", "C1": "s", "C2": "X", "C3": "D", "C4": "*", "C5": "v"}
    offs = {"S_act": (6, 5), "S_stb": (6, -10), "C1": (-6, -9), "C2": (6, 5),
            "C3": (6, -10), "C4": (7, 6), "C5": (-7, -11)}

    # ThermoMPNN budget curve (not stored in canonical budget_curves)
    import csv as _csv
    _rows = [r for r in _csv.DictReader(open(RES / "cascade_results.csv")) if r["strategy"] == "S_stb"]
    _fam = {"RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
            "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
            "RTK": {"EGFR", "ERBB2", "MET", "RET"}, "AG": {"GRB2", "SOS1", "SOS2"},
            "PTPN11": {"PTPN11"}}
    thermo = {}
    for b in ("12", "24", "48", "96"):
        d = {r["gene"]: r for r in _rows if r["budget"] == b}
        cl = {f: [d[g] for g in mem if g in d] for f, mem in _fam.items()}
        for g in d:
            if g not in _fam.get("__", set()) and not any(g in m for m in _fam.values()):
                cl[g] = [d[g]]
        thermo[b] = dict(
            dp_p=statistics.mean(statistics.mean(float(x["dp_p"]) for x in v) for v in cl.values() if v),
            zhr=statistics.mean(statistics.mean(float(x["zhr"]) for x in v) for v in cl.values() if v))
    import statistics as _st
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

    # ---------------- Panel A ----------------
    ax = axes[0]
    ex, ey = s24["S_act"]["zhr"], s24["S_act"]["dp_p"]
    ax.add_patch(Rectangle((ex, 0.022), 0.46 - ex, ey - 0.022,
                           facecolor=OI["vermillion"], alpha=0.08, edgecolor="none", zorder=0))
    rx, ry = 0.4080, 0.0415
    ax.plot([rx], [ry], marker="P", ms=8, color="black", alpha=0.65, zorder=2)
    for k in ("S_act", "S_stb", "C1", "C2", "C3", "C4", "C5"):
        x, y = s24[k]["zhr"], s24[k]["dp_p"]
        exploratory = k == "C4"
        ax.scatter(x, y, s=70, marker=markers[k], color="white" if exploratory else colors[k],
                   edgecolor=colors[k], linewidth=1.1, zorder=3)
        if k in ("S_act", "S_stb", "C2", "C4"):
            dx, dy = offs[k]
            ax.annotate(names[k], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, color=colors[k],
                        ha="right" if dx < 0 else "left")
        if exploratory:
            ax.annotate("exploratory", (x, y), xytext=(7, -5), textcoords="offset points",
                        fontsize=6.0, color=colors[k], ha="left")
    # labels parked in white space, tied to their markers with thin grey leaders
    leader = dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=1, shrinkB=2)
    for k, txy, tc in (("C1", (0.075, 0.151), colors["C1"]),
                       ("C3", (0.075, 0.108), colors["C3"]),
                       ("C5", (0.355, 0.082), "0.35")):
        ax.annotate(names[k], (s24[k]["zhr"], s24[k]["dp_p"]), xytext=txy,
                    textcoords="data", fontsize=6.2, color=tc, ha="left", va="center",
                    arrowprops=leader, zorder=4)
    ax.annotate("random plate", (rx, ry), xytext=(0.365, 0.049), textcoords="data",
                fontsize=6.2, color="black", ha="left", va="center",
                arrowprops=leader, zorder=4)
    pts = sorted([(s24[k]["zhr"], s24[k]["dp_p"]) for k in s24])
    front, best = [], -1.0
    for x, y in pts:
        if y > best:
            front.append((x, y)); best = y
    ax.plot([p[0] for p in front], [p[1] for p in front], ls="--", lw=0.9,
            color="black", alpha=0.55, zorder=2, label="non-dominated frontier")
    ax.set_xlabel("zero-hit risk, ZHR@B")
    ax.set_ylabel("dual-positive precision, DP-P@B")
    ax.set_xlim(0.05, 0.46)
    ax.set_ylim(0.022, 0.165)
    ax.set_title("A  Risk–return trade-off at $B=24$", loc="left")
    ax.legend(loc="lower left", fontsize=6, frameon=False)

    # ---------------- Panel B ----------------
    ax = axes[1]
    budgets = ["12", "24", "48", "96"]
    for k, lab in (("S_act", "ESM-2"), ("C2", "C2 RRF"), ("C4", "C4 stability-first")):
        xs = [curves[b][k]["zhr"] for b in budgets]
        ys = [curves[b][k]["dp_p"] for b in budgets]
        ls = "--" if k == "C4" else "-"
        ax.plot(xs, ys, ls=ls, color=colors[k], lw=1.0, zorder=2)
        for i, (x, y) in enumerate(zip(xs, ys)):
            if k == "C4":  # exploratory: hollow star, as in panel A
                ax.scatter(x, y, s=[18, 30, 44, 60][i], marker=markers[k],
                           facecolor="white", edgecolor=colors[k], linewidth=0.9, zorder=3)
            else:
                ax.scatter(x, y, s=[18, 30, 44, 60][i], marker=markers[k], color=colors[k],
                           edgecolor="white", linewidth=0.5, zorder=3)
        for i in range(3):
            ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=colors[k],
                                        shrinkA=4, shrinkB=4))
        if k == "S_act":
            ax.annotate(lab, (xs[0], ys[0]), xytext=(0.47, 0.132), textcoords="data",
                        fontsize=6.5, color=colors[k], ha="left", va="center")
        elif k == "C2":
            ax.annotate(lab, (xs[0], ys[0]), xytext=(0.45, 0.102), textcoords="data",
                        fontsize=6.5, color=colors[k], ha="left", va="center")
        else:
            ax.annotate(lab, (xs[0], ys[0]), xytext=(6, 4), textcoords="offset points",
                        fontsize=6.5, color=colors[k], ha="left", va="center")
    tx = [thermo[b]["zhr"] for b in budgets]
    ty = [thermo[b]["dp_p"] for b in budgets]
    ax.plot(tx, ty, ls=":", lw=1.0, color=OI["orange"], marker="^", ms=3, label="ThermoMPNN")
    ax.annotate("ThermoMPNN", (tx[1], ty[1]), xytext=(6, -9), textcoords="offset points",
                fontsize=6.0, color=OI["orange"])
    # Budget anchors at the two ends of the ThermoMPNN trajectory
    ax.annotate("B=12", (tx[0], ty[0]), xytext=(-3, 5), textcoords="offset points",
                fontsize=6.0, color=OI["orange"], ha="right", va="bottom")
    ax.annotate("B=96", (tx[-1], ty[-1]), xytext=(2, -5), textcoords="offset points",
                fontsize=6.0, color=OI["orange"], ha="left", va="top")
    ax.set_xlabel("zero-hit risk, ZHR@B")
    ax.set_xlim(0.05, 0.62)
    ax.set_ylim(0.022, 0.165)
    ax.set_title("B  Budget trajectories ($B=12$–96)", loc="left")
    ax.annotate("larger budget", xy=(0.32, 0.05), xycoords="axes fraction",
                xytext=(0.60, 0.05), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black"), fontsize=6.5)

    fig.tight_layout()
    # Reserve a little bottom room so the x-axis labels sit fully inside the canvas
    fig.subplots_adjust(bottom=0.125)
    fig.savefig(FIG / "fig_risk_return.pdf")
    fig.savefig(FIG / "fig_risk_return_preview.png", dpi=220)
    print("→ figures/fig_risk_return.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
