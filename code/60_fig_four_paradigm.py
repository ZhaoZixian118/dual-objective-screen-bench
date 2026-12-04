#!/usr/bin/env python3
"""Four-paradigm extension figure (three panels, 183 mm wide).

A  median within-protein Spearman matrix across the five score sets
B  single-model DP-P@24 under the primary 14-cluster weighting
C  E1-E6 fusion minus the strongest single model M* (paired, cluster-weighted)
"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
plt.rcParams["figure.constrained_layout.use"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.unicode_minus"] = True

OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73",
          vermillion="#D55E00", purple="#CC79A7", grey="#7F7F7F")
MODELS = ["esm2", "saprot", "if1", "thermo", "mpnn"]
LABEL = {"esm2": "ESM-2", "saprot": "SaProt", "if1": "ESM-IF1",
         "thermo": "ThermoMPNN", "mpnn": "ProteinMPNN"}


def main():
    d = json.load(open(RES / "four_paradigm_stats.json"))
    mstar = d["mstar"]
    n = len(MODELS)

    mat = np.full((n, n), np.nan)
    for i, a in enumerate(MODELS):
        mat[i, i] = 1.0
        for j, b in enumerate(MODELS):
            if i == j:
                continue
            key = f"{a}-{b}" if f"{a}-{b}" in d["correlations"] else f"{b}-{a}"
            mat[i, j] = d["correlations"][key]["median"]

    fig, (axA, axB, axC) = plt.subplots(
        1, 3, figsize=(6.5, 2.35), gridspec_kw=dict(width_ratios=[1.16, 0.90, 1.06]))

    # ---- A: correlation matrix -------------------------------------------------
    im = axA.imshow(mat, cmap="Blues", vmin=0.3, vmax=1.0)
    axA.set_xticks(range(n)); axA.set_yticks(range(n))
    axA.set_xticklabels([LABEL[m] for m in MODELS], rotation=30, ha="right", fontsize=6.2)
    axA.set_yticklabels([LABEL[m] for m in MODELS], fontsize=6.2)
    axA.tick_params(length=0)
    for i in range(n):
        for j in range(n):
            axA.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                     fontsize=6.0, color="white" if mat[i, j] > 0.62 else "black")
    for s in axA.spines.values():
        s.set_visible(False)
    axA.set_title(r"A  Model–model $\rho$ (median)", fontsize=6.7, loc="left", pad=4)

    # ---- B: single models ------------------------------------------------------
    order = sorted(MODELS, key=lambda m: d["single"][m]["dp_p14"])
    vals = [d["single"][m]["dp_p14"] for m in order]
    y = np.arange(len(order))
    axB.hlines(y, 0, vals, color=OI["grey"], lw=0.7)
    cols = [OI["vermillion"] if m == mstar else OI["blue"] for m in order]
    axB.scatter(vals, y, s=22, color=cols, zorder=3, linewidths=0)
    for yy, v in zip(y, vals):
        axB.text(v + 0.006, yy, f"{v:.3f}", va="center", fontsize=6.0)
    axB.set_yticks(y)
    axB.set_yticklabels([LABEL[m] for m in order], fontsize=6.2)
    axB.set_xlim(0, max(vals) * 1.34)
    axB.set_ylim(-0.7, len(order) - 0.3)
    axB.set_xlabel("DP-P@24 (14 clusters)", fontsize=6.2, labelpad=2)
    axB.tick_params(labelsize=6.0, length=2, pad=1.5)
    axB.set_title("B  Single models", fontsize=6.9, loc="left", pad=4)
    for s in ("top", "right"):
        axB.spines[s].set_visible(False)

    # ---- C: E1-E6 forest -------------------------------------------------------
    names = list(d["configs"])
    y = np.arange(len(names))[::-1]
    for yy, name in zip(y, names):
        c = d["configs"][name]["delta_vs_mstar"]
        est = 100 * c["estimate"]
        lo, hi = [100 * x for x in c["ci_t"]]
        axC.plot([lo, hi], [yy, yy], color=OI["blue"], lw=0.9,
                 solid_capstyle="butt", zorder=2)
        axC.scatter([est], [yy], s=16, color=OI["blue"], zorder=3, linewidths=0)
    axC.axvline(0, color="black", lw=0.6, zorder=1)
    axC.axvline(5, color=OI["vermillion"], ls=(0, (3, 2)), lw=0.8, zorder=1)
    axC.set_yticks(y); axC.set_yticklabels(names, fontsize=6.2)
    axC.set_xlim(-12.8, 9.4)
    axC.set_ylim(-0.7, len(names) - 0.3)
    axC.text(5.35, len(names) - 0.55, "+5 pp", color=OI["vermillion"],
             fontsize=6.0, va="top", ha="left")
    axC.set_xlabel(r"$\Delta$DP-P@24 vs $M^{*}$ (pp)", fontsize=6.2, labelpad=2)
    axC.tick_params(labelsize=6.0, length=2, pad=1.5)
    axC.set_title("C  E1–E6 fusion", fontsize=6.9, loc="left", pad=4)
    for s in ("top", "right"):
        axC.spines[s].set_visible(False)

    fig.subplots_adjust(left=0.145, right=0.982, top=0.885, bottom=0.205, wspace=0.60)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_four_paradigm.pdf")
    fig.savefig(FIG / "fig_four_paradigm.png", dpi=300)
    print("wrote", FIG / "fig_four_paradigm.pdf")


if __name__ == "__main__":
    main()
