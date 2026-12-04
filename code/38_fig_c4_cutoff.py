#!/usr/bin/env python3
"""38_fig_c4_cutoff.py — SI Figure S4: C4 cutoff sensitivity (moved from main Fig 5C)."""
from __future__ import annotations

import os
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
HERE=Path(__file__).resolve().parent.parent; RES=HERE/"results"; FIG=HERE/"figures"
SKILL=Path(os.environ.get("FIG_SKILL_SCRIPTS", ".")); sys.path.insert(0,str(SKILL))
from setup_style import setup_style
setup_style(journal="science", lang="en")
plt.rcParams["pdf.fonttype"]=42; plt.rcParams["ps.fonttype"]=42
plt.rcParams["axes.unicode_minus"]=True
OI=dict(green="#009E73", vermillion="#D55E00")
c=json.load(open(RES/"canonical_results.json"))
thr=[70,80,90]; d=[]; lo=[]; hi=[]
for p in ("P70","P80","P90"):
    r=(c["c4"]["cluster14"] if p=="P80" else c["threshold_sensitivity"][p]["C4"]["cluster14"])
    d.append(r["estimate"]); lo.append(r["ci_boot_t"][0]); hi.append(r["ci_boot_t"][1])
fig,ax=plt.subplots(figsize=(3.3,2.5))
ax.axhline(0,color="black",lw=0.7)
ax.axhspan(0,0.06,color=OI["green"],alpha=0.05); ax.axhspan(-0.04,0,color=OI["vermillion"],alpha=0.05)
for x,y,l,h in zip(thr,d,lo,hi):
    col=OI["vermillion"] if x==90 else OI["green"]
    ax.errorbar([x],[y],yerr=[[y-l],[h-y]],fmt="o",color=col,ecolor=col,elinewidth=0.9,capsize=2.5,ms=4)
ax.annotate("sign flips\n(n.s.)",(90,d[2]),xytext=(-5,-13),textcoords="offset points",fontsize=6,color=OI["vermillion"],ha="right")
ax.set_xticks(thr); ax.set_xticklabels(["P70","P80","P90"]); ax.set_xlim(64,96); ax.set_ylim(-0.03,0.055)
ax.set_xlabel("dual-hit percentile"); ax.set_ylabel("$\\Delta$DP-P (C4 $-$ ESM-2)")
ax.set_title("Exploratory C4 cutoff sensitivity",loc="left",fontsize=8)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG/"figS4_c4_cutoff.pdf"); fig.savefig(FIG/"figS4_c4_cutoff.png",dpi=300)
print("→ figures/figS4_c4_cutoff.pdf")
