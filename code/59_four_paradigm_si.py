#!/usr/bin/env python3
"""Render the four-paradigm SI table from results/four_paradigm_stats.json."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
D = json.load(open(HERE / "results" / "four_paradigm_stats.json"))
OUT = HERE / "manuscript" / "supplementary" / "four_paradigm_table.tex"

LAB = {"esm2": "ESM-2", "mpnn": "ProteinMPNN", "thermo": "ThermoMPNN",
       "saprot": "SaProt-650M", "if1": "ESM-IF1"}
ORDER = ("esm2", "mpnn", "if1", "saprot", "thermo")


def f3(x):
    return "---" if x is None else f"{x:.3f}"


def sgn(x: float, nd: int = 2) -> str:
    return f"$+{x:.{nd}f}$" if x >= 0 else f"$-{-x:.{nd}f}$"


rows = []
for m in ORDER:
    v = D["single"][m]
    rows.append(f"{LAB[m]} & {f3(v['dp_p14'])} & {f3(v['dp_p8'])} & {f3(v['dp_p24'])}"
                " & --- & --- & --- & --- \\\\")

for name, c in D["configs"].items():
    d = c["delta_vs_mstar"]
    lo, hi = [100.0 * x for x in d["ci_t"]]
    rows.append(
        f"{name} & {f3(c['dp_p14'])} & {f3(c['dp_p8'])} & {f3(c['dp_p24'])} & "
        f"{sgn(100 * d['estimate'])} & {sgn(lo)} to {sgn(hi)} & "
        f"{d['p_wild']:.3f} & {c['p_holm']:.3f} \\\\")

head = (r"Model / rule & DP-P@24 (14c) & 8c & 24p & $\Delta$ vs $M^*$ & "
        r"95\% CI (pp) & $p$ & $p_{\mathrm{Holm}}$ \\")

tex = r"""\begin{table}[H]
\centering
\caption{Four-paradigm extension at $B=24$. Single models and the six locked RRF
configurations (E1--E6; $k=60$). DP-P values are 14-cluster, 8-cluster and
24-protein weighted means. $\Delta$ is the 14-cluster paired difference from the
strongest single model $M^*$, in percentage points, with its parametric 95\% $t$
interval ($\mathrm{df}=13$); $p$ is the two-sided wild cluster bootstrap $p$ for
$\Delta=0$; $p_{\mathrm{Holm}}$ is the one-sided non-superiority $p$ for
$H_0:\Delta\ge+0.05$, Holm-adjusted across E1--E6.}
\label{tabS:fourparadigm}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lrrrcccc@{}}
\toprule
""" + head + r"""
\midrule
""" + "\n".join(rows[:5]) + r"""
\midrule
""" + "\n".join(rows[5:]) + r"""
\bottomrule
\end{tabular}
\par\footnotesize $M^*$ is the strongest single model by 14-cluster DP-P@24.
E1 ESM-2$+$SaProt; E2 ESM-2$+$ESM-IF1; E3 SaProt$+$ThermoMPNN; E4
SaProt$+$ESM-IF1; E5 four-paradigm RRF; E6 all-model RRF.
\end{table}
"""
OUT.write_text(tex)
print("wrote", OUT)
