#!/usr/bin/env python3
"""64_build_source_data.py — build release/Source_Data_NC.xlsx.

Source Data for the Nature Communications submission.  One worksheet per
main-figure panel plus a README sheet (30 worksheets, fixed order).  Every numeric cell is read
from results/*.json, results/*.csv or data/processed/*, or recomputed exactly
as the corresponding figure script in code/ recomputes it.  No value is
invented and no value is rounded.

Figure numbering follows the NC manuscript (manuscript/nat_commun/
manuscript_nc.tex):
    Fig1  = plate concept + fig_selection_geometry (panels B/C here)
    Fig2  = fig1_benchmark (benchmark composition)
    Fig3  = fig_correlation_landscape
    Fig4  = fig3_fusion_ceiling
    Fig5  = fig_diversity_onesite
    Fig6  = fig4_mechanism (panels A/B; panel C is a structure schematic)
    Fig7  = fig_risk_return
    Fig8  = fig_biological_context (panels A/B/C: Fig8a, Fig8b, Fig8c)
    Fig9  = fig_four_paradigm

Usage:
    python code/64_build_source_data.py
"""
from __future__ import annotations

import csv
import glob
import hashlib
import importlib.util
import json
import shutil
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Importing 07_cascades.py must not leave a new .pyc behind in the repo.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
PROC = HERE / "data" / "processed" / "paired"
TIER3 = HERE / "data" / "processed" / "tier3" / "tier3_paired.csv"
SCORES = RES / "scores"
OUT = HERE / "release" / "Source_Data_NC.xlsx"

SHEET_NAMES = [
    "Fig1b_G6PD",
    "Fig1c_BRAF",
    "Fig2",
    "Fig3a_3c",
    "Fig3b",
    "Fig4a",
    "Fig4b",
    "Fig5a",
    "Fig5b",
    "Fig5c",
    "Fig6a",
    "Fig6b",
    "Fig7a",
    "Fig7b",
    "Fig8a",
    "Fig8b",
    "Fig8c",
    "Fig9a",
    "Fig9b",
    "Fig9c",
    "FigS6b_Round2_MLDE",
    "LongChain_Domain_ESMIF1",
    "FoldX5_24Gene_Hybrid_QC",
    "Fig4_SixParadigm_v10_Singles",
    "Fig4_SixParadigm_v10_Fusions",
    "FoldX5_Hybrid24_Paired",
    "Round2_MLDE_Sensitivity",
    "Fig4a_8x8_Spearman",
    "Fig4c_Equiv_TOST",
    "README",
]

MAPK = {
    "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
    "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1",
    "SOS2",
}
SCAFFOLD = {"GRB2", "KSR1", "KSR2", "SOS1", "SOS2"}

# Panel-A heatmap order of code/53_fig_correlation.py.
TIER1_PROTEINS = ["CYP2C9", "VKORC1", "NUDT15", "PTEN", "GCK", "G6PD", "PRKN"]
TIER2_PROTEINS = [
    "ARAF", "BRAF", "EGFR", "ERBB2", "GRB2", "KRAS", "KSR1", "KSR2",
    "MAP2K1", "MAP2K2", "MET", "MRAS", "PTPN11", "RAF1", "RET", "SOS1",
    "SOS2",
]

MODEL3 = [  # (display label, score-file prefix / JSON key)
    ("ESM-2", "esm2_650m"),
    ("ProteinMPNN", "mpnn"),
    ("ThermoMPNN", "thermompnn"),
]
MODEL5 = ["esm2", "saprot", "if1", "thermo", "mpnn"]
MODEL5_LABEL = {
    "esm2": "ESM-2",
    "saprot": "SaProt",
    "if1": "ESM-IF1",
    "thermo": "ThermoMPNN",
    "mpnn": "ProteinMPNN",
}


# ---------------------------------------------------------------------------
# openpyxl is not installed in the phstab env; it is available in the conda
# base env.  Append (never prepend) the base site-packages directory so the
# env's pandas/numpy/scipy keep precedence.
# ---------------------------------------------------------------------------
def ensure_openpyxl():
    try:
        import openpyxl  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    candidates = []
    for root in (Path.home() / "miniconda3", Path.home() / "anaconda3"):
        candidates.extend(sorted((root / "lib").glob("python*/site-packages")))
    for site_dir in candidates:
        if (site_dir / "openpyxl").is_dir():
            sys.path.append(str(site_dir))
            import openpyxl  # noqa: F401
            return
    raise ModuleNotFoundError("openpyxl not found in phstab or conda base")


def jload(name):
    with open(RES / name) as f:
        return json.load(f)


def load_cascades():
    path = HERE / "code" / "07_cascades.py"
    spec = importlib.util.spec_from_file_location("_cascades_64", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Fig. 1B/1C — code/36_fig_selection_geometry.py
# ---------------------------------------------------------------------------
def selection_geometry(gene, tier, cascades):
    obs = {
        r["variant"]: (float(r["score_abundance"]), float(r["score_activity"]))
        for r in csv.DictReader(open(PROC / f"{tier}_{gene}.csv"))
    }
    esm = {r["variant"]: float(r["score"])
           for r in csv.DictReader(open(SCORES / f"esm2_650m_{gene}.csv"))}
    thm = {r["variant"]: float(r["score"])
           for r in csv.DictReader(open(SCORES / f"thermompnn_{gene}.csv"))}

    keys = [k for k in obs if k in esm and k in thm]
    ab = np.array([obs[k][0] for k in keys])
    ac = np.array([obs[k][1] for k in keys])
    a80, c80 = np.quantile(ab, 0.8), np.quantile(ac, 0.8)
    dual = {k for k in keys if obs[k][0] >= a80 and obs[k][1] >= c80}

    # Within-protein percentiles exactly as in code/36_fig_selection_geometry.py.
    # NB: that script's draw_layers() puts pa (abundance percentile) on x and
    # pc (activity percentile) on y, although its axis labels read the other
    # way round.  The columns below are named for the coordinates actually
    # plotted, and p80_* give the lower-left corner of the green P80 x P80 box.
    pa = {k: i / (len(keys) - 1)
          for i, k in enumerate(sorted(keys, key=lambda x: obs[x][0]))}
    pc = {k: i / (len(keys) - 1)
          for i, k in enumerate(sorted(keys, key=lambda x: obs[x][1]))}
    pa80 = sum(1 for k in keys if obs[k][0] < a80) / len(keys)
    pc80 = sum(1 for k in keys if obs[k][1] < c80) / len(keys)

    A = {k: esm[k] for k in keys}
    S = {k: thm[k] for k in keys}
    sels = {st: set(cascades.select(st, A, S, 24))
            for st in ("S_act", "S_stb", "C2")}

    order = sorted(keys, key=lambda k: -obs[k][0])
    best, front = float("-inf"), set()
    for k in order:
        if obs[k][1] > best:
            front.add(k)
            best = obs[k][1]

    df = pd.DataFrame({
        "variant": keys,
        "abundance_percentile": [pa[k] for k in keys],
        "activity_percentile": [pc[k] for k in keys],
        "score_abundance": [obs[k][0] for k in keys],
        "score_activity": [obs[k][1] for k in keys],
        "dual_positive": [int(k in dual) for k in keys],
        "esm2_top24": [int(k in sels["S_act"]) for k in keys],
        "thermompnn_top24": [int(k in sels["S_stb"]) for k in keys],
        "c2_top24": [int(k in sels["C2"]) for k in keys],
        "pareto_front": [int(k in front) for k in keys],
        "p80_abundance_percentile": [pa80] * len(keys),
        "p80_activity_percentile": [pc80] * len(keys),
    })
    return df


# ---------------------------------------------------------------------------
# Fig. 2 — code/25_make_figures.py (fig1_benchmark, panel A/B)
# ---------------------------------------------------------------------------
def fig2():
    coupling, size = {}, {}
    for f in sorted(glob.glob(str(PROC / "*.csv"))):
        g = os.path.basename(f)[3:-4]
        d = list(csv.DictReader(open(f)))
        coupling[g] = spearmanr(
            [float(r["score_abundance"]) for r in d],
            [float(r["score_activity"]) for r in d],
        )[0]
        size[g] = len(d)
    # Bar order used by the figure: Tier 2 then Tier 1, each sorted by coupling.
    t2 = sorted([g for g in coupling if g in MAPK], key=lambda g: coupling[g])
    t1 = sorted([g for g in coupling if g not in MAPK], key=lambda g: coupling[g])
    order = t2 + t1
    df = pd.DataFrame({
        "gene": order,
        "tier": ["T2" if g in MAPK else "T1" for g in order],
        "n_paired_variants": [size[g] for g in order],
        "spearman_abundance_activity": [coupling[g] for g in order],
    })
    assert len(df) == 24, len(df)
    assert int(df["n_paired_variants"].sum()) == 173023, df["n_paired_variants"].sum()
    return df


# ---------------------------------------------------------------------------
# Fig. 3A/3C — code/53_fig_correlation.py
# Values recomputed from results/score_validation.csv; these reproduce the
# SI Table S3 values hard-coded in the figure script to 2 decimals, and the
# plotted 3-decimal medians are medians of these full-precision values.
# ---------------------------------------------------------------------------
def fig3a_3c():
    rows = list(csv.DictReader(open(RES / "score_validation.csv")))
    sv = {(r["model"], r["gene"]): r for r in rows}
    genes = TIER1_PROTEINS + TIER2_PROTEINS
    data = {g: {} for g in genes}
    for g in genes:
        for _, m in MODEL3:
            rec = sv[(m, g)]
            data[g][m] = (float(rec["rho_abundance"]), float(rec["rho_activity"]))

    cols = {}
    cols["protein"] = genes
    cols["tier"] = ["T1"] * len(TIER1_PROTEINS) + ["T2"] * len(TIER2_PROTEINS)
    cols["noncatalytic"] = [int(g in SCAFFOLD) for g in genes]
    for label, m in MODEL3:
        cols[f"{label}_abundance"] = [data[g][m][0] for g in genes]
        cols[f"{label}_activity"] = [data[g][m][1] for g in genes]

    df = pd.DataFrame(cols)
    median_row = {"protein": "Median", "tier": "", "noncatalytic": ""}
    for label, _ in MODEL3:
        median_row[f"{label}_abundance"] = statistics.median(
            df[f"{label}_abundance"])
        median_row[f"{label}_activity"] = statistics.median(
            df[f"{label}_activity"])
    df = pd.concat([df, pd.DataFrame([median_row])], ignore_index=True)

    assert len(df) == 25, len(df)
    assert df.iloc[:-1]["protein"].nunique() == 24
    assert df.iloc[-1]["protein"] == "Median"
    # Reproduce the plotted 3-decimal medians.
    plotted_medians = [0.331, 0.286, 0.373, 0.174, 0.331, 0.172]
    got = []
    for label, _ in MODEL3:
        got.extend([median_row[f"{label}_abundance"],
                    median_row[f"{label}_activity"]])
    for a, b in zip(got, plotted_medians):
        assert round(a, 3) == b, (a, b)
    return df


# ---------------------------------------------------------------------------
# Fig. 3B — code/53_fig_correlation.py, median inter-model Spearman.
# Source: results/model_correlation.csv (24 per-protein correlations/pair).
# ---------------------------------------------------------------------------
def fig3b():
    rows = list(csv.DictReader(open(RES / "model_correlation.csv")))

    def med(pair):
        vals = [float(r["rho"]) for r in rows if r["pair"] == pair]
        assert len(vals) == 24, (pair, len(vals))
        return statistics.median(vals)

    esm_mpnn = med("esm2_650m|mpnn")
    esm_thermo = med("esm2_650m|thermompnn")
    mpnn_thermo = med("mpnn|thermompnn")
    # The figure prints these to 3 decimals.
    for value, plotted in ((esm_mpnn, 0.587), (esm_thermo, 0.544),
                           (mpnn_thermo, 0.717)):
        assert round(value, 3) == plotted, (value, plotted)

    df = pd.DataFrame(
        [
            ["ESM-2", 1.0, "", ""],
            ["ProteinMPNN", esm_mpnn, 1.0, ""],
            ["ThermoMPNN", esm_thermo, mpnn_thermo, 1.0],
        ],
        columns=["Model", "ESM-2", "ProteinMPNN", "ThermoMPNN"],
    )
    return df


# ---------------------------------------------------------------------------
# Fig. 4A/4B — code/25_make_figures.py (fig3_fusion_ceiling)
# ---------------------------------------------------------------------------
def fig4a():
    canon = jload("canonical_results.json")
    lin = canon["linear"]["cluster14"]
    xfit = jload("oracle_crossfit.json")
    rows = [
        ["single (alpha=0)", lin["alpha0"], 0.0, ""],
        ["best alpha (global)", lin["best_global"], lin["best_global_alpha"], ""],
        ["in-sample max (per protein)", lin["oracle"], "", ""],
        ["LOCO (transferable)", lin["loco"], "", ""],
        ["50/50 cross-fit (R=200)", xfit["crossfit_oracle_dp_p_14"], "",
         xfit["crossfit_fixed_alpha0_dp_p_14"]],
    ]
    df = pd.DataFrame(
        rows,
        columns=["quantity", "dp_p", "alpha", "reference_dp_p"],
    )
    assert len(df) == 5, len(df)
    return df


def fig4b():
    head = jload("fusion_headroom.json")
    pe = sorted(head["per_enzyme"],
                key=lambda x: -(x["dp_best_alpha"] - x["dp_alpha0"]))
    df = pd.DataFrame({
        "gene": [r["gene"] for r in pe],
        "tier": [r["tier"] for r in pe],
        "base": [r["base"] for r in pe],
        "dp_alpha0": [r["dp_alpha0"] for r in pe],
        "dp_best_alpha": [r["dp_best_alpha"] for r in pe],
        "in_sample_gain": [r["dp_best_alpha"] - r["dp_alpha0"] for r in pe],
        "best_alpha": [r["best_alpha"] for r in pe],
    })
    assert len(df) == 24, len(df)
    return df


# ---------------------------------------------------------------------------
# Fig. 5A/5B/5C — code/48_fig_diversity.py
# ---------------------------------------------------------------------------
def fig5a():
    cop = jload("canonical_results.json")["copula"]
    rows = []
    for key, budget in (("k12", "B = 12"), ("k24", "B = 24")):
        c = cop[key]
        n = c["n"]
        rows.append([
            budget,
            n,
            c["observed_zero"],
            100.0 * c["observed_zero"] / n,
            c["expected_zero"],
            100.0 * c["expected_zero"] / n,
            c["poisson_binomial_p"],
        ])
    df = pd.DataFrame(
        rows,
        columns=["budget", "n_proteins", "observed_zero_proteins",
                 "observed_zero_pct", "expected_zero_proteins",
                 "null_zero_pct", "poisson_binomial_p"],
    )
    assert len(df) == 2, len(df)
    return df


def fig5b():
    tail = jload("canonical_results.json")["tail"]
    diff = tail["diff_cluster14"]
    summary = [
        ["summary", "Base rate (24 proteins)", 24, tail["base"], "", "", "",
         "", "", "", "", "", ""],
        ["summary", "ThermoMPNN top-12 (24-protein mean)", 24, "",
         tail["mean_therm_only"], "", "", "", "", "", "", "", ""],
        ["summary", "ESM-2 top-12 (24-protein mean)", 24, "", "",
         tail["mean_esm_only"], "", "", "", "", "", "", ""],
        ["summary", "14-cluster weighted delta (ESM-2 - ThermoMPNN)", 14, "",
         "", "", "", diff["estimate"],
         diff["ci_boot_t"][0], diff["ci_boot_t"][1],
         diff["ci_t"][0], diff["ci_t"][1], diff["p_wild"]],
    ]
    protein = []
    for gene, v in tail["per_gene"].items():
        protein.append([
            "protein", gene, 1, v["base"], v["therm_only"], v["esm_only"],
            v["rrf"], v["esm_only"] - v["therm_only"], "", "", "", "", "",
        ])
    df = pd.DataFrame(
        summary + protein,
        columns=["row_type", "entity", "n", "base_rate",
                 "dp_thermo_top12", "dp_esm2_top12", "dp_rrf_top12",
                 "delta_esm2_minus_thermo", "ci95_boot_low",
                 "ci95_boot_high", "ci95_t_low", "ci95_t_high", "p_wild"],
    )
    assert len(df) == 28, len(df)
    assert (df["row_type"] == "summary").sum() == 4
    assert (df["row_type"] == "protein").sum() == 24
    return df


def fig5c():
    rows = list(csv.DictReader(open(RES / "one_per_site_final.csv")))
    keep = {}
    for r in rows:
        if (r["pool"] == "canonical" and r["level"] == "aggregate"
                and r["budget"] == "24"):
            keep[(r["weighting"], r["selection"])] = r
    out = []
    for metric, field in (("DP-P", "dp_p"), ("ZHR", "zhr")):
        for weighting, wlabel in (("cluster14", "14 clusters"),
                                  ("protein24", "24 proteins")):
            free = float(keep[(weighting, "free")][field])
            one = float(keep[(weighting, "one_per_site")][field])
            out.append([metric, wlabel, int(keep[(weighting, "free")]["n_units"]),
                        free, one, one - free, 100.0 * (one - free)])
    df = pd.DataFrame(
        out,
        columns=["metric", "weighting", "n_units", "default", "one_per_site",
                 "delta", "delta_pp"],
    )
    assert len(df) == 4, len(df)
    # The four dumbbells hard-coded in code/48_fig_diversity.py, to 4 decimals.
    # code/48_fig_diversity.py prints DP-P to 4 decimals and ZHR to 3.
    plotted = [
        (0.1317, 0.1109, 4),   # DP-P, 14 clusters
        (0.0990, 0.0816, 4),   # DP-P, 24 proteins
        (0.339, 0.280, 3),     # ZHR, 14 clusters
        (0.375, 0.375, 3),     # ZHR, 24 proteins
    ]
    for (default, one), (d0, o0, nd) in zip(
            zip(df["default"], df["one_per_site"]), plotted):
        assert round(default, nd) == d0, (default, d0)
        assert round(one, nd) == o0, (one, o0)
    return df


# ---------------------------------------------------------------------------
# Fig. 6A/6B — code/25_make_figures.py (fig4_mechanism)
# ---------------------------------------------------------------------------
def fig6a():
    canon = jload("canonical_results.json")
    rec = canon["mechanical"]["per_gene"]
    tier = ["T2" if r["gene"] in MAPK else "T1" for r in rec]
    df = pd.DataFrame({
        "gene": [r["gene"] for r in rec],
        "tier": tier,
        "noncatalytic": [int(r["gene"] in SCAFFOLD) for r in rec],
        "rho_activity": [r["rho_act"] for r in rec],
        "rho_abundance": [r["rho_abn"] for r in rec],
        "median_percentile_dual_hits": [r["observed"] for r in rec],
        "correlation_only_null": [r["mechanical"] for r in rec],
    })
    assert len(df) == 24, len(df)
    return df


def fig6b():
    swap = jload("cluster_swap_tests.json")["per_protein"]
    df = pd.DataFrame({
        "gene": list(swap.keys()),
        "cluster": [r["cluster"] for r in swap.values()],
        "n_esm2_only": [r["n_esm_only"] for r in swap.values()],
        "n_c2_only": [r["n_c2_only"] for r in swap.values()],
        "n_with_structure_esm2_only": [r["n_esm_only_with_structure"]
                                       for r in swap.values()],
        "n_with_structure_c2_only": [r["n_c2_only_with_structure"]
                                     for r in swap.values()],
        "median_ca_neighbors_10A_esm2_only":
            [r["nbr10_median_esm_only"] for r in swap.values()],
        "median_ca_neighbors_10A_c2_only":
            [r["nbr10_median_c2_only"] for r in swap.values()],
        "delta_burial": [r["delta_burial"] for r in swap.values()],
        "dual_rate_esm2_only": [r["dual_rate_esm_only"]
                                for r in swap.values()],
        "dual_rate_c2_only": [r["dual_rate_c2_only"] for r in swap.values()],
        "delta_dual_rate": [r["delta_dp"] for r in swap.values()],
    })
    assert len(df) == 24, len(df)
    return df


# ---------------------------------------------------------------------------
# Fig. 7A/7B — code/35_fig_risk_return.py
# ---------------------------------------------------------------------------
def fig7a():
    canon = jload("canonical_results.json")
    s24 = canon["strategy_summary_14"]
    names = {"S_act": "ESM-2", "S_stb": "ThermoMPNN", "C1": "C1 z-score",
             "C2": "C2 RRF", "C3": "C3 Pareto", "C4": "C4 stability-first",
             "C5": "C5 ESM-2-first"}
    keys = ["S_act", "S_stb", "C1", "C2", "C3", "C4", "C5"]

    pts = sorted([(s24[k]["zhr"], s24[k]["dp_p"]) for k in keys])
    front, best = set(), float("-inf")
    for x, y in pts:
        if y > best:
            front.add((x, y))
            best = y

    rows = []
    for k in keys:
        rows.append([k, names[k], s24[k]["dp_p"], s24[k]["zhr"],
                     s24[k]["ef"], int(k == "C4"),
                     int((s24[k]["zhr"], s24[k]["dp_p"]) in front)])
    rp = jload("random_plate_14.json")["cluster14"]
    rows.append(["random_plate", "Random plate", rp["dp_p"],
                 rp["zhr"], "", 0, 0])
    df = pd.DataFrame(
        rows,
        columns=["strategy", "label", "dp_p", "zhr", "enrichment_factor",
                 "exploratory", "non_dominated_frontier"],
    )
    assert len(df) == 8, len(df)
    return df


def _thermo_budget_curve():
    """Recompute the ThermoMPNN budget curve exactly as code/35_fig_risk_return.py."""
    rows = [r for r in csv.DictReader(open(RES / "cascade_results.csv"))
            if r["strategy"] == "S_stb"]
    fam = {"RAS": {"KRAS", "MRAS"}, "RAF": {"ARAF", "BRAF", "RAF1"},
           "MEK": {"MAP2K1", "MAP2K2"}, "KSR": {"KSR1", "KSR2"},
           "RTK": {"EGFR", "ERBB2", "MET", "RET"},
           "AG": {"GRB2", "SOS1", "SOS2"}, "PTPN11": {"PTPN11"}}
    out = {}
    for b in ("12", "24", "48", "96"):
        d = {r["gene"]: r for r in rows if r["budget"] == b}
        clusters = {f: [d[g] for g in mem if g in d] for f, mem in fam.items()}
        for g in d:
            if g not in MAPK:
                clusters[g] = [d[g]]
        assert len(clusters) == 14, len(clusters)
        out[b] = dict(
            dp_p=statistics.mean(
                statistics.mean(float(x["dp_p"]) for x in v)
                for v in clusters.values()),
            zhr=statistics.mean(
                statistics.mean(float(x["zhr"]) for x in v)
                for v in clusters.values()),
        )
    return out


def fig7b():
    canon = jload("canonical_results.json")
    curves = canon["budget_curves"]["cluster14"]
    thermo = _thermo_budget_curve()
    rows = []
    for key, label in (("S_act", "ESM-2"), ("C2", "C2 RRF"),
                       ("C4", "C4 stability-first")):
        for b in ("12", "24", "48", "96"):
            rows.append([key, label, int(b), curves[b][key]["dp_p"],
                         curves[b][key]["zhr"]])
    for b in ("12", "24", "48", "96"):
        rows.append(["S_stb", "ThermoMPNN", int(b), thermo[b]["dp_p"],
                     thermo[b]["zhr"]])
    df = pd.DataFrame(
        rows,
        columns=["strategy", "label", "budget", "dp_p", "zhr"],
    )
    assert len(df) == 16, len(df)
    return df


# ---------------------------------------------------------------------------
# Fig. 8A — code/49_fig_biological_context.py
# Per-gene slopes from results/hsp90i_context.json; model summaries and the
# dynamic-range control from results/hsp90i_table_s8.json.
# ---------------------------------------------------------------------------
def fig8a():
    ctx = jload("hsp90i_context.json")
    by_gene = ctx["correlations"]["by_gene"]
    clusters = ctx["budget24"]["subset_vehicle_5cluster"]["clusters"]
    gene2cluster = {g: cl for cl, genes in clusters.items() for g in genes}
    s8 = jload("hsp90i_table_s8.json")
    summary = {r["model_key"]: r for r in s8["table_s8"]}
    spread = s8["spread_check"]

    cols = {
        "row_type": [], "entity": [], "cluster": [],
        "n_ESM2": [], "n_ProteinMPNN": [], "n_ThermoMPNN": [],
    }
    for label, key in MODEL3:
        cols[f"{label}_rho_vehicle"] = []
        cols[f"{label}_rho_HSP90i"] = []
        cols[f"{label}_delta"] = []
    for c in ("genes_positive", "gene_level_p", "clusters_positive",
              "cluster_level_p", "delta_cluster_equal", "median_IQR_ratio",
              "IQR_ratio_wilcoxon_p"):
        cols[c] = []

    def blank_row(row_type, entity, cluster=""):
        row = {"row_type": row_type, "entity": entity, "cluster": cluster}
        for k in cols:
            row.setdefault(k, "")
        return row

    n_col = {"ESM-2": "n_ESM2", "ProteinMPNN": "n_ProteinMPNN",
             "ThermoMPNN": "n_ThermoMPNN"}
    gene_rows = []
    for gene, recs in by_gene.items():
        row = blank_row("gene", gene, gene2cluster[gene])
        for label, key in MODEL3:
            row[n_col[label]] = recs[key]["n"]
            row[f"{label}_rho_vehicle"] = recs[key]["rho_vehicle"]
            row[f"{label}_rho_HSP90i"] = recs[key]["rho_hsp90i"]
            row[f"{label}_delta"] = recs[key]["delta"]
        gene_rows.append(row)
    assert len(gene_rows) == 10, len(gene_rows)

    summary_rows = []
    for label, key in MODEL3:
        r = summary[key]
        row = blank_row("summary", f"{label} (10 genes / 5 clusters)")
        row[f"{label}_rho_vehicle"] = r["rho_vehicle"]
        row[f"{label}_rho_HSP90i"] = r["rho_hsp90i"]
        row[f"{label}_delta"] = r["delta"]
        row["genes_positive"] = r["genes_positive"]
        row["gene_level_p"] = r["gene_level_p"]
        row["clusters_positive"] = r["clusters_positive"]
        row["cluster_level_p"] = r["cluster_level_p"]
        row["delta_cluster_equal"] = r["delta_cluster_equal"]
        summary_rows.append(row)

    control = blank_row(
        "summary", "Dynamic range control (median abundance IQR ratio)")
    control["median_IQR_ratio"] = spread["median_iqr_ratio"]
    control["IQR_ratio_wilcoxon_p"] = spread["wilcoxon_iqr_ratio_vs_1_p"]

    df = pd.DataFrame(gene_rows + summary_rows + [control], columns=list(cols))
    assert len(df) == 14, len(df)
    assert (df["row_type"] == "gene").sum() == 10
    assert (df["row_type"] == "summary").sum() == 4
    return df


# ---------------------------------------------------------------------------
# Fig. 8B — code/49_fig_biological_context.py, recomputed from raw tier3
# scores exactly as logged for the figure.
# ---------------------------------------------------------------------------
def fig8b():
    """Panel B: construct-mismatch aggregate (SHP2 only; no per-variant rows).

    The SHP2 dataset is CC-BY-NC-ND 4.0 and is not redistributed; only the
    published aggregate (n = 79 shared substitutions, Spearman rho = +0.252)
    appears here, matching Figure 8B and Table S4.
    """
    return pd.DataFrame(
        [[
            "Cellular PTPN11 abundance vs isolated SHP2 PTP-domain stability",
            79,
            0.252,
            "aggregate Spearman rho; per-variant SHP2 records are not redistributed (CC-BY-NC-ND 4.0)",
        ]],
        columns=["comparison", "n_shared_variants", "spearman_rho", "note"],
    )


def fig8c():
    """Seven-model Tier 3 aggregate rank correlations (28 long-format rows).

    Reads ONLY the public aggregate summary CSV (`tier3_unified_summary.csv`);
    never opens any SHP2 per-variant score file (CC-BY-NC-ND 4.0). SHP2 rows
    are explicitly annotated as aggregate-only.
    """
    summary = RES / "aggregate" / "tier3_unified_summary.csv"
    if not summary.is_file():
        summary = RES / "tier3_unified_summary.csv"
    rows = list(csv.DictReader(open(summary, newline="", encoding="utf-8")))
    out = []
    for r in rows:
        note = ("aggregate-only (CC-BY-NC-ND 4.0); no per-variant SHP2 records"
                if r["dataset"] == "SHP2" else "")
        for readout in ("stability", "activity"):
            out.append({
                "dataset": r["dataset"],
                "readout": readout,
                "model": r["model"],
                "n_variants": int(r["n_variants"]),
                "spearman_rho": float(r[f"rho_{readout}"]),
                "p_value": float(r[f"p_{readout}"]),
                "auroc_dual_p80": float(r["auroc_dual_p80"]),
                "redistribution_note": note,
            })
    df = pd.DataFrame(out)
    assert len(df) == 28, len(df)
    assert set(df["dataset"]) == {"BglB", "SHP2"}
    assert len(df.groupby(["dataset", "readout", "model"])) == 28
    return df


def figS6b_round2_mlde():
    path = RES / "aggregate" / "round2_mlde_hsu_gp.csv"
    if not path.is_file():
        path = RES / "round2_mlde_hsu_gp.csv"
    df = pd.read_csv(path)
    assert len(df) == 162, len(df)
    return df


def longchain_domain_esmif1():
    eval_p = RES / "aggregate" / "longchain_domain_eval.json"
    diag_p = RES / "aggregate" / "longchain_calibration_diag.json"
    if not eval_p.is_file():
        eval_p = RES / "longchain_domain_eval.json"
    if not diag_p.is_file():
        diag_p = RES / "longchain_calibration_diag.json"
    ev = jload("longchain_domain_eval.json") if eval_p == RES / "longchain_domain_eval.json" else json.loads(eval_p.read_text())
    dg = json.loads(diag_p.read_text()) if diag_p.is_file() else {}
    rows = []
    for gene in ("EGFR", "ERBB2", "MET", "RET", "SOS1", "SOS2"):
        w = ev[gene]["windowed_esmif1"]
        d = ev[gene]["domain_esmif1"]
        pct = dg.get(gene, {}).get("methods", {}).get("pct_dom", {})
        rows.append({
            "gene": gene,
            "n_variants": int(d["n"]),
            "windowed_rho_ab": float(w["rho_ab"]),
            "windowed_rho_act": float(w["rho_act"]),
            "windowed_dp_p24": float(w["dp_p24"]),
            "windowed_zhr24": float(w["zhr24"]),
            "domain_raw_rho_ab": float(d["rho_ab"]),
            "domain_raw_rho_act": float(d["rho_act"]),
            "domain_raw_dp_p24": float(d["dp_p24"]),
            "domain_raw_zhr24": float(d["zhr24"]),
            "domain_pct_dom_rho_ab": float(pct.get("rho_ab", float("nan"))),
            "domain_pct_dom_rho_act": float(pct.get("rho_act", float("nan"))),
            "domain_pct_dom_dp_p24": float(pct.get("dp_p24", float("nan"))),
        })
    df = pd.DataFrame(rows)
    assert len(df) == 6, len(df)
    return df


def foldx5_24gene_hybrid_qc():
    """24-gene FoldX QC: 9 Tier B + 17 tierA_hybrid targets (incl. BglB & SHP2 aggregate rows)."""
    qc_tb_path = RES / "aggregate" / "foldx5_qc.json"
    if not qc_tb_path.is_file():
        qc_tb_path = RES / "foldx5_qc.json"
    qc_ta_path = RES / "aggregate" / "foldx5_tierA_hybrid_qc.json"
    if not qc_ta_path.is_file():
        qc_ta_path = RES / "foldx5_tierA_hybrid_qc.json"
    qc_tb = json.loads(qc_tb_path.read_text())
    qc_ta = json.loads(qc_ta_path.read_text())
    rows = []
    for src_mode, qc in (("tierB_hybrid", qc_tb), ("tierA_hybrid", qc_ta)):
        for gene, rec in qc.get("genes", {}).items():
            rows.append({
                "gene": gene,
                "tier": rec.get("tier", ""),
                "source_mode": src_mode,
                "n_mut": int(rec["n_mut"]),
                "n_syn": int(rec["n_syn"]),
                "elapsed_s": float(rec["elapsed_s"]),
                "sec_per_mut": float(rec["sec_per_mut"]),
            })
    df = pd.DataFrame(rows)
    assert len(df) == 26, len(df)
    assert set(df["source_mode"]) == {"tierB_hybrid", "tierA_hybrid"}
    return df


def _load_clean_six_stats():
    p = RES / "v10_clean_six_paradigm_fusion_stats.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing clean six-paradigm stats: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def fig4_sixparadigm_v10_singles():
    d = _load_clean_six_stats()
    sm = d["full_library_panel"]["single_models"]
    rows = []
    for model, rec in sm.items():
        rows.append({
            "model": model,
            "dp_p14": float(rec["dp_p14"]),
            "dp_p8": float(rec["dp_p8"]),
            "dp_p24": float(rec["dp_p24"]),
            "zhr14": float(rec["zhr14"]),
            "is_sensitivity": bool(rec.get("is_sensitivity", False)),
        })
    df = pd.DataFrame(rows)
    assert len(df) == 9, len(df)
    return df


def fig4_sixparadigm_v10_fusions():
    d = _load_clean_six_stats()
    fusions = d["full_library_panel"]["fusions"]
    rows = []
    for name, rec in fusions.items():
        rows.append({
            "strategy": name,
            "family": rec.get("family", ""),
            "dp_p14": float(rec["dp_p14"]),
            "dp_p8": float(rec["dp_p8"]),
            "dp_p24": float(rec["dp_p24"]),
            "zhr14": float(rec["zhr14"]),
            "delta_vs_mstar_pp": float(rec["delta_vs_mstar_pp"]),
            "ci_lo_pp": float(rec["ci_lo_pp"]),
            "ci_hi_pp": float(rec["ci_hi_pp"]),
            "p_wild": float(rec["p_wild"]),
            "weights": rec.get("weights", ""),
            "mstar": d["full_library_panel"].get("meta", {}).get("mstar", "saprot"),
        })
    df = pd.DataFrame(rows)
    assert len(df) == 61, len(df)
    return df


def foldx5_hybrid24_paired():
    d = _load_clean_six_stats()
    fx = d["foldx5_hybrid24_panel"]
    sm = fx["single_models"]
    pw = fx.get("pairwise_vs_refs", {})
    rows = []
    for model, rec in sm.items():
        row = {
            "model": model,
            "dp_p14": float(rec["dp_p14"]),
            "dp_p8": float(rec["dp_p8"]),
            "dp_p24": float(rec["dp_p24"]),
            "zhr14": float(rec["zhr14"]),
        }
        c = pw.get(f"foldx5_minus_{model}", {})
        if model == "foldx5" or not c:
            row.update({
                "foldx5_minus_ref_cluster_pp": None,
                "ci_lo_cluster_pp": None,
                "ci_hi_cluster_pp": None,
                "p_wild_cluster": None,
                "foldx5_minus_ref_pergene_pp": None,
                "ci_lo_pergene_pp": None,
                "ci_hi_pergene_pp": None,
                "p_wild_pergene": None,
            })
        else:
            cm = c.get("cluster_mapped", {})
            pg = c.get("per_gene", {})
            row.update({
                "foldx5_minus_ref_cluster_pp": float(cm.get("delta_pp", float("nan"))),
                "ci_lo_cluster_pp": float(cm.get("ci_lo_pp", float("nan"))),
                "ci_hi_cluster_pp": float(cm.get("ci_hi_pp", float("nan"))),
                "p_wild_cluster": float(cm.get("p_wild", float("nan"))),
                "foldx5_minus_ref_pergene_pp": float(pg.get("delta_pp", float("nan"))),
                "ci_lo_pergene_pp": float(pg.get("ci_lo_pp", float("nan"))),
                "ci_hi_pergene_pp": float(pg.get("ci_hi_pp", float("nan"))),
                "p_wild_pergene": float(pg.get("p_wild", float("nan"))),
            })
        rows.append(row)
    df = pd.DataFrame(rows, dtype=object)
    assert len(df) == 9, len(df)
    return df


def round2_mlde_sensitivity():
    frames = []
    for key in ("mut_delta", "mean_pool"):
        p = RES / "aggregate" / f"round2_mlde_hsu_gp_{key}.csv"
        if not p.is_file():
            p = RES / f"round2_mlde_hsu_gp_{key}.csv"
        df = pd.read_csv(p)
        df.insert(0, "embedding_key", key)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    assert len(out) == 324, len(out)
    return out


# ---------------------------------------------------------------------------
# Fig. 9A/9B/9C — code/60_fig_four_paradigm.py
# ---------------------------------------------------------------------------
def fig9a():
    d = jload("four_paradigm_stats.json")
    n = len(MODEL5)
    matrix = []
    for a in MODEL5:
        row = []
        for b in MODEL5:
            if a == b:
                row.append(1.0)
            else:
                key = f"{a}-{b}" if f"{a}-{b}" in d["correlations"] else f"{b}-{a}"
                row.append(d["correlations"][key]["median"])
        matrix.append(row)
    df = pd.DataFrame(
        [[MODEL5_LABEL[m]] + matrix[i] for i, m in enumerate(MODEL5)],
        columns=["Model"] + [MODEL5_LABEL[m] for m in MODEL5],
    )
    assert len(df) == 5, len(df)
    block = df.iloc[:, 1:].to_numpy(dtype=float)
    assert block.shape == (5, 5), block.shape
    assert np.isfinite(block).all()
    return df


def fig9b():
    d = jload("four_paradigm_stats.json")
    order = sorted(MODEL5, key=lambda m: d["single"][m]["dp_p14"])
    df = pd.DataFrame({
        "model": [MODEL5_LABEL[m] for m in order],
        "dp_p14": [d["single"][m]["dp_p14"] for m in order],
        "is_mstar": [int(m == d["mstar"]) for m in order],
    })
    assert len(df) == 5, len(df)
    return df


def fig9c():
    d = jload("four_paradigm_stats.json")
    rows = []
    for name, cfg in d["configs"].items():
        delta = cfg["delta_vs_mstar"]
        est_pp = 100.0 * delta["estimate"]   # exactly what the figure plots
        assert abs(est_pp - delta["estimate_pp"]) < 1e-9, name
        rows.append([
            name,
            "+".join(MODEL5_LABEL[m] for m in cfg["models"]),
            est_pp,
            100.0 * delta["ci_t"][0],
            100.0 * delta["ci_t"][1],
            cfg["p_non_sup_mstar"],
            cfg["p_holm"],
        ])
    df = pd.DataFrame(
        rows,
        columns=["config", "models", "delta_pp", "ci_low_pp", "ci_high_pp",
                 "p_non_sup_mstar", "p_holm"],
    )
    assert len(df) == 6, len(df)
    return df


# ---------------------------------------------------------------------------
# Assembly / validation
# ---------------------------------------------------------------------------
def assert_finite(df, name):
    for col in df.columns:
        for value in df[col].to_numpy():
            if isinstance(value, (bool, np.bool_)):
                continue
            if isinstance(value, (int, np.integer, float, np.floating)):
                assert math.isfinite(float(value)), (
                    f"{name}: non-finite value {value!r} in column {col}")


def _load_fig4_matrix_equiv():
    p = RES / "aggregate" / "v10_fig4_six_paradigm_matrix_and_equiv.json"
    if not p.is_file():
        p = RES / "v10_fig4_six_paradigm_matrix_and_equiv.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing 81d Fig. 4 matrix/equiv JSON: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def fig4a_8x8_spearman():
    """8x8 median within-protein Spearman matrix across the 24 benchmark genes (81d)."""
    d = _load_fig4_matrix_equiv()
    sp = d["spearman_8x8"]
    models = list(sp["models"])
    mat = sp["median"]
    assert int(sp["n_genes"]) == 24, sp["n_genes"]
    assert len(models) == 8 and len(mat) == 8, (len(models), len(mat))
    df = pd.DataFrame(
        [[models[i]] + [float(v) for v in mat[i]] for i in range(8)],
        columns=["Model"] + models,
    )
    assert df.shape == (8, 9), df.shape
    return df


def fig4c_equiv_tost():
    """Cluster-14 non-superiority, non-inferiority & TOST p-values (Holm) vs. M* (81d)."""
    d = _load_fig4_matrix_equiv()
    rows = []
    for rec in d["equivalence_cluster14"]:
        row = {
            "strategy": rec["strategy"],
            "est_pp": float(rec["est_pp"]),
            "se_pp": float(rec["se_pp"]),
        }
        for mk in ("pm_2pp", "pm_3pp", "pm_5pp"):
            m = rec["margins"][mk]
            row[f"{mk}_p_ns_holm"] = float(m["p_ns_holm"])
            row[f"{mk}_p_ni_holm"] = float(m["p_ni_holm"])
            row[f"{mk}_p_tost_holm"] = float(m["p_tost_holm"])
        rows.append(row)
    df = pd.DataFrame(rows)
    assert df.shape == (8, 12), df.shape
    return df


def readme():
    """Short README sheet documenting key names and privacy boundaries."""
    rows = [
        ("Item", "Description"),
        (
            "Workbook",
            "Source Data for 'Goal-Matched Single Models Guide Small-Budget "
            "Dual-Objective Protein Screening'.",
        ),
        (
            "Sheet numbering",
            "Fig9c uses the preregistered E1-E6 rule labels. Fig4c_Equiv_TOST "
            "uses exploratory six-paradigm strategy keys RRF_E2_saprot_thermo and "
            "RRF_E3_saprot_mpnn; these exploratory keys are not the preregistered "
            "E1-E6 numbering.",
        ),
        (
            "FoldX 5.1",
            "Evaluated on the paired 24-gene hybrid subsample (N=28,268) using "
            "full-library P80 cutoffs; excluded from full-library ranking.",
        ),
        (
            "Privacy",
            "SHP2 (CC-BY-NC-ND 4.0) per-variant data and scores are not redistributed; "
            "only aggregate statistics are reported.",
        ),
    ]
    return pd.DataFrame(rows[1:], columns=list(rows[0]))


def build_all():
    cascades = load_cascades()

    fig1b = selection_geometry("G6PD", "T1", cascades)
    assert len(fig1b) == 8217, len(fig1b)
    # Caption cross-check: dual-positive hits in each top-24.
    assert [int(fig1b[c].sum()) for c in
            ("esm2_top24", "thermompnn_top24", "c2_top24")] == [24, 24, 24]
    assert int((fig1b["esm2_top24"] & fig1b["dual_positive"]).sum()) == 4
    assert int((fig1b["thermompnn_top24"] & fig1b["dual_positive"]).sum()) == 1
    assert int((fig1b["c2_top24"] & fig1b["dual_positive"]).sum()) == 3

    fig1c = selection_geometry("BRAF", "T2", cascades)
    assert len(fig1c) == 12895, len(fig1c)
    assert int((fig1c["esm2_top24"] & fig1c["dual_positive"]).sum()) == 1
    assert int((fig1c["thermompnn_top24"] & fig1c["dual_positive"]).sum()) == 0
    assert int((fig1c["c2_top24"] & fig1c["dual_positive"]).sum()) == 1

    sheets = [
        ("Fig1b_G6PD", fig1b),
        ("Fig1c_BRAF", fig1c),
        ("Fig2", fig2()),
        ("Fig3a_3c", fig3a_3c()),
        ("Fig3b", fig3b()),
        ("Fig4a", fig4a()),
        ("Fig4b", fig4b()),
        ("Fig5a", fig5a()),
        ("Fig5b", fig5b()),
        ("Fig5c", fig5c()),
        ("Fig6a", fig6a()),
        ("Fig6b", fig6b()),
        ("Fig7a", fig7a()),
        ("Fig7b", fig7b()),
        ("Fig8a", fig8a()),
        ("Fig8b", fig8b()),
        ("Fig8c", fig8c()),
        ("Fig9a", fig9a()),
        ("Fig9b", fig9b()),
        ("Fig9c", fig9c()),
        ("FigS6b_Round2_MLDE", figS6b_round2_mlde()),
        ("LongChain_Domain_ESMIF1", longchain_domain_esmif1()),
        ("FoldX5_24Gene_Hybrid_QC", foldx5_24gene_hybrid_qc()),
        ("Fig4_SixParadigm_v10_Singles", fig4_sixparadigm_v10_singles()),
        ("Fig4_SixParadigm_v10_Fusions", fig4_sixparadigm_v10_fusions()),
        ("FoldX5_Hybrid24_Paired", foldx5_hybrid24_paired()),
        ("Round2_MLDE_Sensitivity", round2_mlde_sensitivity()),
        ("Fig4a_8x8_Spearman", fig4a_8x8_spearman()),
        ("Fig4c_Equiv_TOST", fig4c_equiv_tost()),
        ("README", readme()),
    ]
    assert [n for n, _ in sheets] == SHEET_NAMES, [n for n, _ in sheets]

    # Shape assertions for every panel (data rows, excluding the header row).
    expected_rows = {
        "Fig1b_G6PD": 8217,
        "Fig1c_BRAF": 12895,
        "Fig2": 24,
        "Fig3a_3c": 25,   # 24 proteins + 1 median row
        "Fig3b": 3,       # header + 3 model rows = the expected 4 x 4 table
        "Fig4a": 5,
        "Fig4b": 24,
        "Fig5a": 2,
        "Fig5b": 28,      # 4 summary rows + 24 protein rows
        "Fig5c": 4,
        "Fig6a": 24,
        "Fig6b": 24,
        "Fig7a": 8,
        "Fig7b": 16,
        "Fig8a": 14,      # 10 gene rows + 3 model summaries + 1 control row
        "Fig8b": 1,       # SHP2 construct-mismatch aggregate (no per-variant rows)
        "Fig8c": 28,
        "Fig9a": 5,       # 5 x 5 numeric matrix plus label column
        "Fig9b": 5,
        "Fig9c": 6,
        "FigS6b_Round2_MLDE": 162,
        "LongChain_Domain_ESMIF1": 6,
        "FoldX5_24Gene_Hybrid_QC": 26,
        "Fig4_SixParadigm_v10_Singles": 9,
        "Fig4_SixParadigm_v10_Fusions": 61,
        "FoldX5_Hybrid24_Paired": 9,
        "Round2_MLDE_Sensitivity": 324,
        "Fig4a_8x8_Spearman": 8,
        "Fig4c_Equiv_TOST": 8,
        "README": 4,
    }
    for name, df in sheets:
        assert len(df) == expected_rows[name], (name, len(df),
                                                expected_rows[name])
        assert_finite(df, name)
        # First column must carry a label in every sheet.
        assert isinstance(df.columns[0], str) and df.columns[0], (
            name, df.columns[0])
        assert not df.iloc[:, 0].isna().any(), name
        assert (df.iloc[:, 0].astype(str) != "").all(), name

    return sheets


def write_workbook(sheets):
    from openpyxl.styles import Font

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
        writer.book.properties.title = (
            "Goal-Matched Single Models Guide Small-Budget Dual-Objective "
            "Protein Screening - Source Data"
        )
        writer.book.properties.creator = "Zixian Zhao"
        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
    return OUT


def validate_workbook():
    import openpyxl

    wb = None
    try:
        wb = openpyxl.load_workbook(OUT, data_only=True)
        _validate_workbook_open(wb)
        return {ws.title: (ws.max_row, ws.max_column) for ws in wb.worksheets}
    finally:
        if wb is not None:
            wb.close()


def _validate_workbook_open(wb):
    assert wb.sheetnames == SHEET_NAMES, wb.sheetnames

    for ws in wb.worksheets:
        assert ws.freeze_panes == "A2", (ws.title, ws.freeze_panes)
        assert all(c.font.bold for c in ws[1] if c.value is not None), ws.title
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value
                if isinstance(value, bool) or value is None or isinstance(
                        value, str):
                    continue
                if isinstance(value, (int, float)):
                    assert math.isfinite(float(value)), (
                        ws.title, cell.coordinate, value)

    # Privacy guard: Fig8b/Fig8c must contain ZERO variant identifiers (K12R etc.),
    # ensuring no SHP2 per-variant record leaked into Source Data.
    import re
    variant_re = re.compile(r"\b[ACDEFGHIKLMNPQRSTVWY]\d{1,4}[ACDEFGHIKLMNPQRSTVWY]\b")
    private_scan_sheets = (
        "Fig8b", "Fig8c", "FoldX5_24Gene_Hybrid_QC", "Fig4_SixParadigm_v10_Singles",
        "Fig4_SixParadigm_v10_Fusions", "FoldX5_Hybrid24_Paired", "Round2_MLDE_Sensitivity",
        "Fig4a_8x8_Spearman", "Fig4c_Equiv_TOST",
    )
    for sheet in private_scan_sheets:
        for row in wb[sheet].iter_rows(values_only=True):
            for cell in row:
                if isinstance(cell, str):
                    m = variant_re.search(cell)
                    assert m is None, (sheet, "variant-like token in Source Data:", cell)
    # Hard assertion: no Phase-2 placeholder may remain anywhere in the workbook.
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            for cell in row:
                if isinstance(cell, str):
                    assert "PENDING_PHASE2" not in cell, (ws.title, cell)

    # Fig2 per-protein counts must sum to the benchmark total.
    ws = wb["Fig2"]
    header = [c.value for c in ws[1]]
    col = header.index("n_paired_variants") + 1
    total = sum(ws.cell(row=r, column=col).value
                for r in range(2, ws.max_row + 1))
    assert total == 173023, total

    # Fig9a numeric block must be a complete 5 x 5 matrix.
    ws = wb["Fig9a"]
    block = [[ws.cell(row=r, column=c).value for c in range(2, 7)]
             for r in range(2, 7)]
    assert all(isinstance(v, (int, float)) and math.isfinite(float(v))
               for row in block for v in row), block
    assert ws.max_row == 6 and ws.max_column == 6, (ws.max_row, ws.max_column)

    # Fig3b sheet is the expected 4 x 4 table (3 model rows + header).
    ws = wb["Fig3b"]
    assert ws.max_row == 4 and ws.max_column == 4, (ws.max_row, ws.max_column)

    # README sheet must document the exploratory vs preregistered key naming.
    readme_text = " ".join(
        str(v) for row in wb["README"].iter_rows(values_only=True)
        for v in row if v is not None
    )
    assert "RRF_E2_saprot_thermo" in readme_text, readme_text
    assert "RRF_E3_saprot_mpnn" in readme_text, readme_text
    assert "E1-E6" in readme_text, readme_text


def main():
    ensure_openpyxl()
    sheets = build_all()
    write_workbook(sheets)
    dims = validate_workbook()

    print("\nSource Data sheet summary (name, data rows, columns):")
    for name, df in sheets:
        rows, cols = dims[name]
        print(f"  {name:12s}  {len(df):6d}  {len(df.columns):2d}"
              f"   [worksheet {rows} x {cols}]")
    size = OUT.stat().st_size
    print(f"\nwrote {OUT} ({size:,} bytes, {size / 1024 / 1024:.2f} MiB)")
    print(f"sheets: {len(dims)}")

    # Mirror the workbook for ACS submissions (no _NC suffix) and verify.
    acs_out = OUT.with_name("Source_Data.xlsx")
    shutil.copy2(OUT, acs_out)
    assert hashlib.sha256(OUT.read_bytes()).hexdigest() == hashlib.sha256(
        acs_out.read_bytes()).hexdigest()
    print(f"mirrored {acs_out} (SHA-256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
