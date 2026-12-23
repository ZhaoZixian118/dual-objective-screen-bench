# Dual-Objective Screen Bench

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157702.svg)](https://doi.org/10.5281/zenodo.25157702)

**Goal-Matched Single Models Guide Small-Budget Dual-Objective Protein Screening**

Archived releases: v1.3.0 at [10.5281/zenodo.25582488](https://doi.org/10.5281/zenodo.25582488); v1.2.0 at [10.5281/zenodo.25157703](https://doi.org/10.5281/zenodo.25157703); legacy v1.1.0 at [10.5281/zenodo.25071128](https://doi.org/10.5281/zenodo.25071128); v1.0.0 at [10.5281/zenodo.24836227](https://doi.org/10.5281/zenodo.24836227).

[License: MIT (Code)](LICENSE)
[License: CC BY 4.0 (Data)](DATA_LICENSE)

First-round protein engineering campaigns rarely screen thousands of variants. In practice, a wet lab assays **12–96 single substitutions**—a single 96-well plate or a focused panel of 12–48 designs—and needs training-free rankers that recover mutations preserving **both cellular abundance and functional activity** without returning an empty plate. Combining an evolutionary sequence language model with a structure-conditioned or thermodynamic stability ($\Delta\Delta G$) predictor is widely assumed to improve multi-objective yield, yet this assumption had not been tested systematically in the low-$N$ screening regime with cluster-aware statistical inference.

This repository contains the analysis pipeline, preregistered protocols, processed benchmark tables, and methodological documentation accompanying our evaluation of **nine off-the-shelf predictors across six modeling paradigms** on **24 human proteins** (**173,005 paired single substitutions**; **1,412,308 paired variant–model scores**: 1,384,040 across eight full-library models plus 28,268 in the FoldX 5.1 paired subsample).

<p align="center">
  <img src="docs/figures/fig1_workflow.png" width="790" alt="Goal-matched dual-objective screening workflow">
</p>

<p align="center"><em><b>Figure 1.</b> Goal-matched dual-objective screening workflow. An unlabeled library is ranked by five pre-existing models spanning four paradigms, mapped into an abundance–activity Pareto space, and deposited into 12–96-variant screening plates scored by dual-positive precision (DP-P) and zero-hit risk (ZHR).</em></p>


## Methodological Overview & Core Findings

### 1. Small-Budget Dual-Objective Framing (`DP-P@B` and `ZHR@B`)

At screening budgets of $B \in \{12, 24, 48, 96\}$ (primary budget $B = 24$), genome-wide rank correlation is a poor proxy for plate-level yield. Because deep mutational scanning (DMS) assays vary in dynamic range across proteins, a substitution is defined as **dual-positive** when both its intracellular abundance and its functional activity lie at or above the within-protein **80th percentile** ($\text{P80} \times \text{P80}$):

- **Dual-positive precision (`DP-P@B`, primary endpoint):** fraction of the top-$B$ selected variants that are dual-positive.
- **Zero-hit risk (`ZHR@B`, secondary endpoint):** empirical probability that a plate of $B$ selections contains zero dual-positive hits. Under our preregistered gatekeeping hierarchy, `ZHR@24` is tested formally only if the primary `DP-P@24` contrast reaches two-sided $\alpha = 0.05$.
- **Enrichment factor (`EF`):** $\text{DP-P@}B$ divided by the protein's unweighted base dual-positive rate.

Sensitivity checks verify stability across $\text{P70}/\text{P80}/\text{P90}$ cutoffs and two **wild-type-anchored** definitions (requiring both readouts to exceed the within-protein synonymous median, either alone or jointly with $\text{P80}$).

### 2. Family-Level 14-Cluster Inference & Non-Superiority Testing

The 24-protein panel combines **7 Tier 1 metabolic and disease-associated enzymes** (`CYP2C9`, `VKORC1`, `NUDT15`, `PTEN`, `GCK`, `G6PD`, `PRKN`, where abundance and activity are positively coupled) with **17 Tier 2 MAPK-pathway proteins** from a single LABEL-seq atlas (predominantly negatively coupled, including 5 non-catalytic scaffolds, adaptors, or GEFs: `GRB2`, `KSR1`, `KSR2`, `SOS1`, `SOS2`). Treating 17 co-assayed proteins from one signaling pathway as independent inflates effective sample size.

- **Primary inferential unit (14 clusters):** the 7 Tier 1 proteins plus 7 MAPK homology/functional-module clusters (`RAS`, `RAF`, `MEK`, `KSR`, `RTK`, `adaptor/GEF`, `PTPN11`). Both the conservative **8-cluster** platform grouping (collapsing all 17 MAPK genes into one cluster) and unweighted **24-protein** averages are reported alongside it.
- **Wild cluster bootstrap-$t$:** cluster means are computed first ($\text{df} = G - 1$), and paired contrasts are evaluated via an unrestricted wild cluster bootstrap-$t$ with Rademacher weights ($\pm 1$; Webb six-point weights are included as a check for $G = 8$).
- **Preregistered non-superiority test:** before any combination rule was scored, we locked a practical gain threshold of **$\Delta\text{DP-P@24} \ge +0.05$** ($+5$ percentage points, or $\approx 1.2$ extra hits per 24-variant plate) in our `2026-11-25` protocol. We test $H_0: \Delta \ge +0.05$ directly using a one-sided cluster-level $t$-test (plus exact sign-flip test), with Holm adjustment across the six locked four-paradigm fusion rules (`E1`–`E6`). The six-paradigm extension adds exploratory five-paradigm RRF (`E7`) and a bottom-30% ThermoMPNN veto (Holm adjustment across 61 strategies).

### 3. Nine Predictors Spanning Six Modeling Paradigms

Eight full-library models were scored on the identical frozen pool of **173,005 single substitutions** using single-chain AlphaFold Protein Structure Database v6 structures (selecting the isoform with maximum wild-type sequence agreement); FoldX 5.1 was scored on a deterministic separate 24-gene hybrid subsample ($n = 28{,}268$: top-200 union plus 500 stratified controls per gene; full-library P80 cutoffs) and excluded from full-library comparisons:

| Modeling class | Model | Scoring Protocol |
|---|---|---|
| **Sequence language model** | `ESM-2 650M` | Masked marginal likelihood (whole-chain rotary embeddings, max length 1,600 aa) |
| **Sequence language model** | `ESM-C 600M` | Native 2,048-token masked marginal likelihood (`esmc-600m-2024-12`, bfloat16) |
| **Joint sequence–3Di language model** | `SaProt-650M-AF2` | Joint AA $\times$ Foldseek 3Di vocabulary (`pLDDT < 70` masked to `#`); amino-acid masked marginal summed over 21 structural states (20 3Di plus `#`) |
| **Inverse folding** | `ProteinMPNN` (`v_48_020`), `ESM-IF1` (GVP-Transformer) | Structure-conditioned log-likelihood ratio on fixed WT backbone (mean of 10 stochastic decodings); geometric backbone N, C$\alpha$, C coordinates with cached encoder and summed decoder $\log P(\text{mut}) - \log P(\text{wt})$ |
| **MSA / evolutionary coupling** | `VespaG`, `GEMME` | VespaG distilled-GEMME FNN head on ESM-2 3B embeddings (1,022-aa overlapping double windows for the six $>1{,}022$-aa chains); GEMME evolutionary-coupling scores from ProteinGym v1.3 MSAs (10 proteins) and ColabFold MSAs (14 proteins) |
| **Supervised $\Delta\Delta G$ regression** | `ThermoMPNN` | Supervised stability predictor trained on external data including MegaScale; negated so higher = more stable |
| **Physics-based $\Delta\Delta G$** *(separate subsample)* | `FoldX 5.1` | All-atom force-field $\Delta\Delta G$ (`score = -ddG`) on the separate 24-gene hybrid subsample ($n = 28{,}268$); excluded from full-library ranking |

Here, *training-free* means zero labels from the 24-protein benchmark were used to fit, tune, or weight any predictor or fusion rule. For `SaProt-650M-AF2` and `ESM-IF1`, the 6 chains exceeding 1,022 residues (`EGFR`, `ERBB2`, `MET`, `RET`, `SOS1`, `SOS2`) were scored with two overlapping 1,022-aa windows, assigning each mutation to the window where it sits closest to the center (validated on `KRAS` at $\rho = 0.970$). `ESM-C 600M` was scored natively (maximum length 2,048 tokens, no windowing); `VespaG` used ESM-2 3B embeddings with the same two-window scheme for the six long chains. An MMseqs2 homology audit ($24 \times 298$ MegaScale domains, $E \le 10^{-3}$) flagged only `GRB2` (SH3 domains); removing `GRB2` leaves the primary contrast unchanged ($\Delta = -0.0149$).

### 4. Why Training-Free Fusion Plateaus: Three Empirical Mechanisms

Rank fusion fails to beat the best single model **not** because the predictors are redundant, but because of three measurable structural and statistical bottlenecks:

1. **Nearly disjoint top-ranked sets:** `ESM-2` and `ThermoMPNN` share **zero top-12 variants in 21 of 24 proteins** (Gaussian-copula null expectation: $9.06/24$, Poisson-binomial $p = 1.4 \times 10^{-7}$; at $B = 24$: $15/24$ vs. $2.53/24$, $p = 1.6 \times 10^{-11}$).
2. **A ~2$\times$ per-model enrichment ceiling:** even though the two models nominate disjoint candidates, each model's non-overlapping top-12 set achieves only ~2-fold enrichment over the 0.034 unweighted base dual-positive rate (`ESM-2`: 0.084 [~2.5$\times$]; `ThermoMPNN`: 0.066 [~1.9$\times$]). Mixing a strong model with weaker, partially collinear partners (`ESM-IF1`, `ThermoMPNN`) dilutes top-$B$ precision rather than sharpening it.
3. **Displacement into buried core sites:** reciprocal-rank fusion (`C2 RRF`) replaces **52%** of `ESM-2`'s top-24 picks with substitutions at significantly more buried positions (**$+4.5$ C$\alpha$ neighbors within 10 Å**, 95% CI $[+2.6, +6.4]$, wild-bootstrap $p = 4.5 \times 10^{-4}$; 12/14 clusters positive; across-protein medians $12.5 \to 18.0$). Shifting selections deeper into the hydrophobic core without an explicit activity signal fails to raise joint abundance–activity yield ($\Delta\text{DP-P} = -2.8$ pp, $p = 0.12$).

**Out-of-sample weight tuning (50/50 cross-fitting & LOCO):** sweeping all linear rank mixtures $S_\alpha = (1-\alpha)u + \alpha v$ ($\alpha \in [0, 1]$, step 0.05) produces an apparent in-sample per-protein ceiling of **$+5.8$ pp** (`DP-P@24 = 0.1892` vs. `0.1317`). Under **200-split 50/50 cross-fitting**, however, the out-of-sample gain collapses to **$+0.32$ pp** (`0.1208` vs. `0.1176` for fixed $\alpha = 0$), and **leave-one-cluster-out (LOCO)** transfer retains only **$+1.24$ pp** (`0.1441`). Across the full four-paradigm simplex, LOCO reaches `0.139` ($-1.44$ pp vs. `SaProt-650M`), and **50-split 50/50 cross-fitting** adds $+0.97$ pp over `ESM-2` (76% of held-out evaluations positive) while trailing `SaProt-650M` by $0.78$ pp (27% positive).

### 5. Headline Benchmark Results ($B = 24$, Primary 14-Cluster Weighting)

| Strategy / Model | DP-P@24 | ZHR@24 | $\Delta$ vs. reference (pp) | 95% CI (pp) | $p$ |
|---|---:|---:|---:|---:|---:|
| **ESM-2 650M** *(sequence baseline)* | 0.132 | 0.339 | — | — | — |
| ESM-C 600M | 0.127 | 0.363 | — | — | — |
| VespaG | 0.112 | 0.393 | — | — | — |
| GEMME | 0.109 | 0.321 | — | — | — |
| **SaProt-650M-AF2** *(highest single-model point estimate)* | **0.153** | 0.256 | $+2.16$ vs. ESM-2 | $[-2.09, +6.40]$ | **0.295** *(not significant)* |
| ProteinMPNN (`v_48_020`) | 0.107 | 0.393 | $-2.5$ vs. ESM-2 | — | — |
| ESM-IF1 | 0.095 | 0.244 | $-3.7$ vs. ESM-2 | — | — |
| ThermoMPNN | 0.073 | **0.238** | $-5.8$ vs. ESM-2 | — | — |
| FoldX 5.1 *(separate 24-gene subsample)* | 0.055 | 0.440 | — | — | — |
| **C2 RRF** *(preregistered primary)* | 0.117 | 0.399 | **$-1.49$ vs. ESM-2** | $[-3.3, +0.3]$ | **$2.1 \times 10^{-6}$** *(non-superiority)* |
| C4 stability-first *(exploratory)* | 0.148 | 0.286 | $+1.66$ vs. ESM-2 | $[+0.2, +3.1]$ | *(fails P90, 24p, WT-anchor)* |
| **E1** *(SaProt + ESM-2)* | 0.130 | — | $-2.28$ vs. SaProt | $[-4.58, +0.02]$ | **$<0.001$** *(Holm)* |
| **E2** *(ESM-2 + ESM-IF1)* | 0.145 | — | $-0.84$ vs. SaProt | $[-4.36, +2.67]$ | **0.003** *(Holm)* |
| **E3** *(SaProt + ThermoMPNN)* | 0.118 | — | $-3.50$ vs. SaProt | $[-6.96, -0.03]$ | **$<0.001$** *(Holm)* |
| **E4** *(SaProt + ESM-IF1)* | 0.145 | — | $-0.79$ vs. SaProt | $[-4.96, +3.38]$ | **0.005** *(Holm)* |
| **E5** *(4-model RRF)* | 0.141 | — | $-1.19$ vs. SaProt | $[-4.69, +2.31]$ | **0.003** *(Holm)* |
| **E6** *(all 5 models RRF)* | 0.134 | — | $-1.93$ vs. SaProt | $[-4.72, +0.85]$ | **$<0.001$** *(Holm)* |
| **E7** *(five-paradigm RRF, exploratory)* | 0.122 | 0.310 | $-3.10$ vs. SaProt | $[-6.10, -0.23]$ | **0.036** *(wild bootstrap)* |
| **30% ThermoMPNN veto on SaProt** *(exploratory)* | 0.157 | 0.232 | $+0.32$ vs. SaProt | $[-1.43, +2.03]$ | **0.689** *(wild bootstrap)* |
| Four-paradigm simplex (50-split cross-fit) | — | — | **$+0.97$ vs. ESM-2; $-0.78$ vs. SaProt** | — | *(out-of-sample; 76% positive)* |
| Four-paradigm simplex (LOCO) | 0.139 | — | $-1.44$ vs. SaProt | — | *(transferable)* |
| Linear $\alpha$ (two-model 50/50 cross-fit) | 0.121 | — | **$+0.32$ vs. ESM-2** | — | *(out-of-sample)* |
| Linear $\alpha$ (two-model LOCO) | 0.144 | — | $+1.24$ vs. ESM-2 | — | *(transferable)* |

**Practical guidance:** For a first-round library of $B = 12\text{--}96$ variants, default to a **goal-matched single predictor**—`SaProt-650M-AF2` (structure available) or `ESM-2` (sequence only) when maximizing expected dual-positive yield ($0.153$ vs. $0.132$ at $B=24$), or `ThermoMPNN` (`ZHR@24 = 0.238`) / one-variant-per-site `ESM-2` (`ZHR@24 = 0.280`) as exploratory options when avoiding an empty plate is the top priority. FoldX 5.1 is useful as a core-stability diagnostic, not as a dual-positive ranker.

<p align="center">
  <img src="docs/figures/fig7_risk_return.png" width="820" alt="Precision-risk frontier of training-free screening strategies">
</p>

<p align="center"><em><b>Figure 7.</b> Precision–risk frontier at <i>B</i> = 24 and budget trajectories (<i>B</i> = 12–96) under the primary 14-cluster weighting. Single models span the frontier; C4 is exploratory because its nominal precision gain is not robust across cutoffs, weightings, or wild-type anchoring.</em></p>

## Repository Structure

```text
.
├── LICENSE                             # MIT License (code)
├── DATA_LICENSE                        # CC BY 4.0 License (derived benchmark & summaries)
├── THIRD_PARTY_NOTICES.md              # Upstream attributions & SHP2 non-redistribution notice
├── CITATION.cff                        # Citation metadata
├── README.md
├── environment.yml / requirements.txt  # Locked Python & external CLI versions
├── mavedb_license_manifest.csv         # Per-URN license verification across all 58 MaveDB sets
├── code/                               # Numbered scoring/statistical scripts + plotting/
│   ├── plotting/                       # Production plotting scripts (journal figures, v4)
│   ├── 15_prepare_tier3.py             # Tier 3 in vitro preparation (requires manual SHP2 download)
│   ├── 63_build_benchmark_package.py   # Assembles the 9-model 1,412,308-row benchmark matrix
│   ├── 64_build_source_data.py         # Builds the per-figure Source Data workbook (30 sheets)
│   └── ...
├── docs/figures/                       # README figure previews (Figs. 1, 7, 10)
├── data/
│   └── processed/
│       ├── paired/                     # Curated 24-protein paired abundance–activity tables (SHP2 excluded)
│       └── structure_check.csv         # Structure/isoform mapping for the 24 proteins
├── preregistration/                    # Locked protocol amendments (2026-12-03; 2026-12-19)
├── release/
│   ├── screenbench.py                    # Standalone utility for benchmark loading & evaluation
│   ├── BENCHMARK_SHA256SUMS.txt
│   └── benchmark/
│       └── SHA256SUMS.txt              # Checksums for the rebuilt 9-model score matrix
└── results/
    ├── scores/                         # Nine-model per-gene score tables (24 proteins; 222 CSVs)
    ├── aggregate/                      # Six-paradigm, Round-2 MLDE, long-chain, and Tier 3 summaries
    ├── sensitivity/                    # Cutoff, clustering, and hyperparameter sensitivity outputs
    └── *.json, *.csv                   # Processed summary statistics for main & supplementary tables
```

Raw AlphaFold2 structures (`data/raw/`), pretrained model weights (`data/models/`), and the merged score matrix (`release/benchmark/*.csv`, 1,412,308 rows: eight full-library models $\times$ 173,005 variants plus 28,268 FoldX 5.1 subsample rows) are excluded from Git tracking. Per-gene score tables are tracked under `results/scores/`; `python code/63_build_benchmark_package.py --write` rebuilds the merged matrix and checksums from them (the checksum for `model_scores.csv` is recorded in `release/BENCHMARK_SHA256SUMS.txt`).

## Environment & Software Versions

All computations were verified with the following software stack:

| Component | Version |
|---|---|
| Python / PyTorch | `3.10.20` / `2.12.0+cu130` |
| fair-esm | `2.0.0` |
| NumPy / SciPy / pandas | `1.26.3` / `1.15.3` / `2.3.3` |
| scikit-learn / matplotlib / openpyxl | `1.7.2` / `3.9.2` / `3.1.5` |
| Foldseek / MMseqs2 / ProteinMPNN | `8dc75c74` / `20.ae60e` / `v_48_020` |
| ESM-C / GEMME / VespaG / FoldX 5.1 | `esmc-600m-2024-12` / Docker `elodielaine/gemme:gemme` / v0.1.0 / 5.1 |

## Quick Reproduction Guide

### 1. Clone and set up the environment

```bash
git clone https://github.com/ZhaoZixian118/dual-objective-screen-bench.git
cd dual-objective-screen-bench

conda env create -f environment.yml
conda activate screen-bench
```

*(Alternatively, install Python packages into an existing Python 3.10 environment with `pip install -r requirements.txt`. External CLI tools `Foldseek` commit `8dc75c74` and `MMseqs2` `20.ae60e`, plus model weights, are needed only if re-running raw model inference from scratch.)*

### 2. Rebuild and verify the 9-model score matrix

The merged score matrices (`release/benchmark/*.csv`) are excluded from Git tracking. Rebuild the 1,412,308-row `model_scores.csv` (1,384,040 rows across eight full-library models plus 28,268 FoldX 5.1 paired-subsample rows) and the checksum files from the tracked per-gene tables:

```bash
python code/63_build_benchmark_package.py --write
sha256sum release/benchmark/model_scores.csv
# compare with the model_scores.csv line in release/BENCHMARK_SHA256SUMS.txt
```

### 3. Run downstream analyses and figure generation

All paths resolve relative to the repository root (or `$SCREEN_BENCH_ROOT` / `$PARETOENZ_ROOT` if overridden). Run the numbered scripts in `code/` to reproduce cluster-level inference, the preregistered four-paradigm RRF (`E1`–`E6`), the six-paradigm extension (`E7`, 30% ThermoMPNN veto, FoldX 5.1 subsample), 50/50 cross-fitting, LOCO simplex transfer, long-chain domain controls, structural burial diagnostics, and publication figures:

```bash
# Optional: rebuild per-figure Source Data workbook
python code/64_build_source_data.py
```

### 4. Optional: Manual SHP2 download for the Tier 3 *in vitro* check

Experimental measurements for the purified *in vitro* SHP2 catalytic-domain dataset ($n = 87$ single substitutions; Lee et al., 2026) are licensed under **CC-BY-NC-ND 4.0** and are **not redistributed** in this repository or its Zenodo archive. To reproduce the Tier 3 *in vitro* rank-correlation check locally:

1. Download the SHP2 dataset directly from the original OSF deposit: `https://doi.org/10.17605/OSF.IO/YGHQV`.
2. Place the downloaded file in the input location expected by `code/15_prepare_tier3.py` (or pass the path via CLI/environment variable).
3. Run:
   ```bash
   python code/15_prepare_tier3.py
   ```

All primary 24-protein benchmark analyses and figures run completely without SHP2.

<p align="center">
  <img src="docs/figures/fig10_framework.png" width="800" alt="Biophysical basis of single-model dual-objective yield and first-round decision framework">
</p>

<p align="center"><em><b>Figure 10.</b> Biophysical basis of single-model dual-objective yield and first-round decision framework. Disjoint top-ranked sets, dual-positive enrichment, buried-core diversion, and out-of-sample weight-tuning gains below the +5 pp margin summarize the mechanism; the decision guide maps screening goals to a goal-matched single model or exploratory designs.</em></p>

## Licensing & Citation

This repository uses a dual-license model (see `THIRD_PARTY_NOTICES.md` for full upstream attributions):

- **Code (`LICENSE`, MIT License):** all scripts in `code/` and `release/screenbench.py`.
- **Curated Data, Scores & Protocols (`DATA_LICENSE`, CC BY 4.0):** the 24-protein paired benchmark, the nine-model, six-paradigm score matrix (1,412,308 paired variant–model scores), processed summary tables, and the preregistration documents.
- **Third-Party Data:** all 58 MaveDB score sets were verified as `CC0` (`mavedb_license_manifest.csv`); AlphaFold DB v6 and BglB (Carlin et al., 2017) are used under CC BY 4.0; SHP2 (Lee et al., 2026, CC-BY-NC-ND 4.0) is strictly excluded from redistribution.

If you use this benchmark, score matrix, or evaluation pipeline, please cite:

```bibtex
@article{zhao2026single,
  title   = {Goal-Matched Single Models Guide Small-Budget Dual-Objective Protein Screening},
  author  = {Zhao, Zixian},
  year    = {2026},
  note    = {Code and benchmark archived at https://github.com/ZhaoZixian118/dual-objective-screen-bench and Zenodo DOI: 10.5281/zenodo.25582488}
}
```
