# Protocol amendment — four-paradigm extension (2026-12-03)

Status: locked before any new-model scoring. The 2026-11-25 primary
confirmatory analysis (C2 RRF ESM-2 + ThermoMPNN, 14 clusters, ΔDP-P@24,
one-sided H0: Δ ≥ +0.05) is unchanged and remains the only primary test.

## Scope
Add two pre-existing off-the-shelf predictors to the frozen 173,005-variant
paired benchmark:
- SaProt-650M-AF2 (AA × 3Di joint masked language model; HuggingFace
  westlake-repl/SaProt_650M_AF2).
- ESM-IF1 (GVP-Transformer geometric inverse folding; local weights
  esm_if1_gvp4_t16_142M_UR50.pt).
Optional ESMC-600M is not part of the locked analysis and will only be
reported as an exploratory add-on if scored.

## Frozen data and endpoint
- Paired variants and model-score intersection exactly as code/31_canonical.py.
- 14 clusters primary; 8 clusters and 24 proteins sensitivity.
- DP-P@24 primary endpoint; ZHR remains untested (no formal test).
- No change to the variant pool, dual-positive P80 definition, or primary
  contrast.

## Locked expanded comparisons (E1–E6)
RRF k = 60 at B = 24, within-protein percentile ranks:
E1 ESM-2 + SaProt
E2 ESM-2 + ESM-IF1
E3 SaProt + ThermoMPNN
E4 SaProt + ESM-IF1
E5 four-paradigm RRF: ESM-2 + SaProt + ESM-IF1 + ThermoMPNN
E6 all-model RRF (the four above plus ProteinMPNN)

Inference for every E1–E6 contrast:
- 14-cluster and 8-cluster wild cluster bootstrap-t (Rademacher), 10,000 draws.
- One-sided non-superiority test H0: Δ ≥ +0.05 at 14 clusters.
- Holm–Bonferroni across the six configurations.
- Four-paradigm simplex LOCO (weights on the other 13 clusters, step 0.05)
  plus 200 random 50/50 cross-fits; matched half-library α = 0 baseline.

## Scenario rules (fixed before scoring)
Let M* be the strongest single model by 14-cluster DP-P@24.
A. Universal ceiling: M* − ESM-2 < +2.5 pp (or p ≥ 0.05) and all six
   configurations max Δ < +3.0 pp with p_non-sup < 0.05.
B. Single-model jump, fusion still fails: SaProt − ESM-2 ≥ +2.5 pp with
   8-cluster and WT-anchored agreement, but every fusion < +3.0 pp and
   p_non-sup < 0.05.
C. Conditional breakthrough: at least one configuration ≥ +3.0 pp with
   Holm p < 0.05 and passing 8-cluster, P70/P80/P90, WT-anchored, and
   burial-explanation checks; ≥2 failures demote to exploratory.

## Scoring conventions
- SaProt: full-length AFDB v6 PDB → Foldseek 3Di; pLDDT < 70 → "#";
  mask AA only (token "#" + WT 3Di), sum over the 20 3Di states; score
  log P(mut) − log P(wt), higher = more favorable.
- ESM-IF1: N/CA/C coordinates, missing atoms = inf; encoder cached once per
  protein; score = sum loss(wt) − sum loss(mut), higher = more favorable.
- Six proteins > 1022 aa: SaProt 1022-aa centered window; ESM-IF1 full-length
  primary plus 1022-aa window sensitivity.

## Integrity
canonical_results.json sha256 prefix: 95db7e074dca6599
code/31_canonical.py sha256 prefix: 4288670b8ebe3ced
Locked 2026-12-03 before model inference.
