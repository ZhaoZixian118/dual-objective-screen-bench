# Protocol Amendment v10.0 (Path B Dry-Lab Reinforcement)
- Baseline locked commit / release: v9.8.8 (2026-12-19)
- Pre-specified additions prior to evaluating new model scores:
  1. Tier 3 completion: SaProt-650M-AF2 & ESM-IF1 on BglB (2JIE chain A, offset +3, crystal B-factor unmasked) and SHP2 (AF-Q06124, offset 0, pLDDT<70 masked; per-variant outputs local-only under CC-BY-NC-ND 4.0).
  2. Paradigm expansion (4 -> 6 paradigms): ESM-C 600M (native 2,048-token MLM), GEMME & VespaG (MSA/evolutionary coupling), FoldX 5 (two-tier physics force field: Tier A full scan on 15 proteins <=700 aa; Tier B top-200 union + 500 stratified controls on 9 proteins >700 aa).
  3. Long-chain (>1,022 aa) intact-domain ESM-IF1 control: pLDDT<70 + PAE<=12 A + UniProt catalytic domain protection across EGFR, ERBB2, MET, RET, SOS1, SOS2.
  4. Round-2 embedding MLDE: strictly leak-free (Round-1-only scaling/PCA/target z-score) Hsu-style Ridge (analytic SVD LOOCV, 13 alphas in [1e-2, 1e4]) and Matérn-5/2 2-target GP (EHVI, Joint-P, UCB) across greedy_topB & diverse_one_per_site and B in {24, 48, 96}.
  5. Extended fusion & inference: Rank-Product, asymmetric stability tail-veto (q in {10%, 20%, 30%}), SaProt + C1/C3/C4, non-superiority margin sweep delta in {+1..+5} pp (Holm-adjusted), and 14-cluster LOCO audit.
