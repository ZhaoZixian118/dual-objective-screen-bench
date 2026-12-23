# Aggregate results — key-name mapping note

- `v10_clean_six_paradigm_fusion_stats.json` uses exploratory six-paradigm strategy keys `RRF_E2_saprot_thermo`, `RRF_E3_saprot_mpnn`, and `RRF_E5_4m` (among others); these are **not** the preregistered E2/E3/E5 definitions.
- The manuscript and its Supplementary Table S13 take preregistered `E1–E6` strictly from `four_paradigm_stats.json` (keys `E1`…`E6`); only `E7` (`RRF_E7_5p_fulllib`) and the exploratory `30% ThermoMPNN veto` row (`Veto30_saprot_thermo`) are read from the six-paradigm stats file.
- Do not map `RRF_E2_saprot_thermo` → E2, `RRF_E3_saprot_mpnn` → E3, or `RRF_E5_4m` → E5 by name when reusing the JSON.
- `longchain_calibration_diag.json` contains full-library P80 calibration diagnostics for the six long-chain domain-split ESM-IF1 controls (computed before merging/removing synonymous variants, matching `code/80_domain_split_esmif1.py` and `code/81c_v10_clean_six_paradigm_stats.py`).
- No recomputation was performed for this note (documentation only).
