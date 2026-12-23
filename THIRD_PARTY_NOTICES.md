# Third-Party Data & Model Notices

This file documents the upstream provenance, licenses, and redistribution boundaries for all external datasets and pretrained models referenced by **dual-objective-screen-bench**.

---

## 1. External Datasets

### MaveDB Deep Mutational Scanning Score Sets (58 URNs)
- **Source:** [MaveDB](https://www.mavedb.org) (retrieved `2026-11-25`), comprising 48 paired abundance and functional activity score sets across 24 human proteins (7 Tier 1 enzymes + 17 Tier 2 MAPK-pathway genes) plus 10 HSP90-inhibition and vehicle abundance score sets.
- **License Verification:** All 58 score sets were verified via the MaveDB REST API (`https://api.mavedb.org/api/v1/score-sets/<urn>`) to carry **`CC0 1.0`** licenses. The per-URN verification table is recorded in `mavedb_license_manifest.csv`.
- **Redistribution:** Raw MaveDB downloads (`data/raw/`) are excluded from this repository. Curated paired tables (`data/processed/paired/`) and derived summary statistics are distributed under **CC BY 4.0** (`DATA_LICENSE`) with attribution to the original experimental studies listed in Supplementary Tables 7 and 10 (including Simon et al., 2026, bioRxiv `10.64898/2026.10.04.756099` for the Tier 2 MAPK LABEL-seq atlas).

### AlphaFold Protein Structure Database (Release v6)
- **Source:** DeepMind / EMBL-EBI [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk), release v6 (including KRAS isoform 2B, `P01116-2`).
- **License:** **CC BY 4.0**.
- **Redistribution:** Raw PDB/mmCIF structure files (`data/raw/`) are excluded from this repository and can be retrieved directly from AlphaFold DB v6 using the UniProt accessions documented in the benchmark metadata. Derived structural descriptors (10 Å C$\alpha$ contact counts, pLDDT) and model scores are released under **CC BY 4.0**.
- **References:** Jumper et al. (*Nature* 2021); Varadi et al. (*Nucleic Acids Res.* 2024); Bertoni et al. (*Nucleic Acids Res.* 2026).

### BglB Purified *In Vitro* Dataset (Tier 3 External Check)
- **Source:** Carlin et al., *PLOS ONE* (2017) ($n = 78$ paired $T_m$ and $k_{\text{cat}}/K_M$ measurements).
- **License:** **CC BY 4.0**.
- **Redistribution:** Not bundled in the 24-protein main benchmark matrix; reproduced via `code/15_prepare_tier3.py` with full citation to Carlin et al. (2017).

### SHP2 Purified *In Vitro* Dataset (Tier 3 External Check — STRICTLY EXCLUDED)
- **Source:** Lee et al., *bioRxiv* (2026), `10.64898/2026.03.30.715055`; OSF repository `https://doi.org/10.17605/OSF.IO/YGHQV` ($n = 87$ catalytic-domain variants; 79 shared with PTPN11).
- **License:** **CC-BY-NC-ND 4.0** (NonCommercial–NoDerivatives).
- **Non-Redistribution Notice:** In strict compliance with the CC-BY-NC-ND 4.0 license, **no SHP2 experimental measurements, paired variant tables, or per-variant score rows are redistributed** in this GitHub repository, its Git history, or the Zenodo archive. Only the local preparation script (`code/15_prepare_tier3.py`) and download instructions are provided so users can obtain the dataset directly from OSF.

### MegaScale Stability Dataset (Homology Audit Reference Only)
- **Source:** Tsuboyama et al., *Nature* (2023) (298 protein domains).
- **Redistribution:** No MegaScale sequences, structures, or experimental stability values are redistributed. Only the MMseqs2 $24 \times 298$ sequence-homology audit script and aggregate match summary (flagging `GRB2` SH3 homology) are included.

---

## 2. Pretrained Models & External Tools

Model weights (`data/models/`, ~6.5 GB) are **not** redistributed in this repository or on Zenodo. Users re-running inference from scratch must obtain each model from its official distribution under its respective license:

| Model / Tool | Version / Release | Upstream Source & License |
|---|---|---|
| **ESM-2 650M** | `fair-esm 2.0.0` | Meta AI Research (`facebookresearch/esm`, MIT License) |
| **ESM-IF1** | `fair-esm 2.0.0` | Meta AI Research (`facebookresearch/esm`, MIT License) |
| **ProteinMPNN** | `v_48_020` | Baker Lab (`dauparas/ProteinMPNN`, MIT License) |
| **ThermoMPNN** | Official release | Kuhlman Lab (`Kuhlman-Lab/ThermoMPNN`, MIT License) |
| **SaProt-650M-AF2** | Hugging Face release | Westlake University (`westlake-repl/SaProt`, MIT License) |
| **ESM-C 600M** | `esmc-600m-2024-12` | EvolutionaryScale (`esm` package; upstream model license) |
| **GEMME** | Docker `elodielaine/gemme:gemme` | Laine Lab (`elodielaine/GEMME`; upstream license) |
| **VespaG** | v0.1.0 (`esm2.pt` FNN head) | VespaG upstream release (upstream license) |
| **FoldX 5.1** | `foldx_1_20270131` | Centre for Genomic Regulation (academic license; not redistributed) |
| **Foldseek** | commit `8dc75c74` | Steinegger Lab (`steineggerlab/foldseek`, GPL-3.0) |
| **MMseqs2** | `20.ae60e` | Steinegger Lab (`soedinglab/MMseqs2`, GPL-3.0) |
