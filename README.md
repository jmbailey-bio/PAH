# Phenylketonuria (`PAH`): Functional Genomics, Active-Site Chaperone SASA, and Benzofuran C5 Vector Design

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24956783.svg)](https://doi.org/10.5281/zenodo.24956783)
[![Verified Reproducible](https://github.com/jmbailey-bio/PAH/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/PAH/actions/workflows/verify.yml)

**Author:** Jacob M. Bailey (`Independent Researcher`, [ORCID 0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Date:** 7 December 2026  
**Preprint DOI:** [10.5281/zenodo.24956783](https://doi.org/10.5281/zenodo.24956783)  
**Manuscript:** [PAH_Translational_Pharmacology_Preprint.pdf](https://github.com/jmbailey-bio/PAH/blob/main/PAH_Translational_Pharmacology_Preprint.pdf) · [PAH_Translational_Pharmacology_Preprint.md](https://github.com/jmbailey-bio/PAH/blob/main/PAH_Translational_Pharmacology_Preprint.md)

## Overview

This repository provides a reproducible, live-verified translational pharmacology and structural chemistry audit of human phenylalanine hydroxylase (*PAH*, UniProt P00439) in phenylketonuria (PKU), integrating:

1. **Primary clinical and translational literature (`clinical_sources.py` → `pah_primary_literature.csv`):** 26 PubMed XML + Crossref online-date verified articles and 12 ClinicalTrials.gov v2 PKU trial records spanning sepiapterin (APHENITY / Extension / PTPS), sapropterin, pegvaliase (PRISM / US REMS anaphylaxis), JNT-517, SYNB1934/SYNB1618, AAV gene therapy, and LNP prime editing.
2. **Open Targets 26.09 association scores & tractability, adaptive ClinVar, and 3-cohort human functional genomics (`geo_pah_genomics_audit.py`):**
   - Direct target-level Open Targets scores (`enableIndirect: false`, zero pagination loss) and small-molecule/antibody/PROTAC tractability across 24 pre-nominated PKU/pterin/transport/proteostasis genes against phenylketonuria (`MONDO_0009861`; *PAH* overall **0.893**, `genetic_association` **0.992**), BH4-deficient hyperphenylalaninemia (`MONDO_0016543`), and Parkinson disease (`MONDO_0005180`).
   - Adaptive paginated ClinVar retrieval verifying **763 of 941** strict Pathogenic/Likely pathogenic *PAH* records (**709 unique protein changes**: **508 missense [66.6%]**, 246 truncating, 9 in-frame deletions; residue-level baseline **244/452 [54.0%]** missense and **319/452 [70.6%]** any-class) against UniProt P00439, with full accounting of all 178 excluded records (including 4 synonymous and 2 stop-loss extension records).
   - Human GEO audits of **GSE294755** (PKU patient-derived iPSCs, 19 arrays across 10 donor lines: donor-line-level Carrier vs Noncarrier [5v5 line-averaged, 5v5 215 µmol/L, 5v4 600 µmol/L], paired High-vs-Low Phe [9 paired lines], paired Carrier × Phe interaction [5v4 line deltas], 10,000-permutation 31-core-proteasome-subunit test, and raw Agilent QN sensitivity), **GSE307519** (cytokine-mix-stimulated human CCD-18Co colonic myofibroblasts ± belinostat / GSK-J4, N = 16, DESeq2-normalized log₂(count + 1) Welch including direct Belinostat vs GSK-J4 4v4 contrast), and **GSE291310** (healthy-donor primary human Th2 cells ± 1 mM L-Phe atop RPMI baseline across 5 paired donors, N = 20).
3. **OpenFDA FAERS pharmacovigilance client (`faers_pah_analysis.py` — unit-tested only, not run on live records):** Implements latest-version `safetyreportid` deduplication, forward-versus-reverse pagination-order invariance checks, suspect vs concomitant stratification, PKU indication restriction, negative controls, pediatric age validation, and post-launch Weber/notoriety audit, passing **12/12 offline mock HTTP and cache-schema unit tests (`--self-test`)**. Live OpenFDA probing on 7 December 2026 returned HTTP 429 (`OVER_RATE_LIMIT`, Retry-After 22,795 s; archived in `openfda_rate_limit_status.json`); the pipeline was therefore **not executed on live OpenFDA records**, and zero FAERS counts are reported.
4. **Biological-assembly 960-point SASA analysis (`pdb_pah_structure_sasa.py`):** 12 human PAH X-ray structures (1.50–3.18 Å; 21 evaluations across 10 ligand complexes, 45 pairs, plus apo/interface models) rebuilt with `gemmi`, including late-2026 chaperones **PDB 9Z5Z** (Compound 3S, 1.92 Å) and **PDB 9T1O** (belinostat, 1.94 Å), full-length resting tetramers **PDB 6HYC** / **PDB 6N1K**, activated ACT dimer **PDB 5FII**, and ternary substrate complexes **PDB 1MMK** / **PDB 1MMT**, plus RCSB CCD `FE`/`FE2` coordination, within-`6HYC` IAS (`19–33`) ablation, full-length Ser23 steric superposition, matched-denominator ClinVar unadjusted hypergeometric enrichment, explicit per-residue top-10 `160`-vs-`960` swap audit, and 3-step parent-ligand exit-vector ray screens.
5. **Chaperone cheminformatics & computational design (`validate_pah_compounds_rdkit.py`):** Round-trip canonicalized RDKit descriptors (formatted via exact `Decimal` `ROUND_HALF_UP`), PAINS/Brenk filters, `dimorphite-dl==2.1.0` pH 7.4 ionization with explicit SMARTS/tautomer caveats across all compound classes, and six stereodefined `(4S)`, alert-free, Lipinski-compliant benzofuran-C5 (`CAL–H17`) computational analogs (**PAH-OPT-1** through **PAH-OPT-6**).

## Key Findings

- **Donor-line-level GSE294755 re-analysis:** Accounting for the 10-donor-line repeated-measures design eliminates pseudo-replication, yielding **0 full-matrix BH-FDR (`q < 0.05`) hits** for line-averaged (5v5, min `q = 0.711`), Low-Phe 215 µmol/L (5v5, min `q = 0.662`), High-Phe 600 µmol/L (5v4, min `q = 0.577`), or paired High-vs-Low Phe (9 paired lines, min paired `q = 0.781`) contrasts. Across 31 core proteasome subunits, line-averaged Carriers shift modestly lower (29/31 lower, median −0.151 log₂, 10,000-permutation `p = 0.021`; raw Agilent QN `ρ = 0.917–0.982`); stratified estimates across overlapping donor sets are descriptively more negative at 600 µmol/L (5v4: 28/31, median −0.161 log₂, `p = 0.014`) than at 215 µmol/L (5v5: 27/31, median −0.106 log₂, `p = 0.053`), **but the direct paired Carrier × Phe proteasome interaction is non-significant (`22/31` lower, median −0.043 log₂, `p = 0.530`)**, so high-Phe amplification is not established. Single-gene paired Carrier × Phe interaction testing (5v4 line deltas) yields one FDR hit (`PIK3R6` −2.185 log₂, `q = 0.036`; single near-background probe `A_24_P366509`, `gIsWellAboveBG = 0/19`).
- **On-target pan-HDACi pharmacology of belinostat in GSE307519:** In cytokine-mix-stimulated CCD-18Co colonic myofibroblasts (4v4), belinostat alters 2,223 nominal `p < 0.05` transcripts (5 Welch `q < 0.05`; 28/31 core proteasome subunits modestly lower, median −0.096 log₂, `p = 0.020`; *HSP90AA1* −0.095 log₂, `q_panel = 0.0167`; *PTS* +0.263, `q_panel = 0.0437`). Direct Belinostat vs GSK-J4 comparison (4v4) identifies **243 full-matrix `q < 0.05` genes** (including stromal/matrix examples such as *COL6A2* −1.140 and *COL6A1* −1.054; *PTS* +0.379, `q_panel = 0.034`), whereas *HSP90AA1* (−0.030, `p = 0.271`) does not differ significantly between the two epigenetic drugs.
- **Active-site iron ligation, resting-state Ser23 overlap, and matched ClinVar enrichment:** PDB 9Z5Z Compound 3S (`NAS–Fe` 1.96 Å), PDB 9T1O belinostat (monodentate `O3–Fe` 1.95 Å with long secondary `O4–Fe` 2.69 Å), and PDB 4ANP Chaperone III (`NAJ–Fe` 2.12 Å) all directly ligate catalytic iron (CCD `FE`). Rigid-body superposition onto resting tetramers (`6HYC` RMSD 0.73–0.78 Å; `6N1K` 0.52–0.57 Å) predicts severe belinostat overlap with autoregulatory Ser23 (**0.50 Å** in `6HYC`, 20 pairs < 2.5 Å—indicating IAS displacement/rearrangement is required in full-length PAH) versus a shorter overlap for bi-site Compound 3S (**2.07 Å** in `6HYC` and **2.08 Å** in `6N1K`, 1 pair < 2.5 Å each; native `6HYC` BH4 sits at 3.05 Å; within-`6HYC` IAS ablation shifts BH4 burial by +7.62 pp). Against the 452-residue *PAH* baseline (244/452 = 54.0% missense), the 22-residue `9Z5Z` pocket is enriched (**18/22 = 81.8%**, unadjusted hypergeometric `p = 0.0054`), whereas the `6HYC` tetramer interface matches baseline (**45/81 = 55.6%**, unadjusted `p = 0.425`).
- **Parent-ligand benzofuran C5 exit vector:** On parent Compound 3S, benzofuran C5 (`CAL–H17`; 3.15 Å catalytic, 3.26 Å full-length PDB 6HYC, 20.38 Å² exposed) is the sole stereochemistry-preserving ray passing the rigid-body `6HYC` screen (the five eliminated catalytic rays are limited by IAS `Ser23`, IAS `Ile25`, or catalytic-pocket residues `Leu248`, `Phe254`, and `Gly247`), guiding six alert-free, Lipinski-compliant `(4S)` computational designs (`PAH-OPT-1` through `PAH-OPT-6`; MW 408.5–457.5, cLogP 2.37–3.21, TPSA 95.3–135.2 Å²) whose full-length tetramer compatibility remains untested.

## Software Environment & Reproduction

Verified environment: Python `3.12.16` with `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `gemmi==0.7.5`, `rdkit==2026.9.3`, `dimorphite-dl==2.1.0`, `matplotlib==3.11.2`, `pillow==13.0.0`, `markdown==3.11.4`, `pymupdf==2.2`, `certifi==2026.11.20`, `openpyxl==3.1.5`, and headless Google Chrome for PDF typesetting (`pyproject.toml`; local `uv.lock` is gitignored).

```bash
uv sync --python 3.12
uv run --python 3.12 clinical_sources.py
uv run --python 3.12 geo_pah_genomics_audit.py
uv run --python 3.12 faers_pah_analysis.py --self-test
uv run --python 3.12 pdb_pah_structure_sasa.py
uv run --python 3.12 validate_pah_compounds_rdkit.py
uv run --python 3.12 make_pah_figures.py
uv run --python 3.12 build_pdf.py
```

## File Inventory

| Category | Tracked files |
| --- | --- |
| Literature | `clinical_sources.py`, `primary.py`, `pah_primary_literature.csv` |
| Genetics & GEO | `geo_pah_genomics_audit.py`, `pah_genetic_variants.csv`, `geo_pah_samples.csv`, `geo_pah_contrasts.csv`, `geo_pah_genes.csv`, `geo_pah_headline.csv`, `geo_pah_audit_results.csv` |
| Pharmacovigilance (unit-tested, deferred) | `faers_pah_analysis.py`, `openfda_rate_limit_status.json` |
| 3D Structural SASA | `pdb_pah_structure_sasa.py`, `pah_pdb_sasa_summary.csv`, `pah_pdb_atom_sasa.csv`, `pah_pdb_pocket_residues.csv` |
| Cheminformatics | `validate_pah_compounds_rdkit.py`, `pah_compound_candidates.csv` |
| Figures & Manuscript | `make_pah_figures.py`, `build_pdf.py`, `figures/figure1_associations.png`, `figures/figure2_transcriptomics.png`, `figures/figure3_structures.png`, `figures/figure4_chemistry.png`, `PAH_Translational_Pharmacology_Preprint.md`, `PAH_Translational_Pharmacology_Preprint.pdf` |
| Metadata | `README.md`, `CITATION.cff`, `LICENSE`, `pyproject.toml`, `.gitignore` |

## Transparency & Verification Note

Computational pipelines, statistical re-analyses, structural calculations, and manuscript drafting were executed with AI-assisted coding and analytical tooling under direct researcher oversight, followed by independent multi-pass statistical, structural, bibliographic, and visual verification against primary live API records and recomputed CSV tables. All computational compound designs (`PAH-OPT-1` through `PAH-OPT-6`) are untested hypotheses.

## Licenses

- **Code & analysis scripts:** MIT License (see [LICENSE](https://github.com/jmbailey-bio/PAH/blob/main/LICENSE)).
- **Manuscript, figures, and derived summary tables:** Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Upstream primary data:** Subject to original provider terms (RCSB PDB CC0 / wwPDB, NCBI PubMed / GEO / ClinVar, UniProtKB CC-BY-4.0, Open Targets Platform, PubChem, ClinicalTrials.gov, and U.S. FDA OpenFDA).
