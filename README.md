# Reassessing Age-Associated Bulk Transcriptional Noise in Human Tissues: A Multi-Organ Statistical Audit of GTEx v10

Reproducible Python analysis pipeline accompanying the manuscript:

> **Saini, H. K. (2026).** *Reassessing Age-Associated Bulk Transcriptional Noise in Human Tissues: A Multi-Organ Statistical Audit of GTEx v10.* Independent Biogerontology Researcher, Jaipur, Rajasthan, India (ORCID: [0009-0000-2163-019X](https://orcid.org/0009-0000-2163-019X)).

## Overview

This repository provides all analysis and figure-generation scripts used to audit **6,904 complete-case GTEx v10 bulk RNA-seq profiles** (928 unique donors; 12 somatic human organs) across:

1. **2x2x2 Factorial Ablation** (`02_run_factorial_2x2x2.py`): crossing regression architecture (two-step residualization vs. joint simultaneous OLS + HC3), mode-of-death adjustment (`DTHHRDY`), and expression filtering (standard GTEx vs. strict well-expressed).
2. **Skewness-Robust & Permutation Calibration** (`04_run_freedman_lane_and_skew_audit.py`, `08_run_wild_bootstrap_and_categorical_age.py`): Im (2000) skewness-corrected Glejser, Koenker (1981) studentized `e^2`, Smyth (1989) Double GLM, 19,999 approximate Freedman-Lane residual permutations, median-centered Brown-Forsythe exchangeability testing, and 19,999-draw HC3-studentized Rademacher wild bootstrap.
3. **Raw Count-Based TMM-CPM, Sequencing Batch (`SMGEBTCH`), PCA Latent Factors, and Power/Spike-In Simulations** (`05_run_batch_tmm_power_audit.py`, `06_run_counts_fl_and_sim_audit.py`): head-to-head TPM vs. raw read counts (`log2[TMM-CPM + 1]`), VIF-adjusted MDES, and positive-control multiplicative heteroskedasticity spike-ins (fixed `seed = 42` + 5-replicate stability seeds).
4. **Transverse Colon Composition & Sensitivity Checks** (`03_run_sensitivity_checks.py`, `07_run_joint_and_composition_audit.py`): independent 5-gene smooth-muscle muscularis score (`MYH11, ACTA2, TAGLN, CNN1, DES`), ventilator-only (`DTHHRDY = 0`) stratification, and threshold-free UPR Mann-Whitney U testing.
5. **Publication Figures (300 DPI)** (`09_make_figures.py`): reproduces Figures 1-3.

## Software Environment

Tested on **Python 3.11.2** with:
- `numpy==2.1.3`
- `pandas==2.2.3`
- `scipy==1.15.2`
- `statsmodels==0.15.0`
- `matplotlib==3.10.1`

Install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Acquisition (Open Access)

Raw GTEx v10 matrices are not redistributed in this repository due to file size. Download the open-access files directly from the [GTEx Portal (v10)](https://gtexportal.org/home/datasets) and MSigDB, and place them under `data/gtex_v10/` as detailed in [`data/README.md`](data/README.md).

## Execution Order

```bash
python3 scripts/01_run_gtex_discovery.py
python3 scripts/02_run_factorial_2x2x2.py
python3 scripts/03_run_sensitivity_checks.py
python3 scripts/04_run_freedman_lane_and_skew_audit.py
python3 scripts/05_run_batch_tmm_power_audit.py
python3 scripts/06_run_counts_fl_and_sim_audit.py
python3 scripts/07_run_joint_and_composition_audit.py
python3 scripts/08_run_wild_bootstrap_and_categorical_age.py
python3 scripts/09_make_figures.py
```

## License

Released under the [MIT License](LICENSE).
