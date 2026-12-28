# GTEx v10 Bulk Transcriptional Noise Audit

Analysis scripts and supplementary data workbook for:

> **Saini, H. K. (2026).** *Reassessing Age-Associated Bulk Transcriptional Noise in Human Tissues: A Multi-Organ Statistical Audit of GTEx v10.* Independent Biogerontology Researcher, Jaipur, Rajasthan, India (ORCID: [0009-0000-2163-019X](https://orcid.org/0009-0000-2163-019X)).

## What this repo covers

The scripts below analyze **6,904 complete-case GTEx v10 bulk RNA-seq samples** from 928 donors across 12 somatic tissues (standard `SMAFRZE = RNASEQ` freeze; no LCM samples):

1. `scripts/01_run_gtex_discovery.py` - Initial bulk screen, UPR overlap check, and 400-gene decade-binned exploratory Shannon entropy (`S11`).
2. `scripts/02_run_factorial_2x2x2.py` - 2x2x2 factorial ablation crossing two-step vs. joint OLS (HC3), `DTHHRDY` adjustment, and baseline vs. strict well-expressed TPM filtering (`S1`, `S2`).
3. `scripts/03_run_sensitivity_checks.py` - Naive two-step sensitivity checks (`+DTHHRDY`, `+SMGEBTCH`) and cross-organ histone/pseudogene artifact screen.
4. `scripts/04_run_freedman_lane_and_skew_audit.py` - Im (2000) skewness-corrected Glejser, Koenker (1981) studentized `e^2`, Smyth (1989) Double GLM, and 19,999 Freedman-Lane residual permutations (`S4`).
5. `scripts/05_run_batch_tmm_power_audit.py` - Batch (`SMGEBTCH`), TMM scaling, top-10 PCs, full-precision `VIF_age`, effective sample size (`N_eff`), and 80%-power genome-wide MDES (`S5`).
6. `scripts/06_run_counts_fl_and_sim_audit.py` - Raw-count `log2(TMM-CPM + 1)` audit (`S6`), per-gene Freedman-Lane (`B = 19,999`), and multi-`gamma` (0.25, 0.35, 0.50) spike-in power and empirical FDP benchmarks (`S7`).
7. `scripts/07_run_joint_and_composition_audit.py` - Strict joint OLS audit, histone/pseudogene expression check (`S8`), and Transverse Colon 5-gene muscularis adjustment (`399 -> 0`, `S3`).
8. `scripts/08_run_wild_bootstrap_and_categorical_age.py` - Brown-Forsythe exchangeability test, 19,999 HC3-studentized Rademacher wild bootstrap, and 12-organ categorical age-decade F-tests (`S9`).
9. `scripts/09_run_colon_negcontrols_and_noncolon_composition.py` - 3-arm 50-draw negative controls in Transverse Colon (`seed = 2026`) and 5-organ non-colon cell-type composition checks (`S10`).
10. `scripts/10_run_effect_size_distributions.py` - Threshold-free `|beta_std|` quantiles across all 169,347 non-colon tests and Colon (`S12`).
11. `scripts/11_make_figures.py` - Generates Figures 1 to 5 at 300 DPI in `results/figures/`.
12. `scripts/12_build_supplementary_excel.py` - Verifies the bundled 13-sheet workbook `supplementary/Saini_2026_GTEx_v10_Supplementary_Data.xlsx` (`README_Overview` + `S1` to `S12`, 623 formulas).

## Running the pipeline

```bash
pip install -r requirements.txt
```

Download the open-access GTEx v10 TPM/read matrices and metadata into `data/gtex_v10/` (file list in `data/README.md`), then run scripts `01` through `12` in order:

```bash
python3 scripts/01_run_gtex_discovery.py
python3 scripts/02_run_factorial_2x2x2.py
# ... through scripts/11_make_figures.py
python3 scripts/12_build_supplementary_excel.py
```

## License

MIT License (see `LICENSE`).
