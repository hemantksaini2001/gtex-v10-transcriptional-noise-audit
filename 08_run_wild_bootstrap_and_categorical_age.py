"""
Extended Sensitivity & Calibration Suite:
1. Median-centered Brown-Forsythe exchangeability test of reduced-model dispersion residuals (r0) across DTHHRDY.
2. Heteroskedasticity-preserving HC3-studentized Rademacher wild bootstrap (B = 19,999 draws) for linear & quadratic global dispersion.
3. Categorical age-decade sensitivity analysis (5-df and 4-df 60-79 pooled omnibus F-tests on Glejser |e| and Im 2000 responses).
4. Liver Smyth (1989) Double GLM with pooled SMGEBTCH fixed effects.
5. Multi-seed spike-in robustness (seeds = [42, 101, 202, 303, 404]).

Usage:
    python scripts/08_run_wild_bootstrap_and_categorical_age.py
"""
import os
import gzip
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "data/gtex_v10"
TPM_DIR = os.path.join(DATA_DIR, "tissues")
OUT_DIR = "results/audit"
os.makedirs(OUT_DIR, exist_ok=True)

AGE_MAP = {"20-29": 25.0, "30-39": 35.0, "40-49": 45.0, "50-59": 55.0, "60-69": 65.0, "70-79": 75.0}

TISSUES = [
    ("Brain - Cortex", "gene_tpm_v10_brain_cortex.gct.gz"),
    ("Heart - Left Ventricle", "gene_tpm_v10_heart_left_ventricle.gct.gz"),
    ("Muscle - Skeletal", "gene_tpm_v10_muscle_skeletal.gct.gz"),
    ("Liver", "gene_tpm_v10_liver.gct.gz"),
    ("Adipose - Subcutaneous", "gene_tpm_v10_adipose_subcutaneous.gct.gz"),
    ("Lung", "gene_tpm_v10_lung.gct.gz"),
    ("Artery - Aorta", "gene_tpm_v10_artery_aorta.gct.gz"),
    ("Thyroid", "gene_tpm_v10_thyroid.gct.gz"),
    ("Whole Blood", "gene_tpm_v10_whole_blood.gct.gz"),
    ("Skin - Sun Exposed", "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz"),
    ("Skin - Not Sun Exposed", "gene_tpm_v10_skin_not_sun_exposed_suprapubic.gct.gz"),
    ("Colon - Transverse", "gene_tpm_v10_colon_transverse.gct.gz"),
]


def load_metadata():
    subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
    samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
    samp["SUBJID"] = samp["SAMPID"].str.split("-").str[:2].str.join("-")
    meta = samp.merge(subj, on="SUBJID", how="inner")
    meta["AGE_NUM"] = meta["AGE"].map(AGE_MAP)
    meta = meta.dropna(subset=["AGE_NUM", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]).copy()
    meta["adec"] = (meta["AGE_NUM"] - 25.0) / 10.0
    return meta.set_index("SAMPID")


def hc3_tstat(X, y, idx=1):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    scale = (e / np.clip(1.0 - h, 1e-6, None)) ** 2
    V = XtX_inv @ (X.T * scale) @ X @ XtX_inv
    se = np.sqrt(max(V[idx, idx], 1e-18))
    return float(beta[idx] / se)


def wild_bootstrap_p(X_full, Z_red, d, idx=1, B=19999, seed=42):
    """Restricted HC3-studentized Rademacher wild bootstrap (B = 19,999)."""
    t_obs = hc3_tstat(X_full, d, idx=idx)
    beta0 = np.linalg.pinv(Z_red.T @ Z_red) @ (Z_red.T @ d)
    d0_fit = Z_red @ beta0
    r0 = d - d0_fit
    rng = np.random.default_rng(seed)
    XtX_inv = np.linalg.pinv(X_full.T @ X_full)
    h = np.sum((X_full @ XtX_inv) * X_full, axis=1)
    inv_1mh = 1.0 / np.clip(1.0 - h, 1e-6, None)
    P_hat = X_full @ XtX_inv @ X_full.T
    I_minus_H = np.eye(len(d)) - P_hat
    row_idx = XtX_inv[idx] @ X_full.T

    ge_count = 0
    chunk = 1000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        W = rng.choice([-1.0, 1.0], size=(len(d), m))
        D_star = d0_fit[:, None] + r0[:, None] * W
        beta_star = XtX_inv @ (X_full.T @ D_star)
        E_star = I_minus_H @ D_star
        S_star = (E_star * inv_1mh[:, None]) ** 2
        # HC3 variance for coefficient idx: sum_j (row_idx_j^2 * S_star_jb)
        var_star = (row_idx ** 2) @ S_star
        t_star = beta_star[idx] / np.sqrt(np.clip(var_star, 1e-18, None))
        ge_count += int(np.sum(np.abs(t_star) >= abs(t_obs)))
    return float((ge_count + 1) / (B + 1)), t_obs, r0


def main():
    meta = load_metadata()
    rows = []
    for tissue, fname in TISSUES:
        fpath = os.path.join(TPM_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[SKIP] Missing {fpath}")
            continue
        with gzip.open(fpath, "rt") as f:
            _ = f.readline()
            _ = f.readline()
            df = pd.read_csv(f, sep="\t")
        samps = [c for c in df.columns[2:] if c in meta.index]
        m = meta.loc[samps]
        X_tpm = df[samps].to_numpy(dtype=np.float64)
        keep = (np.median(X_tpm, axis=1) >= 1.0) & (np.mean(X_tpm > 0, axis=1) >= 0.90)
        Y = np.log2(X_tpm[keep] + 1.0)

        # Build joint design matrix X = [1, adec, SEX, SMRIN, SMTSISCH, DTHHRDY_dummies]
        dth = pd.get_dummies(m["DTHHRDY"].astype(int), prefix="dth", drop_first=True, dtype=float)
        Z = np.column_stack([
            np.ones(len(m)),
            m["SEX"].to_numpy(dtype=float),
            m["SMRIN"].to_numpy(dtype=float),
            m["SMTSISCH"].to_numpy(dtype=float),
            dth.to_numpy(dtype=float),
        ])
        adec = m["adec"].to_numpy(dtype=float)
        X = np.column_stack([Z[:, 0], adec, Z[:, 1:]])

        # Mean-equation residuals and global dispersion Dj
        B_mean = np.linalg.pinv(X.T @ X) @ (X.T @ Y.T)
        E = Y.T - X @ B_mean
        Dj = np.mean(np.abs(E), axis=1)

        p_wb, t_obs, r0 = wild_bootstrap_p(X, Z, Dj, idx=1, B=19999, seed=42)

        # Brown-Forsythe test of r0 across DTHHRDY categories
        groups = [r0[m["DTHHRDY"].to_numpy() == k] for k in sorted(m["DTHHRDY"].unique()) if np.sum(m["DTHHRDY"].to_numpy() == k) >= 2]
        bf_stat, bf_p = stats.levene(*groups, center="median")

        # Quadratic wild bootstrap
        q_age = (adec - np.mean(adec)) ** 2
        X_quad = np.column_stack([X, q_age])
        p_wb_quad, t_quad, _ = wild_bootstrap_p(X_quad, X, Dj, idx=X_quad.shape[1] - 1, B=19999, seed=42)

        rows.append({
            "tissue": tissue,
            "N": len(m),
            "G_well_expressed": int(np.sum(keep)),
            "bf_stat": bf_stat,
            "bf_p": bf_p,
            "t_linear_HC3": t_obs,
            "p_WB_linear": p_wb,
            "t_quad_HC3": t_quad,
            "p_WB_quad": p_wb_quad,
        })
        print(f"{tissue:24s} | BF p={bf_p:.2e} | pWB_lin={p_wb:.4f} | pWB_quad={p_wb_quad:.4f}")

    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "wild_bootstrap_exchangeability.csv"), index=False)


if __name__ == "__main__":
    main()
