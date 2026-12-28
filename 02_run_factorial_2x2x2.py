"""2x2x2 factorial ablation: regression design, DTHHRDY adjustment, and TPM filtering (S1, S2)."""
import os, glob, gzip, time
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "data/gtex_v10"
OUT_CSV = "results/audit/factorial_2x2x2_ablation.csv"
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

TISSUE_MAP = {
    "gene_tpm_v10_brain_cortex.gct.gz": "Brain - Cortex",
    "gene_tpm_v10_heart_left_ventricle.gct.gz": "Heart - Left Ventricle",
    "gene_tpm_v10_muscle_skeletal.gct.gz": "Muscle - Skeletal",
    "gene_tpm_v10_liver.gct.gz": "Liver",
    "gene_tpm_v10_adipose_subcutaneous.gct.gz": "Adipose - Subcutaneous",
    "gene_tpm_v10_lung.gct.gz": "Lung",
    "gene_tpm_v10_artery_aorta.gct.gz": "Artery - Aorta",
    "gene_tpm_v10_thyroid.gct.gz": "Thyroid",
    "gene_tpm_v10_whole_blood.gct.gz": "Whole Blood",
    "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz": "Skin - Sun Exposed",
    "gene_tpm_v10_skin_not_sun_exposed_suprapubic.gct.gz": "Skin - Not Sun Exposed",
    "gene_tpm_v10_colon_transverse.gct.gz": "Colon - Transverse",
}

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out

def vectorized_ols_hc3(X, Y, col_idx=1):
    """
    X: (N, K), Y: (N, G). Returns beta, t_hc3, p_hc3 for col_idx, and residuals E (N, G).
    Exact algebraic match to statsmodels OLS(..., cov_type='HC3').
    """
    N, K = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    P = XtX_inv @ X.T          # (K, N)
    B = P @ Y                  # (K, G)
    E = Y - X @ B              # (N, G)
    # Leverage h_i = diag(X (X'X)^-1 X')
    h = np.sum((X @ XtX_inv) * X, axis=1)  # (N,)
    denom = np.maximum(1.0 - h, 1e-12)
    # Row col_idx of (X'X)^-1 X' is P[col_idx, :] (N,)
    w = P[col_idx, :]          # (N,)
    # HC3 variance of beta[col_idx]: sum_i w_i^2 * (e_i / (1 - h_i))^2
    u = (w / denom)[:, None]   # (N, 1)
    var_b = np.sum((u * E) ** 2, axis=0)   # (G,)
    se = np.sqrt(np.maximum(var_b, 1e-30))
    beta = B[col_idx, :]
    t_stat = beta / se
    # Match statsmodels normal/t df = N - K (two-sided t)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=N - K)
    return beta, t_stat, p_val, E

def run_arm(Y, age_dec, cov_mat, mode):
    """
    mode == 'twostep':
      Stage 1: residualize Y on [1, cov_mat] -> R
      Stage 2 mean: R ~ [1, age_dec] (HC3) -> p_mean, E
      Stage 2 noise: |E| ~ [1, age_dec] (HC3) -> p_noise
    mode == 'joint':
      Mean: Y ~ [1, age_dec, cov_mat] (HC3) -> p_mean, E
      Noise: |E| ~ [1, age_dec, cov_mat] (HC3) -> p_noise
    """
    N = Y.shape[0]
    ones = np.ones((N, 1), dtype=np.float64)
    if mode == "twostep":
        Xc = np.hstack([ones, cov_mat])
        # Stage 1 residuals
        P1 = np.linalg.inv(Xc.T @ Xc) @ Xc.T
        R = Y - Xc @ (P1 @ Y)
        Xa = np.hstack([ones, age_dec[:, None]])
        _, _, p_mean, E = vectorized_ols_hc3(Xa, R, col_idx=1)
        _, _, p_noise, _ = vectorized_ols_hc3(Xa, np.abs(E), col_idx=1)
    else:
        Xj = np.hstack([ones, age_dec[:, None], cov_mat])
        _, _, p_mean, E = vectorized_ols_hc3(Xj, Y, col_idx=1)
        _, _, p_noise, _ = vectorized_ols_hc3(Xj, np.abs(E), col_idx=1)

    q_mean = bh_fdr(p_mean)
    q_noise = bh_fdr(p_noise)
    sig_m = q_mean < 0.05
    sig_n = q_noise < 0.05
    pn = int(np.sum(sig_n & (~sig_m)))
    conc = int(np.sum(sig_n & sig_m))
    pm = int(np.sum(sig_m & (~sig_n)))
    tot_n = int(np.sum(sig_n))
    return pn, conc, tot_n, pm

def main():
    t0 = time.time()
    subj = pd.read_csv(f"{DATA_DIR}/GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt", sep="\t")
    samp = pd.read_csv(f"{DATA_DIR}/GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt", sep="\t", low_memory=False)
    age_map = {"20-29": 25, "30-39": 35, "40-49": 45, "50-59": 55, "60-69": 65, "70-79": 75}

    rows = []
    for fname, tname in TISSUE_MAP.items():
        path = os.path.join(DATA_DIR, "tissues", fname)
        # Load header and matrix
        with gzip.open(path, "rt") as f:
            _ = f.readline(); _ = f.readline()
            header = f.readline().strip().split("\t")
        sample_ids = header[2:]
        meta = pd.DataFrame({"SAMPID": sample_ids})
        meta["SUBJID"] = meta["SAMPID"].apply(lambda x: "-".join(x.split("-")[:2]))
        meta = meta.merge(samp[["SAMPID", "SMRIN", "SMTSISCH"]], on="SAMPID", how="left")
        meta = meta.merge(subj[["SUBJID", "AGE", "SEX", "DTHHRDY"]], on="SUBJID", how="left")
        keep_mask = meta[["AGE", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]].notna().all(axis=1).values
        cc = meta.loc[keep_mask].reset_index(drop=True)
        N = len(cc)

        # Read TPM numeric matrix (genes x samples)
        usecols = [i + 2 for i, k in enumerate(keep_mask) if k]
        tpm_df = pd.read_csv(path, sep="\t", skiprows=2, usecols=usecols, dtype=np.float32)
        M = tpm_df.values  # (G_raw, N)

        # Two expression filter masks
        std_mask = (np.mean(M >= 0.1, axis=1) >= 0.20)
        well_mask = (np.median(M, axis=1) >= 1.0) & (np.mean(M > 0.0, axis=1) >= 0.90)

        Y_std = np.log2(M[std_mask].T.astype(np.float64) + 1.0)
        Y_well = np.log2(M[well_mask].T.astype(np.float64) + 1.0)

        age_dec = (cc["AGE"].map(age_map).values.astype(np.float64) - 25.0) / 10.0
        sex = (cc["SEX"].values.astype(np.float64) - 1.0)[:, None]
        smrin = cc["SMRIN"].values.astype(np.float64)[:, None]
        smtsisch = cc["SMTSISCH"].values.astype(np.float64)[:, None]
        cov_base = np.hstack([sex, smrin, smtsisch])

        dth = cc["DTHHRDY"].astype(int).values
        dth_dummies = np.column_stack([(dth == k).astype(np.float64) for k in [1, 2, 3, 4]])
        # Drop any all-zero dummy column if a category is absent in a tissue
        dth_dummies = dth_dummies[:, dth_dummies.sum(axis=0) > 0]
        cov_dth = np.hstack([cov_base, dth_dummies])

        arms = [
            ("Two-Step", "No",  "Standard",      "twostep", cov_base, Y_std),
            ("Two-Step", "No",  "Well-Expressed","twostep", cov_base, Y_well),
            ("Two-Step", "Yes", "Standard",      "twostep", cov_dth,  Y_std),
            ("Two-Step", "Yes", "Well-Expressed","twostep", cov_dth,  Y_well),
            ("Joint",    "No",  "Standard",      "joint",   cov_base, Y_std),
            ("Joint",    "No",  "Well-Expressed","joint",   cov_base, Y_well),
            ("Joint",    "Yes", "Standard",      "joint",   cov_dth,  Y_std),
            ("Joint",    "Yes", "Well-Expressed","joint",   cov_dth,  Y_well),
        ]

        for model_lbl, dth_lbl, filt_lbl, mode, cmat, Ymat in arms:
            pn, conc, tot_n, pm = run_arm(Ymat, age_dec, cmat, mode)
            rows.append({
                "tissue": tname, "N": N, "G": Ymat.shape[1],
                "model": model_lbl, "dthhrdy": dth_lbl, "filter": filt_lbl,
                "pure_noise": pn, "concordant": conc, "total_noise": tot_n, "pure_mean": pm,
            })
        print(f"Done {tname} (N={N}) in {time.time()-t0:.1f}s")

    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV} ({len(res)} rows)")

    # Print clean 8-arm summary across the 11 non-colon organs + Transverse Colon
    non_colon = res[res["tissue"] != "Colon - Transverse"]
    colon = res[res["tissue"] == "Colon - Transverse"]

    print("\n=== 2x2x2 FACTORIAL ABLATION SUMMARY (11 NON-COLON ORGANS vs COLON - TRANSVERSE) ===")
    summary_rows = []
    for (m, d, f), grp in non_colon.groupby(["model", "dthhrdy", "filter"], sort=False):
        c_row = colon[(colon["model"] == m) & (colon["dthhrdy"] == d) & (colon["filter"] == f)].iloc[0]
        summary_rows.append({
            "Model": m, "DTHHRDY": d, "Filter": f,
            "11_Organs_Med_TotNoise": int(grp["total_noise"].median()),
            "11_Organs_Sum_TotNoise": int(grp["total_noise"].sum()),
            "11_Organs_Sum_PureNoise": int(grp["pure_noise"].sum()),
            "WholeBlood_TotNoise": int(grp[grp["tissue"] == "Whole Blood"]["total_noise"].iloc[0]),
            "Lung_TotNoise": int(grp[grp["tissue"] == "Lung"]["total_noise"].iloc[0]),
            "Muscle_TotNoise": int(grp[grp["tissue"] == "Muscle - Skeletal"]["total_noise"].iloc[0]),
            "Colon_TotNoise": int(c_row["total_noise"]),
            "Colon_PureNoise": int(c_row["pure_noise"]),
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))

if __name__ == "__main__":
    main()
