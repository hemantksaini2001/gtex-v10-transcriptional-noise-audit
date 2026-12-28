"""Batch (SMGEBTCH), TMM, 10-PC sensitivity, full-precision VIF_age, N_eff, and MDES power audit (S5)."""
import os, gzip, time
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = "data/gtex_v10"
TISSUE_DIR = os.path.join(DATA_DIR, "tissues")
OUT_DIR = "results/audit"
os.makedirs(OUT_DIR, exist_ok=True)

AGE_MAP = {"20-29": 25.0, "30-39": 35.0, "40-49": 45.0, "50-59": 55.0, "60-69": 65.0, "70-79": 75.0}

TISSUE_FILES = [
    ("Brain - Cortex", "gene_tpm_v10_brain_cortex.gct.gz"),
    ("Heart - Left Ventricle", "gene_tpm_v10_heart_left_ventricle.gct.gz"),
    ("Muscle - Skeletal", "gene_tpm_v10_muscle_skeletal.gct.gz"),
    ("Liver", "gene_tpm_v10_liver.gct.gz"),
    ("Adipose - Subcutaneous", "gene_tpm_v10_adipose_subcutaneous.gct.gz"),
    ("Lung", "gene_tpm_v10_lung.gct.gz"),
    ("Artery - Aorta", "gene_tpm_v10_artery_aorta.gct.gz"),
    ("Thyroid", "gene_tpm_v10_thyroid.gct.gz"),
    ("Whole Blood", "gene_tpm_v10_whole_blood.gct.gz"),
    ("Skin - Sun Exposed (Lower leg)", "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz"),
    ("Skin - Not Sun Exposed (Suprapubic)", "gene_tpm_v10_skin_not_sun_exposed_suprapubic.gct.gz"),
    ("Colon - Transverse", "gene_tpm_v10_colon_transverse.gct.gz"),
]

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q
    return out

def tmm_scale_tpm(mat_g_by_n):
    """
    Robinson & Oshlack (2010) TMM composition scaling factors applied to TPM matrix (G x N):
    Trims top/bottom 30% of log2 fold-changes (M) and top/bottom 5% of mean log2 expression (A)
    against the median-sample reference, returning TMM-rescaled TPM matrix.
    """
    # Reference sample: sample whose 75th percentile is closest to mean 75th percentile
    q75 = np.percentile(mat_g_by_n, 75, axis=0)
    ref_idx = int(np.argmin(np.abs(q75 - np.mean(q75))))
    ref = mat_g_by_n[:, ref_idx]
    factors = np.ones(mat_g_by_n.shape[1], dtype=np.float64)
    for j in range(mat_g_by_n.shape[1]):
        if j == ref_idx:
            continue
        obs = mat_g_by_n[:, j]
        valid = (obs > 0) & (ref > 0)
        if np.sum(valid) < 50:
            continue
        M = np.log2(obs[valid] / ref[valid])
        A = 0.5 * np.log2(obs[valid] * ref[valid])
        lo_m, hi_m = np.percentile(M, [30, 70])
        lo_a, hi_a = np.percentile(A, [5, 95])
        keep = (M >= lo_m) & (M <= hi_m) & (A >= lo_a) & (A <= hi_a)
        if np.sum(keep) < 20:
            keep = np.ones_like(M, dtype=bool)
        factors[j] = 2.0 ** np.mean(M[keep])
    # Center geometric mean of factors to 1.0
    factors = factors / np.exp(np.mean(np.log(factors)))
    return mat_g_by_n / factors[None, :]

def ols_hc3_batch(X, Y, col_idx=1):
    """Vectorized OLS with HC3 SEs using pseudoinverse/ridge-safe QR for full-rank X."""
    N, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    P_mat = XtX_inv @ X.T
    B = P_mat @ Y
    E = Y - X @ B
    h = np.sum((X @ XtX_inv) * X, axis=1)
    scale = 1.0 / np.maximum(1.0 - h, 1e-4)
    w = (P_mat[col_idx, :] * scale) ** 2
    var_b = w @ (E ** 2)
    se_b = np.sqrt(np.maximum(var_b, 1e-30))
    t_val = B[col_idx, :] / se_b
    rank = int(np.linalg.matrix_rank(X))
    df = max(N - rank, 1)
    p_val = 2.0 * stats.t.sf(np.abs(t_val), df=df)
    return B[col_idx, :], t_val, p_val, E, df

def mdes_partial_r(df, alpha, power=0.80):
    """Minimum detectable partial |r| at given df, two-sided alpha, and power (exact non-central t)."""
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=df)
    # Solve P(|T(df, ncp)| > t_crit) = power via binary search on ncp
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        pwr = 1.0 - stats.nct.cdf(t_crit, df=df, nc=mid) + stats.nct.cdf(-t_crit, df=df, nc=mid)
        if pwr < power:
            lo = mid
        else:
            hi = mid
    ncp = 0.5 * (lo + hi)
    # For partial correlation r_p: ncp = r_p * sqrt(df / (1 - r_p^2))  => r_p = ncp / sqrt(ncp^2 + df)
    r_mdes = ncp / np.sqrt(ncp ** 2 + df)
    return r_mdes, ncp

subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
samp["SUBJID"] = samp["SAMPID"].str.extract(r"^(GTEX-[^-]+)")
print("SMGEBTCH present:", "SMGEBTCH" in samp.columns, "| unique batches:", samp["SMGEBTCH"].nunique() if "SMGEBTCH" in samp.columns else 0)
meta_all = samp[samp["SMAFRZE"] == "RNASEQ"].merge(subj, on="SUBJID", how="inner")

rows = []
for tissue_name, fname in TISSUE_FILES:
    t0 = time.time()
    fpath = os.path.join(TISSUE_DIR, fname)
    with gzip.open(fpath, "rt") as f:
        _ = f.readline(); _ = f.readline()
        df = pd.read_csv(f, sep="\t")
    sample_cols = [c for c in df.columns if c not in ("Name", "Description")]
    sub_meta = meta_all[meta_all["SAMPID"].isin(sample_cols)].dropna(
        subset=["AGE", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]
    ).drop_duplicates("SAMPID").copy()
    keep_cols = sub_meta["SAMPID"].tolist()
    mat = df[keep_cols].to_numpy(dtype=np.float64)
    mask = (np.median(mat, axis=1) >= 1.0) & (np.mean(mat > 0.0, axis=1) >= 0.90)
    mat_f = mat[mask, :]
    Y = np.log2(mat_f + 1.0).T
    N, G = Y.shape

    a_dec = (sub_meta["AGE"].map(AGE_MAP).to_numpy() - 25.0) / 10.0
    sex = (sub_meta["SEX"].to_numpy() == 2).astype(np.float64)
    rin = sub_meta["SMRIN"].to_numpy(dtype=np.float64)
    isch = sub_meta["SMTSISCH"].to_numpy(dtype=np.float64)
    dth = sub_meta["DTHHRDY"].astype(int).to_numpy()
    dth_d = np.column_stack([(dth == k).astype(np.float64) for k in [1, 2, 3, 4]])
    valid_d = np.any(dth_d > 0, axis=0)
    Z_base = np.column_stack([np.ones(N), sex, rin, isch, dth_d[:, valid_d]])
    X_base = np.column_stack([Z_base[:, 0], a_dec, Z_base[:, 1:]])

    # --- A. POWER ANALYSIS & VIF ---
    # R^2 of a_dec on Z_base
    b_a = np.linalg.lstsq(Z_base, a_dec, rcond=None)[0]
    a_res = a_dec - Z_base @ b_a
    r2_age_z = 1.0 - np.sum(a_res ** 2) / np.sum((a_dec - np.mean(a_dec)) ** 2)
    vif_age = 1.0 / max(1.0 - r2_age_z, 1e-6)
    n_eff = N / vif_age
    df_base = N - X_base.shape[1]

    # Exact 80% power MDES at genome-wide Bonferroni (0.05/G) and at FDR-like alpha=0.001
    r_mdes_gw, ncp_gw = mdes_partial_r(df_base, alpha=0.05 / G, power=0.80)
    r_mdes_001, _ = mdes_partial_r(df_base, alpha=0.001, power=0.80)

    # Also compute median empirical relative dispersion shift detectable over 40 years (4 decades)
    _, _, p_m0, E0, _ = ols_hc3_batch(X_base, Y, col_idx=1)
    abs_E0 = np.abs(E0)
    mean_abs_e = np.mean(abs_E0, axis=0)
    sd_abs_e = np.std(abs_E0, axis=0, ddof=1)
    sd_a_res = np.std(a_res, ddof=1)
    # beta_mdes_per_decade = r_mdes * sd_abs_e / (sd_a_res * sqrt(1 - r_mdes^2))
    beta_mdes_40yr_pct = float(np.median(4.0 * (r_mdes_gw / np.sqrt(1 - r_mdes_gw**2)) * (sd_abs_e / sd_a_res) / mean_abs_e) * 100.0)
    n_mean_base = int(np.sum(bh_fdr(p_m0) < 0.05))
    _, _, p_n0, _, _ = ols_hc3_batch(X_base, abs_E0, col_idx=1)
    n_noise_base = int(np.sum(bh_fdr(p_n0) < 0.05))
    pct_vent = float(np.mean(dth == 0) * 100.0)

    # --- B. TMM COMPOSITION RESCALING ---
    mat_tmm = tmm_scale_tpm(mat_f)
    Y_tmm = np.log2(mat_tmm + 1.0).T
    _, _, p_mt, E_tmm, _ = ols_hc3_batch(X_base, Y_tmm, col_idx=1)
    _, _, p_nt, _, _ = ols_hc3_batch(X_base, np.abs(E_tmm), col_idx=1)
    n_mean_tmm = int(np.sum(bh_fdr(p_mt) < 0.05))
    n_noise_tmm = int(np.sum(bh_fdr(p_nt) < 0.05))

    # --- C. SEQUENCING BATCH (SMGEBTCH) ---
    # Group batches with >= 5 samples; pool rare batches (<5) into "OTHER" to avoid singular 1-sample batches
    batches = sub_meta["SMGEBTCH"].fillna("NA").astype(str)
    vc = batches.value_counts()
    n_batches_raw = len(vc)
    major_b = vc[vc >= 5].index.tolist()
    if len(major_b) > 1:
        b_clean = batches.where(batches.isin(major_b), "OTHER")
        b_dummies = pd.get_dummies(b_clean, drop_first=True, dtype=float).to_numpy()
        X_batch = np.column_stack([X_base, b_dummies])
    else:
        X_batch = X_base
    _, _, p_mb, E_b, df_b = ols_hc3_batch(X_batch, Y_tmm, col_idx=1)
    _, _, p_nb, _, _ = ols_hc3_batch(X_batch, np.abs(E_b), col_idx=1)
    n_mean_batch = int(np.sum(bh_fdr(p_mb) < 0.05))
    n_noise_batch = int(np.sum(bh_fdr(p_nb) < 0.05))

    # --- D. PEER-EQUIVALENT LATENT FACTORS (Top 10 Expression PCs on TMM-scaled Y_tmm; Zhou et al. 2022) ---
    # Standardize genes and take top 10 SVD PCs (protecting age? First standard GTEx-style unsupervised top 10 PCs)
    Yc = Y_tmm - np.mean(Y_tmm, axis=0, keepdims=True)
    U_svd, S_svd, _ = np.linalg.svd(Yc, full_matrices=False)
    pcs10 = U_svd[:, :10]
    X_peer = np.column_stack([X_batch, pcs10])
    _, _, p_mp, E_p, df_p = ols_hc3_batch(X_peer, Y_tmm, col_idx=1)
    _, _, p_np, _, _ = ols_hc3_batch(X_peer, np.abs(E_p), col_idx=1)
    n_mean_peer = int(np.sum(bh_fdr(p_mp) < 0.05))
    n_noise_peer = int(np.sum(bh_fdr(p_np) < 0.05))

    rows.append({
        "Tissue": tissue_name, "N": N, "G": G, "Pct_Vent": round(pct_vent, 1),
        "VIF_age": float(vif_age), "N_eff": round(n_eff, 0),
        "MDES_r_GW": round(r_mdes_gw, 3), "MDES_r_001": round(r_mdes_001, 3),
        "MDES_40yr_pct": round(beta_mdes_40yr_pct, 1),
        "Base_Mean": n_mean_base, "Base_Noise": n_noise_base,
        "TMM_Mean": n_mean_tmm, "TMM_Noise": n_noise_tmm,
        "TMM_Batch_Mean": n_mean_batch, "TMM_Batch_Noise": n_noise_batch,
        "TMM_Batch_PC10_Mean": n_mean_peer, "TMM_Batch_PC10_Noise": n_noise_peer,
        "n_major_batches": len(major_b),
    })
    print(f"{tissue_name:35s} ({time.time()-t0:.1f}s) | N={N:3d} VIF={vif_age:.2f} r_GW={r_mdes_gw:.3f} | Base={n_noise_base:3d} TMM={n_noise_tmm:3d} +Batch={n_noise_batch:3d} +PC10={n_noise_peer:3d} | Mean: Base={n_mean_base:4d} +PC10={n_mean_peer:4d}")

df_res = pd.DataFrame(rows)
df_res.to_csv(os.path.join(OUT_DIR, "tmm_batch_peer_power_audit.csv"), index=False)
print("\n=== FULL TABLE ===")
print(df_res[["Tissue","N","VIF_age","N_eff","MDES_r_GW","MDES_40yr_pct","Base_Noise","TMM_Noise","TMM_Batch_Noise","TMM_Batch_PC10_Noise","Base_Mean","TMM_Batch_PC10_Mean"]].to_string(index=False))
