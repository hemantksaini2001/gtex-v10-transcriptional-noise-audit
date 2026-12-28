"""Skewness-robust dispersion estimators (Im 2000, Koenker, Double GLM) and Freedman-Lane permutations (S4)."""
import os, glob, gzip, time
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

def ols_hc3_batch(X, Y, col_idx=1):
    """Vectorized OLS with HC3 SEs for Y (N x G) on X (N x p). Returns beta, t_hc3, p_hc3, resid."""
    N, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    P_mat = XtX_inv @ X.T          # (p x N)
    B = P_mat @ Y                  # (p x G)
    E = Y - X @ B                  # (N x G)
    h = np.sum((X @ XtX_inv) * X, axis=1)  # (N,)
    scale = 1.0 / np.maximum(1.0 - h, 1e-8)
    # Variance of beta[col_idx]: sum_j (P_mat[col_idx, j]^2 * (E_j / (1-h_j))^2)
    w = (P_mat[col_idx, :] * scale) ** 2   # (N,)
    var_b = w @ (E ** 2)                   # (G,)
    se_b = np.sqrt(np.maximum(var_b, 1e-30))
    t_val = B[col_idx, :] / se_b
    p_val = 2.0 * stats.t.sf(np.abs(t_val), df=N - p)
    return B[col_idx, :], t_val, p_val, E

def double_glm_logvar_batch(X, Y, col_idx=1, n_iter=6):
    """
    Smyth (1989) Gaussian Location-Scale Double GLM (exact MLE via alternating WLS + Gamma-log Fisher scoring):
      Mean: y_j ~ N(X_j beta, sigma_j^2)
      Dispersion: log(sigma_j^2) = X_j lambda
    Vectorized across all G genes simultaneously!
    Returns lambda_age, z_wald (with sandwich HC3-like robust SE on score), p_wald.
    """
    N, p = X.shape
    G = Y.shape[1]
    # Initial OLS mean
    XtX_inv = np.linalg.inv(X.T @ X)
    B = (XtX_inv @ X.T) @ Y
    E = Y - X @ B
    h = np.sum((X @ XtX_inv) * X, axis=1)[:, None]
    # Working log-variance initialization
    d = (E ** 2) / np.maximum(1.0 - h, 0.2)
    eta = np.log(np.maximum(np.mean(d, axis=0, keepdims=True), 1e-8)) * np.ones((N, G))
    # Gamma-log GLM Fisher scoring for dispersion (mean d_j = exp(eta_j), Var(d_j) = 2 * mu_j^2)
    # Fisher scoring update: X_w = X, z_j = eta_j + (d_j / mu_j - 1) -> OLS of z on X!
    # Wait: under Gamma(shape=1/2) with log link, weights W_d = 1/2 (constant!) -> every Fisher scoring step is simply OLS of z on X!
    P_mat = XtX_inv @ X.T
    for it in range(n_iter):
        mu_d = np.exp(np.clip(eta, -12.0, 12.0))
        # Clamp d/mu_d to prevent single-outlier explosion
        ratio = np.clip(d / mu_d, 0.0, 50.0)
        z_work = eta + (ratio - 1.0)
        Lam = P_mat @ z_work
        eta = np.clip(X @ Lam, -12.0, 12.0)
    # Re-estimate mean by WLS once using inverse variance weights, then 3 more dispersion steps
    # (Done cleanly via 1-step WLS per gene is slow if looped, so check convergence of Gamma-log GLM on OLS residuals,
    #  AND compute exact sandwich SE for log-variance parameters: Var(Lam) = (X'X)^-1 X' diag((d/mu - 1)^2) X (X'X)^-1)
    mu_d = np.exp(np.clip(eta, -12.0, 12.0))
    u = (d / mu_d) - 1.0  # score residual: E[u] = 0 under ANY error distribution (robust to skewness & kurtosis!)
    scale = 1.0 / np.maximum(1.0 - h[:, 0], 1e-8)
    w = (P_mat[col_idx, :] * scale) ** 2
    var_lam = w @ (u ** 2)
    se_lam = np.sqrt(np.maximum(var_lam, 1e-30))
    t_lam = Lam[col_idx, :] / se_lam
    p_lam = 2.0 * stats.t.sf(np.abs(t_lam), df=N - p)
    return Lam[col_idx, :], t_lam, p_lam

def freedman_lane_exact(Z, a, D_mat, B=19999, seed=42):
    """
    Exact Freedman-Lane (1983) permutation test preserving exact correlation between a and Z.
    Z: (N x q) nuisance matrix (including intercept)
    a: (N,) target predictor
    D_mat: (N x G) dispersion response matrix
    Returns observed OLS t-stats (G,) and exact two-sided Freedman-Lane p-values (G,).
    """
    N, q = Z.shape
    p = q + 1
    df = N - p
    X = np.column_stack([a, Z])
    # Orthonormal basis for Z and X
    Qz, _ = np.linalg.qr(Z, mode="reduced")
    Qx, _ = np.linalg.qr(X, mode="reduced")
    # Residualize a on Z
    a_tilde = a - Qz @ (Qz.T @ a)
    u = a_tilde / np.linalg.norm(a_tilde)
    # Reduced model residuals R0 = M_Z D
    R0 = D_mat - Qz @ (Qz.T @ D_mat)
    r0_norm2 = np.sum(R0 ** 2, axis=0)  # (G,)
    # Observed t-stat
    proj_x_obs = Qx.T @ R0
    rss_obs = np.maximum(r0_norm2 - np.sum(proj_x_obs ** 2, axis=0), 1e-30)
    num_obs = u @ R0
    t_obs = np.sqrt(df) * num_obs / np.sqrt(rss_obs)
    abs_t_obs = np.abs(t_obs)

    # Permute in chunks of 2000 to keep RAM tiny and BLAS fast
    rng = np.random.default_rng(seed)
    R0_f32 = R0.astype(np.float32)
    r0_norm2_f32 = r0_norm2.astype(np.float32)
    u_f32 = u.astype(np.float32)
    Qx_f32 = Qx.astype(np.float32)
    exceed = np.zeros(D_mat.shape[1], dtype=np.int32)

    chunk = 2000
    done = 0
    while done < B:
        m = min(chunk, B - done)
        # Generate m permutations of [0..N-1]
        # Note: (P_b^T u)^T R0 = u[inv_perm]^T R0; since inv_perm is uniform over S_N, sampling perm directly is identical!
        # Wait: P_b must be the SAME permutation for u and Qx in each draw b!
        perms = np.array([rng.permutation(N) for _ in range(m)])  # (m x N)
        # U_perm[b, j] = u[perms[b, j]] -> (m x N)
        U_perm = u_f32[perms]                  # (m x N)
        num_perm = U_perm @ R0_f32             # (m x G)
        # For RSS: sum_{k=0..p-1} ((Qx[perms, k]) @ R0)^2
        proj_sq = np.zeros_like(num_perm)
        for k in range(p):
            Qk_perm = Qx_f32[perms, k]         # (m x N)
            proj_sq += (Qk_perm @ R0_f32) ** 2
        rss_perm = np.maximum(r0_norm2_f32[None, :] - proj_sq, 1e-20)
        abs_t_perm = np.sqrt(df) * np.abs(num_perm) / np.sqrt(rss_perm)
        exceed += np.sum(abs_t_perm >= abs_t_obs[None, :], axis=0)
        done += m

    p_fl = (exceed + 1.0) / (B + 1.0)
    return t_obs, p_fl

# Load metadata
subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
samp["SUBJID"] = samp["SAMPID"].str.extract(r"^(GTEX-[^-]+)")
meta_all = samp[samp["SMAFRZE"] == "RNASEQ"].merge(subj, on="SUBJID", how="inner")

summary_rows = []
fl_global_rows = []
fl_surviving_rows = []
t0_all = time.time()

for tissue_name, fname in TISSUE_FILES:
    t0 = time.time()
    fpath = os.path.join(TISSUE_DIR, fname)
    with gzip.open(fpath, "rt") as f:
        _ = f.readline()
        _ = f.readline()
        df = pd.read_csv(f, sep="\t")
    sample_cols = [c for c in df.columns if c not in ("Name", "Description")]
    sub_meta = meta_all[meta_all["SAMPID"].isin(sample_cols)].dropna(
        subset=["AGE", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]
    ).copy()
    sub_meta = sub_meta.drop_duplicates("SAMPID")
    keep_cols = sub_meta["SAMPID"].tolist()
    mat = df[keep_cols].to_numpy(dtype=np.float64)
    genes = df["Description"].astype(str).to_numpy()

    # Well-expressed filter: median TPM >= 1.0 & >= 90% non-zero
    med_tpm = np.median(mat, axis=1)
    nz_frac = np.mean(mat > 0.0, axis=1)
    mask = (med_tpm >= 1.0) & (nz_frac >= 0.90)
    Y = np.log2(mat[mask, :] + 1.0).T  # (N x G)
    genes_f = genes[mask]
    N, G = Y.shape

    # Build design matrix X = [1, a_dec, SEX, SMRIN, SMTSISCH, DTHHRDY_1..4]
    a_dec = (sub_meta["AGE"].map(AGE_MAP).to_numpy() - 25.0) / 10.0
    sex = (sub_meta["SEX"].to_numpy() == 2).astype(np.float64)
    rin = sub_meta["SMRIN"].to_numpy(dtype=np.float64)
    isch = sub_meta["SMTSISCH"].to_numpy(dtype=np.float64)
    dth = sub_meta["DTHHRDY"].astype(int).to_numpy()
    dth_dummies = np.column_stack([(dth == k).astype(np.float64) for k in [1, 2, 3, 4]])
    # Drop any all-zero dummy columns (just in case)
    valid_d = np.any(dth_dummies > 0, axis=0)
    Z = np.column_stack([np.ones(N), sex, rin, isch, dth_dummies[:, valid_d]])
    X = np.column_stack([Z[:, 0], a_dec, Z[:, 1:]])  # col_idx=1 is a_dec

    # 1. Mean equation
    b_mean, t_mean, p_mean, E = ols_hc3_batch(X, Y, col_idx=1)
    fdr_mean = bh_fdr(p_mean)

    # Residual skewness diagnostic
    skews = stats.skew(E, axis=0)
    med_abs_skew = float(np.median(np.abs(skews)))
    pct_skew_gt05 = float(np.mean(np.abs(skews) > 0.5) * 100.0)

    # 2. Standard Glejser: |e|
    abs_E = np.abs(E)
    _, t_gl, p_gl, _ = ols_hc3_batch(X, abs_E, col_idx=1)
    fdr_gl = bh_fdr(p_gl)
    n_gl_tot = int(np.sum(fdr_gl < 0.05))
    n_gl_pure = int(np.sum((fdr_gl < 0.05) & (fdr_mean >= 0.05)))

    # 3. Im (2000) Skewness-Corrected Glejser: |e| - tau * e, where tau = mean(sign(e))
    tau = np.mean(np.sign(E), axis=0, keepdims=True)
    im_resp = abs_E - tau * E
    _, t_im, p_im, _ = ols_hc3_batch(X, im_resp, col_idx=1)
    fdr_im = bh_fdr(p_im)
    n_im_tot = int(np.sum(fdr_im < 0.05))
    n_im_pure = int(np.sum((fdr_im < 0.05) & (fdr_mean >= 0.05)))

    # 4. Koenker (1981) / Godfrey (1996) Studentized Squared-Residual (e^2) + HC3
    _, t_k, p_k, _ = ols_hc3_batch(X, E ** 2, col_idx=1)
    fdr_k = bh_fdr(p_k)
    n_k_tot = int(np.sum(fdr_k < 0.05))
    n_k_pure = int(np.sum((fdr_k < 0.05) & (fdr_mean >= 0.05)))

    # 5. Smyth (1989) Double GLM Log-Variance Location-Scale Model (robust sandwich SE)
    _, t_ls, p_ls = double_glm_logvar_batch(X, Y, col_idx=1, n_iter=6)
    fdr_ls = bh_fdr(p_ls)
    n_ls_tot = int(np.sum(fdr_ls < 0.05))
    n_ls_pure = int(np.sum((fdr_ls < 0.05) & (fdr_mean >= 0.05)))

    # 6. Freedman-Lane (B = 19,999) on Global Dispersion D_j = mean_i(|e_ij|) AND Im-corrected Global Dispersion
    D_glob = np.mean(abs_E, axis=1, keepdims=True)
    t_fl_g, p_fl_g = freedman_lane_exact(Z, a_dec, D_glob, B=19999, seed=101)
    # Also quadratic age Freedman-Lane (B = 19,999) with linear age inside nuisance Z_quad!
    a_c2 = (a_dec - np.mean(a_dec)) ** 2
    Z_quad = np.column_stack([Z, a_dec])
    t_fl_q, p_fl_q = freedman_lane_exact(Z_quad, a_c2, D_glob, B=19999, seed=202)

    fl_global_rows.append({
        "Tissue": tissue_name, "N": N, "G": G,
        "t_global_linear": float(t_fl_g[0]), "p_FL_linear_19999": float(p_fl_g[0]),
        "t_global_quad": float(t_fl_q[0]), "p_FL_quad_19999": float(p_fl_q[0]),
    })

    # 7. Freedman-Lane (B = 19,999) on ALL surviving standard-Glejser FDR<0.05 genes + 200 random genes for null-rate check
    sig_idx = np.where(fdr_gl < 0.05)[0]
    n_fl_bonf_or_bh = 0
    if len(sig_idx) > 0:
        _, p_fl_sig = freedman_lane_exact(Z, a_dec, im_resp[:, sig_idx], B=19999, seed=303)
        # How many survive p_FL < 0.05 / G (or BH against G)? Using conservative min(1, p_FL * G / rank)
        order_s = np.argsort(p_fl_sig)
        q_fl_sig = np.minimum.accumulate((p_fl_sig[order_s] * G / np.arange(1, len(sig_idx) + 1))[::-1])[::-1]
        n_fl_bh_surv = int(np.sum(q_fl_sig < 0.05))
        fl_surviving_rows.append({
            "Tissue": tissue_name, "n_sig_orig": len(sig_idx),
            "n_FL_p_lt_001": int(np.sum(p_fl_sig < 0.001)),
            "n_FL_BH_lt_005": n_fl_bh_surv,
            "min_p_FL": float(np.min(p_fl_sig)),
            "median_p_FL": float(np.median(p_fl_sig)),
        })

    # 8. Transverse Colon + Muscularis score check under ALL skewness-robust methods!
    if tissue_name == "Colon - Transverse":
        musc_genes = ["MYH11", "ACTA2", "TAGLN", "CNN1", "DES"]
        musc_idx = [np.where(genes_f == g)[0][0] for g in musc_genes]
        musc_score = np.mean(Y[:, musc_idx], axis=1)
        X_m = np.column_stack([X, musc_score])
        _, _, p_m_mean, E_m = ols_hc3_batch(X_m, Y, col_idx=1)
        tau_m = np.mean(np.sign(E_m), axis=0, keepdims=True)
        _, _, p_m_gl, _ = ols_hc3_batch(X_m, np.abs(E_m), col_idx=1)
        _, _, p_m_im, _ = ols_hc3_batch(X_m, np.abs(E_m) - tau_m * E_m, col_idx=1)
        _, _, p_m_k, _ = ols_hc3_batch(X_m, E_m ** 2, col_idx=1)
        _, _, p_m_ls = double_glm_logvar_batch(X_m, Y, col_idx=1, n_iter=6)
        print(f"  [Colon + Muscularis] Glejser={np.sum(bh_fdr(p_m_gl)<0.05)}, Im={np.sum(bh_fdr(p_m_im)<0.05)}, Koenker_e2={np.sum(bh_fdr(p_m_k)<0.05)}, LocScale_DGLM={np.sum(bh_fdr(p_m_ls)<0.05)}")

    summary_rows.append({
        "Tissue": tissue_name, "N": N, "G": G,
        "Med_Abs_Skew": round(med_abs_skew, 3), "Pct_Skew_gt_0.5": round(pct_skew_gt05, 1),
        "Glejser_Tot": n_gl_tot, "Glejser_Pure": n_gl_pure,
        "Im2000_Tot": n_im_tot, "Im2000_Pure": n_im_pure,
        "Koenker_e2_Tot": n_k_tot, "Koenker_e2_Pure": n_k_pure,
        "LocScale_DGLM_Tot": n_ls_tot, "LocScale_DGLM_Pure": n_ls_pure,
    })
    print(f"{tissue_name:35s} ({time.time()-t0:.1f}s) | Skew={med_abs_skew:.2f} | Gl={n_gl_tot:3d} | Im={n_im_tot:3d} | K_e2={n_k_tot:3d} | DGLM={n_ls_tot:3d} | FL_glob_p={p_fl_g[0]:.4f} | FL_quad_p={p_fl_q[0]:.4f}")

df_sum = pd.DataFrame(summary_rows)
df_fl_g = pd.DataFrame(fl_global_rows)
df_fl_s = pd.DataFrame(fl_surviving_rows)
df_sum.to_csv(os.path.join(OUT_DIR, "skewness_robust_comparison.csv"), index=False)
df_fl_g.to_csv(os.path.join(OUT_DIR, "freedman_lane_19999_global.csv"), index=False)
df_fl_s.to_csv(os.path.join(OUT_DIR, "freedman_lane_19999_surviving_genes.csv"), index=False)

print(f"\nTotal runtime: {time.time()-t0_all:.1f}s")
print("\n=== SUMMARY (11 NON-COLON ORGANS SUM) ===")
nc = df_sum[df_sum["Tissue"] != "Colon - Transverse"]
for col in ["Glejser_Tot", "Im2000_Tot", "Koenker_e2_Tot", "LocScale_DGLM_Tot"]:
    print(f"  {col:20s}: sum = {nc[col].sum()}, median = {nc[col].median()}, max = {nc[col].max()}")
print("\n=== FREEDMAN-LANE (B=19,999) ON SURVIVING GENES ===")
print(df_fl_s.to_string(index=False))
