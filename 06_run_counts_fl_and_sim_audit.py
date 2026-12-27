import os
import gzip
import time
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "data/gtex_v10"
TPM_DIR = os.path.join(DATA_DIR, "tissues")
CNT_DIR = os.path.join(DATA_DIR, "counts")
OUT_DIR = "results/audit"
os.makedirs(OUT_DIR, exist_ok=True)

AGE_MIDPOINTS = {
    "20-29": 25.0,
    "30-39": 35.0,
    "40-49": 45.0,
    "50-59": 55.0,
    "60-69": 65.0,
    "70-79": 75.0,
}

TISSUES = [
    ("brain_cortex", "Brain - Cortex"),
    ("heart_left_ventricle", "Heart - Left Ventricle"),
    ("muscle_skeletal", "Muscle - Skeletal"),
    ("liver", "Liver"),
    ("adipose_subcutaneous", "Adipose - Subcutaneous"),
    ("lung", "Lung"),
    ("artery_aorta", "Artery - Aorta"),
    ("thyroid", "Thyroid"),
    ("whole_blood", "Whole Blood"),
    ("skin_sun_exposed_lower_leg", "Skin - Sun Exposed"),
    ("skin_not_sun_exposed_suprapubic", "Skin - Not Sun Exposed"),
    ("colon_transverse", "Colon - Transverse"),
]

MUSC_GENES = ["MYH11", "ACTA2", "TAGLN", "CNN1", "DES"]


def load_metadata():
    subj = pd.read_csv(
        os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"),
        sep="\t",
    )
    samp = pd.read_csv(
        os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"),
        sep="\t",
        low_memory=False,
    )
    samp["SUBJID"] = samp["SAMPID"].str.split("-").str[:2].str.join("-")
    meta = samp.merge(subj, on="SUBJID", how="inner")
    meta["AGE_NUM"] = meta["AGE"].map(AGE_MIDPOINTS)
    meta = meta.dropna(subset=["AGE_NUM", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]).copy()
    meta["DTHHRDY"] = meta["DTHHRDY"].astype(int)
    meta["SEX"] = meta["SEX"].astype(int)
    meta["AGE_DEC"] = (meta["AGE_NUM"] - meta["AGE_NUM"].mean()) / 10.0
    return meta.set_index("SAMPID")


def load_gct(path, meta_idx):
    with gzip.open(path, "rt") as f:
        _ = f.readline()
        _ = f.readline()
        header = f.readline().rstrip("\n").split("\t")
    sample_cols = header[2:]
    keep_cols = [c for c in sample_cols if c in meta_idx]
    keep_idx = [header.index(c) for c in keep_cols]

    gene_names = []
    rows = []
    with gzip.open(path, "rt") as f:
        _ = f.readline()
        _ = f.readline()
        _ = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            gene_names.append(parts[1])
            rows.append([float(parts[i]) for i in keep_idx])
    mat = np.asarray(rows, dtype=np.float64)  # G x N
    return np.array(gene_names), keep_cols, mat


def build_design(meta_sub, extra_cols=None, include_batch=False, pcs=None):
    age_dec = (meta_sub["AGE_NUM"].values - meta_sub["AGE_NUM"].values.mean()) / 10.0
    sex = (meta_sub["SEX"].values == 2).astype(float)
    rin = (meta_sub["SMRIN"].values - meta_sub["SMRIN"].values.mean()) / meta_sub["SMRIN"].values.std()
    isch = (meta_sub["SMTSISCH"].values - meta_sub["SMTSISCH"].values.mean()) / meta_sub["SMTSISCH"].values.std()

    # DTHHRDY indicators (reference = 0)
    dth = meta_sub["DTHHRDY"].values
    dth_cols = []
    for lvl in sorted(np.unique(dth)):
        if lvl == 0:
            continue
        dth_cols.append((dth == lvl).astype(float))

    cols = [np.ones(len(meta_sub)), age_dec, sex, rin, isch] + dth_cols
    if extra_cols is not None:
        for ec in extra_cols:
            ec_std = (ec - ec.mean()) / (ec.std() + 1e-12)
            cols.append(ec_std)

    if include_batch and "SMGEBTCH" in meta_sub.columns:
        batches = meta_sub["SMGEBTCH"].fillna("MISSING").astype(str).values
        vc = pd.Series(batches).value_counts()
        valid_b = vc[vc >= 5].index.tolist()
        if len(valid_b) > 1:
            # Drop largest batch as reference
            for b in valid_b[1:]:
                cols.append((batches == b).astype(float))

    if pcs is not None:
        for k in range(pcs.shape[1]):
            cols.append(pcs[:, k])

    X = np.column_stack(cols)
    # Remove any collinear columns via QR/SVD rank check if needed
    return X


def ols_hc3_matrix(X, Y):
    """
    Vectorized OLS + HC3 for Y (N x G) on X (N x p).
    Returns coef_age (G,), t_hc3_age (G,), p_hc3_age (G,), resid (N x G), beta_all (p x G)
    """
    N, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    H_mat = X @ XtX_inv  # N x p
    h = np.sum(H_mat * X, axis=1)  # leverage (N,)
    h = np.clip(h, 0.0, 0.999)
    beta = XtX_inv @ (X.T @ Y)  # p x G
    resid = Y - X @ beta  # N x G

    # HC3 for column 1 (AGE_DEC)
    # var(beta_1) = sum_j (a_j^2 * e_j^2 / (1 - h_j)^2) where a = (XtX_inv X^T)[1, :]
    a1 = H_mat[:, 1]  # N,
    w = (a1 / (1.0 - h)) ** 2  # N,
    se1 = np.sqrt(w @ (resid ** 2))  # G,
    t1 = beta[1, :] / np.maximum(se1, 1e-12)
    df = max(N - p, 1)
    p1 = 2.0 * stats.t.sf(np.abs(t1), df=df)
    return beta[1, :], t1, p1, resid, beta


def calc_tmm_factors(counts):
    """
    Exact Robinson & Oshlack (2010) TMM normalization factors on raw read counts (G x N).
    """
    lib_sizes = counts.sum(axis=0)
    # Reference sample: 75th percentile closest to mean 75th percentile (edgeR default)
    q75 = np.percentile(counts / np.maximum(lib_sizes, 1.0), 75, axis=0)
    ref_idx = int(np.argmin(np.abs(q75 - np.mean(q75))))
    ref = counts[:, ref_idx]
    ref_lib = lib_sizes[ref_idx]

    factors = np.ones(counts.shape[1], dtype=np.float64)
    for j in range(counts.shape[1]):
        if j == ref_idx:
            continue
        obs = counts[:, j]
        obs_lib = lib_sizes[j]
        mask = (obs > 0) & (ref > 0)
        if mask.sum() < 50:
            factors[j] = 1.0
            continue
        obs_m = obs[mask]
        ref_m = ref[mask]
        M = np.log2((obs_m / obs_lib) / (ref_m / ref_lib))
        A = 0.5 * np.log2((obs_m / obs_lib) * (ref_m / ref_lib))
        v = (obs_lib - obs_m) / (obs_lib * obs_m) + (ref_lib - ref_m) / (ref_lib * ref_m)

        # Trim 30% of M and 5% of A
        lo_M, hi_M = np.percentile(M, [30, 70])
        lo_A, hi_A = np.percentile(A, [5, 95])
        keep = (M >= lo_M) & (M <= hi_M) & (A >= lo_A) & (A <= hi_A) & np.isfinite(M) & np.isfinite(v) & (v > 0)
        if keep.sum() < 20:
            factors[j] = 1.0
        else:
            w = 1.0 / v[keep]
            factors[j] = 2.0 ** (np.sum(w * M[keep]) / np.sum(w))
    # Geometric mean = 1
    factors = factors / np.exp(np.mean(np.log(factors)))
    return factors, lib_sizes


def run_double_glm_fast(X, resid_mean, max_iter=15):
    """Smyth (1989) Gamma-log Double GLM with HC3 sandwich SE on e^2."""
    N, p = X.shape
    y_var = np.maximum(resid_mean ** 2, 1e-10)  # N x G
    G = y_var.shape[1]
    t_vals = np.zeros(G)
    p_vals = np.ones(G)
    df = max(N - p, 1)

    # Vectorized IRLS across genes in chunks or per-gene?
    # Since N ~ 260-808, per-gene IRLS for 200 spiked genes or chunked is fast!
    # For full-genome we only need it in simulation (where G = 12k-15k), let's vectorize IRLS!
    # Wait: Gamma-log Fisher scoring has constant weights W = I (for canonical log link on Gamma, V(mu)=mu^2, g'(mu)=1/mu => W = 1/(V*g'^2) = 1)!
    # THAT'S AMAZING! For Gamma GLM with log link, the Fisher scoring weight matrix is IDENTICALLY W = I!
    # So the IRLS step is simply: eta_new = X @ beta_new, where z = eta + (y_var - mu) / mu, and beta_new = (X^T X)^{-1} X^T z!
    XtX_inv = np.linalg.pinv(X.T @ X)
    H_mat = X @ XtX_inv  # N x p
    h = np.clip(np.sum(H_mat * X, axis=1), 0.0, 0.999)
    a1 = H_mat[:, 1]
    w_hc3 = (a1 / (1.0 - h)) ** 2

    eta = np.log(np.maximum(np.mean(y_var, axis=0, keepdims=True), 1e-8)) * np.ones((N, 1))
    beta = np.zeros((p, G))
    for _ in range(max_iter):
        mu = np.exp(np.clip(eta, -20.0, 20.0))
        z = eta + (y_var - mu) / mu
        beta_new = XtX_inv @ (X.T @ z)
        eta_new = X @ beta_new
        if np.max(np.abs(beta_new - beta)) < 1e-5:
            beta = beta_new
            eta = eta_new
            break
        beta = beta_new
        eta = eta_new

    mu = np.exp(np.clip(eta, -20.0, 20.0))
    working_resid = (y_var - mu) / mu
    se1 = np.sqrt(w_hc3 @ (working_resid ** 2))
    t_vals = beta[1, :] / np.maximum(se1, 1e-12)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df)
    return t_vals, p_vals


def compute_pcs(Y_nxG, k=10):
    Yc = Y_nxG - Y_nxG.mean(axis=0, keepdims=True)
    # SVD on N x N Gram matrix is much faster when N << G
    K = Yc @ Yc.T
    eigvals, eigvecs = np.linalg.eigh(K)
    top = eigvecs[:, ::-1][:, :k]
    return top


def freedman_lane_per_gene(X, W_nxK, B=19999, seed=2026):
    """
    Exact two-sided Freedman-Lane residual permutations for K genes simultaneously.
    X: N x p where col 1 is AGE_DEC and Z = X[:, [0, 2, ..., p-1]] is nuisance matrix.
    W_nxK: N x K dispersion response matrix (|e_ij|).
    Returns: t_obs (K,), p_fl (K,)
    """
    N, p = X.shape
    K = W_nxK.shape[1]
    df = N - p
    x = X[:, 1:2]  # N x 1
    Z = np.delete(X, 1, axis=1)  # N x (p-1)

    # Orthonormal basis for Z via QR
    Q_Z, _ = np.linalg.qr(Z)  # N x (p-1)
    # Orthogonalize x against Z
    x_perp = x - Q_Z @ (Q_Z.T @ x)  # N x 1
    x_norm2 = float(np.sum(x_perp ** 2))
    x_unit = (x_perp / np.sqrt(x_norm2)).ravel()  # N,

    # Reduced-model residuals of W on Z: R0 = M_Z W
    R0 = W_nxK - Q_Z @ (Q_Z.T @ W_nxK)  # N x K
    r0_norm2 = np.sum(R0 ** 2, axis=0)  # K,

    # Observed OLS t-stat for x in full model [x, Z]
    # Note: M_Z W = R0, so num = x_unit^T R0, RSS = r0_norm2 - num^2
    num_obs = x_unit @ R0  # K,
    rss_obs = np.maximum(r0_norm2 - num_obs ** 2, 1e-15)
    t_obs = num_obs * np.sqrt(df / rss_obs)
    abs_t_obs = np.abs(t_obs)

    rng = np.random.default_rng(seed)
    exceed = np.zeros(K, dtype=np.int64)

    # Process in chunks of 1000 permutations for speed & low memory
    # For each permutation b:
    # M_Z (P_b R0) has norm^2 = ||R0||^2 - ||Q_Z^T (P_b R0)||^2
    # And x_unit^T M_Z (P_b R0) = x_unit^T (P_b R0) = (P_b^T x_unit)^T R0
    # Wait: Q_Z^T (P_b R0) = (P_b^T Q_Z)^T R0!
    # Let's loop over permutations in vectorized chunks or fast loop:
    # For K <= 400 and N <= 808, looping 19,999 times with (P_b R0) is slow,
    # whereas batching x_perm (chunk x N) @ R0 (N x K) is BLAS-3!
    # Wait: for exact ||Q_Z^T (P_b R0)||^2, we need Q_Z^T @ R0[perm] (8 x K).
    # Even better: R0[perm] is N x K; wait, (p-1) = 8, so Q_Z[inv_perm].T @ R0 is 8 x K!
    # Let's check speed: 20,000 * (8 x 808) @ (808 x 16) is tiny! For Colon (K=399), 20,000 * 9 * 808 * 399 ~ 5.8e10 ops = ~15s in float32/64!
    # Let's stack [x_unit, Q_Z] into U (N x p) and use float64 in batches of 500!
    U = np.column_stack([x_unit, Q_Z])  # N x p
    batch_size = 500
    for start in range(0, B, batch_size):
        bs = min(batch_size, B - start)
        # Generate bs permutations of 0..N-1
        # U_batch: (bs, p, N) where U_batch[b, :, perm] = U.T  => equivalently U[inv_perm].T
        # Since P_b is uniform random permutation, P_b^T is also uniform random permutation!
        # So we just permute rows of U!
        U_perm = np.empty((bs * p, N), dtype=np.float64)
        for b in range(bs):
            perm = rng.permutation(N)
            U_perm[b * p : (b + 1) * p, :] = U[perm, :].T
        # Single BLAS-3 matmul: (bs*p, N) @ (N, K) -> (bs*p, K) -> reshape (bs, p, K)
        proj = (U_perm @ R0).reshape(bs, p, K)
        num = proj[:, 0, :]  # (bs, K)
        qz_norm2 = np.sum(proj[:, 1:, :] ** 2, axis=1)  # (bs, K)
        rss = np.maximum(r0_norm2[None, :] - qz_norm2 - num ** 2, 1e-15)
        abs_t_perm = np.abs(num) * np.sqrt(df / rss)
        exceed += np.sum(abs_t_perm >= abs_t_obs[None, :], axis=0)

    p_fl = (1.0 + exceed) / (B + 1.0)
    return t_obs, p_fl


def main():
    t0 = time.time()
    meta = load_metadata()
    print(f"Loaded metadata: {len(meta)} complete-case samples", flush=True)

    # =========================================================
    # PART 1: RAW GENE READ COUNTS (GTEx v10 counts-by-tissue)
    # =========================================================
    print("\n=== PART 1: COUNT-BASED ANALYSIS (GTEx v10 gene_reads) ===", flush=True)
    count_rows = []
    for slug, label in TISSUES:
        cnt_path = os.path.join(CNT_DIR, f"gene_reads_v10_{slug}.gct.gz")
        genes, cols, raw_counts = load_gct(cnt_path, meta.index)
        meta_sub = meta.loc[cols]
        N = len(cols)

        # TMM on raw read counts
        tmm_factors, lib_sizes = calc_tmm_factors(raw_counts)
        eff_lib = (lib_sizes * tmm_factors) / 1e6
        tmm_cpm = raw_counts / np.maximum(eff_lib[None, :], 1e-12)

        # Count-native well-expressed filter: median raw count >= 10 & non-zero in >= 90% samples
        med_cnt = np.median(raw_counts, axis=1)
        nz_frac = np.mean(raw_counts > 0, axis=1)
        keep = (med_cnt >= 10.0) & (nz_frac >= 0.90)
        Y = np.log2(tmm_cpm[keep, :] + 1.0).T  # N x G
        g_keep = genes[keep]
        G = Y.shape[1]

        X_base = build_design(meta_sub, include_batch=False)
        _, t_m, p_m, resid_m, _ = ols_hc3_matrix(X_base, Y)
        fdr_m = multipletests(p_m, method="fdr_bh")[1]
        n_mean = int(np.sum(fdr_m < 0.05))

        # Joint OLS + HC3 Glejser on count-based log2(TMM-CPM + 1)
        abs_e = np.abs(resid_m)
        _, t_n, p_n, _, _ = ols_hc3_matrix(X_base, abs_e)
        fdr_n = multipletests(p_n, method="fdr_bh")[1]
        n_glej = int(np.sum(fdr_n < 0.05))
        n_pure_noise = int(np.sum((fdr_n < 0.05) & (fdr_m >= 0.05)))
        n_pure_mean = int(np.sum((fdr_m < 0.05) & (fdr_n >= 0.05)))

        # Im (2000) skewness-corrected Glejser on counts
        tau = np.mean(np.sign(resid_m), axis=0, keepdims=True)
        g_im = abs_e - tau * resid_m
        _, _, p_im, _, _ = ols_hc3_matrix(X_base, g_im)
        fdr_im = multipletests(p_im, method="fdr_bh")[1]
        n_im = int(np.sum(fdr_im < 0.05))

        # + SMGEBTCH
        X_batch = build_design(meta_sub, include_batch=True)
        _, _, _, resid_b, _ = ols_hc3_matrix(X_batch, Y)
        _, _, p_nb, _, _ = ols_hc3_matrix(X_batch, np.abs(resid_b))
        fdr_nb = multipletests(p_nb, method="fdr_bh")[1]
        n_batch = int(np.sum(fdr_nb < 0.05))

        # + SMGEBTCH + 10 PCs
        pcs = compute_pcs(Y, k=10)
        X_pc = build_design(meta_sub, include_batch=True, pcs=pcs)
        _, _, p_mpc, resid_pc, _ = ols_hc3_matrix(X_pc, Y)
        _, _, p_npc, _, _ = ols_hc3_matrix(X_pc, np.abs(resid_pc))
        fdr_npc = multipletests(p_npc, method="fdr_bh")[1]
        n_pc = int(np.sum(fdr_npc < 0.05))
        n_mean_pc = int(np.sum(multipletests(p_mpc, method="fdr_bh")[1] < 0.05))

        # Double GLM on counts
        _, p_dglm = run_double_glm_fast(X_base, resid_m)
        fdr_dglm = multipletests(p_dglm, method="fdr_bh")[1]
        n_dglm = int(np.sum(fdr_dglm < 0.05))

        row = {
            "tissue": label,
            "N": N,
            "G_counts": G,
            "pure_mean": n_pure_mean,
            "total_mean": n_mean,
            "pure_noise": n_pure_noise,
            "counts_glejser": n_glej,
            "counts_im2000": n_im,
            "counts_dglm": n_dglm,
            "counts_batch": n_batch,
            "counts_batch_10pcs": n_pc,
            "mean_10pcs": n_mean_pc,
        }
        count_rows.append(row)
        print(
            f"  {label:24s} N={N:3d} G={G:5d} | PureMean={n_pure_mean:4d} | Glej={n_glej:3d} (PN={n_pure_noise:3d}) | Im={n_im:2d} | DGLM={n_dglm:3d} | +Batch={n_batch:2d} | +10PCs={n_pc:2d}",
            flush=True,
        )

        # Colon muscularis adjustment on raw counts
        if slug == "colon_transverse":
            musc_idx = [i for i, g in enumerate(g_keep) if g in MUSC_GENES]
            musc_score = Y[:, musc_idx].mean(axis=1)
            X_musc = build_design(meta_sub, extra_cols=[musc_score], include_batch=False)
            _, _, _, res_mu, _ = ols_hc3_matrix(X_musc, Y)
            _, _, p_nmu, _, _ = ols_hc3_matrix(X_musc, np.abs(res_mu))
            n_glej_mu = int(np.sum(multipletests(p_nmu, method="fdr_bh")[1] < 0.05))
            tau_mu = np.mean(np.sign(res_mu), axis=0, keepdims=True)
            _, _, p_im_mu, _, _ = ols_hc3_matrix(X_musc, np.abs(res_mu) - tau_mu * res_mu)
            n_im_mu = int(np.sum(multipletests(p_im_mu, method="fdr_bh")[1] < 0.05))
            _, p_dg_mu = run_double_glm_fast(X_musc, res_mu)
            n_dg_mu = int(np.sum(multipletests(p_dg_mu, method="fdr_bh")[1] < 0.05))
            print(
                f"  {'Colon (+Musc. Counts)':24s} N={N:3d} G={G:5d} | Glej={n_glej_mu} | Im={n_im_mu} | DGLM={n_dg_mu}",
                flush=True,
            )
            count_rows.append({
                "tissue": "Colon - Transverse (+Musc.)",
                "N": N,
                "G_counts": G,
                "pure_mean": np.nan,
                "total_mean": np.nan,
                "pure_noise": 0,
                "counts_glejser": n_glej_mu,
                "counts_im2000": n_im_mu,
                "counts_dglm": n_dg_mu,
                "counts_batch": 0,
                "counts_batch_10pcs": 0,
                "mean_10pcs": np.nan,
            })

    df_cnt = pd.DataFrame(count_rows)
    df_cnt.to_csv(os.path.join(OUT_DIR, "count_based_tmm_cpm_audit.csv"), index=False)
    nc = df_cnt[~df_cnt["tissue"].str.startswith("Colon")]
    print(
        f"  --> 11 non-colon sums (Counts): Glejser={nc['counts_glejser'].sum()}, PureNoise={nc['pure_noise'].sum()}, Im={nc['counts_im2000'].sum()}, DGLM={nc['counts_dglm'].sum()}, +SMGEBTCH={nc['counts_batch'].sum()}, +10PCs={nc['counts_batch_10pcs'].sum()}",
        flush=True,
    )

    # =========================================================
    # PART 2: PER-GENE FREEDMAN-LANE (B = 19,999) ON SURVIVING HITS
    # =========================================================
    print("\n=== PART 2: PER-GENE FREEDMAN-LANE (B = 19,999) ===", flush=True)
    fl_rows = []
    for slug, label in TISSUES:
        tpm_path = os.path.join(TPM_DIR, f"gene_tpm_v10_{slug}.gct.gz")
        genes, cols, tpm = load_gct(tpm_path, meta.index)
        meta_sub = meta.loc[cols]
        med_tpm = np.median(tpm, axis=1)
        nz_frac = np.mean(tpm > 0, axis=1)
        keep = (med_tpm >= 1.0) & (nz_frac >= 0.90)
        Y = np.log2(tpm[keep, :] + 1.0).T
        g_keep = genes[keep]
        G = Y.shape[1]

        X_base = build_design(meta_sub, include_batch=False)
        _, _, _, resid_m, _ = ols_hc3_matrix(X_base, Y)
        abs_e = np.abs(resid_m)
        _, t_hc3, p_hc3, _, _ = ols_hc3_matrix(X_base, abs_e)
        fdr_hc3 = multipletests(p_hc3, method="fdr_bh")[1]
        hit_idx = np.where(fdr_hc3 < 0.05)[0]

        if len(hit_idx) == 0:
            fl_rows.append({
                "tissue": label,
                "n_glejser_hits": 0,
                "n_fl_p005": 0,
                "n_fl_bonf_gw": 0,
                "n_fl_fdr_gw": 0,
                "median_p_fl": np.nan,
                "min_p_fl": np.nan,
            })
            continue

        t_obs, p_fl = freedman_lane_per_gene(X_base, abs_e[:, hit_idx], B=19999, seed=2026)
        # Genome-wide BH-FDR conservatively assuming non-tested genes have p_hc3 (or p > max(p_fl))
        p_combined = p_hc3.copy()
        p_combined[hit_idx] = p_fl
        fdr_fl_gw = multipletests(p_combined, method="fdr_bh")[1][hit_idx]

        n_p005 = int(np.sum(p_fl < 0.05))
        n_bonf = int(np.sum(p_fl < (0.05 / G)))
        n_fdr_gw = int(np.sum(fdr_fl_gw < 0.05))
        fl_rows.append({
            "tissue": label,
            "n_glejser_hits": int(len(hit_idx)),
            "n_fl_p005": n_p005,
            "n_fl_bonf_gw": n_bonf,
            "n_fl_fdr_gw": n_fdr_gw,
            "median_p_fl": float(np.median(p_fl)),
            "min_p_fl": float(np.min(p_fl)),
        })
        print(
            f"  {label:24s} hits={len(hit_idx):3d} | p_FL<0.05: {n_p005:3d} | GW-FDR_FL<0.05: {n_fdr_gw:3d} | med_p_FL={np.median(p_fl):.4g} | min_p_FL={np.min(p_fl):.4g}",
            flush=True,
        )

    df_fl = pd.DataFrame(fl_rows)
    df_fl.to_csv(os.path.join(OUT_DIR, "freedman_lane_19999_per_gene.csv"), index=False)

    # =========================================================
    # PART 3: POSITIVE-CONTROL SIMULATED NOISE SPIKE-IN RECOVERY
    # =========================================================
    print("\n=== PART 3: POSITIVE-CONTROL SIMULATED NOISE SPIKE-IN RECOVERY ===", flush=True)
    sim_tissues = [
        ("muscle_skeletal", "Muscle - Skeletal"),
        ("whole_blood", "Whole Blood"),
        ("heart_left_ventricle", "Heart - Left Ventricle"),
        ("brain_cortex", "Brain - Cortex"),
        ("liver", "Liver"),
    ]
    sim_rows = []
    rng = np.random.default_rng(42)
    N_SPIKE = 200
    GAMMAS = [0.25, 0.35, 0.50]

    for slug, label in sim_tissues:
        tpm_path = os.path.join(TPM_DIR, f"gene_tpm_v10_{slug}.gct.gz")
        genes, cols, tpm = load_gct(tpm_path, meta.index)
        meta_sub = meta.loc[cols]
        N = len(cols)
        med_tpm = np.median(tpm, axis=1)
        nz_frac = np.mean(tpm > 0, axis=1)
        keep = (med_tpm >= 1.0) & (nz_frac >= 0.90)
        Y_orig = np.log2(tpm[keep, :] + 1.0).T
        G = Y_orig.shape[1]

        X_base = build_design(meta_sub, include_batch=False)
        X_batch = build_design(meta_sub, include_batch=True)
        _, _, _, resid_orig, beta_orig = ols_hc3_matrix(X_base, Y_orig)
        Y_hat = X_base @ beta_orig

        age_z = (meta_sub["AGE_NUM"].values - meta_sub["AGE_NUM"].values.mean()) / meta_sub["AGE_NUM"].values.std()
        spike_idx = rng.choice(G, size=N_SPIKE, replace=False)
        is_spike = np.zeros(G, dtype=bool)
        is_spike[spike_idx] = True

        for gamma in GAMMAS:
            # Multiplicative heteroscedasticity preserving real skewness & covariates
            # Variance ratio across +1 SD vs -1 SD of age = exp(4*gamma); SD ratio across 2 SD = exp(2*gamma)
            scale = np.exp(gamma * age_z)[:, None]
            # Normalize scale so overall residual RMS stays comparable
            scale = scale / np.sqrt(np.mean(scale ** 2))
            Y_sim = Y_orig.copy()
            Y_sim[:, spike_idx] = Y_hat[:, spike_idx] + resid_orig[:, spike_idx] * scale

            # Run full Joint OLS + HC3
            _, _, _, res_s, _ = ols_hc3_matrix(X_base, Y_sim)
            abs_es = np.abs(res_s)
            coef_g, _, p_g, _, _ = ols_hc3_matrix(X_base, abs_es)
            fdr_g = multipletests(p_g, method="fdr_bh")[1]

            # Realized mean standardized |beta_std| of spiked genes
            # beta_std = coef * sd(age_dec) / sd(|e|)
            sd_age_dec = np.std(X_base[:, 1])
            sd_abse = np.std(abs_es[:, spike_idx], axis=0)
            mean_beta_std = float(np.mean(np.abs(coef_g[spike_idx]) * sd_age_dec / np.maximum(sd_abse, 1e-12)))

            tpr_glej = 100.0 * np.mean(fdr_g[is_spike] < 0.05)
            fpr_glej = 100.0 * np.mean(fdr_g[~is_spike] < 0.05)

            # Im (2000)
            tau_s = np.mean(np.sign(res_s), axis=0, keepdims=True)
            _, _, p_im, _, _ = ols_hc3_matrix(X_base, abs_es - tau_s * res_s)
            fdr_im = multipletests(p_im, method="fdr_bh")[1]
            tpr_im = 100.0 * np.mean(fdr_im[is_spike] < 0.05)

            # Double GLM
            _, p_dg = run_double_glm_fast(X_base, res_s)
            fdr_dg = multipletests(p_dg, method="fdr_bh")[1]
            tpr_dg = 100.0 * np.mean(fdr_dg[is_spike] < 0.05)

            # + SMGEBTCH
            _, _, _, res_sb, _ = ols_hc3_matrix(X_batch, Y_sim)
            _, _, p_gb, _, _ = ols_hc3_matrix(X_batch, np.abs(res_sb))
            fdr_gb = multipletests(p_gb, method="fdr_bh")[1]
            tpr_batch = 100.0 * np.mean(fdr_gb[is_spike] < 0.05)

            sim_rows.append({
                "tissue": label,
                "N": N,
                "gamma": gamma,
                "sd_ratio_2sd": float(np.exp(2.0 * gamma)),
                "realized_beta_std": mean_beta_std,
                "tpr_glejser_pct": tpr_glej,
                "fpr_glejser_pct": fpr_glej,
                "tpr_im2000_pct": tpr_im,
                "tpr_dglm_pct": tpr_dg,
                "tpr_batch_pct": tpr_batch,
            })
            print(
                f"  {label:22s} (N={N:3d}) gamma={gamma:.2f} (SD×{np.exp(2*gamma):.2f}, |β|={mean_beta_std:.3f}) | TPR: Glej={tpr_glej:5.1f}% Im={tpr_im:5.1f}% DGLM={tpr_dg:5.1f}% +Batch={tpr_batch:5.1f}% | FPR={fpr_glej:.3f}%",
                flush=True,
            )

    df_sim = pd.DataFrame(sim_rows)
    df_sim.to_csv(os.path.join(OUT_DIR, "positive_control_spikein_simulation.csv"), index=False)
    print(f"\nALL 3 AUDITS COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
