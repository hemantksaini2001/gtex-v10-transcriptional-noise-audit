"""
Composition Negative Controls (Transverse Colon) & 5-Organ Non-Colon Composition Sensitivity (S10).
Reproduces Supplementary Table S10:
  - Panel A: 3-arm 50-draw negative controls on Colon - Transverse (N = 478, G = 16,502, seed = 2026):
      1. Unrestricted random 5-gene scores
      2. Muscularis-orthogonal random 5-gene scores (sampled from genes with |r(gene, musc_score)| < 0.10)
      3. Pure i.i.d. Gaussian N(0, 1) noise scores
  - Panel B: Systematic tissue-specific 5-gene cell-type marker sensitivity across all 5 hit-bearing non-colon organs.

Usage:
    python scripts/09_run_colon_negcontrols_and_noncolon_composition.py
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
MUSC_MARKERS = ["MYH11", "ACTA2", "TAGLN", "CNN1", "DES"]
NONCOLON_MARKERS = [
    ("Muscle - Skeletal", "gene_tpm_v10_muscle_skeletal.gct.gz", ["MYH7", "TNNT1", "TNNI1", "MYL2", "MYL3"]),
    ("Artery - Aorta", "gene_tpm_v10_artery_aorta.gct.gz", ["PECAM1", "VWF", "CDH5", "KDR", "ERG"]),
    ("Skin - Sun Exposed (Lower leg)", "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz", ["KRT1", "KRT10", "KRT14", "KRT5", "DSG1"]),
    ("Whole Blood", "gene_tpm_v10_whole_blood.gct.gz", ["CSF3R", "CXCR2", "FCGR3B", "S100A8", "S100A9"]),
    ("Adipose - Subcutaneous", "gene_tpm_v10_adipose_subcutaneous.gct.gz", ["CD68", "CD163", "C1QA", "C1QB", "TYROBP"]),
]


def ols_hc3_pvals(X, Y, col_idx=1):
    N, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    P = XtX_inv @ X.T
    B = P @ Y
    E = Y - X @ B
    h = np.sum((X @ XtX_inv) * X, axis=1)
    scale = 1.0 / np.maximum(1.0 - h, 1e-4)
    w = (P[col_idx, :] * scale) ** 2
    se = np.sqrt(np.maximum(w @ (E ** 2), 1e-30))
    t = B[col_idx, :] / se
    df = max(N - int(np.linalg.matrix_rank(X)), 1)
    return 2.0 * stats.t.sf(np.abs(t), df=df), E


def count_glejser_and_im(X, Y):
    _, E = ols_hc3_pvals(X, Y, col_idx=1)
    abs_E = np.abs(E)
    p_gl, _ = ols_hc3_pvals(X, abs_E, col_idx=1)
    n_gl = int(np.sum(multipletests(p_gl, method="fdr_bh")[1] < 0.05))
    # Im (2000) skewness-corrected Glejser: |e| - tau * e, where tau = mean(sign(e))
    tau = np.mean(np.sign(E), axis=0, keepdims=True)
    Y_im = abs_E - tau * E
    p_im, _ = ols_hc3_pvals(X, Y_im, col_idx=1)
    n_im = int(np.sum(multipletests(p_im, method="fdr_bh")[1] < 0.05))
    return n_gl, n_im


def zscore_marker_composite(df_expr, sample_cols, symbols):
    sub = df_expr[df_expr["Description"].isin(symbols)][sample_cols].to_numpy(dtype=np.float64)
    comp = np.mean(np.log2(sub + 1.0), axis=0)
    return (comp - comp.mean()) / np.maximum(comp.std(ddof=0), 1e-12)


def load_tissue(fname, meta_all):
    with gzip.open(os.path.join(TPM_DIR, fname), "rt") as f:
        _ = f.readline(); _ = f.readline()
        df = pd.read_csv(f, sep="\t")
    sample_cols = [c for c in df.columns if c not in ("Name", "Description")]
    sub_meta = meta_all[meta_all["SAMPID"].isin(sample_cols)].dropna(
        subset=["AGE", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]
    ).drop_duplicates("SAMPID").copy()
    keep = sub_meta["SAMPID"].tolist()
    mat = df[keep].to_numpy(dtype=np.float64)
    mask = (np.median(mat, axis=1) >= 1.0) & (np.mean(mat > 0.0, axis=1) >= 0.90)
    Y = np.log2(mat[mask, :] + 1.0).T
    N = len(sub_meta)
    a_dec = (sub_meta["AGE"].map(AGE_MAP).to_numpy() - 25.0) / 10.0
    sex = (sub_meta["SEX"].to_numpy() == 2).astype(np.float64)
    rin = sub_meta["SMRIN"].to_numpy(dtype=np.float64)
    isch = sub_meta["SMTSISCH"].to_numpy(dtype=np.float64)
    dth = sub_meta["DTHHRDY"].astype(int).to_numpy()
    dth_d = np.column_stack([(dth == k).astype(np.float64) for k in [1, 2, 3, 4]])
    dth_d = dth_d[:, np.any(dth_d > 0, axis=0)]
    X = np.column_stack([np.ones(N), a_dec, sex, rin, isch, dth_d])
    return df, keep, Y, X


def main():
    subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
    samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
    samp["SUBJID"] = samp["SAMPID"].str.extract(r"^(GTEX-[^-]+)")
    meta_all = samp[samp["SMAFRZE"] == "RNASEQ"].merge(subj, on="SUBJID", how="inner")

    # Panel A: Transverse Colon 3-arm 50-draw negative controls (seed = 2026)
    df_c, keep_c, Y_c, X_c = load_tissue("gene_tpm_v10_colon_transverse.gct.gz", meta_all)
    musc = zscore_marker_composite(df_c, keep_c, MUSC_MARKERS)
    Yc_z = (Y_c - Y_c.mean(axis=0)) / np.maximum(Y_c.std(axis=0), 1e-12)
    r_musc = np.abs((Yc_z.T @ musc) / len(musc))
    ortho_idx = np.where(r_musc < 0.10)[0]

    rng = np.random.default_rng(2026)
    arm_rows = []
    for arm_name in ["Unrestricted_5gene", "Muscularis_Orthogonal_5gene", "Gaussian_N01"]:
        gls, ims = [], []
        for _ in range(50):
            if arm_name == "Unrestricted_5gene":
                idx = rng.choice(Y_c.shape[1], size=5, replace=False)
                sc = Yc_z[:, idx].mean(axis=1)
            elif arm_name == "Muscularis_Orthogonal_5gene":
                idx = rng.choice(ortho_idx, size=5, replace=False)
                sc = Yc_z[:, idx].mean(axis=1)
            else:
                sc = rng.standard_normal(Y_c.shape[0])
            sc = (sc - sc.mean()) / np.maximum(sc.std(), 1e-12)
            n_gl, n_im = count_glejser_and_im(np.column_stack([X_c, sc]), Y_c)
            gls.append(n_gl); ims.append(n_im)
        arm_rows.append({
            "Arm": arm_name, "Glejser_Median": np.median(gls),
            "Glejser_Q25": np.percentile(gls, 25), "Glejser_Q75": np.percentile(gls, 75),
            "Glejser_ZeroCount": int(np.sum(np.array(gls) == 0)),
            "Im2000_Median": np.median(ims),
        })
    pd.DataFrame(arm_rows).to_csv(os.path.join(OUT_DIR, "colon_negative_controls_s10.csv"), index=False)

    # Panel B: 5-organ non-colon composition sensitivity
    nc_rows = []
    for organ, fname, markers in NONCOLON_MARKERS:
        df_o, keep_o, Y_o, X_o = load_tissue(fname, meta_all)
        base_gl, base_im = count_glejser_and_im(X_o, Y_o)
        comp = zscore_marker_composite(df_o, keep_o, markers)
        adj_gl, adj_im = count_glejser_and_im(np.column_stack([X_o, comp]), Y_o)
        nc_rows.append({"Organ": organ, "N": Y_o.shape[0], "Base_Glejser": base_gl, "Adj_Glejser": adj_gl, "Base_Im2000": base_im, "Adj_Im2000": adj_im})
    pd.DataFrame(nc_rows).to_csv(os.path.join(OUT_DIR, "noncolon_composition_s10.csv"), index=False)
    print("[OK] Saved S10 negative-control and non-colon composition sensitivity tables.")


if __name__ == "__main__":
    main()
