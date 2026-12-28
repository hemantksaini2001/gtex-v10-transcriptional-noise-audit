"""
Threshold-Free Standardized Age Effect-Size Distributions (|beta_std|) Across All 12 GTEx v10 Organs (S12).
Computes empirical quantiles (median, p90, p95, p99) and tail exceedance fractions (>=0.15, >=0.20)
for Mean, Glejser |e|, and Im (2000) skewness-corrected dispersion across all 169,347 non-colon tests + Colon.

Usage:
    python scripts/10_run_effect_size_distributions.py
"""
import os
import gzip
import numpy as np
import pandas as pd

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
    ("Skin - Sun Exposed (Lower leg)", "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz"),
    ("Skin - Not Sun Exposed (Suprapubic)", "gene_tpm_v10_skin_not_sun_exposed_suprapubic.gct.gz"),
    ("Colon - Transverse", "gene_tpm_v10_colon_transverse.gct.gz"),
]


def std_beta(X, Y):
    B = np.linalg.pinv(X.T @ X) @ (X.T @ Y)
    sd_a = np.std(X[:, 1], ddof=0)
    sd_y = np.maximum(np.std(Y, axis=0, ddof=0), 1e-12)
    return np.abs(B[1, :]) * (sd_a / sd_y), Y - X @ B


def summarize_dist(arr):
    return {
        "med": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "ge015": float(np.mean(arr >= 0.15)),
        "ge020": float(np.mean(arr >= 0.20)),
    }


def main():
    subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
    samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
    samp["SUBJID"] = samp["SAMPID"].str.extract(r"^(GTEX-[^-]+)")
    meta_all = samp[samp["SMAFRZE"] == "RNASEQ"].merge(subj, on="SUBJID", how="inner")

    rows = []
    pool_m, pool_g, pool_i = [], [], []
    for organ, fname in TISSUES:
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
        N, G = Y.shape
        a_dec = (sub_meta["AGE"].map(AGE_MAP).to_numpy() - 25.0) / 10.0
        sex = (sub_meta["SEX"].to_numpy() == 2).astype(np.float64)
        rin = sub_meta["SMRIN"].to_numpy(dtype=np.float64)
        isch = sub_meta["SMTSISCH"].to_numpy(dtype=np.float64)
        dth = sub_meta["DTHHRDY"].astype(int).to_numpy()
        dth_d = np.column_stack([(dth == k).astype(np.float64) for k in [1, 2, 3, 4]])
        dth_d = dth_d[:, np.any(dth_d > 0, axis=0)]
        X = np.column_stack([np.ones(N), a_dec, sex, rin, isch, dth_d])

        bm, E = std_beta(X, Y)
        abs_E = np.abs(E)
        bg, _ = std_beta(X, abs_E)
        tau = np.mean(np.sign(E), axis=0, keepdims=True)
        bi, _ = std_beta(X, abs_E - tau * E)

        if organ != "Colon - Transverse":
            pool_m.append(bm); pool_g.append(bg); pool_i.append(bi)
        sm, sg, si = summarize_dist(bm), summarize_dist(bg), summarize_dist(bi)
        rows.append({
            "Organ": organ, "N": N, "G": G,
            **{f"Mean_{k}": v for k, v in sm.items()},
            **{f"Glejser_{k}": v for k, v in sg.items()},
            **{f"Im2000_{k}": v for k, v in si.items()},
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "effect_size_distributions_s12.csv"), index=False)
    print("[OK] Saved S12 threshold-free standardized effect-size distributions.")


if __name__ == "__main__":
    main()
