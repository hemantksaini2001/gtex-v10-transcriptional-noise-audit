"""Initial GTEx v10 bulk screen, UPR enrichment, and exploratory Shannon entropy (S11)."""
import os
import gzip
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "data/gtex_v10"
TISSUE_DIR = os.path.join(DATA_DIR, "tissues")
OUT_DIR = "results/discovery"
os.makedirs(OUT_DIR, exist_ok=True)

AGE_MIDPOINTS = {
    "20-29": 25.0,
    "30-39": 35.0,
    "40-49": 45.0,
    "50-59": 55.0,
    "60-69": 65.0,
    "70-79": 75.0,
}

TISSUE_MAP = [
    ("brain_cortex", "Brain - Cortex", "Post-Mitotic"),
    ("heart_left_ventricle", "Heart - Left Ventricle", "Post-Mitotic"),
    ("muscle_skeletal", "Muscle - Skeletal", "Post-Mitotic"),
    ("liver", "Liver", "Metabolic"),
    ("adipose_subcutaneous", "Adipose - Subcutaneous", "Metabolic"),
    ("lung", "Lung", "Metabolic"),
    ("artery_aorta", "Artery - Aorta", "Metabolic"),
    ("thyroid", "Thyroid", "Metabolic"),
    ("whole_blood", "Whole Blood", "Proliferative"),
    ("skin_sun_exposed_lower_leg", "Skin - Sun Exposed (Lower leg)", "Proliferative"),
    ("skin_not_sun_exposed_suprapubic", "Skin - Not Sun Exposed (Suprapubic)", "Proliferative"),
    ("colon_transverse", "Colon - Transverse", "Proliferative"),
]

CORE_HALLMARKS = [
    "Oxidative Phosphorylation",
    "Inflammatory Response",
    "TNF-alpha Signaling via NF-kB",
    "Unfolded Protein Response",
    "DNA Repair",
    "p53 Pathway",
    "Interferon Gamma Response",
    "mTORC1 Signaling",
    "Apoptosis",
    "Reactive Oxygen Species Pathway",
]


def load_gmt(path):
    sets = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0].strip()
                genes = set(g.strip() for g in parts[2:] if g.strip())
                sets[name] = genes
    return sets


def extract_subject_id(sample_id):
    parts = str(sample_id).split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else str(sample_id)


def vectorized_ols_hc3(Y, x):
    """Y: (G, N), x: (N,). Returns beta, tval, pval, resid."""
    N = len(x)
    X = np.column_stack([np.ones(N), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    P = XtX_inv @ X.T  # (2, N)
    # Hat diagonal h_j
    h = np.sum((X @ XtX_inv) * X, axis=1)  # (N,)
    inv_1mh2 = 1.0 / ((1.0 - h) ** 2)

    B = Y @ P.T  # (G, 2)
    Y_hat = B @ X.T  # (G, N)
    E = Y - Y_hat  # (G, N)

    c1_sq = P[1, :] ** 2  # (N,)
    var_b1 = (E ** 2) @ (c1_sq * inv_1mh2)  # (G,)
    se_b1 = np.sqrt(np.maximum(var_b1, 1e-18))
    beta1 = B[:, 1]
    tval = beta1 / se_b1
    pval = 2.0 * stats.t.sf(np.abs(tval), df=N - 2)
    return beta1, tval, pval, E


def equalized_entropy_by_decade(R, age_mid, n_bins=8, n_boot=60, seed=42):
    """Compute average gene-level Shannon entropy per age decade with equalized downsampling."""
    rng = np.random.default_rng(seed)
    decades = sorted(np.unique(age_mid))
    # Keep decades with >= 15 samples
    valid_decades = [d for d in decades if np.sum(age_mid == d) >= 15]
    if len(valid_decades) < 4:
        return {}
    n_min = min(np.sum(age_mid == d) for d in valid_decades)
    # Use a subsample of up to 500 genes if large, or all genes in a pathway
    G = R.shape[0]
    if G == 0:
        return {}
    # Precompute per-gene quantile bin edges across all samples
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(R, qs, axis=1).T  # (G, n_bins+1)
    edges[:, 0] -= 1e-6
    edges[:, -1] += 1e-6

    out = {}
    for d in valid_decades:
        idx_pool = np.where(age_mid == d)[0]
        boot_vals = np.zeros(n_boot)
        for b in range(n_boot):
            sub_idx = rng.choice(idx_pool, size=n_min, replace=False)
            sub_R = R[:, sub_idx]  # (G, n_min)
            # Vectorized binning: compare against internal edges (n_bins - 1)
            # bin_idx in [0, n_bins-1]
            ent_sum = 0.0
            for g in range(G):
                hist, _ = np.histogram(sub_R[g], bins=edges[g])
                p = hist / n_min
                p = p[p > 0]
                ent_sum += -np.sum(p * np.log2(p))
            boot_vals[b] = ent_sum / G
        out[int(d)] = float(np.mean(boot_vals))
    return out


def main():
    samples = pd.read_csv(
        os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"),
        sep="\t",
        usecols=["SAMPID", "SMTSD", "SMRIN", "SMTSISCH"],
        low_memory=False,
    )
    samples["SUBJID"] = samples["SAMPID"].map(extract_subject_id)

    subjects = pd.read_csv(
        os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"),
        sep="\t",
        usecols=["SUBJID", "SEX", "AGE"],
        low_memory=False,
    )
    meta_all = samples.merge(subjects, on="SUBJID", how="inner")
    meta_all["age_mid"] = meta_all["AGE"].map(AGE_MIDPOINTS)
    meta_all["age_dec"] = (meta_all["age_mid"] - 25.0) / 10.0
    meta_all = meta_all.dropna(subset=["age_dec", "SEX", "SMRIN", "SMTSISCH"]).copy()
    meta_all["SEX"] = meta_all["SEX"].astype(float)
    meta_all["SMRIN"] = meta_all["SMRIN"].astype(float)
    meta_all["SMTSISCH"] = meta_all["SMTSISCH"].astype(float)
    meta_all = meta_all.set_index("SAMPID")

    hallmarks = load_gmt(os.path.join(DATA_DIR, "MSigDB_Hallmark_2020.gmt"))
    print(f"Loaded {len(hallmarks)} MSigDB Hallmarks.")

    tissue_summaries = []
    hallmark_records = []
    decade_records = []

    for slug, smtsd, comp in TISSUE_MAP:
        fpath = os.path.join(TISSUE_DIR, f"gene_tpm_v10_{slug}.gct.gz")
        df = pd.read_csv(fpath, sep="\t", skiprows=2, low_memory=False)
        sample_cols = [c for c in df.columns[2:] if c in meta_all.index]
        meta = meta_all.loc[sample_cols].copy()

        expr = df[sample_cols].to_numpy(dtype=np.float64)
        keep_mask = (expr >= 0.1).mean(axis=1) >= 0.20
        df_f = df.loc[keep_mask, ["Name", "Description"]].reset_index(drop=True)
        log_expr = np.log2(expr[keep_mask] + 1.0)

        # Regress out technical confounders: SEX, SMRIN, SMTSISCH
        X_cov = np.column_stack([
            np.ones(len(meta)),
            meta["SEX"].to_numpy(),
            meta["SMRIN"].to_numpy(),
            meta["SMTSISCH"].to_numpy(),
        ])
        coef, _, _, _ = np.linalg.lstsq(X_cov, log_expr.T, rcond=None)
        R = log_expr - (X_cov @ coef).T  # (G, N)

        age_dec = meta["age_dec"].to_numpy()
        age_mid = meta["age_mid"].to_numpy()

        # 1. Mean shift
        beta_m, t_m, p_m, E_m = vectorized_ols_hc3(R, age_dec)
        # 2. Noise shift (Glejser heteroskedasticity test on mean-detrended residuals)
        abs_E = np.abs(E_m)
        beta_n, t_n, p_n, _ = vectorized_ols_hc3(abs_E, age_dec)

        fdr_m = multipletests(np.nan_to_num(p_m, nan=1.0), method="fdr_bh")[1]
        fdr_n = multipletests(np.nan_to_num(p_n, nan=1.0), method="fdr_bh")[1]

        sig_m = fdr_m < 0.05
        sig_n = fdr_n < 0.05
        pure_noise = sig_n & (~sig_m)
        pure_noise_up = pure_noise & (beta_n > 0)
        pure_noise_down = pure_noise & (beta_n < 0)
        pure_mean = sig_m & (~sig_n)
        concordant = sig_m & sig_n
        stable = (~sig_m) & (~sig_n)

        # Jaccard similarity between all sig_m and all sig_n
        union_mn = np.sum(sig_m | sig_n)
        jaccard = (np.sum(concordant) / union_mn) if union_mn > 0 else 0.0
        r_corr, _ = stats.spearmanr(np.abs(t_m), t_n)

        tissue_summaries.append({
            "slug": slug,
            "tissue": smtsd,
            "compartment": comp,
            "n_samples": len(sample_cols),
            "n_genes": len(df_f),
            "n_pure_noise": int(np.sum(pure_noise)),
            "n_pure_noise_up": int(np.sum(pure_noise_up)),
            "n_pure_noise_down": int(np.sum(pure_noise_down)),
            "n_pure_mean": int(np.sum(pure_mean)),
            "n_concordant": int(np.sum(concordant)),
            "n_stable": int(np.sum(stable)),
            "pct_pure_noise": 100.0 * np.mean(pure_noise),
            "pct_pure_mean": 100.0 * np.mean(pure_mean),
            "jaccard_deg_dng": jaccard,
            "spearman_abs_tmean_tnoise": r_corr,
        })

        # Save per-tissue gene results
        res_df = pd.DataFrame({
            "gene_id": df_f["Name"],
            "gene_symbol": df_f["Description"],
            "beta_mean": beta_m,
            "t_mean": t_m,
            "p_mean": p_m,
            "fdr_mean": fdr_m,
            "beta_noise": beta_n,
            "t_noise": t_n,
            "p_noise": p_n,
            "fdr_noise": fdr_n,
            "category": np.select(
                [pure_noise_up, pure_noise_down, pure_mean, concordant],
                ["Pure-Noise-Up", "Pure-Noise-Down", "Pure-Mean", "Concordant"],
                default="Stable",
            ),
        })
        res_df.to_csv(os.path.join(OUT_DIR, f"{slug}_genes.csv.gz"), index=False, compression="gzip")

        # Hallmark pathway analysis
        symbols = df_f["Description"].to_numpy()
        for h_name in CORE_HALLMARKS:
            gset = hallmarks.get(h_name, set())
            in_set = np.array([s in gset for s in symbols], dtype=bool)
            n_in = int(np.sum(in_set))
            if n_in < 15:
                continue
            # Mann-Whitney U for t_noise and |t_mean| vs background
            _, p_mw_noise = stats.mannwhitneyu(t_n[in_set], t_n[~in_set], alternative="two-sided")
            _, p_mw_mean = stats.mannwhitneyu(np.abs(t_m[in_set]), np.abs(t_m[~in_set]), alternative="two-sided")
            # Fisher exact test for Pure-Noise-Up enrichment
            a = int(np.sum(in_set & pure_noise_up))
            b = int(np.sum(in_set & ~pure_noise_up))
            c = int(np.sum(~in_set & pure_noise_up))
            d = int(np.sum(~in_set & ~pure_noise_up))
            odds_pn, p_fish_pn = stats.fisher_exact([[a, b], [c, d]], alternative="greater")

            hallmark_records.append({
                "tissue": smtsd,
                "compartment": comp,
                "hallmark": h_name,
                "n_genes": n_in,
                "mean_t_noise": float(np.mean(t_n[in_set])),
                "median_t_noise": float(np.median(t_n[in_set])),
                "mean_t_mean": float(np.mean(t_m[in_set])),
                "mean_abs_t_mean": float(np.mean(np.abs(t_m[in_set]))),
                "p_mw_noise": float(p_mw_noise),
                "p_mw_mean": float(p_mw_mean),
                "n_pure_noise_up": a,
                "pct_pure_noise_up": 100.0 * a / n_in,
                "n_pure_mean": int(np.sum(in_set & pure_mean)),
                "pct_pure_mean": 100.0 * np.sum(in_set & pure_mean) / n_in,
                "or_pure_noise_up": float(odds_pn),
                "p_fisher_pure_noise_up": float(p_fish_pn),
            })

        # Decade-by-decade trajectory for top 3 aging hallmarks + global transcriptome (sample 400 genes)
        for label, mask in [
            ("Global (400-gene sample)", np.arange(len(df_f)) % max(1, len(df_f) // 400) == 0),
            ("Oxidative Phosphorylation", np.array([s in hallmarks.get("Oxidative Phosphorylation", set()) for s in symbols])),
            ("Inflammatory Response", np.array([s in hallmarks.get("Inflammatory Response", set()) for s in symbols])),
            ("Unfolded Protein Response", np.array([s in hallmarks.get("Unfolded Protein Response", set()) for s in symbols])),
        ]:
            if np.sum(mask) < 15:
                continue
            ent_map = equalized_entropy_by_decade(R[mask], age_mid, n_bins=8, n_boot=50, seed=42)
            # Also compute mean absolute deviation from young (20-29 or 30-39) mean expression
            young_mask = age_mid <= 35
            if np.sum(young_mask) < 10:
                young_mask = age_mid <= 45
            young_mean = np.mean(R[mask][:, young_mask], axis=1)
            for dec_age, ent_val in ent_map.items():
                d_mask = age_mid == dec_age
                dec_mean_shift = float(np.mean(np.abs(np.mean(R[mask][:, d_mask], axis=1) - young_mean)))
                dec_iqr = float(np.mean(np.subtract(*np.percentile(R[mask][:, d_mask], [75, 25], axis=1))))
                decade_records.append({
                    "tissue": smtsd,
                    "compartment": comp,
                    "pathway": label,
                    "age_mid": dec_age,
                    "n_dec": int(np.sum(d_mask)),
                    "shannon_entropy": ent_val,
                    "mean_iqr": dec_iqr,
                    "mean_abs_shift_vs_young": dec_mean_shift,
                })

        print(
            f"{smtsd:38s} | N={len(sample_cols):4d} | G={len(df_f):5d} | "
            f"PureNoise={np.sum(pure_noise):4d} (Up={np.sum(pure_noise_up):4d}) | "
            f"PureMean={np.sum(pure_mean):5d} | Conc={np.sum(concordant):4d} | "
            f"Jaccard={jaccard:.3f}"
        )

    sum_df = pd.DataFrame(tissue_summaries)
    hm_df = pd.DataFrame(hallmark_records)
    hm_df["fdr_mw_noise"] = multipletests(hm_df["p_mw_noise"], method="fdr_bh")[1]
    hm_df["fdr_fisher_pure_noise_up"] = multipletests(hm_df["p_fisher_pure_noise_up"], method="fdr_bh")[1]
    dec_df = pd.DataFrame(decade_records)

    sum_df.to_csv(os.path.join(OUT_DIR, "tissue_summary.csv"), index=False)
    hm_df.to_csv(os.path.join(OUT_DIR, "hallmark_enrichment.csv"), index=False)
    dec_df.to_csv(os.path.join(OUT_DIR, "decade_trajectories.csv"), index=False)
    print("\nALL 12 TISSUES COMPLETED!")


if __name__ == "__main__":
    main()
