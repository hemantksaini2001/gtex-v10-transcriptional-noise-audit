"""Two-step sensitivity checks (+DTHHRDY, +SMGEBTCH) and cross-organ artifact screen."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "data/gtex_v10"
TISSUE_DIR = os.path.join(DATA_DIR, "tissues")
PRIM_DIR = "results/discovery"
OUT_DIR = "results/output"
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


def load_gmt(path):
    gene_to_hm = {}
    sets = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                name = parts[0].strip()
                genes = set(g.strip() for g in parts[2:] if g.strip())
                sets[name] = genes
                for g in genes:
                    gene_to_hm.setdefault(g, []).append(name)
    return sets, gene_to_hm


def extract_subject_id(sample_id):
    parts = str(sample_id).split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else str(sample_id)


def vectorized_ols_hc3(Y, x):
    N = len(x)
    X = np.column_stack([np.ones(N), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    P = XtX_inv @ X.T
    h = np.sum((X @ XtX_inv) * X, axis=1)
    inv_1mh2 = 1.0 / ((1.0 - h) ** 2)

    B = Y @ P.T
    Y_hat = B @ X.T
    E = Y - Y_hat

    c1_sq = P[1, :] ** 2
    var_b1 = (E ** 2) @ (c1_sq * inv_1mh2)
    se_b1 = np.sqrt(np.maximum(var_b1, 1e-18))
    beta1 = B[:, 1]
    tval = beta1 / se_b1
    pval = 2.0 * stats.t.sf(np.abs(tval), df=N - 2)
    return beta1, tval, pval, E


def regress_out_design(log_expr, X_cov):
    coef, _, _, _ = np.linalg.lstsq(X_cov, log_expr.T, rcond=None)
    return log_expr - (X_cov @ coef).T


def build_design_matrix(meta, include_dthhrdy=False, include_batch=False):
    cols = [
        pd.Series(1.0, index=meta.index, name="const"),
        meta["SEX"].astype(float),
        meta["SMRIN"].astype(float),
        meta["SMTSISCH"].astype(float),
    ]
    if include_dthhrdy:
        d_dum = pd.get_dummies(meta["DTHHRDY"].astype(str), prefix="DTH", drop_first=True, dtype=float)
        cols.append(d_dum)
    if include_batch:
        # Pool rare SMNABTCH (<10 samples) to prevent overfitting, plus SMCENTER and SMNABTCHT
        b_counts = meta["SMNABTCH"].value_counts()
        pooled_b = meta["SMNABTCH"].where(meta["SMNABTCH"].isin(b_counts[b_counts >= 10].index), "RARE_BATCH")
        b_dum = pd.get_dummies(pooled_b.astype(str), prefix="BATCH", drop_first=True, dtype=float)
        c_dum = pd.get_dummies(meta["SMCENTER"].astype(str), prefix="CTR", drop_first=True, dtype=float)
        t_dum = pd.get_dummies(meta["SMNABTCHT"].astype(str), prefix="BTYPE", drop_first=True, dtype=float)
        cols.extend([c_dum, t_dum, b_dum])
    X_df = pd.concat(cols, axis=1)
    # Drop zero-variance columns
    X_df = X_df.loc[:, (X_df.nunique() > 1) | (X_df.columns == "const")]
    return X_df.to_numpy(dtype=np.float64), X_df.shape[1]


def equalized_entropy_by_decade(R, age_mid, n_bins=8, n_boot=50, seed=42):
    rng = np.random.default_rng(seed)
    decades = sorted(np.unique(age_mid))
    valid_decades = [d for d in decades if np.sum(age_mid == d) >= 15]
    if len(valid_decades) < 4:
        return {}
    n_min = min(np.sum(age_mid == d) for d in valid_decades)
    G = R.shape[0]
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(R, qs, axis=1).T
    edges[:, 0] -= 1e-6
    edges[:, -1] += 1e-6

    out = {}
    for d in valid_decades:
        idx_pool = np.where(age_mid == d)[0]
        boot_vals = np.zeros(n_boot)
        for b in range(n_boot):
            sub_idx = rng.choice(idx_pool, size=n_min, replace=False)
            sub_R = R[:, sub_idx]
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
        usecols=["SAMPID", "SMTSD", "SMRIN", "SMTSISCH", "SMNABTCH", "SMNABTCHT", "SMCENTER"],
        low_memory=False,
    )
    samples["SUBJID"] = samples["SAMPID"].map(extract_subject_id)

    subjects = pd.read_csv(
        os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"),
        sep="\t",
        usecols=["SUBJID", "SEX", "AGE", "DTHHRDY"],
        low_memory=False,
    )
    meta_all = samples.merge(subjects, on="SUBJID", how="inner")
    meta_all["age_mid"] = meta_all["AGE"].map(AGE_MIDPOINTS)
    meta_all["age_dec"] = (meta_all["age_mid"] - 25.0) / 10.0
    meta_all = meta_all.dropna(subset=["age_dec", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]).copy()
    meta_all["SMNABTCH"] = meta_all["SMNABTCH"].fillna("MISSING")
    meta_all["SMNABTCHT"] = meta_all["SMNABTCHT"].fillna("MISSING")
    meta_all["SMCENTER"] = meta_all["SMCENTER"].fillna("MISSING")
    meta_all = meta_all.set_index("SAMPID")

    hm_sets, gene_to_hm = load_gmt(os.path.join(DATA_DIR, "MSigDB_Hallmark_2020.gmt"))
    upr_set = hm_sets.get("Unfolded Protein Response", set())

    audit_rows = []
    # Track gene replication across tissues for Silent Aging (Pure-Noise-Up in both Primary and S1)
    gene_tissue_hits = {}
    top_tissue_genes = []

    for slug, smtsd, comp in TISSUE_MAP:
        fpath = os.path.join(TISSUE_DIR, f"gene_tpm_v10_{slug}.gct.gz")
        df = pd.read_csv(fpath, sep="\t", skiprows=2, low_memory=False)
        sample_cols = [c for c in df.columns[2:] if c in meta_all.index]
        meta = meta_all.loc[sample_cols].copy()

        expr = df[sample_cols].to_numpy(dtype=np.float64)
        keep_mask = (expr >= 0.1).mean(axis=1) >= 0.20
        df_f = df.loc[keep_mask, ["Name", "Description"]].reset_index(drop=True)
        log_expr = np.log2(expr[keep_mask] + 1.0)
        age_dec = meta["age_dec"].to_numpy()
        age_mid = meta["age_mid"].to_numpy()
        symbols = df_f["Description"].to_numpy()

        # Primary (on exact DTHHRDY-complete sample set for apples-to-apples comparison)
        X0, p0 = build_design_matrix(meta, include_dthhrdy=False, include_batch=False)
        R0 = regress_out_design(log_expr, X0)
        bm0, tm0, pm0, Em0 = vectorized_ols_hc3(R0, age_dec)
        bn0, tn0, pn0, _ = vectorized_ols_hc3(np.abs(Em0), age_dec)
        fdrm0 = multipletests(np.nan_to_num(pm0, nan=1.0), method="fdr_bh")[1]
        fdrn0 = multipletests(np.nan_to_num(pn0, nan=1.0), method="fdr_bh")[1]

        # S1: + DTHHRDY
        X1, p1 = build_design_matrix(meta, include_dthhrdy=True, include_batch=False)
        R1 = regress_out_design(log_expr, X1)
        bm1, tm1, pm1, Em1 = vectorized_ols_hc3(R1, age_dec)
        bn1, tn1, pn1, _ = vectorized_ols_hc3(np.abs(Em1), age_dec)
        fdrm1 = multipletests(np.nan_to_num(pm1, nan=1.0), method="fdr_bh")[1]
        fdrn1 = multipletests(np.nan_to_num(pn1, nan=1.0), method="fdr_bh")[1]

        # S2: + DTHHRDY + SMNABTCH/SMCENTER/SMNABTCHT
        X2, p2 = build_design_matrix(meta, include_dthhrdy=True, include_batch=True)
        R2 = regress_out_design(log_expr, X2)
        bm2, tm2, pm2, Em2 = vectorized_ols_hc3(R2, age_dec)
        bn2, tn2, pn2, _ = vectorized_ols_hc3(np.abs(Em2), age_dec)
        fdrm2 = multipletests(np.nan_to_num(pm2, nan=1.0), method="fdr_bh")[1]
        fdrn2 = multipletests(np.nan_to_num(pn2, nan=1.0), method="fdr_bh")[1]

        rho_s1_noise, _ = stats.spearmanr(tn0, tn1)
        rho_s2_noise, _ = stats.spearmanr(tn0, tn2)
        rho_s1_mean, _ = stats.spearmanr(tm0, tm1)
        rho_s2_mean, _ = stats.spearmanr(tm0, tm2)

        def counts(fm, fn, bn):
            sm = fm < 0.05
            sn = fn < 0.05
            pn = sn & (~sm)
            pnu = pn & (bn > 0)
            pm = sm & (~sn)
            conc = sm & sn
            u = np.sum(sm | sn)
            jac = np.sum(conc) / u if u > 0 else 0.0
            return int(np.sum(pn)), int(np.sum(pnu)), int(np.sum(pm)), int(np.sum(conc)), jac

        pn0_c, pnu0_c, pm0_c, c0, j0 = counts(fdrm0, fdrn0, bn0)
        pn1_c, pnu1_c, pm1_c, c1, j1 = counts(fdrm1, fdrn1, bn1)
        pn2_c, pnu2_c, pm2_c, c2, j2 = counts(fdrm2, fdrn2, bn2)

        # S1 Midlife Entropy Peak check (400-gene subsample)
        sub_mask = np.arange(len(df_f)) % max(1, len(df_f) // 400) == 0
        ent_s1 = equalized_entropy_by_decade(R1[sub_mask], age_mid, n_bins=8, n_boot=50, seed=42)
        peak_dec_s1 = max(ent_s1, key=ent_s1.get) if ent_s1 else np.nan

        # UPR enrichment in S1 and S2 (for Whole Blood especially)
        in_upr = np.array([s in upr_set for s in symbols], dtype=bool)
        pnu1_mask = (fdrn1 < 0.05) & (fdrm1 >= 0.05) & (bn1 > 0)
        pnu2_mask = (fdrn2 < 0.05) & (fdrm2 >= 0.05) & (bn2 > 0)
        if smtsd == "Whole Blood":
            a1 = int(np.sum(in_upr & pnu1_mask))
            b1 = int(np.sum(in_upr & ~pnu1_mask))
            c_1 = int(np.sum(~in_upr & pnu1_mask))
            d1 = int(np.sum(~in_upr & ~pnu1_mask))
            or_upr_s1, p_upr_s1 = stats.fisher_exact([[a1, b1], [c_1, d1]], alternative="greater")

            a2 = int(np.sum(in_upr & pnu2_mask))
            b2 = int(np.sum(in_upr & ~pnu2_mask))
            c_2 = int(np.sum(~in_upr & pnu2_mask))
            d2 = int(np.sum(~in_upr & ~pnu2_mask))
            or_upr_s2, p_upr_s2 = stats.fisher_exact([[a2, b2], [c_2, d2]], alternative="greater")
            print(
                f"\n[WHOLE BLOOD UPR CHECK] S1(+DTHHRDY): {a1}/{int(np.sum(in_upr))} "
                f"(OR={or_upr_s1:.2f}, p={p_upr_s1:.2e}) | "
                f"S2(+DTHHRDY+BATCH): {a2}/{int(np.sum(in_upr))} "
                f"(OR={or_upr_s2:.2f}, p={p_upr_s2:.2e})\n"
            )

        # Robust Pure-Noise-Up genes: significant in Primary AND S1 (+DTHHRDY) AND S2 (+Batch)
        pnu0_mask = (fdrn0 < 0.05) & (fdrm0 >= 0.05) & (bn0 > 0)
        robust_pnu = pnu0_mask & pnu1_mask & pnu2_mask
        for idx in np.where(robust_pnu)[0]:
            sym = symbols[idx]
            gid = df_f.iloc[idx]["Name"]
            key = (gid, sym)
            rec = gene_tissue_hits.setdefault(key, {"tissues": [], "t_noise_s2": [], "beta_noise_s2": [], "beta_mean_s2": []})
            rec["tissues"].append(smtsd)
            rec["t_noise_s2"].append(float(tn2[idx]))
            rec["beta_noise_s2"].append(float(bn2[idx]))
            rec["beta_mean_s2"].append(float(bm2[idx]))

        # Top 10 robust Pure-Noise-Up per tissue
        rob_idx = np.where(robust_pnu)[0]
        if len(rob_idx) > 0:
            order = rob_idx[np.argsort(-tn2[rob_idx])[:10]]
            for rank, idx in enumerate(order, 1):
                sym = symbols[idx]
                top_tissue_genes.append({
                    "tissue": smtsd,
                    "rank": rank,
                    "gene_id": df_f.iloc[idx]["Name"],
                    "gene_symbol": sym,
                    "hallmarks": "; ".join(gene_to_hm.get(sym, [])) or "Other",
                    "beta_noise_s2": float(bn2[idx]),
                    "t_noise_s2": float(tn2[idx]),
                    "fdr_noise_s2": float(fdrn2[idx]),
                    "beta_mean_s2": float(bm2[idx]),
                    "fdr_mean_s2": float(fdrm2[idx]),
                })

        audit_rows.append({
            "tissue": smtsd,
            "compartment": comp,
            "n_samples_complete": len(sample_cols),
            "n_cov_s2": p2,
            "prim_pure_noise": pn0_c,
            "prim_pure_mean": pm0_c,
            "s1_dth_pure_noise": pn1_c,
            "s1_dth_pure_noise_up": pnu1_c,
            "s1_dth_pure_mean": pm1_c,
            "s1_jaccard": round(j1, 3),
            "s2_batch_pure_noise": pn2_c,
            "s2_batch_pure_noise_up": pnu2_c,
            "s2_batch_pure_mean": pm2_c,
            "s2_jaccard": round(j2, 3),
            "n_robust_silent_aging_all3": int(np.sum(robust_pnu)),
            "rho_tnoise_prim_vs_s1": round(rho_s1_noise, 3),
            "rho_tnoise_prim_vs_s2": round(rho_s2_noise, 3),
            "rho_tmean_prim_vs_s2": round(rho_s2_mean, 3),
            "s1_entropy_peak_decade": peak_dec_s1,
        })

        print(
            f"{smtsd:35s} | N={len(sample_cols):3d} | "
            f"S1(DTH): PN={pn1_c:4d} PM={pm1_c:4d} (rho={rho_s1_noise:.3f}) | "
            f"S2(+Batch): PN={pn2_c:4d} PM={pm2_c:4d} (rho={rho_s2_noise:.3f}) | "
            f"Robust3={np.sum(robust_pnu):4d} | S1Peak={peak_dec_s1}"
        )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(os.path.join(OUT_DIR, "gtex_v10_sensitivity_audit.csv"), index=False)

    # Cross-organ conserved Silent Aging genes
    conserved_rows = []
    for (gid, sym), rec in gene_tissue_hits.items():
        conserved_rows.append({
            "gene_id": gid,
            "gene_symbol": sym,
            "n_organs_replicated": len(rec["tissues"]),
            "organs": "; ".join(rec["tissues"]),
            "mean_t_noise_s2": float(np.mean(rec["t_noise_s2"])),
            "mean_beta_noise_s2": float(np.mean(rec["beta_noise_s2"])),
            "mean_beta_mean_s2": float(np.mean(rec["beta_mean_s2"])),
            "hallmarks": "; ".join(gene_to_hm.get(sym, [])) or "Other",
        })
    cons_df = pd.DataFrame(conserved_rows).sort_values(
        ["n_organs_replicated", "mean_t_noise_s2"], ascending=[False, False]
    )
    cons_df.head(100).to_csv(os.path.join(OUT_DIR, "gtex_v10_top_silent_aging_genes.csv"), index=False)
    pd.DataFrame(top_tissue_genes).to_csv(
        os.path.join(PRIM_DIR, "top10_robust_silent_aging_by_tissue.csv"), index=False
    )

    print("\n=== TOP 20 CROSS-ORGAN CONSERVED 'SILENT AGING' GENES (ALL 3 MODELS: PRIMARY + DTHHRDY + BATCH) ===")
    print(
        cons_df[["gene_symbol", "n_organs_replicated", "mean_t_noise_s2", "hallmarks", "organs"]]
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
