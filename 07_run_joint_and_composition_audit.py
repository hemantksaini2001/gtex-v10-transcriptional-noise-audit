"""Strict joint OLS audit, histone/pseudogene expression check (S8), and Colon muscularis collapse (S3)."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "data/gtex_v10"
TISSUE_DIR = os.path.join(DATA_DIR, "tissues")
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

TISSUE_MAP = [
    ("brain_cortex", "Brain - Cortex"),
    ("heart_left_ventricle", "Heart - Left Ventricle"),
    ("muscle_skeletal", "Muscle - Skeletal"),
    ("liver", "Liver"),
    ("adipose_subcutaneous", "Adipose - Subcutaneous"),
    ("lung", "Lung"),
    ("artery_aorta", "Artery - Aorta"),
    ("thyroid", "Thyroid"),
    ("whole_blood", "Whole Blood"),
    ("skin_sun_exposed_lower_leg", "Skin - Sun Exposed (Lower leg)"),
    ("skin_not_sun_exposed_suprapubic", "Skin - Not Sun Exposed (Suprapubic)"),
    ("colon_transverse", "Colon - Transverse"),
]


def load_gmt(path):
    sets = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                sets[parts[0].strip()] = set(g.strip() for g in parts[2:] if g.strip())
    return sets


def extract_subject_id(sample_id):
    parts = str(sample_id).split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else str(sample_id)


def joint_ols_hc3(Y, X, age_col_idx=1):
    """Exact simultaneous OLS with HC3 SEs. Y: (G, N), X: (N, p)."""
    N, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    P = XtX_inv @ X.T  # (p, N)
    h = np.sum((X @ XtX_inv) * X, axis=1)
    inv_1mh2 = 1.0 / np.maximum((1.0 - h) ** 2, 1e-8)

    B = Y @ P.T  # (G, p)
    Y_hat = B @ X.T
    E = Y - Y_hat

    c_sq = P[age_col_idx, :] ** 2
    var_b = (E ** 2) @ (c_sq * inv_1mh2)
    se_b = np.sqrt(np.maximum(var_b, 1e-18))
    beta = B[:, age_col_idx]
    tval = beta / se_b
    pval = 2.0 * stats.t.sf(np.abs(tval), df=N - p)
    return beta, tval, pval, E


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
        usecols=["SUBJID", "SEX", "AGE", "DTHHRDY"],
        low_memory=False,
    )
    meta_all = samples.merge(subjects, on="SUBJID", how="inner")
    meta_all["age_mid"] = meta_all["AGE"].map(AGE_MIDPOINTS)
    meta_all["age_dec"] = (meta_all["age_mid"] - 25.0) / 10.0
    meta_all = meta_all.dropna(subset=["age_dec", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"]).copy()
    meta_all = meta_all.set_index("SAMPID")

    # CHECK 0: Age vs DTHHRDY collinearity across donors
    uniq_subj = meta_all.drop_duplicates("SUBJID")
    r_age_dth, p_age_dth = stats.spearmanr(uniq_subj["age_mid"], uniq_subj["DTHHRDY"])
    print(f"=== CHECK 0: DONOR AGE vs DTHHRDY CORRELATION ===")
    print(f"Unique donors N={len(uniq_subj)} | Spearman r(AGE, DTHHRDY) = {r_age_dth:.3f} (p = {p_age_dth:.2e})")
    print(pd.crosstab(uniq_subj["AGE"], uniq_subj["DTHHRDY"]))

    hm_sets = load_gmt(os.path.join(DATA_DIR, "MSigDB_Hallmark_2020.gmt"))
    upr_set = hm_sets.get("Unfolded Protein Response", set())

    print("\n=== CHECK 1 & 2: JOINT SIMULTANEOUS OLS (Y ~ AGE + SEX + SMRIN + SMTSISCH + DTHHRDY) ===")
    print("Also comparing ALL expressed genes (TPM>=0.1 in >=20%) vs STRICT well-expressed genes (median TPM >= 1.0, >=90% non-zero)")

    audit_rows = []
    histone_check = []
    perm_check = []

    for slug, smtsd in TISSUE_MAP:
        fpath = os.path.join(TISSUE_DIR, f"gene_tpm_v10_{slug}.gct.gz")
        df = pd.read_csv(fpath, sep="\t", skiprows=2, low_memory=False)
        sample_cols = [c for c in df.columns[2:] if c in meta_all.index]
        meta = meta_all.loc[sample_cols].copy()

        expr = df[sample_cols].to_numpy(dtype=np.float64)
        keep_all = (expr >= 0.1).mean(axis=1) >= 0.20
        df_f = df.loc[keep_all, ["Name", "Description"]].reset_index(drop=True)
        expr_f = expr[keep_all]
        log_expr = np.log2(expr_f + 1.0)
        symbols = df_f["Description"].to_numpy()

        # Well-expressed mask: median TPM >= 1.0 AND >= 90% samples > 0
        med_tpm = np.median(expr_f, axis=1)
        frac_nz = (expr_f > 0).mean(axis=1)
        well_mask = (med_tpm >= 1.0) & (frac_nz >= 0.90)

        # Build JOINT design matrix: [1, age_dec, SEX, SMRIN, SMTSISCH, DTHHRDY_dummies]
        d_dum = pd.get_dummies(meta["DTHHRDY"].astype(int).astype(str), prefix="DTH", drop_first=True, dtype=float)
        X_joint = pd.concat([
            pd.Series(1.0, index=meta.index, name="const"),
            meta["age_dec"].astype(float),
            meta["SEX"].astype(float),
            meta["SMRIN"].astype(float),
            meta["SMTSISCH"].astype(float),
            d_dum,
        ], axis=1).to_numpy(dtype=np.float64)

        # Joint simultaneous OLS for MEAN
        bm, tm, pm, E_joint = joint_ols_hc3(log_expr, X_joint, age_col_idx=1)
        # Joint simultaneous Glejser OLS for NOISE: |E_joint| ~ [1, age_dec, SEX, SMRIN, SMTSISCH, DTHHRDY_dummies]
        bn, tn, pn, _ = joint_ols_hc3(np.abs(E_joint), X_joint, age_col_idx=1)

        fdrm = multipletests(np.nan_to_num(pm, nan=1.0), method="fdr_bh")[1]
        fdrn = multipletests(np.nan_to_num(pn, nan=1.0), method="fdr_bh")[1]

        # All expressed genes counts
        sm_a = fdrm < 0.05
        sn_a = fdrn < 0.05
        pn_a = int(np.sum(sn_a & ~sm_a))
        pnu_a = int(np.sum(sn_a & ~sm_a & (bn > 0)))
        pm_a = int(np.sum(sm_a & ~sn_a))
        conc_a = int(np.sum(sm_a & sn_a))
        jac_a = conc_a / max(1, int(np.sum(sm_a | sn_a)))

        # Strictly well-expressed genes (recompute FDR within well-expressed set)
        fdrm_w = multipletests(np.nan_to_num(pm[well_mask], nan=1.0), method="fdr_bh")[1]
        fdrn_w = multipletests(np.nan_to_num(pn[well_mask], nan=1.0), method="fdr_bh")[1]
        sm_w = fdrm_w < 0.05
        sn_w = fdrn_w < 0.05
        pn_w = int(np.sum(sn_w & ~sm_w))
        pnu_w = int(np.sum(sn_w & ~sm_w & (bn[well_mask] > 0)))
        pm_w = int(np.sum(sm_w & ~sn_w))
        conc_w = int(np.sum(sm_w & sn_w))
        jac_w = conc_w / max(1, int(np.sum(sm_w | sn_w)))

        # CHECK 3: Quadratic test on individual mean-abs-residual across well-expressed genes!
        # For each sample j, compute mean(|E_joint[well_mask, j]|) = individual-level global dispersion
        indiv_disp = np.mean(np.abs(E_joint[well_mask]), axis=0)
        age_c = meta["age_dec"].to_numpy() - np.mean(meta["age_dec"].to_numpy())
        X_quad = np.column_stack([X_joint, age_c ** 2])
        # OLS for indiv_disp on X_quad
        b_q, t_q, p_q, _ = joint_ols_hc3(indiv_disp[None, :], X_quad, age_col_idx=X_quad.shape[1] - 1)
        b_lin, t_lin, p_lin, _ = joint_ols_hc3(indiv_disp[None, :], X_joint, age_col_idx=1)

        # CHECK 4: Permutation null check (5 permutations of age_dec) for FPR calibration
        rng = np.random.default_rng(7)
        false_pn = []
        for _ in range(5):
            X_perm = X_joint.copy()
            X_perm[:, 1] = rng.permutation(X_perm[:, 1])
            _, _, _, Ep = joint_ols_hc3(log_expr[well_mask], X_perm, age_col_idx=1)
            _, _, pnp, _ = joint_ols_hc3(np.abs(Ep), X_perm, age_col_idx=1)
            fdr_p = multipletests(np.nan_to_num(pnp, nan=1.0), method="fdr_bh")[1]
            false_pn.append(int(np.sum(fdr_p < 0.05)))

        # Check Whole Blood UPR under strict joint OLS + well-expressed
        if smtsd == "Whole Blood":
            sym_w = symbols[well_mask]
            in_upr = np.array([s in upr_set for s in sym_w], dtype=bool)
            pnu_w_mask = sn_w & (~sm_w) & (bn[well_mask] > 0)
            a = int(np.sum(in_upr & pnu_w_mask))
            b = int(np.sum(in_upr & ~pnu_w_mask))
            c = int(np.sum(~in_upr & pnu_w_mask))
            d = int(np.sum(~in_upr & ~pnu_w_mask))
            or_u, p_u = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
            print(f"\n[STRICT JOINT OLS - WHOLE BLOOD UPR (well-expressed)]: {a}/{int(np.sum(in_upr))} Pure-Noise-Up (OR={or_u:.2f}, p={p_u:.2e})")

            # Also check Ventilator-only (DTHHRDY == 0) in Whole Blood!
            v_mask = (meta["DTHHRDY"] == 0).to_numpy()
            if np.sum(v_mask) >= 100:
                Xv = np.column_stack([
                    np.ones(np.sum(v_mask)),
                    meta["age_dec"].to_numpy()[v_mask],
                    meta["SEX"].to_numpy()[v_mask],
                    meta["SMRIN"].to_numpy()[v_mask],
                    meta["SMTSISCH"].to_numpy()[v_mask],
                ])
                _, _, pmv, Ev = joint_ols_hc3(log_expr[well_mask][:, v_mask], Xv, age_col_idx=1)
                bnv, tnv, pnv, _ = joint_ols_hc3(np.abs(Ev), Xv, age_col_idx=1)
                fdrm_v = multipletests(pmv, method="fdr_bh")[1]
                fdrn_v = multipletests(pnv, method="fdr_bh")[1]
                print(
                    f"[VENTILATOR-ONLY DTHHRDY==0 WHOLE BLOOD, N={np.sum(v_mask)}]: "
                    f"Pure-Noise={np.sum((fdrn_v<0.05)&(fdrm_v>=0.05))}, "
                    f"Pure-Mean={np.sum((fdrm_v<0.05)&(fdrn_v>=0.05))}, "
                    f"Concordant={np.sum((fdrm_v<0.05)&(fdrn_v<0.05))}\n"
                )

        # Check expression levels of the top "Silent Aging" genes we reported earlier
        for gname in ["MAPK8IP1P2", "H2BC10", "H4C2", "H2AC19", "H2AC4"]:
            idx = np.where(symbols == gname)[0]
            if len(idx) > 0:
                k = idx[0]
                histone_check.append({
                    "tissue": smtsd,
                    "gene": gname,
                    "med_tpm": float(med_tpm[k]),
                    "frac_nz": float(frac_nz[k]),
                    "fdr_mean_joint": float(fdrm[k]),
                    "fdr_noise_joint": float(fdrn[k]),
                    "t_noise_joint": float(tn[k]),
                })

        audit_rows.append({
            "tissue": smtsd,
            "N": len(sample_cols),
            "G_all": len(df_f),
            "PN_all": pn_a,
            "PM_all": pm_a,
            "Conc_all": conc_a,
            "Jac_all": round(jac_a, 3),
            "G_well": int(np.sum(well_mask)),
            "PN_well": pn_w,
            "PN_up_well": pnu_w,
            "PM_well": pm_w,
            "Conc_well": conc_w,
            "Jac_well": round(jac_w, 3),
            "perm_false_sig_median": float(np.median(false_pn)),
            "disp_lin_t": round(float(t_lin[0]), 2),
            "disp_lin_p": float(p_lin[0]),
            "disp_quad_t": round(float(t_q[0]), 2),
            "disp_quad_p": float(p_q[0]),
        })

        print(
            f"{smtsd:35s} | N={len(sample_cols):3d} | "
            f"ALL: PN={pn_a:4d} PM={pm_a:4d} C={conc_a:4d} | "
            f"WELL(med>=1,90%nz): PN={pn_w:4d}(Up={pnu_w:4d}) PM={pm_w:4d} C={conc_w:4d} J={jac_w:.3f} | "
            f"PermNull={np.median(false_pn):.0f} | Quad_t={t_q[0]:+.2f}(p={p_q[0]:.3f})"
        )

    pd.DataFrame(audit_rows).to_csv(os.path.join(OUT_DIR, "reviewer2_joint_audit.csv"), index=False)
    hc_df = pd.DataFrame(histone_check)
    print("\n=== CHECK 5: EXPRESSION LEVEL AUDIT OF TOP HISTONE / PSEUDOGENE HITS ===")
    print(hc_df.groupby("gene")[["med_tpm", "frac_nz", "t_noise_joint"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
