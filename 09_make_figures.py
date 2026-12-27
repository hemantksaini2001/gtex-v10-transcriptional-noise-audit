"""
Reproduces Figures 1-3 at 300 DPI directly from GTEx v10 metadata and audit outputs:
- Figure 1: Mode of Death (DTHHRDY) across donor age decades (N = 928 merged RNA-seq donors).
- Figure 2: Collapse of total FDRnoise < 0.05 genes (Pure-Noise + Concordant) from Naive Two-Step to Strict Joint OLS.
- Figure 3: Strict Joint OLS comparison of Pure-Mean vs. Total Noise-Associated genes across 12 organs.

Prerequisites: Run scripts 02_run_factorial_2x2x2.py and 07_run_joint_and_composition_audit.py first.
"""
import os
import gzip
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

DATA_DIR = "data/gtex_v10"
TPM_DIR = os.path.join(DATA_DIR, "tissues")
AUD_DIR = "results/audit"
OUT_DIR = "results/figures"
os.makedirs(OUT_DIR, exist_ok=True)

SHORT = {
    "Brain - Cortex": "Brain Cortex",
    "Heart - Left Ventricle": "Heart (LV)",
    "Muscle - Skeletal": "Skeletal Muscle",
    "Liver": "Liver",
    "Adipose - Subcutaneous": "Adipose (Subcut.)",
    "Lung": "Lung",
    "Artery - Aorta": "Artery (Aorta)",
    "Thyroid": "Thyroid",
    "Whole Blood": "Whole Blood",
    "Skin - Sun Exposed (Lower leg)": "Skin (Sun-Exp.)",
    "Skin - Not Sun Exposed (Suprapubic)": "Skin (Non-Sun)",
    "Skin - Sun Exposed": "Skin (Sun-Exp.)",
    "Skin - Not Sun Exposed": "Skin (Non-Sun)",
    "Colon - Transverse": "Colon (Transv.)",
}

TISSUE_FILES = [
    "gene_tpm_v10_brain_cortex.gct.gz",
    "gene_tpm_v10_heart_left_ventricle.gct.gz",
    "gene_tpm_v10_muscle_skeletal.gct.gz",
    "gene_tpm_v10_liver.gct.gz",
    "gene_tpm_v10_adipose_subcutaneous.gct.gz",
    "gene_tpm_v10_lung.gct.gz",
    "gene_tpm_v10_artery_aorta.gct.gz",
    "gene_tpm_v10_thyroid.gct.gz",
    "gene_tpm_v10_whole_blood.gct.gz",
    "gene_tpm_v10_skin_sun_exposed_lower_leg.gct.gz",
    "gene_tpm_v10_skin_not_sun_exposed_suprapubic.gct.gz",
    "gene_tpm_v10_colon_transverse.gct.gz",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# --- Figure 1: Donor AGE vs DTHHRDY among the 928 unique complete-case RNA-seq donors ---
subj = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SubjectPhenotypesDS.txt"), sep="\t")
samp = pd.read_csv(os.path.join(DATA_DIR, "GTEx_Analysis_v10_Annotations_SampleAttributesDS.txt"), sep="\t", low_memory=False)
samp["SUBJID"] = samp["SAMPID"].str.split("-").str[:2].str.join("-")
meta = samp.merge(subj, on="SUBJID", how="inner").dropna(subset=["AGE", "SEX", "SMRIN", "SMTSISCH", "DTHHRDY"])
valid_samps = set(meta["SAMPID"])

used_donors = set()
for fn in TISSUE_FILES:
    fp = os.path.join(TPM_DIR, fn)
    with gzip.open(fp, "rt") as f:
        _ = f.readline()
        _ = f.readline()
        hdr = f.readline().strip().split("\t")[2:]
    for sid in hdr:
        if sid in valid_samps:
            used_donors.add("-".join(sid.split("-")[:2]))

donors = subj[subj["SUBJID"].isin(used_donors)].dropna(subset=["AGE", "DTHHRDY"]).copy()
age_order = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
ct = pd.crosstab(donors["AGE"], donors["DTHHRDY"].astype(int)).reindex(age_order).fillna(0)
chi2, pval, dof, _ = stats.chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
props = ct.div(ct.sum(axis=1), axis=0) * 100.0

fig, ax = plt.subplots(figsize=(7.0, 3.9), dpi=300)
dth_labels = {0: "0: Ventilator", 1: "1: Violent/Fast", 2: "2: Fast Natural", 3: "3: Intermediate", 4: "4: Slow Death"}
dth_colors = {0: "#1E3A5F", 1: "#2B6CB0", 2: "#63B3ED", 3: "#ED8936", 4: "#C53030"}
bottom = np.zeros(len(age_order))
x = np.arange(len(age_order))
for k in [0, 1, 2, 3, 4]:
    vals = props[k].to_numpy() if k in props.columns else np.zeros(len(age_order))
    ax.bar(x, vals, bottom=bottom, color=dth_colors[k], width=0.60, label=dth_labels[k])
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels([f"{a}\n(n={int(ct.loc[a].sum())})" for a in age_order], fontsize=9.5)
ax.set_ylabel("Percentage of Donors (%)", fontsize=10.5)
ax.set_ylim(0, 108)
ax.set_title(
    f"Mode of Death (DTHHRDY) Across Donor Age Decades (GTEx v10, N = {len(donors)})\n"
    f"Pearson chi2({dof}) = {chi2:.2f}, p = {pval:.2e}, Cramer's V = {cramers_v:.3f}",
    fontsize=11, fontweight="bold", pad=12,
)
ax.legend(bbox_to_anchor=(0.5, -0.24), loc="upper center", ncol=5, frameon=False, fontsize=8.5)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_age_dthhrdy_confounding.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Figures 2 & 3 from factorial_2x2x2_ablation.csv and reviewer2_joint_audit.csv ---
fac = pd.read_csv(os.path.join(AUD_DIR, "factorial_2x2x2_ablation.csv"))
aud = pd.read_csv(os.path.join(AUD_DIR, "reviewer2_joint_audit.csv"))

# Identify naive two-step (No DTHHRDY, Standard) and strict joint (+DTHHRDY, Well-Expressed) rows
naive_df = fac[(fac["model"] == "Two-Step") & (fac["dthhrdy"] == "No") & (fac["filter"] == "Standard")][["tissue", "total_noise"]].rename(columns={"total_noise": "naive_total"})
strict_df = fac[(fac["model"] == "Joint") & (fac["dthhrdy"] == "Yes") & (fac["filter"] == "Well-Expressed")][["tissue", "total_noise"]].rename(columns={"total_noise": "strict_total"})
m = naive_df.merge(strict_df, on="tissue").merge(aud[["tissue", "PM_well"]], on="tissue")
m["short"] = m["tissue"].map(SHORT).fillna(m["tissue"])

# Figure 2
m2 = m.sort_values("naive_total", ascending=True)
fig, ax = plt.subplots(figsize=(7.8, 5.3), dpi=300)
y = np.arange(len(m2))
h = 0.38
ax.barh(y + h / 2, m2["naive_total"], height=h, color="#D62828", label="Naive Two-Step (No DTHHRDY, Standard Filter)")
ax.barh(y - h / 2, m2["strict_total"], height=h, color="#1E3A5F", label="Strict Joint OLS (+DTHHRDY, Well-Expressed)")
for idx, (_, row) in enumerate(m2.iterrows()):
    ax.text(row["naive_total"] + 120, idx + h / 2, f"{int(row['naive_total']):,}", va="center", fontsize=8.5, color="#9B1C1C")
    lbl = f"{int(row['strict_total']):,} (0 +Musc.)" if "Colon" in row["tissue"] else f"{int(row['strict_total']):,}"
    ax.text(row["strict_total"] + 120, idx - h / 2, lbl, va="center", fontsize=8.5, fontweight=("bold" if "Colon" in row["tissue"] else "normal"), color="#1E3A5F")
ax.set_yticks(y)
ax.set_yticklabels(m2["short"], fontsize=9.5)
ax.set_xlabel("Total Noise-Associated Genes (FDRnoise < 0.05; Complete-Case N = 6,904)", fontsize=10)
ax.set_xlim(0, m2["naive_total"].max() * 1.15)
ax.set_title("Collapse of Apparent Bulk Transcriptional Noise Under Joint Modeling\nTotal FDRnoise < 0.05 Genes (Pure-Noise + Concordant)", fontsize=11, fontweight="bold", pad=26)
ax.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
ax.grid(axis="x", alpha=0.3, ls="--")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_naive_vs_joint_collapse.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# Figure 3
m3 = m.sort_values("PM_well", ascending=True)
fig, ax = plt.subplots(figsize=(7.5, 5.3), dpi=300)
y = np.arange(len(m3))
ax.barh(y + h / 2, m3["PM_well"], height=h, color="#2563EB", label="Pure-Mean Genes (Directional Shift)")
ax.barh(y - h / 2, m3["strict_total"], height=h, color="#D62828", label="Total Noise Genes (FDRnoise < 0.05)")
for idx, (_, row) in enumerate(m3.iterrows()):
    ax.text(row["PM_well"] + 80, idx + h / 2, f"{int(row['PM_well']):,}", va="center", fontsize=8.5, color="#1D4ED8")
    lbl = f"{int(row['strict_total']):,} (0 +Musc.)" if "Colon" in row["tissue"] else f"{int(row['strict_total']):,}"
    ax.text(row["strict_total"] + 80, idx - h / 2, lbl, va="center", fontsize=8.5, fontweight=("bold" if "Colon" in row["tissue"] else "normal"), color="#9B1C1C")
ax.set_yticks(y)
ax.set_yticklabels(m3["short"], fontsize=9.5)
ax.set_xlabel("Significant Well-Expressed Genes (FDR < 0.05; Complete-Case N = 6,904)", fontsize=10)
ax.set_xlim(0, m3["PM_well"].max() * 1.16)
ax.set_title("Directional Mean Remodeling Dominates Over Bulk Dispersion in GTEx v10\nStrict Joint OLS (+DTHHRDY, Well-Expressed): Pure-Mean vs. Total Noise", fontsize=11, fontweight="bold", pad=26)
ax.legend(bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
ax.grid(axis="x", alpha=0.3, ls="--")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_joint_mean_vs_noise.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

print("Generated all 3 audited 300 DPI figures cleanly.")
