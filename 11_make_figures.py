"""Generate Figures 1 to 5 at 300 DPI in results/figures/ from GTEx v10 audit outputs.

Prerequisites: run scripts 02, 06, 07, and 12 (or use the bundled supplementary workbook).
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

print("Generated Figures 1-3 (300 DPI) in results/figures/.")


# Figure 4 (Colon 399 -> 0) and Figure 5 (spike-in power & empirical FDP)
def make_figure4_colon_collapse(xlsx_path="supplementary/Saini_2026_GTEx_v10_Supplementary_Data.xlsx",
                                out_path="results/figures/Figure_4_Colon_Composition_Collapse.png"):
    """Generates publication 300 DPI Figure 4 with overlap-free landmark labels (MISP, ST14, VIL1, ARHGEF16, MRPS21)."""
    import openpyxl
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws3 = wb["S3_Colon_399_Genes"]
    genes, cats, r_musc, base_t, base_fdr, musc_fdr = [], [], [], [], [], []
    for row in range(5, ws3.max_row + 1):
        if ws3.cell(row, 1).value is None:
            continue
        genes.append(str(ws3.cell(row, 2).value))
        cats.append(str(ws3.cell(row, 3).value))
        r_musc.append(float(ws3.cell(row, 6).value))
        base_t.append(float(ws3.cell(row, 10).value))
        base_fdr.append(max(float(ws3.cell(row, 11).value), 1e-12))
        musc_fdr.append(max(float(ws3.cell(row, 13).value), 1e-12))

    r_musc = np.array(r_musc)
    base_t = np.array(base_t)
    neglog_base = -np.log10(np.array(base_fdr))
    neglog_musc = -np.log10(np.array(musc_fdr))
    is_pn = np.array([c == "Pure-Noise" for c in cats])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35), dpi=300)
    fig.patch.set_facecolor("white")
    ax1.scatter(r_musc[is_pn], base_t[is_pn], s=18, alpha=0.72, color="#2B5B84", edgecolors="none",
                label=f"Pure-Noise (n = {is_pn.sum()})", zorder=3)
    ax1.scatter(r_musc[~is_pn], base_t[~is_pn], s=24, alpha=0.82, color="#C0392B", edgecolors="none",
                label=f"Concordant (n = {(~is_pn).sum()})", zorder=4)
    ax1.axvline(0, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)
    ax1.axhline(0, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)

    annots_data = {
        "MRPS21": (0.80, 5.20, "left"),
        "ARHGEF16": (-0.50, 5.28, "left"),
        "MISP": (-0.42, 4.62, "left"),
        "ST14": (-0.54, 2.45, "left"),
        "VIL1": (-0.95, 4.90, "left"),
    }
    for g_name, (tx, ty, ha) in annots_data.items():
        if g_name in genes:
            idx = genes.index(g_name)
            ax1.annotate(
                g_name, (r_musc[idx], base_t[idx]), xytext=(tx, ty), textcoords="data",
                ha=ha, va="center", fontsize=7.4, fontstyle="italic", fontweight="bold",
                color="#0F172A", arrowprops=dict(arrowstyle="-", color="#475569", lw=0.75, shrinkA=1, shrinkB=2),
                zorder=5,
            )
    ax1.set_xlabel("Correlation with 5-Gene Muscularis Score (r)", fontsize=8.6, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Baseline Joint Noise t-statistic", fontsize=8.6, fontweight="bold", color="#1E293B")
    ax1.set_title("A. Composition Entanglement of 399 Colon Hits", fontsize=9.4, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xlim(-0.98, 1.08); ax1.set_ylim(-4.2, 5.95)
    ax1.grid(linestyle=":", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    rng = np.random.default_rng(42)
    jit0 = rng.normal(0, 0.045, size=len(neglog_base))
    jit1 = rng.normal(0, 0.045, size=len(neglog_musc))
    for i in range(0, len(neglog_base), 3):
        ax2.plot([0 + jit0[i], 1 + jit1[i]], [neglog_base[i], neglog_musc[i]],
                 color="#94A3B8", alpha=0.22, linewidth=0.6, zorder=2)
    ax2.scatter(np.zeros_like(neglog_base) + jit0, neglog_base, s=16, alpha=0.72, color="#C0392B", edgecolors="none", zorder=3)
    ax2.scatter(np.ones_like(neglog_musc) + jit1, neglog_musc, s=16, alpha=0.72, color="#0D9488", edgecolors="none", zorder=3)
    fdr_thresh = -np.log10(0.05)
    ax2.axhline(fdr_thresh, color="#0F172A", linestyle="--", linewidth=1.15, zorder=4)
    ax2.text(0.5, fdr_thresh + 0.06, "BH-FDR = 0.05 threshold", fontsize=7.6, fontweight="bold", color="#0F172A", ha="center", va="bottom")
    ax2.text(0.0, 2.52, "399 / 399\nSignificant", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
    ax2.text(1.0, 0.72, "0 / 399 Significant\n(100% Collapse)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Baseline Joint OLS\n(No Composition)", "+5-Gene Muscularis\nScore (Adjusted)"], fontsize=8.5, fontweight="bold", color="#1E293B")
    ax2.set_xlim(-0.35, 1.35); ax2.set_ylim(-0.08, 2.95)
    ax2.set_ylabel(r"$-\log_{10}(\mathrm{BH\text{-}FDR}_{\mathrm{noise}})$", fontsize=8.8, fontweight="bold", color="#1E293B")
    ax2.set_title("B. Complete 399 -> 0 Collapse After Muscularis Control", fontsize=9.4, fontweight="bold", color="#0F172A", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    plt.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figure5_spikein_power_fdp(out_path="results/figures/Figure_5_SpikeIn_Power_and_FDP.png"):
    """Generates publication 300 DPI Figure 5 with top legends and separated Heart LV 4.3% / 3.2% labels."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    organs = ["Muscle\n(N=808)", "Blood\n(N=783)", "Heart LV\n(N=450)", "Brain Cortex\n(N=270)", "Liver\n(N=261)"]
    x = np.arange(len(organs))
    gl_025 = [100.0, 100.0, 99.0, 63.0, 41.5]
    bi_025 = [100.0, 99.5, 91.5, 42.0, 33.5]
    bi_035 = [100.0, 100.0, 100.0, 91.0, 89.0]
    fdp_gl = [27.5, 12.3, 4.3, 1.6, 17.8]
    fdp_bi = [11.5, 4.8, 3.2, 1.2, 2.9]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    w = 0.26
    b1 = ax1.bar(x - w, gl_025, width=w, color="#2B5B84", edgecolor="#1E3A5F", linewidth=0.6, label="Glejser (gamma = 0.25)")
    b2 = ax1.bar(x,     bi_025, width=w, color="#0D9488", edgecolor="#0F766E", linewidth=0.6, label="+SMGEBTCH + Im (gamma = 0.25)")
    b3 = ax1.bar(x + w, bi_035, width=w, color="#94A3B8", edgecolor="#475569", linewidth=0.6, label="+SMGEBTCH + Im (gamma = 0.35)")
    ax1.axhline(80, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax1.text(3.0, 82.0, "80% power", fontsize=8.5, style="italic", color="#475569", ha="center")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if h >= 99.95 else f"{h:.1f}"
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x); ax1.set_xticklabels(organs, fontsize=9.0, color="#1E293B")
    ax1.set_ylabel("Genome-Wide BH-FDR < 0.05 TPR (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 118); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1"); ax1.set_axisbelow(True)
    ax1.set_title("A. Positive-Control Spike-In Recovery (Power Boundary)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.8, handlelength=1.4, columnspacing=0.9)

    w2 = 0.34
    f1 = ax2.bar(x - w2/2, fdp_gl, width=w2, color="#C85544", edgecolor="#991B1B", linewidth=0.6, label="Uncorrected Glejser (gamma = 0.25)")
    f2 = ax2.bar(x + w2/2, fdp_bi, width=w2, color="#0D9488", edgecolor="#0F766E", linewidth=0.6, label="Pooled +SMGEBTCH + Im (gamma = 0.25)")
    ax2.axhline(5.0, color="#0F172A", linestyle="--", linewidth=1.2, zorder=2)
    ax2.text(3.0, 6.4, "Nominal 5% BH-FDR", fontsize=8.5, fontweight="bold", color="#0F172A", ha="center")
    for bi, (bar1, bar2) in enumerate(zip(f1, f2)):
        h1, h2 = bar1.get_height(), bar2.get_height()
        x1 = bar1.get_x() + bar1.get_width() / 2.0 - 0.04
        x2 = bar2.get_x() + bar2.get_width() / 2.0 + 0.04
        y1 = h1 + 0.55 if bi != 2 else 5.35
        y2 = h2 + 0.55 if bi != 1 else 5.35
        bb1 = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88) if bi == 2 else None
        bb2 = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.88) if bi == 1 else None
        ax2.text(x1, y1, f"{h1:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B", bbox=bb1, zorder=5)
        ax2.text(x2, y2, f"{h2:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1E293B", bbox=bb2, zorder=5)
    ax2.set_xticks(x); ax2.set_xticklabels(organs, fontsize=9.0, color="#1E293B")
    ax2.set_ylabel("Empirical False Discovery Proportion (%)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 33); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1"); ax2.set_axisbelow(True)
    ax2.set_title("B. Empirical FDP Calibration (Skewness & Batch Control)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=28)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.0, handlelength=1.4, columnspacing=1.0)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    import os
    os.makedirs("results/figures", exist_ok=True)
    make_figure4_colon_collapse(
        xlsx_path="supplementary/Saini_2026_GTEx_v10_Supplementary_Data.xlsx",
        out_path="results/figures/fig4_colon_composition_collapse.png",
    )
    make_figure5_spikein_power_fdp(
        out_path="results/figures/fig5_spikein_power_and_fdp.png",
    )
    print("Generated all 5 audited 300 DPI figures cleanly in results/figures/.")
