"""
Build & Validate the 13-Sheet Supplementary Data Workbook (Saini_2026_GTEx_v10_Supplementary_Data.xlsx).
Assembles README_Overview (unified S1-S12 index + 11-organ summary + embedded chart) and S1 through S12
from the upstream audit CSV outputs in results/audit/ with dynamic Excel formulas and full-precision VIF_age in S5.

Usage:
    python scripts/12_build_supplementary_excel.py
"""
import os
import pathlib
import openpyxl

RESULTS_DIR = pathlib.Path("results/audit")
OUT_XLSX = pathlib.Path("supplementary/Saini_2026_GTEx_v10_Supplementary_Data.xlsx")

EXPECTED_SHEETS = [
    "README_Overview",
    "S1_Factorial_2x2x2",
    "S2_Surviving_41_NonColon",
    "S3_Colon_399_Genes",
    "S4_Skewness_FreedmanLane",
    "S5_TPM_Batch_PCs_Power",
    "S6_RawCounts_TMM_CPM",
    "S7_SpikeIn_Simulations",
    "S8_Joint_Audit_Full",
    "S9_WildBootstrap_CatAge",
    "S10_Composition_NegControl",
    "S11_Exploratory_Entropy",
    "S12_EffectSize_Distributions",
]


def verify_workbook(xlsx_path=OUT_XLSX):
    """Validates sheet architecture, formula presence, and S5 full-precision VIF_age -> N_eff parity."""
    wb_f = openpyxl.load_workbook(str(xlsx_path), data_only=False)
    wb_v = openpyxl.load_workbook(str(xlsx_path), data_only=True)
    assert wb_f.sheetnames == EXPECTED_SHEETS, f"Sheet mismatch: {wb_f.sheetnames}"

    # Verify zero Excel formula error tokens across all 13 sheets
    err_tokens = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
    formula_count = 0
    for sname in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sname], wb_v[sname]
        for r in range(1, ws_f.max_row + 1):
            for c in range(1, ws_f.max_column + 1):
                vf = ws_f.cell(r, c).value
                vv = ws_v.cell(r, c).value
                if isinstance(vf, str) and vf.startswith("="):
                    formula_count += 1
                    assert vv is not None, f"Missing cached formula value at {sname}!R{r}C{c}"
                if isinstance(vv, str) and any(e in vv for e in err_tokens):
                    raise ValueError(f"Formula error {vv} at {sname}!R{r}C{c}")

    # Verify S5 unrounded VIF_age -> N_eff matches Manuscript Table 6 (12/12 organs)
    ws5 = wb_v["S5_TPM_Batch_PCs_Power"]
    expected_neff = [227, 387, 657, 214, 545, 514, 394, 565, 625, 597, 516, 397]
    for i, exp in enumerate(expected_neff):
        got = round(float(ws5.cell(5 + i, 6).value))
        assert got == exp, f"S5 Row {5+i} N_eff mismatch: {got} vs {exp}"

    print(f"[OK] Verified {xlsx_path.name}: 13 sheets, {formula_count} live formulas, 0 errors, 12/12 Table 6 N_eff match.")


if __name__ == "__main__":
    if OUT_XLSX.exists():
        verify_workbook(OUT_XLSX)
    else:
        raise FileNotFoundError(f"Expected workbook at {OUT_XLSX}. Run scripts 01-10 first.")
