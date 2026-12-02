"""
Merge the four Leeds (Boobier et al. 2020) solubility CSVs into one file.

Steps:
(0) per-file: add solvent name + solvent SMILES column, then merge
(1) drop rows without temperature
(2) convert logS (log10 mol/L) -> mole fraction solubility, add x and ln(x)

Conversion (same approximation as SolProp: solution density ~ solvent density):
    c        = 10**logS            [mol solute / L solution]
    m_solute = c * M_solute        [g in 1 L]
    n_solv   = (rho_solv - m_solute) / M_solv   [mol in 1 L]
    x        = c / (c + n_solv)
Error grows when x is large; rows with x > 0.1 are flagged (SolProp convention),
rows where the approximation breaks down (rho - m_solute <= 0) get NaN.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

DATA_DIR = Path("../data")  
OUT_PATH = Path("leeds_solubility_merged.csv")

# 溶剂: (文件名, SMILES, 密度 g/L @~25C, 摩尔质量 g/mol)
SOLVENTS = {
    "acetone": ("acetone_solubility_data.csv", "CC(C)=O", 784.5, 58.080),
    "benzene": ("benzene_solubility_data.csv", "c1ccccc1", 876.5, 78.114),
    "ethanol": ("ethanol_solubility_data.csv", "CCO",      789.3, 46.068),
    "water":   ("water_solubility_data.csv",   "O",        997.0, 18.015),
}

# ---------- (0) 每个子文件先加 solvent / solvent_smiles 列，再合并 ----------
frames = []
for solvent_name, (fname, solvent_smiles, rho, m_solv) in SOLVENTS.items():
    df = pd.read_csv(DATA_DIR / fname)
    df = df.rename(columns={"Smiles": "SMILES"})            # 水文件列名不一致
    df = df[["StdInChIKey", "SMILES", "LogS", "T", "Source"]].copy()
    df.insert(0, "solvent", solvent_name)
    df.insert(1, "solvent_smiles", solvent_smiles)
    df["solvent_density_gL"] = rho
    df["solvent_molar_mass"] = m_solv
    frames.append(df)

merged = pd.concat(frames, ignore_index=True)
merged = merged.rename(columns={
    "StdInChIKey": "solute_inchikey",
    "SMILES": "solute_smiles",
    "LogS": "logS",       # log10(mol/L)
    "T": "T_C",
    "Source": "source",
})
n_total = len(merged)

# ---------- (1) 删掉没有温度的行, 温度统一换成开尔文 ----------
merged["T_C"] = pd.to_numeric(merged["T_C"], errors="coerce")
merged = merged.dropna(subset=["T_C"]).reset_index(drop=True)
merged["temperature_K"] = merged["T_C"] + 273.15
merged = merged.drop(columns=["T_C"])
print(f"合并 {n_total} 行, 删除缺失温度后剩 {len(merged)} 行")
print(merged["solvent"].value_counts().to_string())

# ---------- (2) logS -> mole fraction ----------
def molar_mass(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol) if mol is not None else np.nan

mw = {s: molar_mass(s) for s in merged["solute_smiles"].unique()}
merged["solute_molar_mass"] = merged["solute_smiles"].map(mw)
n_bad_smiles = merged["solute_molar_mass"].isna().sum()
if n_bad_smiles:
    print(f"警告: {n_bad_smiles} 行的 SMILES 无法被 RDKit 解析, x 记为 NaN")

c = 10.0 ** merged["logS"]                                   # mol/L
m_solute = c * merged["solute_molar_mass"]                   # g solute / L
mass_solvent = merged["solvent_density_gL"] - m_solute       # g solvent / L
n_solvent = mass_solvent / merged["solvent_molar_mass"]      # mol solvent / L

x = c / (c + n_solvent)
x = x.where(mass_solvent > 0)          # 近似失效 (溶质质量超过溶液质量) -> NaN
merged["solubility_mol_fraction"] = x
merged["ln_solubility_mol_fraction"] = np.log(x)

n_invalid = merged["solubility_mol_fraction"].isna().sum()
n_high = (merged["solubility_mol_fraction"] > 0.1).sum()
print(f"删除无法换算的行 (近似失效或坏SMILES): {n_invalid} 行")
print(f"删除 x > 0.1 的行 (换算误差较大): {n_high} 行")

# ---------- (3) 删掉换算失败和换算误差过大的行 ----------
merged = merged[merged["solubility_mol_fraction"].notna()
                & (merged["solubility_mol_fraction"] <= 0.1)].reset_index(drop=True)
print(f"最终行数: {len(merged)}")
print(merged["solvent"].value_counts().to_string())
print(f"唯一溶质数: {merged['solute_inchikey'].nunique()}")

merged = merged.drop(columns=["solvent_density_gL", "solvent_molar_mass",
                              "solute_molar_mass"])
merged.to_csv(OUT_PATH, index=False)
print(f"已保存: {OUT_PATH.resolve()}")