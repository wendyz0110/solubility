"""清洗 SolProp (CombiSolu-Exp) 数据集。

步骤:
  (1) 删除没有温度记录的行
  (2) 只保留 solubility 单位为 mole fraction 的行
  (3) 添加 ln(mole fraction) 列
  额外: 列名/字符串去空格、温度单位校验、非法溶解度值过滤、
        (solute, solvent, T) 重复项取平均(与 BigSolDB 清洗策略一致)

用法: python clean_solprop.py <input.csv> <output.csv>
"""
import sys

import numpy as np
import pandas as pd

IN_PATH = "../data/Solprop.csv"
OUT_PATH = "solprop_cleaned.csv"

df = pd.read_csv(IN_PATH)
n0 = len(df)

# --- 基础整理: 列名与字符串列去首尾空格 ---
df.columns = [c.strip() for c in df.columns]
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# --- (1) 删除无温度记录的行 ---
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df = df[df["temperature"].notna()]
n1 = len(df)

# 温度单位校验: 标注为 K 或缺失但数值在合理 K 区间(150~700)的保留
bad_t = ~df["temperature"].between(150, 700)
if bad_t.any():
    print(f"[warn] {bad_t.sum()} 行温度不在 150-700 K 区间, 已删除")
    df = df[~bad_t]

# --- (2) 只保留单位为 mole fraction 的行 ---
df = df[df["units reported in paper"] == "mole fraction"]
n2 = len(df)

# --- 溶解度数值合法性: (0, 1] 之外的 mole fraction 不物理 ---
x = pd.to_numeric(df["solubility reported in paper"], errors="coerce")
bad_x = x.isna() | (x <= 0) | (x > 1)
if bad_x.any():
    print(f"[warn] {bad_x.sum()} 行 mole fraction 非法(NaN/<=0/>1), 已删除")
    df = df[~bad_x]
n3 = len(df)

# --- 精简列并重命名 ---
df = df.rename(columns={
    "solubility reported in paper": "solubility_mol_fraction",
    "std reported in paper": "solubility_std",
})
keep = ["solute_smiles", "solute_name", "solvent_smiles", "solvent_name",
        "temperature", "solubility_mol_fraction", "solubility_std", "source"]
df = df[keep]

# --- (solute, solvent, T) 重复项取平均 (与 BigSolDB 清洗一致) ---
group_keys = ["solute_smiles", "solvent_smiles", "temperature"]
n_dup = df.duplicated(subset=group_keys).sum()
df = (df.groupby(group_keys, as_index=False)
        .agg({"solute_name": "first", "solvent_name": "first",
              "solubility_mol_fraction": "mean",
              "solubility_std": "mean",
              "source": "first"}))
n4 = len(df)

# --- (3) 添加 ln(mole fraction) 列 ---
df["ln_mol_fraction"] = np.log(df["solubility_mol_fraction"])

df.to_csv(OUT_PATH, index=False)

print(f"原始行数:                {n0}")
print(f"删除无温度后:            {n1}")
print(f"仅保留 mole fraction 后: {n2}")
print(f"删除非法溶解度后:        {n3}")
print(f"重复项合并 ({n_dup} 行被平均): {n4}")
print(f"唯一溶质: {df['solute_smiles'].nunique()}, 唯一溶剂: {df['solvent_smiles'].nunique()}")
print(f"温度范围: {df['temperature'].min():.1f} - {df['temperature'].max():.1f} K")
print(f"ln(x) 范围: {df['ln_mol_fraction'].min():.2f} ~ {df['ln_mol_fraction'].max():.2f}")
print(f"已保存: {OUT_PATH}")