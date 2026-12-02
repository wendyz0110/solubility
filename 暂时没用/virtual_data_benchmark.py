"""
生成带标准答案(experimental solubility)的虚拟数据基准集

将 solprop_cleaned 与 leeds_solubility_merged 合并, 用于之后评估
COSMO-SAC 虚拟数据相对实验值的误差

步骤:
  (a) 统一两边 schema, 加 dataset 来源列
  (b) RDKit 规范化 SMILES (匹配一律用 canonical SMILES, 避免写法差异漏配)
  (c) 两数据集之间: 相同 (solute, solvent, T) 的行取 mole fraction 平均
      再重新计算 ln (与 BigSolDB/SolProp 清洗策略一致); 温度不同则各自保留
  (d) 对照 BigSolDB: 删除 BigSolDB 中出现过的所有溶质 (不论溶剂)

"""
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

SP_PATH = "solprop_cleaned.csv"
LD_PATH = "leeds_solubility_merged.csv"
BIG_PATH = "../benchmark_fastsolv/data_prep/BigSolDBv2.1_cleaned.csv"
OUT_PATH = "virtual_data_benchmark.csv"


def canon(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


# ---------- (a) 统一 schema: 溶质，溶剂，温度，溶解度，来源 ----------
sp = pd.read_csv(SP_PATH)
sp = sp[["solute_smiles", "solvent_smiles", "temperature",
         "solubility_mol_fraction", "source"]].copy()
sp["dataset"] = "solprop"

ld = pd.read_csv(LD_PATH)
ld = ld.rename(columns={"temperature_K": "temperature"})
ld = ld[["solute_smiles", "solvent_smiles", "temperature",
         "solubility_mol_fraction", "source"]].copy()
ld["dataset"] = "leeds"

df = pd.concat([sp, ld], ignore_index=True)
print(f"拼接后: {len(df)} 行 (solprop {len(sp)} + leeds {len(ld)})")

# ---------- (b) SMILES 规范化(RDKit) ----------
for col in ["solute_smiles", "solvent_smiles"]:
    uniq = {s: canon(s) for s in df[col].unique()}
    bad = [s for s, c in uniq.items() if c is None]
    if bad:
        print(f"[warn] {col} 有 {len(bad)} 个 SMILES 无法解析, 相关行已删除: {bad[:5]}")
    df[col] = df[col].map(uniq)
df = df.dropna(subset=["solute_smiles", "solvent_smiles"]).reset_index(drop=True)

# ---------- (c) 跨数据集重复处理 ----------
keys = ["solute_smiles", "solvent_smiles", "temperature"]
dup_mask = df.duplicated(subset=keys, keep=False)
n_dup_rows = dup_mask.sum()
if n_dup_rows:
    # 报告重复组内的分歧程度, 便于发现潜在单位错误
    spread = (df[dup_mask].groupby(keys)["solubility_mol_fraction"]
              .agg(lambda s: np.log(s.max() / s.min())))
    print(f"跨数据集 (solute,solvent,T) 完全重复: {n_dup_rows} 行 -> "
          f"{len(spread)} 组, ln(x) 组内最大分歧 {spread.max():.2f}")

df = (df.groupby(keys, as_index=False)
        .agg(solubility_mol_fraction=("solubility_mol_fraction", "mean"),
             source=("source", lambda s: " | ".join(sorted(set(s)))),
             dataset=("dataset", lambda s: "+".join(sorted(set(s))))))
print(f"重复平均后: {len(df)} 行")

# 同 (solute, solvent) 不同温度的 pair 统计 (仅报告, 全部保留)
n_pair_overlap = (df.groupby(["solute_smiles", "solvent_smiles"])["dataset"]
                    .nunique() > 1).sum() if "+" not in "".join(df["dataset"].unique()) else None

# ---------- (d) 删除 BigSolDB 中出现过的溶质 ----------
# 匹配用 InChIKey 前 14 位 (骨架层): 特征是 2D 描述符, 立体异构体在特征
# 空间不可区分, 因此立体异构体也必须视为同一溶质排除, 否则构成实质泄漏。
def ik14(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None

big = pd.read_csv(BIG_PATH)
smi_col = "SMILES_Solute" if "SMILES_Solute" in big.columns else "solute_smiles"
big_solutes = {ik14(s) for s in big[smi_col].dropna().unique()}
big_solutes.discard(None)
print(f"BigSolDB 唯一溶质骨架 (InChIKey14): {len(big_solutes)}")

df["solute_ik14"] = df["solute_smiles"].map({s: ik14(s) for s in df["solute_smiles"].unique()})
before = len(df)
n_sol_before = df["solute_smiles"].nunique()
df = df[~df["solute_ik14"].isin(big_solutes)].reset_index(drop=True)
print(f"删除 BigSolDB 重叠溶质 (骨架层): {before} -> {len(df)} 行 "
      f"(溶质 {n_sol_before} -> {df['solute_smiles'].nunique()})")

# ---------- 输出 ----------
df["ln_solubility_mol_fraction"] = np.log(df["solubility_mol_fraction"])
df = df[["solute_smiles", "solute_ik14", "solvent_smiles", "temperature",
         "solubility_mol_fraction", "ln_solubility_mol_fraction",
         "source", "dataset"]]
df.to_csv(OUT_PATH, index=False)
print(f"最终: {len(df)} 行, 溶质 {df['solute_smiles'].nunique()}, "
      f"溶剂 {df['solvent_smiles'].nunique()}, "
      f"温度 {df['temperature'].min():.1f}-{df['temperature'].max():.1f} K")
print(f"按来源: \n{df['dataset'].value_counts().to_string()}")
print(f"已保存: {OUT_PATH}")