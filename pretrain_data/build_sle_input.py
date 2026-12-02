"""build_sle_input.py — 生成 SLE 求解器的输入表

流程:
  (1) 从 BigSolDB 抽真实的 (solute, solvent, temperature) 三元组
      (对齐真实温度点, 不加密)
  (2) 按 solute 规范化 SMILES, join solute_props.csv 带入 pTm_K / pHfus_J_mol
      -> Tm/Hfus 预测失败 (NaN) 的溶质对应行被自然剔除
  (3) 固态检查: 某行温度 T >= pTm 说明该温度下溶质是液体, 固体 SLE 框架
      失效, 该行剔除 (只剔该行, 不是整个溶质)
  (4) 预计算 SLE 右侧值 sle_rhs = -(Hfus/R)*(1/T - 1/Tm)
      = 理想溶解度的对数 ln(x*gamma), 与 x/gamma 无关, 迭代前定死
  (5) 留空 ln_gamma / ln_x_solubility 两列, 等 COSMO-SAC 耦合迭代填

用法: python build_sle_input.py
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ================= 配置 =================
BIGSOLDB_PATH = "../benchmark_fastsolv/data_prep/BigSolDBv2.1_cleaned.csv"
SOLUTE_PROPS_PATH = "solute_props.csv"
OUT_PATH = "sle_input.csv"

R = 8.314462618 # J/(mol*K), 与pHfus的 J/mol 单位配套

def canon(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


# ============ (1) 抽三元组 ============
big = pd.read_csv(BIGSOLDB_PATH)
tri = (big[["solute_smiles", "solvent_smiles", "temperature"]]
       .dropna()
       .drop_duplicates()
       .reset_index(drop=True))
print(f"BigSolDB 真实三元组 (solute,solvent,T): {len(tri)}")

# 规范化 (BigSolDB 内 SMILES 应已规范, 保险再做一遍, 和 solute_props 对齐)
tri["solute_smiles"] = tri["solute_smiles"].map(
    {s: canon(s) for s in tri["solute_smiles"].unique()})
tri = tri.dropna(subset=["solute_smiles"]).reset_index(drop=True)

# ============ (2) join solute_props ============
props = pd.read_csv(SOLUTE_PROPS_PATH)[
    ["solute_smiles", "solute_ik14", "pTm_K", "pHfus_J_mol", "status"]]
df = tri.merge(props, on="solute_smiles", how="left")

n_before = len(df)
# Tm/Hfus 任一为 NaN (预测失败或非固体) 的行剔除
df = df.dropna(subset=["pTm_K", "pHfus_J_mol"]).reset_index(drop=True)
print(f"join 后剔除 Tm/Hfus 缺失行: {n_before} -> {len(df)} "
      f"(丢失 {n_before - len(df)} 行, 涉及预测失败的溶质)")

# ============ (3) 固态检查 ============
# T >= pTm 时溶质在该温度是液体, 固体 SLE 不适用 -> 该行剔除
liquid_mask = df["temperature"] >= df["pTm_K"]
n_liquid = int(liquid_mask.sum())
if n_liquid:
    print(f"[固态检查] {n_liquid} 行温度 >= pTm (溶质在该温度为液体), 剔除")
df = df[~liquid_mask].reset_index(drop=True)

# ============ (4) 预计算 SLE 右侧值 ============
# sle_rhs = -(Hfus/R) * (1/T - 1/Tm) = ln(x*gamma) 的理想值
T = df["temperature"]
Tm = df["pTm_K"]
Hfus = df["pHfus_J_mol"]
df["sle_rhs"] = -(Hfus / R) * (1.0 / T - 1.0 / Tm)

# sle_rhs 就是 gamma=1 (理想) 时的 ln x; 真实 ln x 会更负 (gamma>1) 或更正
print(f"[sle_rhs] 范围 {df['sle_rhs'].min():.2f} ~ {df['sle_rhs'].max():.2f} "
      f"(= 理想 ln x)")

# ============ (5) 留空迭代待填列 ============
df["ln_gamma"] = np.nan            # COSMO-SAC 在收敛组成处的 ln gamma
df["ln_x_solubility"] = np.nan     # 迭代自洽解出的 ln(mole fraction)

# ---- 整理列序并输出 ----
df = df[["solute_smiles", "solute_ik14", "solvent_smiles", "temperature",
         "pTm_K", "pHfus_J_mol", "sle_rhs",
         "ln_gamma", "ln_x_solubility"]]
df.to_csv(OUT_PATH, index=False)

print(f"\n最终 SLE 输入: {len(df)} 行")
print(f"  唯一溶质 {df['solute_smiles'].nunique()}, "
      f"唯一溶剂 {df['solvent_smiles'].nunique()}, "
      f"温度 {df['temperature'].min():.1f}-{df['temperature'].max():.1f} K")
print(f"已保存: {OUT_PATH}")
print(df.head(3).to_string())

# ================================================================
# (6) 筛选分析：若按溶质分子量阈值筛选，会削减多少数据？
#     —— 只分析、不改变已保存的 sle_input.csv
#     双视角：
#       视角A：unique 溶质数减少多少（分子数）
#       视角B：映射回 BigSolDB 原始行数减少多少（频率 / pretrain 数据量）
#            这才真正反映 pretrain 数据被削减的程度，因为大分子
#            往往低频，只看分子数会高估损失。
# ================================================================
from rdkit.Chem import Descriptors, Lipinski

MW_THRESHOLD = 300.0

# ---- 给每个唯一溶质算分子量、重原子数、可旋转键数 ----
uniq_solutes = df[["solute_ik14", "solute_smiles"]].drop_duplicates("solute_ik14").copy()

def _props(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return pd.Series([np.nan, np.nan, np.nan])
    return pd.Series([Descriptors.MolWt(m),
                      m.GetNumHeavyAtoms(),
                      Lipinski.NumRotatableBonds(m)])

uniq_solutes[["mw", "heavy", "rot_bonds"]] = uniq_solutes["solute_smiles"].apply(_props)

# 被筛掉的溶质（分子量超阈值）
dropped = uniq_solutes[uniq_solutes["mw"] > MW_THRESHOLD]
kept    = uniq_solutes[uniq_solutes["mw"] <= MW_THRESHOLD]
dropped_ik = set(dropped["solute_ik14"])

print("\n" + "=" * 60)
print(f"筛选分析：溶质分子量阈值 MW <= {MW_THRESHOLD:.0f}")
print("=" * 60)

# ---------- 视角 A：unique 溶质数 ----------
n_su_total = len(uniq_solutes)
print(f"\n[视角A: 分子数]")
print(f"  唯一溶质总数         : {n_su_total}")
print(f"  保留 (MW<= {MW_THRESHOLD:.0f})    : {len(kept)} ({len(kept)/n_su_total*100:.1f}%)")
print(f"  筛掉 (MW > {MW_THRESHOLD:.0f})    : {len(dropped)} ({len(dropped)/n_su_total*100:.1f}%)")

# ---------- 视角 B1：SLE 输入表的行损失 ----------
sle_rows_total = len(df)
sle_rows_dropped = int(df["solute_ik14"].isin(dropped_ik).sum())
print(f"\n[视角B1: SLE 输入表行数 (sle_input.csv, 已过滤固态等)]")
print(f"  总行数               : {sle_rows_total}")
print(f"  保留                 : {sle_rows_total - sle_rows_dropped} "
      f"({(sle_rows_total-sle_rows_dropped)/sle_rows_total*100:.1f}%)")
print(f"  损失                 : {sle_rows_dropped} ({sle_rows_dropped/sle_rows_total*100:.1f}%)")

# ---------- 视角 B2：映射回 BigSolDB 原始文档的行损失 ----------
# 这才是你要的：pretrain 数据(以真实 BigSolDB 为基础)整体削减多少
big_full = pd.read_csv(BIGSOLDB_PATH)
big_full["_ik14"] = big_full["solute_smiles"].map(
    {s: canon(s) for s in big_full["solute_smiles"].unique()})
# canon 后再转 ik14，与 df 的 solute_ik14 对齐
def _ik14(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None
big_full["_ik14"] = big_full["solute_smiles"].map(
    {s: _ik14(s) for s in big_full["solute_smiles"].unique()})

big_total = len(big_full)
big_dropped = int(big_full["_ik14"].isin(dropped_ik).sum())
print(f"\n[视角B2: BigSolDB 原始文档行数] ★你要的指标")
print(f"  BigSolDB 总行数      : {big_total}")
print(f"  被筛溶质波及的行     : {big_dropped} ({big_dropped/big_total*100:.1f}%)")
print(f"  剩余可用于 pretrain  : {big_total - big_dropped} "
      f"({(big_total-big_dropped)/big_total*100:.1f}%)")

# ---------- 计算成本节省 (按重原子数^2.8 估) ----------
uniq_solutes["cost"] = uniq_solutes["heavy"] ** 2.8
cost_total = uniq_solutes["cost"].sum()
cost_kept = kept["heavy"].pow(2.8).sum()
print(f"\n[计算成本估计: DFT ~ 重原子数^2.8]")
print(f"  保留溶质占总成本     : {cost_kept/cost_total*100:.0f}%")
print(f"  筛掉可省             : {(1-cost_kept/cost_total)*100:.0f}%")

print(f"\n小结：筛掉 {len(dropped)/n_su_total*100:.0f}% 的溶质、"
      f"损失 {big_dropped/big_total*100:.0f}% 的 BigSolDB 行，"
      f"换来约 {(1-cost_kept/cost_total)*100:.0f}% 的计算时间。")
# ================================================================
# (7) 应用筛选，生成 sle_input_cleaned.csv
#     只保留溶质 MW <= 阈值 的行（溶剂不筛）。
#     原始 sle_input.csv 保留不动作为存档；下游脚本改读这个 cleaned。
# ================================================================
CLEANED_PATH = "sle_input_cleaned.csv"

# dropped_ik 已在第(6)节算好：MW > 阈值 的溶质 ik14 集合
df_cleaned = df[~df["solute_ik14"].isin(dropped_ik)].reset_index(drop=True)

# 附带溶质分子量一列，便于下游/复查（可选，不影响使用）
mw_map = uniq_solutes.set_index("solute_ik14")["mw"].to_dict()
df_cleaned["solute_mw"] = df_cleaned["solute_ik14"].map(mw_map)

df_cleaned.to_csv(CLEANED_PATH, index=False)

print("\n" + "=" * 60)
print(f"已生成筛选后文件: {CLEANED_PATH}")
print("=" * 60)
print(f"  行数    : {len(df)} -> {len(df_cleaned)} "
      f"(保留 {len(df_cleaned)/len(df)*100:.1f}%)")
print(f"  唯一溶质: {df['solute_ik14'].nunique()} -> {df_cleaned['solute_ik14'].nunique()}")
print(f"  唯一溶剂: {df['solvent_smiles'].nunique()} -> {df_cleaned['solvent_smiles'].nunique()} "
      f"(溶剂不筛)")
print(f"  溶质MW范围: {df_cleaned['solute_mw'].min():.0f} ~ {df_cleaned['solute_mw'].max():.0f}")
print(f"\n下游 sigma_profile 脚本把输入改成 {CLEANED_PATH} 即可。")