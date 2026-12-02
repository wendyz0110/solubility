"""build_sle_input.py — 生成 SLE 求解器的输入表

流程:
  (1) 从 BigSolDB dedup parquet 抽真实 (solute, solvent, temperature) 三元组
      (对齐真实温度点, 不加密)
  (2) 规范化 solute SMILES, join solute_props.csv 带入 pTm_K / pHfus_J_mol
      -> Tm/Hfus 预测失败 (NaN) 的溶质对应行被自然剔除
  (3) 固态检查: T >= pTm 说明该温度溶质是液体, 固体 SLE 失效, 该行剔除
  (4) 预计算 sle_rhs = -(Hfus/R)*(1/T - 1/Tm) = 理想 ln(x*gamma)
  (5) 留空 ln_gamma / ln_x_solubility, 等 COSMO-SAC 迭代填
  (6) 筛选分析 (只打印, 不改产出): MW<=阈值 会削减多少 (视角A 分子数 / 视角B1 SLE行数)
  (7) 应用 MW 筛选, 生成 sle_input_cleaned.csv

说明: 全程用规范异构 SMILES 当 key, 不用 ik14。

用法: 先跑 solute_prop.py, 再跑本脚本
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ==================== 路径 / 配置 (按需改) ====================
BIGSOL_PARQUET = "../../data/bigsoldb_dedup.parquet"    # 数据源: dedup parquet
SOLUTE_PROPS_PATH = "solute_props.csv"        # solute_prop.py 的产物
OUT_PATH = "sle_input.csv"                    # 未筛选存档
CLEANED_PATH = "sle_input_filtered_300.csv"        # MW >= 300 大分子去掉，筛选后, 下游 SLE 读这个

# parquet 列名
COL_SOLUTE_SMILES = "solute_smiles"
COL_SOLVENT_SMILES = "solvent_smiles"
COL_T = "temperature"

MW_THRESHOLD = 300.0        # 溶质分子量上限 (只筛溶质, 溶剂不筛)
R = 8.314462618             # J/(mol*K), 与 pHfus 的 J/mol 配套
# ============================================================


def canon(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


def main():
    # ============ (1) 抽三元组 ============
    big = pd.read_parquet(BIGSOL_PARQUET,
                          columns=[COL_SOLUTE_SMILES, COL_SOLVENT_SMILES, COL_T])
    tri = (big.rename(columns={COL_SOLUTE_SMILES: "solute_smiles",
                               COL_SOLVENT_SMILES: "solvent_smiles",
                               COL_T: "temperature"})
           [["solute_smiles", "solvent_smiles", "temperature"]]
           .dropna().drop_duplicates().reset_index(drop=True))
    print(f"BigSolDB(dedup) 真实三元组 (solute,solvent,T): {len(tri)}")

    # 规范化 (和 solute_props 对齐)
    tri["solute_smiles"] = tri["solute_smiles"].map(
        {s: canon(s) for s in tri["solute_smiles"].unique()})
    tri = tri.dropna(subset=["solute_smiles"]).reset_index(drop=True)

    # ============ (2) join solute_props ============
    props = pd.read_csv(SOLUTE_PROPS_PATH)[
        ["solute_smiles", "pTm_K", "pHfus_J_mol", "status"]]
    df = tri.merge(props, on="solute_smiles", how="left")

    n_before = len(df)
    df = df.dropna(subset=["pTm_K", "pHfus_J_mol"]).reset_index(drop=True)
    print(f"join 后剔除 Tm/Hfus 缺失行: {n_before} -> {len(df)} "
          f"(丢失 {n_before - len(df)} 行, 涉及预测失败的溶质)")

    # ============ (3) 固态检查 ============
    liquid_mask = df["temperature"] >= df["pTm_K"]
    n_liquid = int(liquid_mask.sum())
    if n_liquid:
        print(f"[固态检查] {n_liquid} 行温度 >= pTm (溶质为液体), 剔除")
    df = df[~liquid_mask].reset_index(drop=True)

    # ============ (4) 预计算 sle_rhs ============
    T = df["temperature"]; Tm = df["pTm_K"]; Hfus = df["pHfus_J_mol"]
    df["sle_rhs"] = -(Hfus / R) * (1.0 / T - 1.0 / Tm)
    print(f"[sle_rhs] 范围 {df['sle_rhs'].min():.2f} ~ {df['sle_rhs'].max():.2f} (= 理想 ln x)")

    # ============ (5) 留空迭代待填列 ============
    df["ln_gamma"] = np.nan
    df["ln_x_solubility"] = np.nan

    df = df[["solute_smiles", "solvent_smiles", "temperature",
             "pTm_K", "pHfus_J_mol", "sle_rhs", "ln_gamma", "ln_x_solubility"]]
    df.to_csv(OUT_PATH, index=False)
    print(f"\n未筛选 SLE 输入: {len(df)} 行 | 唯一溶质 {df['solute_smiles'].nunique()}, "
          f"唯一溶剂 {df['solvent_smiles'].nunique()}, "
          f"温度 {df['temperature'].min():.1f}-{df['temperature'].max():.1f} K")
    print(f"已保存: {OUT_PATH}")

    # ============ (6) 筛选分析 (只打印) ============
    uniq = df[["solute_smiles"]].drop_duplicates().copy()
    uniq["mw"] = uniq["solute_smiles"].map(
        {s: (Descriptors.MolWt(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else np.nan)
         for s in uniq["solute_smiles"]})
    dropped_smiles = set(uniq.loc[uniq["mw"] > MW_THRESHOLD, "solute_smiles"])
    kept_n = int((uniq["mw"] <= MW_THRESHOLD).sum())
    n_su = len(uniq)
    print("\n" + "=" * 56)
    print(f"筛选分析: 溶质 MW <= {MW_THRESHOLD:.0f}")
    print("=" * 56)
    print(f"[视角A 分子数] 唯一溶质 {n_su} -> 保留 {kept_n} "
          f"({kept_n/n_su*100:.1f}%), 筛掉 {len(dropped_smiles)} "
          f"({len(dropped_smiles)/n_su*100:.1f}%)")
    sle_dropped = int(df["solute_smiles"].isin(dropped_smiles).sum())
    print(f"[视角B1 SLE行数] {len(df)} -> 保留 {len(df)-sle_dropped} "
          f"({(len(df)-sle_dropped)/len(df)*100:.1f}%), 损失 {sle_dropped} "
          f"({sle_dropped/len(df)*100:.1f}%)")

    # ============ (7) 应用筛选 -> cleaned ============
    df_cleaned = df[~df["solute_smiles"].isin(dropped_smiles)].reset_index(drop=True)
    mw_map = uniq.set_index("solute_smiles")["mw"].to_dict()
    df_cleaned["solute_mw"] = df_cleaned["solute_smiles"].map(mw_map)
    df_cleaned.to_csv(CLEANED_PATH, index=False)

    print("\n" + "=" * 56)
    print(f"已生成筛选后文件: {CLEANED_PATH}")
    print("=" * 56)
    print(f"  行数    : {len(df)} -> {len(df_cleaned)} ({len(df_cleaned)/len(df)*100:.1f}%)")
    print(f"  唯一溶质: {df['solute_smiles'].nunique()} -> {df_cleaned['solute_smiles'].nunique()}")
    print(f"  唯一溶剂: {df['solvent_smiles'].nunique()} -> {df_cleaned['solvent_smiles'].nunique()} (溶剂不筛)")
    print(f"  溶质MW范围: {df_cleaned['solute_mw'].min():.0f} ~ {df_cleaned['solute_mw'].max():.0f}")
    print(f"\n下游 generate_virtual_solubility.py 把输入改成 {CLEANED_PATH} 即可。")


if __name__ == "__main__":
    main()

"""
筛选结果：
(solubility) wendyzong@Wendys-MacBook-Air virtual_data % python build_sle_input.py
BigSolDB(dedup) 真实三元组 (solute,solvent,T): 72383
join 后剔除 Tm/Hfus 缺失行: 72383 -> 72383 (丢失 0 行, 涉及预测失败的溶质)
[固态检查] 571 行温度 >= pTm (溶质为液体), 剔除
[sle_rhs] 范围 -14.85 ~ -0.00 (= 理想 ln x)

未筛选 SLE 输入: 71812 行 | 唯一溶质 1002, 唯一溶剂 165, 温度 251.8-414.4 K
已保存: sle_input.csv

========================================================
筛选分析: 溶质 MW <= 300
========================================================
[视角A 分子数] 唯一溶质 1002 -> 保留 647 (64.6%), 筛掉 355 (35.4%)
[视角B1 SLE行数] 71812 -> 保留 50942 (70.9%), 损失 20870 (29.1%)

========================================================
已生成筛选后文件: sle_input_filtered_300.csv
========================================================
  行数    : 71812 -> 50942 (70.9%)
  唯一溶质: 1002 -> 647
  唯一溶剂: 165 -> 134 (溶剂不筛)
  溶质MW范围: 68 ~ 299

下游 generate_virtual_solubility.py 把输入改成 sle_input_filtered_300.csv 即可。
"""