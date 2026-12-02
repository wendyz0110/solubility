#!/usr/bin/env python3
"""
build_pairs.py

构建虚拟数据的 (溶质, 溶剂) 配对表——温度扩充之前的骨架。

输出每一行 = 一个 (溶质, 溶剂) 对，携带溶质的 pTm / pHfus，
供后续温度扩充 + SLE 求解使用。

列设计参照 sle_input.csv，但去掉这些还没算 / 不需要的列：
    - solute_ik14   : 按要求不保留
    - temperature   : 温度点后面单独扩充，这里跳过
    - sle_rhs       : 还没算
    - ln_gamma      : 还没算
    - ln_x_solubility : 还没算
保留：solute_smiles, solvent_smiles, pTm_K, pHfus_J_mol

刻意不含 sigma profile 的 51 列——保持配对表瘦身；
sigma 在真正跑 SLE 时再按 SMILES join，避免这里就膨胀到几个 GB。

join 键：两侧都用 RDKit canonical isomeric SMILES。
    - 溶剂用 solvent_expansion.csv 的 smiles_canonical 列（已是 canonical）
    - 溶质对 solute_props.csv 的 solute_smiles 现场 canonical 化

规模提醒：957 溶质 x 948 溶剂 ≈ 90.7 万对，x10 温度后 ≈ 907 万行。
    本配对表不含温度、不含 sigma，体积可控；但下游 SLE 生成需分块处理。
"""

import argparse
import sys
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ---- 输入 / 输出 ----
SOLUTE_PATH = "solute_props.csv"
SOLVENT_PATH = "data/solvent_expansion.csv"
OUTPUT_PATH = "sle_pairs.csv"

# ---- 列名 ----
SOLUTE_SMILES_COL = "solute_smiles"      # solute_props.csv 里的溶质 SMILES
SOLUTE_SOURCE_COL = "source"             # 用于 --exclude-solprop
PTM_COL = "pTm_K"
PHFUS_COL = "pHfus_J_mol"
SOLVENT_CANON_COL = "smiles_canonical"   # solvent_expansion.csv 里已 canonical 的溶剂 SMILES


def canonicalize(smi):
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solute", default=SOLUTE_PATH)
    ap.add_argument("--solvent", default=SOLVENT_PATH)
    ap.add_argument("--out", default=OUTPUT_PATH)
    ap.add_argument("--exclude-solprop", action="store_true",
                    help="剔除 source==solprop 的溶质（避免外部测试集结构泄漏进预训练）")
    args = ap.parse_args()

    # ---- 读溶质 ----
    sol = pd.read_csv(args.solute)
    n_sol0 = len(sol)
    for col in (SOLUTE_SMILES_COL, PTM_COL, PHFUS_COL):
        if col not in sol.columns:
            sys.exit(f"[错误] 溶质表缺列 '{col}'。实际: {list(sol.columns)}")

    if args.exclude_solprop:
        if SOLUTE_SOURCE_COL in sol.columns:
            before = len(sol)
            sol = sol[sol[SOLUTE_SOURCE_COL].str.lower() != "solprop"].copy()
            print(f"[剔除] solprop 溶质 {before - len(sol)} 个（--exclude-solprop）")
        else:
            print(f"[警告] 找不到 '{SOLUTE_SOURCE_COL}' 列，无法剔除 solprop")

    # 溶质 canonical 化 + 去重（同分子多写法只留一份 pTm/pHfus）
    sol["solute_canonical"] = sol[SOLUTE_SMILES_COL].map(canonicalize)
    n_fail = sol["solute_canonical"].isna().sum()
    if n_fail:
        print(f"[警告] {n_fail} 个溶质 SMILES 无法解析，丢弃")
        sol = sol.dropna(subset=["solute_canonical"]).copy()
    dup = sol["solute_canonical"].duplicated().sum()
    if dup:
        print(f"[去重] 溶质 canonical 重复 {dup} 个，保留首行")
        sol = sol.drop_duplicates(subset=["solute_canonical"], keep="first").copy()

    solutes = sol[["solute_canonical", PTM_COL, PHFUS_COL]].reset_index(drop=True)
    print(f"[溶质] {n_sol0} -> 唯一可用 {len(solutes)}")

    # ---- 读溶剂 ----
    sv = pd.read_csv(args.solvent)
    if SOLVENT_CANON_COL not in sv.columns:
        sys.exit(f"[错误] 溶剂表缺列 '{SOLVENT_CANON_COL}'。实际前几列: {list(sv.columns[:5])}")
    solvents = (sv[[SOLVENT_CANON_COL]]
                .dropna()
                .drop_duplicates()
                .rename(columns={SOLVENT_CANON_COL: "solvent_canonical"})
                .reset_index(drop=True))
    print(f"[溶剂] 唯一 {len(solvents)}")

    # ---- 笛卡尔积 ----
    solutes["_k"] = 1
    solvents["_k"] = 1
    pairs = solutes.merge(solvents, on="_k").drop(columns="_k")
    print(f"[叉乘] {len(solutes)} x {len(solvents)} = {len(pairs):,} 对")

    # ---- 整理输出列（对齐 sle_input 命名：solute_smiles / solvent_smiles）----
    pairs = pairs.rename(columns={
        "solute_canonical": "solute_smiles",
        "solvent_canonical": "solvent_smiles",
    })
    out = pairs[["solute_smiles", "solvent_smiles", PTM_COL, PHFUS_COL]]

    out.to_csv(args.out, index=False)
    print(f"[完成] 写出 {args.out}: {len(out):,} 行, 列 = {list(out.columns)}")
    print(f"        （不含温度/sle_rhs/sigma；温度扩充 x10 后约 {len(out)*10:,} 行）")


if __name__ == "__main__":
    main()