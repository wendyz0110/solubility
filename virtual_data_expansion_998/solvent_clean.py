#!/usr/bin/env python3
"""
solvent_clean.py

从 unified_molecular_data.csv 中拆出「确认是溶剂 且 有完整 COSMO profile」的行
（is_solven == True 且 has_cosmo == True），再做 RDKit canonical isomeric 归一化
并去重，产出一份 join-ready 的溶剂扩张表 solvent_expansion.csv。

为什么用 is_solven ∧ has_cosmo：
    - has_cosmo=True 只保证 sigma profile / volume 完整，不保证该分子是溶剂
      （unified 里有大量 has_cosmo 的溶质）。
    - is_solven=True 才是「来自溶剂源」的标签。
    两者取交集，得到既是溶剂、又能直接用于 COSMO-SAC / SLE 计算的分子。

用途：这批溶剂之后要和 BigSolDB 溶质做笛卡尔积、并和 sigma 查表键 / 描述符表对齐。
      canonical 归一化保证 join 键在所有下游数据集里书写形式一致。

注意：本脚本只处理 SMILES 键、筛选和去重，不生成 Mordred 描述符
      （描述符等溶质+溶剂大表 schema 定好后统一生成）。
"""

import argparse
import sys
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")  # 静音 RDKit 的解析警告

INPUT_PATH = "data/unified_molecular_data.csv"   # 输入 unified 表路径
OUTPUT_PATH = "data/solvent_expansion.csv"       # 输出溶剂扩张表路径

SMILES_COL = "smiles"           # 原始 SMILES 列名
CANON_COL = "smiles_canonical"  # 新增的 canonical 列名
SOLVENT_COL = "is solven"       # 溶剂标签列（注意：字段名带空格、少个 t）
COSMO_COL = "has_cosmo"         # profile 完整标签列


def canonicalize(smi):
    """返回 RDKit canonical isomeric SMILES；无法解析返回 None。"""
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=INPUT_PATH,
                    help="输入 unified_molecular_data.csv 路径")
    ap.add_argument("--out", dest="out", default=OUTPUT_PATH,
                    help="输出溶剂扩张表路径")
    ap.add_argument("--keep", choices=["first", "error"], default="first",
                    help="遇到 canonical 后重复时的策略："
                         "first=保留第一行（默认）；error=报错停止")
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    n0 = len(df)
    print(f"[读取] {args.inp}: {n0} 行, {len(df.columns)} 列")

    # 校验必需列存在
    for col in (SMILES_COL, SOLVENT_COL, COSMO_COL):
        if col not in df.columns:
            sys.exit(f"[错误] 找不到列 '{col}'。实际列样例: {list(df.columns[:8])}...")

    # 1) 拆出 is_solven ∧ has_cosmo 的行
    mask = (df[SOLVENT_COL] == True) & (df[COSMO_COL] == True)
    n_solv = int((df[SOLVENT_COL] == True).sum())
    n_cosmo = int((df[COSMO_COL] == True).sum())
    sub = df.loc[mask].copy()
    print(f"[筛选] is_solven=True: {n_solv} | has_cosmo=True: {n_cosmo} "
          f"| 两者都满足: {len(sub)}")

    # 2) canonical 化
    sub[CANON_COL] = sub[SMILES_COL].map(canonicalize)

    # 3) 报告解析失败
    fail_mask = sub[CANON_COL].isna()
    n_fail = int(fail_mask.sum())
    if n_fail:
        print(f"[警告] {n_fail} 个 SMILES 无法被 RDKit 解析，将被丢弃：")
        print(sub.loc[fail_mask, SMILES_COL].head(20).tolist())
    sub = sub.loc[~fail_mask].copy()

    # 4) 检查并处理 canonical 后的重复
    dup_counts = sub[CANON_COL].value_counts()
    dup_counts = dup_counts[dup_counts > 1]
    n_collision = len(dup_counts)
    if n_collision:
        print(f"[提示] {n_collision} 个 canonical SMILES 出现多行（原始写法不同）：")
        for cs in dup_counts.index[:20]:
            originals = sub.loc[sub[CANON_COL] == cs, SMILES_COL].tolist()
            print(f"    {cs}  <-  {originals}")
        if args.keep == "error":
            sys.exit("[停止] 检测到重复且 --keep=error。改用 --keep=first 保留首行。")
        sub = sub.drop_duplicates(subset=[CANON_COL], keep="first").copy()
        print(f"[去重] 按 canonical 保留首行，去掉 {int(dup_counts.sum() - n_collision)} 行")

    # 5) 存盘
    n1 = len(sub)
    sub.to_csv(args.out, index=False)
    print(f"[完成] 写出 {args.out}")
    print(f"        {n0} 行 -> 筛选 {int(mask.sum())} 行 -> 去重后 {n1} 行 "
          f"-> 唯一溶剂 {sub[CANON_COL].nunique()} 个")
    print(f"        join 键请统一使用 '{CANON_COL}' 列")


if __name__ == "__main__":
    main()