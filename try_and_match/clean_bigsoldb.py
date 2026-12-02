#!/usr/bin/env python3
"""
clean_bigsoldb.py

原始 BigSolDB v2.x CSV  ->  带 Mordred(ALL_2D)描述符的 parquet。

清洗步骤(对齐 / 偏离作者 krasnov.py 的地方都标了注)：
  - 删 PEG 系溶剂 (PEG-200/300/400)          [同作者]
  - 保留水 (DROP_WATER=False)                 [偏离作者：作者去水，去水见对话里的说明]
  - 删多组分溶质 (SMILES_Solute 含 '.')        [同作者]
  - 删 RDKit 无法解析 solute/solvent 的行       [稳健性，作者靠 thermo NA-drop 间接做]

本脚本【不做】的事(有意留给后续)：
  - overlap 删除(和 SolProp/Leeds 重叠的溶质) -> 下一个脚本
  - 单位/target 选择 -> 三种表示 (mole_fraction / mol/L / LogS(mol/L)) 全部保留，
    后续按用途取列：锚点用 LogS(mol/L)，你的实验支用 ln(Solubility(mole_fraction))
  - 描述符列清洗(丢 null/常数列、填 NaN) -> 后续步骤

描述符：用 fastprop 的 get_descriptors(ALL_2D)，只对 unique SMILES 算一次再映射回行
(约 1.3k solute + 0.2k solvent，而不是 ~10 万行，省内存省时间)。
输出列名 solute_<desc> / solvent_<desc>，与下游 SOLUTE_COLUMNS / SOLVENT_COLUMNS 对齐。

用法：
    python clean_bigsoldb.py --input BigSolDB.csv --output bigsoldb_fastprop.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from fastprop.defaults import ALL_2D
from fastprop.descriptors import get_descriptors

RDLogger.DisableLog("rdApp.*")  # 静音 RDKit 解析告警(坏 SMILES 我们自己统计)

INPUT_FPATH = Path("data/BigSolDBv2.1.csv")
OUTPUT_FPATH = Path("data/bigsoldb_raw.parquet")

# ======================================================================
# 配置开关
# ======================================================================
DROP_PEG = True            # 删 PEG 系溶剂(同作者)
DROP_WATER = True         # 作者是 True(去水)；我们保留水。想复现非水锚点就改 True
DROP_MULTIFRAG_SOLUTE = True   # 删含 '.' 的溶质(盐/共晶/混合物)
DROP_MULTIFRAG_SOLVENT = False # 作者只查 solute；溶剂一般是具名单分子，默认不查

PEG_SOLVENTS = {"PEG-200", "PEG-300", "PEG-400"}
WATER_NAMES = {"water"}

# 要原样保留的 BigSolDB 源列
KEEP_COLS = [
    "SMILES_Solute",
    "Temperature_K",
    "Solvent",
    "SMILES_Solvent",
    "Solubility(mole_fraction)",
    "Solubility(mol/L)",
    "LogS(mol/L)",
    "Compound_Name",
    "Source",
]

# ======================================================================
# 描述符：对一组 SMILES 去重后算 ALL_2D，返回 (有效smiles序, 描述符矩阵, 失败smiles)
# ======================================================================
def descriptors_for_unique(smiles_series: pd.Series, kind: str):
    uniq = list(dict.fromkeys(smiles_series.astype(str)))  # 保序去重
    mols, valid, failed = [], [], []
    for smi in uniq:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            failed.append(smi)
        else:
            mols.append(m)
            valid.append(smi)

    print(f"[desc] {kind}: {len(uniq)} unique SMILES, {len(failed)} 解析失败")
    if not mols:
        raise RuntimeError(f"{kind}: 没有任何可解析的分子")

    raw = get_descriptors(False, ALL_2D, mols)  # standardize=False，同作者
    desc_df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
    # 对齐到 ALL_2D 的列名/顺序(若返回已是 ALL_2D 顺序则无副作用)
    if list(desc_df.columns) != list(ALL_2D) and set(ALL_2D).issubset(set(desc_df.columns)):
        desc_df = desc_df[ALL_2D]
    descs = desc_df.to_numpy(dtype=np.float32)
    assert descs.shape == (len(valid), len(ALL_2D)), \
        f"{kind}: 描述符形状 {descs.shape} 与预期 {(len(valid), len(ALL_2D))} 不符"
    return valid, descs, failed


# ======================================================================
# 主流程
# ======================================================================
def main(inp: Path, out: Path):
    df = pd.read_csv(inp)
    n0 = len(df)
    print(f"[load] {n0} 行, {df['SMILES_Solute'].nunique()} solute, "
          f"{df['SMILES_Solvent'].nunique()} solvent")

    missing = [c for c in KEEP_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"源文件缺列: {missing}")

    # ---- 行级清洗 ----
    if DROP_PEG:
        m = df["Solvent"].isin(PEG_SOLVENTS)
        print(f"[clean] 删 PEG 溶剂 {int(m.sum())} 行")
        df = df[~m]
    if DROP_WATER:
        m = df["Solvent"].isin(WATER_NAMES)
        print(f"[clean] 删水 {int(m.sum())} 行")
        df = df[~m]
    if DROP_MULTIFRAG_SOLUTE:
        m = df["SMILES_Solute"].astype(str).str.contains(".", regex=False)
        print(f"[clean] 删多组分溶质(含'.') {int(m.sum())} 行")
        df = df[~m]
    if DROP_MULTIFRAG_SOLVENT:
        m = df["SMILES_Solvent"].astype(str).str.contains(".", regex=False)
        print(f"[clean] 删多组分溶剂(含'.') {int(m.sum())} 行")
        df = df[~m]
    df = df.reset_index(drop=True)
    print(f"[clean] 行级清洗后剩 {len(df)} 行")

    # ---- 描述符(只对 unique 分子算) ----
    solute_valid, solute_descs, solute_failed = descriptors_for_unique(df["SMILES_Solute"], "solute")
    solvent_valid, solvent_descs, solvent_failed = descriptors_for_unique(df["SMILES_Solvent"], "solvent")

    # 丢掉 solute 或 solvent 解析失败的行
    su_ok, sv_ok = set(solute_valid), set(solvent_valid)
    keep = df["SMILES_Solute"].astype(str).isin(su_ok) & df["SMILES_Solvent"].astype(str).isin(sv_ok)
    if (~keep).any():
        print(f"[clean] 删解析失败分子所在的 {int((~keep).sum())} 行")
    df = df[keep].reset_index(drop=True)

    # ---- 行 -> 描述符矩阵(整数索引，避免逐行 python 列表，省内存) ----
    su_index = {s: i for i, s in enumerate(solute_valid)}
    sv_index = {s: i for i, s in enumerate(solvent_valid)}
    su_codes = df["SMILES_Solute"].astype(str).map(su_index).to_numpy()
    sv_codes = df["SMILES_Solvent"].astype(str).map(sv_index).to_numpy()
    solute_mat = solute_descs[su_codes]    # (n_rows, 1613) float32
    solvent_mat = solvent_descs[sv_codes]

    # ---- 组装输出 ----
    meta = df[KEEP_COLS].copy()
    # 下游 train/split 用的小写别名(和 train_cv.py / classes.py 对齐)。
    # temperature 保留原始 K；logS 有意【不】在这里生成 —— 单位选择留给后续。
    meta["solute_smiles"] = df["SMILES_Solute"].values
    meta["solvent_smiles"] = df["SMILES_Solvent"].values
    meta["temperature"] = df["Temperature_K"].values
    meta["source"] = df["Source"].values

    solute_cols = [f"solute_{d}" for d in ALL_2D]
    solvent_cols = [f"solvent_{d}" for d in ALL_2D]
    solute_df = pd.DataFrame(solute_mat, columns=solute_cols, index=meta.index)
    solvent_df = pd.DataFrame(solvent_mat, columns=solvent_cols, index=meta.index)

    final = pd.concat([meta, solute_df, solvent_df], axis=1)
    del solute_mat, solvent_mat, solute_df, solvent_df  # 尽早释放，8GB 机器友好

    out.parent.mkdir(parents=True, exist_ok=True)
    final.to_parquet(out, index=False)

    # ---- 小结 ----
    print("=" * 60)
    print(f"[done] 写出 {out}")
    print(f"       行数     : {len(final)}  (原始 {n0})")
    print(f"       列数     : {final.shape[1]}  (meta {len(meta.columns)} + "
          f"solute {len(solute_cols)} + solvent {len(solvent_cols)})")
    print(f"       溶质/溶剂: {final['solute_smiles'].nunique()} / "
          f"{final['solvent_smiles'].nunique()}")
    print(f"       水是否保留: {'是' if not DROP_WATER else '否'}")
    if solute_failed or solvent_failed:
        print(f"       解析失败 : solute {len(solute_failed)}, solvent {len(solvent_failed)}")
    # 顺带报一下三种 target 表示的缺失(mol/L 那两列约 3% 缺，选它当 target 会掉这些行)
    for col in ("Solubility(mole_fraction)", "Solubility(mol/L)", "LogS(mol/L)"):
        n_na = int(final[col].isna().sum())
        print(f"       {col:28s} 缺失 {n_na} ({n_na/len(final):.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=INPUT_FPATH)
    ap.add_argument("--output", type=Path, default=OUTPUT_FPATH)
    args = ap.parse_args()
    main(args.input, args.output)