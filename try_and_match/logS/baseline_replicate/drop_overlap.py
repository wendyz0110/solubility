#!/usr/bin/env python3
"""
drop_overlap.py

从已清洗的 BigSolDB parquet 里，删掉“溶质结构出现在外部测试集里”的所有行，
严格照作者 utils.py 的 drop_overlap 逻辑：
  - 匹配键 = RDKit Chem.CanonSmiles(canonical **isomeric** SMILES，保留立体化学)
  - 粒度   = 溶质(只要溶质命中测试集，整行删，不管溶剂)
  - 方向   = 从 BigSolDB(src) 删掉溶质 ∈ 测试集(ref) 的行

相对作者原版的稳健性补强(不改变匹配语义)：
  - CanonSmiles 失败的 SMILES 跳过并计数(作者原版会直接崩)
  - 只对 unique SMILES 做 canonical 化再映射回行(作者是逐行 apply，这里更快)
  - 每个测试集文件的溶质列名可单独配置(Leeds water 列名是 'Smiles'，其余是 'SMILES')

参照集范围:默认 = 论文实际评估的四个(SolProp 非水 + 有机 Leeds 三溶剂)。
Leeds water 论文没当测试集，默认【不】纳入；你保留了水、且打算在水上评估时再打开。
"""

from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# ======================================================================
# 路径
# ======================================================================
INPUT_FPATH = DATA / "bigsoldb_raw.parquet"        # clean_bigsoldb.py 的产物
OUTPUT_FPATH = DATA / "bigsoldb_dedup.parquet"

# BigSolDB 里溶质 SMILES 的列名
SRC_SOLUTE_COL = "solute_smiles"

# ======================================================================
# 参照测试集：(文件路径, 该文件里溶质 SMILES 的列名)
#   - SolProp：用非水版以贴合论文；列名 solute_smiles
#   - Leeds acetone/benzene/ethanol：列名 SMILES
#   - Leeds water：列名 Smiles —— 默认注释掉(论文未用作测试集)
# ======================================================================
REF_FILES: list[tuple[Path, str]] = [
    (DATA / "Solprop.csv", "solute_smiles"),
    (DATA / "acetone_solubility_data.csv", "SMILES"),
    (DATA / "benzene_solubility_data.csv", "SMILES"),
    (DATA / "ethanol_solubility_data.csv", "SMILES"),
    # (DATA / "water_solubility_data.csv", "Smiles"),   # 保留水并要在水上评估时打开
]


def _canon(s: str):
    """canonical isomeric SMILES；失败返回 None。"""
    try:
        return Chem.CanonSmiles(str(s))
    except Exception:
        return None


def _canon_unique(smiles_iter):
    """对一堆 SMILES 去重后 canonical 化，返回 {raw_smiles: canon} 映射 + 失败计数。"""
    uniq = list(dict.fromkeys(str(s) for s in smiles_iter))
    mapping, n_fail = {}, 0
    for s in uniq:
        c = _canon(s)
        if c is None:
            n_fail += 1
        mapping[s] = c
    return mapping, n_fail


def build_reference_set(ref_files) -> set:
    """把所有参照测试集文件的溶质 canonical SMILES 汇成一个集合。"""
    ref_canon = set()
    for fpath, col in ref_files:
        if not fpath.exists():
            raise FileNotFoundError(f"参照文件不存在: {fpath}")
        df = pd.read_csv(fpath)
        if col not in df.columns:
            raise KeyError(f"{fpath.name} 里没有列 '{col}'，实际列: {list(df.columns)[:8]}...")
        mapping, n_fail = _canon_unique(df[col].dropna())
        good = {c for c in mapping.values() if c is not None}
        ref_canon |= good
        print(f"[ref] {fpath.name:32s} rows={len(df):5d} uniq_canon={len(good):5d} canon_fail={n_fail}")
    print(f"[ref] 参照集合计 unique canonical 溶质: {len(ref_canon)}")
    return ref_canon


def main(inp: Path, out: Path, ref_files):
    df = pd.read_parquet(inp)
    print(f"[load] {len(df)} 行, {df[SRC_SOLUTE_COL].nunique()} unique 溶质(raw SMILES)")

    ref_canon = build_reference_set(ref_files)

    # src 侧只对 unique 溶质 canonical 化再映射回行
    src_map, src_fail = _canon_unique(df[SRC_SOLUTE_COL])
    if src_fail:
        # 理论上 clean_bigsoldb.py 已滤掉不可解析的溶质，这里兜底
        print(f"[warn] src 有 {src_fail} 个溶质 canonical 化失败(将被视为不命中、保留)")
    src_canon = df[SRC_SOLUTE_COL].astype(str).map(src_map)

    overlap_mask = src_canon.isin(ref_canon)
    n_drop_rows = int(overlap_mask.sum())
    dropped_solutes = df.loc[overlap_mask, SRC_SOLUTE_COL].nunique()

    print(f"{len(df)} <--- number of entries in the source data")
    out_df = df.loc[~overlap_mask].reset_index(drop=True)
    print(f"{len(out_df)} <--- number of entries after dropping solutes in reference sets")
    print(f"[drop] 删了 {n_drop_rows} 行 / {dropped_solutes} 个重叠溶质")
    print(f"[keep] 剩 {len(out_df)} 行 / {out_df[SRC_SOLUTE_COL].nunique()} 个溶质")

    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)
    print(f"[done] 写出 {out}")


if __name__ == "__main__":
    main(INPUT_FPATH, OUTPUT_FPATH, REF_FILES)


"""
(solubility) wendyzong@Wendys-MacBook-Air try_and_match % python drop_overlap.py
[load] 102043 行, 1332 unique 溶质(raw SMILES)
[ref] Solprop.csv                      rows= 4953 uniq_canon=  115 canon_fail=0
[ref] acetone_solubility_data.csv      rows=  452 uniq_canon=  452 canon_fail=0
[ref] benzene_solubility_data.csv      rows=  464 uniq_canon=  464 canon_fail=0
[ref] ethanol_solubility_data.csv      rows=  695 uniq_canon=  695 canon_fail=0
[ref] water_solubility_data.csv        rows=  900 uniq_canon=  900 canon_fail=0
[ref] 参照集合计 unique canonical 溶质: 2126
102043 <--- number of entries in the source data
74189 <--- number of entries after dropping solutes in reference sets
[drop] 删了 27854 行 / 322 个重叠溶质
[keep] 剩 74189 行 / 1010 个溶质
[done] 写出 /Users/wendyzong/Desktop/solubility/try_and_match/data/bigsoldb_dedup.parquet
"""