"""
process_leeds.py — 复刻作者 boobier.py 的 Leeds 处理逻辑，适配我们手头的三个 CSV。

依赖：同目录下要有作者的 utils.py（提供 get_descs）。

⚠️ macOS 注意：Mordred 用多进程算描述符，mac 默认 spawn 会重新 import 主模块，
   所以执行体必须放在 if __name__ == "__main__" 下，否则子进程递归 spawn 直接 EOFError。

作者 boobier.py 原样保留的逻辑：
  * Leeds = 三个文件（acetone / benzene / ethanol），每个文件【没有溶剂列】，溶剂按文件固定指定：
    acetone→CC(=O)C, benzene→C1=CC=CC=C1, ethanol→OCC
  1. read_csv().dropna()   → 丢掉任何含 NaN 的行（关键：T="NA" 的行）
  2. T + 273.15            → 摄氏转开尔文（Leeds 的 T 是摄氏！）
  3. rename: LogS→logS, T→temperature, SMILES→solute_smiles；插入 solvent_smiles
  4. get_descs 算 Mordred ALL_2D
  5. drop_overlap(leeds, "krasnov") → 丢掉在 BigSolDB 里出现过的溶质
  * target: LogS 直接当 log10 mol/L，无换算

我们的偏离：
  [OURS-2] T 用 to_numeric(errors='coerce') 处理 "NA" 再 dropna，再 +273.15
  [OURS-3] drop_overlap 改成读我们【去重后训练集】的溶质（我们训练已删 Leeds 溶质，多半 no-op，保留做保险）
  [OURS-4] 三个溶剂合并成一个 parquet，保留 leeds_solvent 便于按溶剂分组算 RMSE

留给 test.py：fillna(0) + 用【训练集 scaler】标准化，别重新 fit，别套 cleaned 的 drop-list。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from try_and_match.lnx.baseline_replicate.utils import get_descs

# ============ config（按需改）============
LEEDS_FILES = {
    "acetone": "data/acetone_solubility_data.csv",
    "benzene": "data/benzene_solubility_data.csv",
    "ethanol": "data/ethanol_solubility_data.csv",
}
SOLVENT_SMILES = {           # 和作者完全一致
    "acetone": "CC(=O)C",
    "benzene": "C1=CC=CC=C1",
    "ethanol": "OCC",
}
TRAIN_PARQUET = "data/bigsoldb_dedup.parquet"
TRAIN_SOLUTE_COL = "solute_smiles"
OUT_PATH = "data/leeds_fastprop.parquet"
# ========================================


def _canon(s):
    try:
        return Chem.CanonSmiles(s)
    except Exception:
        return None


def main():
    parts = []
    for name, path in LEEDS_FILES.items():
        d = pd.read_csv(path)
        d["T"] = pd.to_numeric(d["T"], errors="coerce")          # "NA" → NaN
        d = d.dropna(subset=["T", "SMILES", "LogS"]).reset_index(drop=True)
        d["T"] = d["T"] + 273.15                                 # 摄氏 → 开尔文
        d = d.rename(columns={"LogS": "logS", "T": "temperature", "SMILES": "solute_smiles"})
        d["solvent_smiles"] = SOLVENT_SMILES[name]
        d["leeds_solvent"] = name
        parts.append(d)

    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)

    # 丢无法解析的溶质 SMILES
    ok = df["solute_smiles"].map(_canon).notna()
    if (~ok).any():
        print(f"[smiles] 丢掉 {int((~ok).sum())} 行无法解析的 SMILES")
    df = df[ok].reset_index(drop=True)

    # 4. 描述符
    feat = get_descs(df).reset_index(drop=True)
    feat["leeds_solvent"] = df["leeds_solvent"].values
    if "Source" in df.columns:
        feat["source"] = df["Source"].values

    # 5. [OURS-3] drop_overlap 对我们的训练集
    train_solutes = set(
        pd.read_parquet(TRAIN_PARQUET, columns=[TRAIN_SOLUTE_COL])[TRAIN_SOLUTE_COL].map(_canon).dropna()
    )
    overlap = feat["solute_smiles"].map(_canon).isin(train_solutes)
    print(f"[overlap] Leeds 里落在训练集的溶质行数 = {int(overlap.sum())}")
    feat = feat[~overlap].reset_index(drop=True)

    print(f"Leeds: {n0} -> {len(feat)} 行, {feat['solute_smiles'].map(_canon).nunique()} 溶质")
    for name in LEEDS_FILES:
        print(f"  {name}: {int((feat['leeds_solvent'] == name).sum())} 行")
    feat.to_parquet(OUT_PATH, index=False)
    print("written:", OUT_PATH)


if __name__ == "__main__":
    main()