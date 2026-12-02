"""
process_solprop.py — 复刻作者 vermeire.py 的 SolProp 处理逻辑，适配到我们手头的 CSV。

依赖：同目录下要有作者的 utils.py（提供 get_descs）。

⚠️ macOS 注意：Mordred 用多进程算描述符，mac 默认 spawn 会重新 import 主模块，
   所以执行体必须放在 if __name__ == "__main__" 下，否则子进程递归 spawn 直接 EOFError。

作者 vermeire.py 原样保留的逻辑：
  1. 读 CombiSolu 文件（一个或多个）concat
  2. 丢掉 experimental_logS [mol/L] 缺失的行
  3. experimental_logS [mol/L] 重命名为 logS（log10 mol/L，和训练 target 同口径，不换算）
  4. get_descs 算 Mordred ALL_2D（solute + solvent 各一套，列名 solute_*/solvent_*）
  5. DROP_WATER=True → 丢掉溶剂是水（SMILES "O"）的行
  * 作者【不】在 vermeire.py 里做溶质去重

我们的偏离（每处标 [OURS-n]）：
  [OURS-2] temperature_units 已是 K，加断言 + to_numeric 兜底；丢掉解析不了的 SMILES
  [OURS-3] 零泄漏保险：丢掉在我们【去重后训练集】里出现过的溶质（对 SolProp 预期 no-op）
  [OURS-4] 输出 parquet，描述符列 solute_*/solvent_* 与训练 parquet 对齐

留给 test.py：fillna(0) + 用【训练集 scaler】标准化，别重新 fit，别套 cleaned 的 676 列 drop-list。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from try_and_match.lnx.baseline_replicate.utils import get_descs

# ============ config（按需改）============
SOLPROP_CSV = ["data/Solprop.csv"]            # 一个或多个原始 SolProp CSV（会 concat）
TRAIN_PARQUET = "data/bigsoldb_dedup.parquet"     # drop_overlap.py 的产物
TRAIN_SOLUTE_COL = "solute_smiles"           # 训练 parquet 里溶质 SMILES 的列名
LOGS_COL = "experimental_logS [mol/L]"
DROP_WATER = True
OUT_PATH = "data/solprop_test.parquet"
# ========================================


def _canon(s):
    try:
        return Chem.CanonSmiles(s)
    except Exception:
        return None


def main():
    water_canon = Chem.CanonSmiles("O")

    # 1. 读入 + concat
    frames = [pd.read_csv(p) for p in SOLPROP_CSV]
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)

    # 2. logS 缺失丢弃
    df[LOGS_COL] = pd.to_numeric(df[LOGS_COL], errors="coerce")
    df = df[df[LOGS_COL].notna()].reset_index(drop=True)
    df = df.rename(columns={LOGS_COL: "logS"})

    # 温度：断言 K + to_numeric 兜底
    if "temperature_units" in df.columns:
        bad = set(df["temperature_units"].dropna().astype(str).str.strip().unique()) - {"K"}
        assert not bad, f"发现非 K 温度单位 {bad}，需要先统一转成 K"
    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df = df[df["temperature"].notna()].reset_index(drop=True)

    # 丢掉 SMILES 解析不了的行
    ok = df["solute_smiles"].map(_canon).notna() & df["solvent_smiles"].map(_canon).notna()
    if (~ok).any():
        print(f"[smiles] 丢掉 {int((~ok).sum())} 行无法解析的 SMILES")
    df = df[ok].reset_index(drop=True)

    # 4. 描述符
    feat = get_descs(df)
    if "source" in df.columns:
        feat.insert(0, "source", df["source"].values)

    # 5. DROP_WATER
    if DROP_WATER:
        is_water = feat["solvent_smiles"].map(_canon) == water_canon
        print(f"[water] 丢掉 {int(is_water.sum())} 行水做溶剂的数据")
        feat = feat[~is_water].reset_index(drop=True)

    # [OURS-3] 零泄漏保险（对 SolProp 预期 0）
    train_solutes = set(
        pd.read_parquet(TRAIN_PARQUET, columns=[TRAIN_SOLUTE_COL])[TRAIN_SOLUTE_COL].map(_canon).dropna()
    )
    overlap = feat["solute_smiles"].map(_canon).isin(train_solutes)
    print(f"[overlap] SolProp 里落在训练集的溶质行数 = {int(overlap.sum())}（预期 0）")
    feat = feat[~overlap].reset_index(drop=True)

    print(f"SolProp: {n0} -> {len(feat)} 行, {feat['solute_smiles'].map(_canon).nunique()} 溶质")
    feat.to_parquet(OUT_PATH, index=False)
    print("written:", OUT_PATH)


if __name__ == "__main__":
    main()