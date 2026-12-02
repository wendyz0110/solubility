"""
build_solprop_lnx.py — 从 CombiSolu-Exp.csv 直接构建 solprop_lnx_test.parquet,
用于 ln(mole fraction) 支的外部评估。脱离旧的 solprop_test.parquet,自成一路。

基于 process_solprop.py,流程结构【只改一处行筛选】+【加两个派生列】,其余逐条一致:
  · 旧: 丢掉 experimental_logS 缺失的行(保留所有单位、logS 有效的行)
  · 新: 只留 units reported in paper == "mole fraction" 的行(纯摩尔分数子集)
    这两个筛选选出的行集不同:新脚本丢掉 ~449 行非摩尔分数单位(g/kg、mol/kg 等),
    多留 12 行 x>0.5 浓端行(摩尔分数有效、但 experimental_logS 为 NaN)。

新增列(每处标 [LNX-n]):
  [LNX-1] 行筛选换成 units == "mole fraction"
  [LNX-2] mole_fraction     = solubility reported in paper 的数值(仅摩尔分数行)
  [LNX-3] ln_mole_fraction  = ln(mole_fraction)  ← ln(x) 支的原生 target,零密度误差
  logS 仍保留(= experimental_logS [mol/L]);x>0.5 那 12 行的 logS 会是 NaN。

与 process_solprop.py 保持一致的部分:
  温度断言 K + to_numeric、丢坏 SMILES、get_descs(Mordred ALL_2D)、DROP_WATER、
  [OURS-3] 训练集溶质去重叠(对 SolProp 预期 0,保留作防泄漏保险)、输出列 solute_*/solvent_*。

依赖:同目录 utils.py(提供 get_descs)。
⚠️ macOS:Mordred 多进程 spawn 会重 import 主模块,执行体必须在 __main__ 下。

输出 solprop_lnx_test.parquet 列:
  source, solute_smiles, solvent_smiles, temperature, logS,
  mole_fraction, ln_mole_fraction, 以及 solute_*/solvent_* 描述符。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from try_and_match.lnx.baseline_replicate.utils import get_descs

# ============ config(按需改)============
SOLPROP_CSV = ["../../data/CombiSolu-Exp.csv"]          # 原始 CombiSolu-Exp CSV(可多个,会 concat)
TRAIN_PARQUET = "../../data/bigsoldb_dedup.parquet"     # drop_overlap 用的训练集
TRAIN_SOLUTE_COL = "solute_smiles"
LOGS_COL = "experimental_logS [mol/L]"
REPORTED_COL = "solubility reported in paper"
UNITS_COL = "units reported in paper"
MOLE_FRACTION_UNIT = "mole fraction"
DROP_WATER = True
OUT_PATH = "../../data/solprop_lnx_test.parquet"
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

    # [LNX-1] 行筛选:只留原始单位为 mole fraction 的行(替代旧的"丢 NaN logS")
    units = df[UNITS_COL].astype(str).str.strip()
    df = df[units == MOLE_FRACTION_UNIT].reset_index(drop=True)
    print(f"[LNX-1] units==mole fraction: {n0} -> {len(df)} 行")

    # [LNX-2] mole_fraction = 原始报值(数值);[LNX-3] ln_mole_fraction = ln(x)
    df["mole_fraction"] = pd.to_numeric(df[REPORTED_COL], errors="coerce")
    bad_mf = df["mole_fraction"].isna() | (df["mole_fraction"] <= 0)
    if bad_mf.any():
        print(f"[LNX-2] 丢掉 {int(bad_mf.sum())} 行 mole_fraction 无效(<=0 或非数值)")
        df = df[~bad_mf].reset_index(drop=True)
    df["ln_mole_fraction"] = np.log(df["mole_fraction"])

    # logS 保留(= experimental_logS [mol/L],不丢缺失;x>0.5 那批会是 NaN)
    df["logS"] = pd.to_numeric(df[LOGS_COL], errors="coerce")

    # 温度:断言 K + to_numeric 兜底
    if "temperature_units" in df.columns:
        bad = set(df["temperature_units"].dropna().astype(str).str.strip().unique()) - {"K"}
        assert not bad, f"发现非 K 温度单位 {bad},需要先统一转成 K"
    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df = df[df["temperature"].notna()].reset_index(drop=True)

    # 丢掉 SMILES 解析不了的行
    ok = df["solute_smiles"].map(_canon).notna() & df["solvent_smiles"].map(_canon).notna()
    if (~ok).any():
        print(f"[smiles] 丢掉 {int((~ok).sum())} 行无法解析的 SMILES")
    df = df[ok].reset_index(drop=True)

    # 4. 描述符(Mordred ALL_2D)
    feat = get_descs(df)

    # 把 get_descs 不一定带过来的元信息列按位置挂回(与旧脚本 insert source 同法)
    for col in ("source", "logS", "mole_fraction", "ln_mole_fraction"):
        if col not in feat.columns and col in df.columns:
            feat[col] = df[col].values

    # 5. DROP_WATER
    if DROP_WATER:
        is_water = feat["solvent_smiles"].map(_canon) == water_canon
        print(f"[water] 丢掉 {int(is_water.sum())} 行水做溶剂的数据")
        feat = feat[~is_water].reset_index(drop=True)

    # [OURS-3] 零泄漏保险(对 SolProp 预期 0)
    train_solutes = set(
        pd.read_parquet(TRAIN_PARQUET, columns=[TRAIN_SOLUTE_COL])[TRAIN_SOLUTE_COL].map(_canon).dropna()
    )
    overlap = feat["solute_smiles"].map(_canon).isin(train_solutes)
    print(f"[overlap] SolProp 里落在训练集的溶质行数 = {int(overlap.sum())}(预期 0)")
    feat = feat[~overlap].reset_index(drop=True)

    # 元信息列排前面,便于查看
    meta = ["source", "solute_smiles", "solvent_smiles", "temperature",
            "logS", "mole_fraction", "ln_mole_fraction"]
    meta = [c for c in meta if c in feat.columns]
    feat = feat[meta + [c for c in feat.columns if c not in meta]]

    n_logS_nan = int(feat["logS"].isna().sum()) if "logS" in feat.columns else -1
    print(f"SolProp(ln x): {n0} -> {len(feat)} 行, "
          f"{feat['solute_smiles'].map(_canon).nunique()} 溶质, "
          f"logS 缺失(x>0.5 浓端) {n_logS_nan} 行")
    feat.to_parquet(OUT_PATH, index=False)
    print("written:", OUT_PATH)


if __name__ == "__main__":
    main()