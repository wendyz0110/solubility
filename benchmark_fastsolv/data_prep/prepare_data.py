# prepare_data.py
#
# 用法: python prepare_data.py
#
# 依赖: pandas, numpy, rdkit, fastprop (+ mordredcommunity)
#
# 职责: 把 BigSolDB 2.1 的原始 CSV 一步跑成可训练的特征文件。
#   clean()     : 数据清洗（去重平均 + ln 转换 + 删多片段溶质）
#   featurize() : 调 utils.get_descs 算 Mordred 描述符
#   main()      : clean() -> featurize()，并分别存两个产物 CSV
#
# 设计说明 (与原文 krasnov.py 的区别):
#   - 输入换成 BigSolDB 2.1 (新版)，而非原文的旧版 BigSolDB.csv
#   - target 换成 ln(mole fraction)，删掉原文 _fraction_to_molarity 的密度换算
#     (因此不再依赖 thermo 包)
#   - 不删水、不删 PEG (稀有溶剂留作后续泛化测试)
#   - 不做 drop_overlap (没有外部 test set)
#   - 新增: 同 (溶质, 溶剂, 精确温度) 重复记录求平均 (防 CV 泄漏)

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from utils import get_descs

RDLogger.DisableLog("rdApp.*")  # 静音 RDKit 解析报错

# ------------------------- 配置 -------------------------
# 输入: BigSolDB 2.1 原始文件 (列名见下方 clean() 中的引用)
RAW_PATH = Path("../../data/BigSolDBv2.1_raw.csv")

# 产物 1: 轻量清洗结果 (不含描述符，给人 review / debug 用，也是清洗凭证)
CLEANED_PATH = Path("BigSolDBv2.1_cleaned.csv")

# 产物 2: 带 3226 维描述符的特征文件 (喂给 train.py)
# 用 Parquet 而非 CSV：3226 列 × 近 10 万行的 CSV 会有数 GB、读写极慢且丢 float32 精度；
# Parquet 体积小几倍、读写快几十倍、保留精度。train.py 用 pd.read_parquet 读。
FEATURIZED_PATH = Path("../../data/bigsoldb_fastprop.parquet")

# 原始列名 (BigSolDB 2.1)
COL_SOLUTE = "SMILES_Solute"
COL_SOLVENT = "SMILES_Solvent"
COL_TEMP = "Temperature_K"
COL_SOLUBILITY = "Solubility(mole_fraction)"


def clean(raw_df: pd.DataFrame) -> pd.DataFrame:
    """对 BigSolDB 2.1 原始数据做清洗

    输入 (raw_df): 读自 BigSolDBv2.1_raw.csv 的原始 DataFrame
        至少包含列: SMILES_Solute, SMILES_Solvent, Temperature_K
        Solubility(mole_fraction)，以及其它元数据列 (Solvent, Source 等)

    清洗步骤 (顺序有意义):
        1. 去重平均: 对完全相同的 (溶质, 溶剂, 精确温度) 的多条记录，
           把 mole fraction 求平均、其余列取第一条，记 n_merged 便于追溯
        2. ln 转换: target = ln(mole fraction)
        3. 删多片段溶质: SMILES 含 '.' 的 (盐/共晶) 删掉，算描述符会有歧义

    输出 (pd.DataFrame): 清洗后的 DataFrame 含标准化后的列名
        solute_smiles / solvent_smiles / temperature / logS (=ln 摩尔分数) / source ...
    """
    df = raw_df.copy()
    n0 = len(df)
    print(f"{n0} <-- 原始记录数")

    # --- 步骤 1: 同 (溶质, 溶剂, 精确温度) 去重平均 ---
    group_keys = [COL_SOLUTE, COL_SOLVENT, COL_TEMP]
    numeric_cols = [COL_SOLUBILITY]
    other_cols = [c for c in df.columns if c not in group_keys + numeric_cols]

    agg_dict = {c: "mean" for c in numeric_cols}
    agg_dict.update({c: "first" for c in other_cols})

    df = df.groupby(group_keys, as_index=False).agg(agg_dict)

    merge_counts = raw_df.groupby(group_keys).size().rename("n_merged").reset_index()
    df = df.merge(merge_counts, on=group_keys)
    n1 = len(df)
    print(f"{n1} <-- 去重平均后 (合并掉 {n0 - n1} 条重复测量)")

    # --- 步骤 2: ln(mole fraction) 转换 ---
    n_nonpos = (df[COL_SOLUBILITY] <= 0).sum()
    assert n_nonpos == 0, f"发现 {n_nonpos} 条 mole_fraction <= 0，ln 会得 -inf，需先处理"
    df["logS"] = np.log(df[COL_SOLUBILITY])  # 列名沿用 logS，实际是 ln(x)

    # --- 步骤 3: 删多片段溶质 (SMILES 含 '.') ---
    is_single = ~df[COL_SOLUTE].str.contains(r"\.", regex=True)
    df = df[is_single].reset_index(drop=True)
    n2 = len(df)
    print(f"{n2} <-- 删多片段溶质后 (删掉 {n1 - n2} 条)")

    # --- 步骤 4: 删非法 SMILES (RDKit 解析失败的行) ---
    # BigSolDB 2.1 里存在个别脏 SMILES (如 '-'、空值)，会让 MolFromSmiles 返回 None，
    # 进而在描述符计算 (get_descs) 时报 "None is not rdkit.Chem.Mol"。
    # 这里对溶质和溶剂都做有效性校验，任一无效则删整行，保证进 get_descs 的都干净。
    def _valid_smiles(s):
        return isinstance(s, str) and Chem.MolFromSmiles(s) is not None

    solute_ok = df[COL_SOLUTE].apply(_valid_smiles)
    solvent_ok = df[COL_SOLVENT].apply(_valid_smiles)
    both_ok = solute_ok & solvent_ok
    n_bad = int((~both_ok).sum())
    if n_bad > 0:
        # 打印被删的脏值 (最多各 10 个)，便于人工核对是不是真的该删
        print(f"  非法溶质 SMILES: {list(df.loc[~solute_ok, COL_SOLUTE].unique())[:10]}")
        print(f"  非法溶剂 SMILES: {list(df.loc[~solvent_ok, COL_SOLVENT].unique())[:10]}")
    df = df[both_ok].reset_index(drop=True)
    n3 = len(df)
    print(f"{n3} <-- 删非法 SMILES 后 (删掉 {n_bad} 条)")

    # --- 标准化列名 (对齐 get_descs 的预期) ---
    df = df.rename(
        columns={
            COL_SOLUTE: "solute_smiles",
            COL_SOLVENT: "solvent_smiles",
            COL_TEMP: "temperature",
            "Source": "source",
        }
    )
    return df


def featurize(clean_df: pd.DataFrame) -> pd.DataFrame:
    """对清洗后的数据算 Mordred 描述符。

    输入 (clean_df): clean() 的输出，含 solute_smiles / solvent_smiles /
        temperature / logS / source。
    输出 (pd.DataFrame): get_descs 返回的宽表 (4 列 + 3226 维描述符)，
        并把 source 列补回来 (get_descs 只保留 4 个关键列)。
    """
    # source 在 get_descs 里会被丢掉，先存下来，算完补回
    has_source = "source" in clean_df.columns
    sources = clean_df["source"].to_list() if has_source else None

    fastprop_data = get_descs(clean_df)

    if has_source:
        fastprop_data.insert(1, "source", sources)
    return fastprop_data


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"找不到原始数据 {RAW_PATH.resolve()}")

    raw_df = pd.read_csv(RAW_PATH)

    # 清洗 -> 存轻量 cleaned CSV
    clean_df = clean(raw_df)
    clean_df.to_csv(CLEANED_PATH, index=False)
    print(f"已保存清洗结果: {CLEANED_PATH}  ({len(clean_df)} 行, {clean_df.shape[1]} 列)")

    # 特征提取 -> 存带描述符 CSV
    fastprop_data = featurize(clean_df)
    fastprop_data.to_parquet(FEATURIZED_PATH, index=False)
    print(f"已保存特征文件: {FEATURIZED_PATH}  ({len(fastprop_data)} 行, {fastprop_data.shape[1]} 列)")


if __name__ == "__main__":
    main()