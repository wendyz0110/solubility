#!/usr/bin/env python3
"""
build_virtual_training_data.py

把 SLE 求解产出的虚拟溶解度加工成预训练特征文件，格式与 baseline 的
bigsoldb_dedup 完全对齐（solute_/solvent_ 各一套 ALL_2D 描述符横拼）。

【分块 + 断点续算】
  ~868 万行 x 3228 列 float32 一次性拼接约 11GB，会撑爆 8GB 内存。
  所以分块处理：每块单独拼描述符 + 写一个 part 分片，内存峰值只有单块大小。
  中断后重跑自动跳过已写分片，从下一块继续（与 SLE 脚本同一套机制）。

流程：
  1) 一次性读虚拟结果 + 清洗（去未收敛/NaN），得到干净行集。
  2) 建描述符映射（全局只建一次，两种来源）：
       - 重叠分子：从 bigsoldb_dedup 拷（与 baseline 逐位一致，零重算）
       - 新分子：fastprop get_descriptors(ALL_2D) 现算（同 baseline 口径）
  3) 分块：每块取一段行，向量化拼 solute|solvent 描述符，原子写 part_xxxxx.parquet。
  4) 全部块完成后合并成 virtual_fastprop.parquet（内存不够也可跳过合并，
     训练时直接读 part 目录）。

依赖：pandas, numpy, rdkit, fastprop（同 baseline 环境）
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from fastprop.defaults import ALL_2D
from fastprop.descriptors import get_descriptors

RDLogger.DisableLog("rdApp.*")

# ------------------------- 配置 -------------------------
VIRTUAL_RESULTS = Path("virtual_output/virtual_solubility_results.parquet")
BASELINE_FEAT = Path("../try_and_match/data/bigsoldb_dedup.parquet")     # 已含描述符，供重叠分子拷贝
OUTPUT_DIR = Path("pretrain_input")        # 分片 + 合并结果都放这
PART_PREFIX = "part_"
MERGED_PARQUET = "pretrain_input.parquet"

DESCRIPTOR_COLUMNS = ["solute_" + d for d in ALL_2D] + ["solvent_" + d for d in ALL_2D]

# 虚拟结果列名
COL_SOLUTE = "solute_smiles"
COL_SOLVENT = "solvent_smiles"
COL_T = "temperature"
COL_TARGET_SRC = "ln_x_solubility"
COL_CONVERGED = "sle_converged"

# 分块大小：每块行数。3228 列 float32，20 万行 x 3228 x 4B ≈ 2.6GB/块，8GB 可承受。
CHUNK_SIZE = 200_000
# 是否在最后合并成单文件（8GB 内存可能不够合并 868 万行，可设 False 只留分片）
DO_MERGE = False


def canonical(s):
    if not isinstance(s, str) or not s.strip():
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def _part_path(i):
    return OUTPUT_DIR / f"{PART_PREFIX}{i:05d}.parquet"


# ------------------------- 清洗 -------------------------
def load_and_clean():
    df = pd.read_parquet(VIRTUAL_RESULTS)
    n0 = len(df)
    print(f"[读取] {VIRTUAL_RESULTS}: {n0:,} 行")

    df = df[df[COL_CONVERGED] == True].copy()
    n1 = len(df)
    print(f"  去未收敛/缺失: {n0:,} -> {n1:,}（丢 {n0-n1:,}）")

    df = df[np.isfinite(df[COL_TARGET_SRC].to_numpy())].copy()
    n2 = len(df)
    if n2 < n1:
        print(f"  去 ln_x 非有限: {n1:,} -> {n2:,}（丢 {n1-n2:,}）")

    # canonical 化（建映射 + 拼接 key）
    # 关键优化：只对【唯一】SMILES 算 canonical，再 map 回全表。
    # 868 万行里唯一分子仅 ~1873 个，逐行算会重复上千倍。
    uniq_solute = pd.unique(df[COL_SOLUTE])
    uniq_solvent = pd.unique(df[COL_SOLVENT])
    canon_map = {}
    for s in np.union1d(uniq_solute, uniq_solvent):
        canon_map[s] = canonical(s)
    print(f"  canonical: 只算 {len(canon_map)} 个唯一 SMILES（而非逐行）")
    df["_solute_c"] = df[COL_SOLUTE].map(canon_map)
    df["_solvent_c"] = df[COL_SOLVENT].map(canon_map)
    bad = df["_solute_c"].isna() | df["_solvent_c"].isna()
    if bad.any():
        print(f"  丢 canonical 失败: {int(bad.sum())} 行")
        df = df[~bad]
    return df.reset_index(drop=True)


# ------------------------- 描述符映射 -------------------------
def build_descriptor_matrix(unique_smiles):
    """
    返回 (desc_matrix, key_to_row)：
      desc_matrix: (n_unique, n_desc) 每个唯一分子一行描述符
      key_to_row:  {canonical_smiles -> desc_matrix 行号}
    重叠拷 baseline，新分子现算——都只对唯一分子做一次。
    """
    unique_smiles = [s for s in unique_smiles if s is not None]

    # baseline 拷贝（只对 baseline 唯一分子算 canonical）
    base = pd.read_parquet(BASELINE_FEAT)
    solute_desc_cols = ["solute_" + d for d in ALL_2D]
    solvent_desc_cols = ["solvent_" + d for d in ALL_2D]
    base_map = {}
    for smi_col, desc_cols in [("solute_smiles", solute_desc_cols),
                               ("solvent_smiles", solvent_desc_cols)]:
        sub = base[[smi_col] + desc_cols].drop_duplicates(subset=[smi_col])
        for _, row in sub.iterrows():
            k = canonical(row[smi_col])
            if k is not None and k not in base_map:
                base_map[k] = row[desc_cols].to_numpy(dtype=np.float32)
    del base

    overlap = [s for s in unique_smiles if s in base_map]
    newmols = [s for s in unique_smiles if s not in base_map]
    print(f"[描述符] 重叠(拷 baseline): {len(overlap)} | 新算: {len(newmols)}")

    # 新分子只算一次 Mordred
    new_desc = {}
    if newmols:
        mols = [Chem.MolFromSmiles(s) for s in newmols]
        descs = get_descriptors(False, ALL_2D, mols).to_numpy(dtype=np.float32)
        new_desc = {s: d for s, d in zip(newmols, descs)}
        print(f"[描述符] 新分子 Mordred 完成: {len(newmols)}")

    # 组装成矩阵 + 行号映射
    n_desc = len(ALL_2D)
    keys = list(unique_smiles)
    desc_matrix = np.empty((len(keys), n_desc), dtype=np.float32)
    key_to_row = {}
    for i, k in enumerate(keys):
        key_to_row[k] = i
        desc_matrix[i] = base_map[k] if k in base_map else new_desc[k]
    return desc_matrix, key_to_row


# ------------------------- 分块拼接 -------------------------
def _stack_via_index(smiles_series, lookup, desc_matrix, key_to_row):
    """
    用整数索引一次性取描述符，避免 868 万次 python 字典查询 + np.stack。
    smiles_series: 该块的 canonical SMILES 列
    desc_matrix:   (n_unique, n_desc) 所有唯一分子的描述符矩阵
    key_to_row:    {canonical_smiles -> desc_matrix 的行号}
    """
    idx = smiles_series.map(key_to_row).to_numpy()
    return desc_matrix[idx]


def process_chunk(df_chunk, desc_matrix, key_to_row):
    """给一段行拼描述符，返回可写 parquet 的 DataFrame。"""
    solute_mat = _stack_via_index(df_chunk["_solute_c"], None, desc_matrix, key_to_row)
    solvent_mat = _stack_via_index(df_chunk["_solvent_c"], None, desc_matrix, key_to_row)
    full = np.hstack((solute_mat, solvent_mat)).astype(np.float32)
    desc_df = pd.DataFrame(full, columns=DESCRIPTOR_COLUMNS,
                           index=df_chunk.index)
    base = pd.DataFrame({
        "solute_smiles": df_chunk[COL_SOLUTE].values,
        "solvent_smiles": df_chunk[COL_SOLVENT].values,
        "logS": df_chunk[COL_TARGET_SRC].values,   # 实为 ln(x)
        "temperature": df_chunk[COL_T].values,
    }, index=df_chunk.index)
    return pd.concat([base, desc_df], axis=1)


def merge_parts(n_chunks):
    print("\n[合并] 拼接所有分片...")
    parts = [pd.read_parquet(_part_path(i)) for i in range(n_chunks)
             if _part_path(i).exists()]
    merged = pd.concat(parts, ignore_index=True)
    out = OUTPUT_DIR / MERGED_PARQUET
    merged.to_parquet(out, index=False)
    print(f"[合并完成] {out}: {len(merged):,} 行, {merged.shape[1]} 列")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean()
    n = len(df)
    n_chunks = (n + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"[规模] 清洗后 {n:,} 行 -> {n_chunks} 块（每块 {CHUNK_SIZE:,}）")

    # 描述符矩阵（全局只建一次，唯一分子各算一次）
    uniq = pd.unique(np.hstack([df["_solvent_c"].values, df["_solute_c"].values]))
    desc_matrix, key_to_row = build_descriptor_matrix(list(uniq))

    # 断点续算：跳过已写分片
    done = [i for i in range(n_chunks) if _part_path(i).exists()]
    if done:
        print(f"[续算] {len(done)}/{n_chunks} 块已完成，跳过")

    for i in range(n_chunks):
        if _part_path(i).exists():
            continue
        start, end = i * CHUNK_SIZE, min((i + 1) * CHUNK_SIZE, n)
        chunk = df.iloc[start:end]
        out_chunk = process_chunk(chunk, desc_matrix, key_to_row)

        tmp = str(_part_path(i)) + ".tmp"
        out_chunk.to_parquet(tmp, index=False)
        os.replace(tmp, _part_path(i))
        print(f"[块 {i+1}/{n_chunks}] 行 {start:,}~{end:,} -> {_part_path(i).name}")

    remaining = [i for i in range(n_chunks) if not _part_path(i).exists()]
    if remaining:
        print(f"\n[未完成] 还剩 {len(remaining)} 块，重跑本脚本会接着算。")
    else:
        print(f"\n[全部完成] {n_chunks} 个分片在 {OUTPUT_DIR}/")
        if DO_MERGE:
            merge_parts(n_chunks)
        else:
            print("[提示] DO_MERGE=False，未合并成单文件。"
                  "训练时可直接读 part 目录（868 万行合并成单文件约 11GB，"
                  "8GB 内存可能不够，故默认不合并）。")
        # 结构打印（读一个分片示意）
        sample = pd.read_parquet(_part_path(0))
        print("\n" + "=" * 60)
        print("分片结构")
        print("=" * 60)
        print("前 6 列:", list(sample.columns[:6]))
        print("总列数:", sample.shape[1],
              f"(应=4 + {len(ALL_2D)}x2 = {4 + len(ALL_2D)*2})")
        print("\n前 3 行 (前 8 列):")
        print(sample.iloc[:3, :8].to_string(index=False))


if __name__ == "__main__":
    main()