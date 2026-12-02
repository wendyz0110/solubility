from pathlib import Path

import numpy as np
import pandas as pd
from fastprop.defaults import ALL_2D
from fastprop.descriptors import get_descriptors
from rdkit import Chem

DESCRIPTOR_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D] + ["solvent_" + d for d in ALL_2D]


def get_descs(src_df: pd.DataFrame):
    """为溶质和溶剂分别计算 Mordred 2D 描述符，返回可写入 CSV 的 DataFrame

    输入 (src_df: pd.DataFrame): 
        必须包含以下列（其余列会被忽略）：
        - 'solute_smiles'   : 溶质 SMILES
        - 'solvent_smiles'  : 溶剂 SMILES
        - 'temperature'     : 温度 (K)
        - 'logS'            : 训练目标。
                              *** 重要：这里沿用原文的列名 'logS'，但它的真实含义
                                  是 ln(摩尔分数)，不是原文的 logS(mol/L)***
                              保留 'logS' 这个名字只是为了不改动下游
                              (train.py / classes.py) 中大量对 'logS' 的引用；
                              其物理含义已换成 SLE 方程直接给出的 ln(x₁)

    输出 (pd.DataFrame)：
        原始的 4 列 ['solute_smiles', 'solvent_smiles', 'logS', 'temperature']，
        加上 solute_/solvent_ 各 1613 维、共 3226 维 Mordred 描述符列（DESCRIPTOR_COLUMNS）。
        每行 = 一个 (溶质, 溶剂, 温度) 样本及其拼接后的描述符特征。

    说明：
        同一个分子只计算一次描述符（先对不重复 SMILES 求描述符，再按行查表拼接）
        避免 BigSolDB 中同一溶质/溶剂在多行重复出现时的冗余计算
    """

    # 提取出不重复的溶质和溶剂 对这些不重复的分子进行描述符提取
    unique_smiles: np.ndarray = np.hstack((pd.unique(src_df["solvent_smiles"]), pd.unique(src_df["solute_smiles"])))
    descs: np.ndarray = get_descriptors(False, ALL_2D, list(Chem.MolFromSmiles(i) for i in unique_smiles)).to_numpy(dtype=np.float32)

    # 组装成 fastprop 期望的格式：建立 smiles -> 描述符 的映射
    smiles_to_descs: dict = {smiles: desc for smiles, desc in zip(unique_smiles, descs)}
    base: pd.DataFrame = src_df[["solute_smiles", "solvent_smiles", "logS", "temperature"]].reset_index(drop=True)

    # 向量化拼接：先按行堆成大矩阵，再一次性拼进 DataFrame。
    # （原文逐行 np.hstack + df[cols]=[...] 赋值在近 10 万行 × 3226 维时极慢且吃内存，
    #   会卡在 pandas 的对象数组转换里；这里改成 numpy 预堆 + 一次 concat，快 ~40x。）
    solute_mat: np.ndarray = np.stack([smiles_to_descs[s] for s in base["solute_smiles"]])   # (n, 1613)
    solvent_mat: np.ndarray = np.stack([smiles_to_descs[s] for s in base["solvent_smiles"]])  # (n, 1613)
    full: np.ndarray = np.hstack((solute_mat, solvent_mat)).astype(np.float32)                # (n, 3226)
    desc_df: pd.DataFrame = pd.DataFrame(full, columns=DESCRIPTOR_COLUMNS, index=base.index)
    fastprop_data: pd.DataFrame = pd.concat([base, desc_df], axis=1)
    
    return fastprop_data