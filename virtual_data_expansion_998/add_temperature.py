#!/usr/bin/env python3
"""
expand_temperature.py

在 (溶质, 溶剂) 配对表基础上做温度扩充，并算好 SLE 右侧值 sle_rhs，
输出 parquet。

输入：sle_pairs.csv
    列 = solute_smiles, solvent_smiles, pTm_K, pHfus_J_mol, solvent_Tboil_K

处理：
  1) 去掉缺沸点的溶剂（solvent_Tboil_K 为 NaN 的行）——即那 8 个沸点落在
     求解区间外的异常溶剂，940 溶剂保留。
  2) 每个 (溶质, 溶剂) 对，温度上限
         Tmax = min(0.98 * pTm_K, 0.98 * solvent_Tboil_K)
     取更小者——既不超过溶质熔点(SLE 前提)，也不让溶剂沸腾。
  3) 从 Tmax 往下每隔 5K 取 10 个点：
         T = Tmax, Tmax-5, ..., Tmax-45
     不设温度下限，下限自然为 Tmax - 45K，整体跨度固定 45K。
  4) 每行算 SLE 右侧值：
         sle_rhs = -(Hfus/R) * (1/T - 1/Tm)
     其中 Hfus = pHfus_J_mol (J/mol), Tm = pTm_K (K), R = 8.314 J/(mol·K)。
     这是 ln(x1 * gamma1) 的目标值；后续 SLE 迭代求解 x1 时用它作右端。

输出：sle_input_expanded.parquet
    每个 (溶质,溶剂) 对展开成 10 行（每行一个温度点）。
"""

import argparse
import numpy as np
import pandas as pd

R_GAS = 8.314  # J/(mol·K)

# ---- 参数 ----
TMAX_FRAC_PTM = 0.98      # Tmax 相对 pTm 的系数
TMAX_FRAC_TBOIL = 0.98    # Tmax 相对 T_boil 的系数
N_POINTS = 10             # 每对温度点数
STEP_K = 5.0             # 步长 (K)

# ---- I/O ----
INPUT_PATH = "sle_pairs.csv"
OUTPUT_PATH = "sle_input_expanded.parquet"

# ---- 列名 ----
SOLUTE_COL = "solute_smiles"
SOLVENT_COL = "solvent_smiles"
PTM_COL = "pTm_K"
PHFUS_COL = "pHfus_J_mol"
TBOIL_COL = "solvent_Tboil_K"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=INPUT_PATH)
    ap.add_argument("--out", dest="out", default=OUTPUT_PATH)
    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    n0 = len(df)
    print(f"[读取] {args.inp}: {n0:,} 行, 唯一溶剂 {df[SOLVENT_COL].nunique()}")

    # 1) 去掉缺沸点的溶剂
    df = df.dropna(subset=[TBOIL_COL]).copy()
    n_dropped = n0 - len(df)
    print(f"[清洗] 去掉缺沸点行 {n_dropped:,} 行（{df[SOLVENT_COL].nunique()} 溶剂保留）")

    # 2) 温度上限 Tmax = min(0.98*pTm, 0.98*Tboil)
    df["Tmax"] = np.minimum(
        TMAX_FRAC_PTM * df[PTM_COL].to_numpy(),
        TMAX_FRAC_TBOIL * df[TBOIL_COL].to_numpy(),
    )

    # 3) 温度扩充：每对 10 个点，Tmax 往下每 5K
    #    用向量化展开：offsets = [0, -5, ..., -45]
    offsets = -STEP_K * np.arange(N_POINTS)          # shape (10,)
    # 每行 Tmax 广播出 10 个温度点
    T_matrix = df["Tmax"].to_numpy()[:, None] + offsets[None, :]   # (N, 10)

    # 展开成长表：每对复制 10 次，温度列填入
    expanded = df.loc[df.index.repeat(N_POINTS)].reset_index(drop=True)
    expanded["temperature"] = T_matrix.reshape(-1)

    # 4) sle_rhs = -(Hfus/R) * (1/T - 1/Tm)
    Hfus = expanded[PHFUS_COL].to_numpy()
    Tm = expanded[PTM_COL].to_numpy()
    T = expanded["temperature"].to_numpy()
    expanded["sle_rhs"] = -(Hfus / R_GAS) * (1.0 / T - 1.0 / Tm)

    # 整理输出列顺序
    out_cols = [SOLUTE_COL, SOLVENT_COL, PTM_COL, PHFUS_COL,
                TBOIL_COL, "Tmax", "temperature", "sle_rhs"]
    expanded = expanded[out_cols]

    expanded.to_parquet(args.out, index=False)
    print(f"[完成] 写出 {args.out}: {len(expanded):,} 行")
    print(f"        （{df.shape[0]:,} 对 x {N_POINTS} 温度点）")

    # ---- 打印结构给用户核对 ----
    print("\n" + "=" * 60)
    print("输出 parquet 结构")
    print("=" * 60)
    print("列名及类型:")
    print(expanded.dtypes.to_string())
    print("\n前 5 行:")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(expanded.head().to_string(index=False))
    print("\n抽查：第一个 (溶质,溶剂) 对的 10 个温度点（应从 Tmax 递减到 Tmax-45）:")
    first = expanded.head(N_POINTS)[["temperature", "sle_rhs"]]
    print(first.to_string(index=False))
    print(f"\n温度范围: {expanded['temperature'].min():.1f} ~ "
          f"{expanded['temperature'].max():.1f} K")
    print(f"sle_rhs 范围: {expanded['sle_rhs'].min():.3f} ~ "
          f"{expanded['sle_rhs'].max():.3f}")


if __name__ == "__main__":
    main()