"""
compute_aleatoric_limit.py - 估计 ln(mole fraction) 单位下的 aleatoric limit

背景（自检阶段）：
  原文 SI S4 用"同 solute + 同 solvent + 同温度(±1K)、但不同 source(实验室)"的重复
  测量之间的分散度，估计溶解度任务的固有不可预测性（aleatoric limit）。原文得到
  inter-lab std=0.34、RMSE=0.75（log10 mol/L 单位）。

  你的 target 是 ln(mole fraction)，量纲不同，limit 必须在你的单位下重算，不能靠
  乘 ln(10)≈2.303 换算（浓度定义 mol/L->mole fraction 是非线性的）。

关键：必须用【去重之前的 raw】数据
  你的 prepare_data.py 第一步就把"同(solute,solvent,精确温度)"的重复求了平均，
  会抹掉跨源分散信息。所以算 limit 不能用 bigsoldb_fastprop.parquet 或 cleaned.csv，
  必须回到 BigSolDBv2.1_raw.csv，在那上面找跨 source 的重复。

  （训练用去重后的数据、算 limit 用去重前的 raw —— 两者各取所需，不矛盾：
    去重让训练标签更干净；算 limit 需要保留原始分散来估计任务固有噪声。）

输出两个量：
  1) inter-lab limit（主，和原文可比）：跨 source 重复组的组内分散
     - std：组内标准差的平均（对应原文的 0.34）
     - RMSE：把每个测量与其组均值的偏差平方后汇总开根（对应原文的 0.75）
  2) 附带参考：组大小分布、涉及多少 solute/solvent，便于判断估计可靠性

用法：python compute_aleatoric_limit.py
  按你本地实际路径改 RAW_PATH 与列名常量。
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---- 配置（对齐你的 prepare_data.py 的原始列名）----
RAW_PATH = Path("../../data/BigSolDBv2.1_raw.csv")   # 去重前的原始文件

COL_SOLUTE = "SMILES_Solute"
COL_SOLVENT = "SMILES_Solvent"
COL_TEMP = "Temperature_K"
COL_SOLUBILITY = "Solubility(mole_fraction)"
COL_SOURCE = "Source"

TEMP_TOL = 1.0        # 温度容差(K)，原文用 1K
MIN_SOURCES = 2       # 一个"重复组"至少要来自这么多不同 source


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"找不到 raw 文件 {RAW_PATH.resolve()}\n"
            "注意：必须用去重【之前】的 BigSolDBv2.1_raw.csv，不能用 cleaned/parquet"
        )
    df = pd.read_csv(RAW_PATH)
    n0 = len(df)

    # 只保留需要的列，转 ln(mole fraction)
    need = [COL_SOLUTE, COL_SOLVENT, COL_TEMP, COL_SOLUBILITY, COL_SOURCE]
    df = df[need].dropna(subset=[COL_SOLUBILITY])
    df = df[df[COL_SOLUBILITY] > 0].copy()
    df["lnx"] = np.log(df[COL_SOLUBILITY])   # ln(mole fraction)，和你的 logS 同定义

    # 温度分桶：把温度按 TEMP_TOL 量化，使 ±容差内的落进同一桶
    df["T_bin"] = (df[COL_TEMP] / TEMP_TOL).round().astype(int)

    # 分组：同 solute + 同 solvent + 同温度桶
    grp_keys = [COL_SOLUTE, COL_SOLVENT, "T_bin"]
    g = df.groupby(grp_keys)

    # 只保留"来自 >=MIN_SOURCES 个不同 source"的组（真正的 inter-lab 重复）
    dev_all = []          # 每个测量对其组均值的偏差（用于 RMSE）
    stds = []             # 每组的组内 std（用于平均 std）
    n_groups = 0
    solutes, solvents = set(), set()
    group_sizes = []

    for (sol, slv, tb), sub in g:
        if sub[COL_SOURCE].nunique() < MIN_SOURCES:
            continue
        vals = sub["lnx"].to_numpy()
        if len(vals) < 2:
            continue
        mu = vals.mean()
        dev_all.extend((vals - mu).tolist())
        stds.append(vals.std(ddof=1))     # 无偏组内 std
        n_groups += 1
        solutes.add(sol); solvents.add(slv)
        group_sizes.append(len(vals))

    dev_all = np.asarray(dev_all)
    if n_groups == 0:
        print("没有找到跨 source 的重复组——检查列名/容差设置")
        return

    inter_lab_rmse = float(np.sqrt(np.mean(dev_all ** 2)))
    mean_within_std = float(np.mean(stds))

    print("=" * 64)
    print("Aleatoric limit（ln mole fraction 单位，跨源重复测量）")
    print("=" * 64)
    print(f"raw 总行数: {n0}")
    print(f"跨源重复组数 (>= {MIN_SOURCES} sources, 温度±{TEMP_TOL}K): {n_groups}")
    print(f"  涉及 {len(solutes)} solutes, {len(solvents)} solvents")
    print(f"  组大小: 中位 {int(np.median(group_sizes))}, 最大 {max(group_sizes)}, "
          f"参与测量数 {len(dev_all)}")
    print("-" * 64)
    print(f">> inter-lab RMSE = {inter_lab_rmse:.4f}   (对应原文 log10 下的 0.75)")
    print(f">> inter-lab std  = {mean_within_std:.4f}   (对应原文 log10 下的 0.34)")
    print("-" * 64)
    # 粗略换算参照（仅供直觉，不用于报告）
    print(f"[仅参照] 原文 log10 RMSE 0.75 × ln10 ≈ {0.75*np.log(10):.2f}"
          f"（若你的值远离它，说明含水/数据差异使 limit 不同——以实测为准）")
    print("=" * 64)
    print("\n用法提醒：")
    print("  你下游 traintest 的 CV RMSE 与这个 limit 对比，判断还有多少可优化空间：")
    print("  - CV RMSE 远高于 limit -> 还有 epistemic 空间（模型/数据可改进）")
    print("  - CV RMSE 接近 limit  -> 逼近任务固有噪声，再优化收益有限")


if __name__ == "__main__":
    main()