"""
baseline_floor.py - 计算 HPO 块上的 mean-guessing 地板线（不训练，纯统计）

目的：判断 HPO 里模型 RMSE≈2.4 到底是“学到了但外推难”(A) 还是“基本没学到”(B)。
  - 用每折 train 的 logS 均值去“预测”该折 holdout 的所有点，算 RMSE。
  - 这是“什么都不学、只猜一个常数”能达到的水平。
  - 模型 RMSE 只有明显低于这个地板，才说明它真的学到了东西。

折划分与 hpo.py 完全一致（同 GroupKFold、同 seed、同 carve_val 逻辑），
所以这里的地板和你 HPO 跑的是同一批折，可直接对照。

判读：
  - 模型 2.4 vs 地板 2.5 附近  -> 只赢一点点，偏 B（欠拟合/pipeline 可疑）
  - 模型 2.4 vs 地板 3.3+      -> 模型学到不少，偏 A（数据外推本来就难）

用法：把它放在 hpo/ 目录（和 bigsoldb_hpo.parquet 同级），python baseline_floor.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split as sk_train_test_split

# ---- 与 hpo.py 保持一致的配置 ----
HPO_FPATH = Path(__file__).resolve().parent / "bigsoldb_hpo.parquet"
N_HPO_FOLDS = 3
VAL_FRACTION = 0.10
RANDOM_SEED = 3511
TARGET_COL = "logS"          # 这个 parquet 里 logS == ln(mole fraction)
SOLUTE_COL = "solute_smiles"


def build_folds(metadata_df):
    """和 hpo.py 完全相同的 3 折划分：返回 [(train_idx, val_idx, holdout_idx), ...]"""
    n = len(metadata_df)
    groups = metadata_df[SOLUTE_COL].to_numpy()
    gkf = GroupKFold(n_splits=N_HPO_FOLDS)
    folds = []
    for fold_idx, (trainval_idx, holdout_idx) in enumerate(gkf.split(np.arange(n), groups=groups)):
        sub = metadata_df.iloc[trainval_idx]
        uniq_sol = pd.unique(sub[SOLUTE_COL])
        sol_train, _ = sk_train_test_split(
            uniq_sol, test_size=VAL_FRACTION, random_state=RANDOM_SEED + fold_idx
        )
        train_mask = sub[SOLUTE_COL].isin(sol_train).to_numpy()
        train_idx = trainval_idx[train_mask]
        val_idx = trainval_idx[~train_mask]
        folds.append((train_idx, val_idx, holdout_idx))
    return folds


def main():
    # 只读需要的两列，秒级
    df = pd.read_parquet(HPO_FPATH, columns=[SOLUTE_COL, TARGET_COL])
    df[SOLUTE_COL] = df[SOLUTE_COL].astype("object")
    y = df[TARGET_COL].to_numpy()

    folds = build_folds(df[[SOLUTE_COL]])

    print("=" * 64)
    print("mean-guessing 地板线（用 train 的 logS 均值猜 holdout）")
    print("=" * 64)
    floor_rmses = []
    for fi, (train_idx, val_idx, holdout_idx) in enumerate(folds):
        train_mean = y[train_idx].mean()                       # 只用 train 均值
        holdout_true = y[holdout_idx]
        floor_rmse = float(np.sqrt(np.mean((holdout_true - train_mean) ** 2)))
        floor_rmses.append(floor_rmse)
        # 也报 holdout 自身的 std（= 用 holdout 真均值时的 RMSE，理论下限）作参照
        holdout_std = float(holdout_true.std())
        print(f"fold{fi}: train_mean(lnx)={train_mean:+.3f} | "
              f"floor RMSE={floor_rmse:.4f} | holdout_std={holdout_std:.4f} "
              f"(n_holdout={len(holdout_idx)})")

    print("-" * 64)
    print(f"地板线 RMSE(折间): {np.mean(floor_rmses):.4f} ± {np.std(floor_rmses):.4f}")
    print("-" * 64)

    # 对照：把你 HPO 里 top 配置的折间均值贴进来对比
    model_rmse = 2.28   # <- 你 top-4 里大约的折间均值，可改
    floor = np.mean(floor_rmses)
    gain = floor - model_rmse
    print(f"参照：模型折间 RMSE ≈ {model_rmse:.2f}")
    print(f"相对地板的改进: {gain:+.3f}  ({gain/floor:+.1%})")
    if gain < 0.15:
        print(">> 只比猜均值好一点点：偏 B（欠拟合 / pipeline 可疑），建议查特征清洗与标准化")
    elif gain < 0.5:
        print(">> 有一定改进但不大：介于 A/B 之间，建议看 parity 图 + 在 traintest 大数据上复核")
    else:
        print(">> 明显优于猜均值：偏 A（模型学到了，外推本身难，HPO 块小是主因）")
    print("=" * 64)


if __name__ == "__main__":
    main()