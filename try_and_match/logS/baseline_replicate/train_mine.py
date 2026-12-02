"""
train_mine.py - 复现作者 fastprop-sobolev 的训练:4 模型 ensemble,BigSolDB 全量当 train+val。

相对作者原 train.py 的改动(每处都标了 [MOD-n]):
  [MOD-1] 数据源 CSV -> dedup parquet(drop_overlap.py 的产物)
  [MOD-2] 删掉降采样扫描:去掉 training_percent 和 for training_count 循环,只做全量
  [MOD-3] target 列:parquet 无 logS,从 TARGET_COL(=LogS(mol/L),作者口径 log10 mol/L)取,
          并丢掉该列缺失的行(约 3%)
  [MOD-4] 修作者 solvent scaler bug(原码 val 的 solvent 误用 solute 方差)——唯一故意纠正
  [MOD-5] 划分改为按【溶质 solute】切(作者代码默认 source;这里对齐论文正文的溶质无泄漏切法)
  [MOD-6] 每个 replicate 切完存一个 JSON,记录该模型的 train/val 划分(4 模型→4 JSON),下游可复用

  注:描述符 NaN 不预处理。fastprop 的 standard_scale 内部已用 nanmean+均值插补处理 NaN、
  并把零方差列归 0,所以原始 ALL_2D(含全空列/常数列)直接喂进去是安全的,也是作者的口径。

跑法:
    DISABLE_CUSTOM_LOSS=0 python train.py      # Sobolev 开(默认就是开)
    DISABLE_CUSTOM_LOSS=1 python train.py      # 纯 MSE 基线
训完 4 个 checkpoint + 4 个 split JSON 落在 output/<时间戳>/,把该目录指给 test.py 做集成评估。
"""

import datetime
import json
import logging
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split  # 作者用 astartes,等价的随机划分,换 sklearn 少个依赖
from fastprop.data import fastpropDataLoader, standard_scale
from fastprop.defaults import ALL_2D, _init_loggers, init_logger
from fastprop.metrics import (
    SCORE_LOOKUP,
    mean_absolute_error_score,
    root_mean_squared_error_loss,
    weighted_mean_absolute_percentage_error_score,
    r2_score,
)
from fastprop.model import train_and_test
from lightning.pytorch import seed_everything

from classes import SolubilityDataset, fastpropSolubility

logger = init_logger(__name__)

# =====================================================================
# 配置
# =====================================================================
NUM_REPLICATES = 4                # 4 模型 ensemble(内层)
SPLIT_TYPE = "solute"             # [MOD-5] 按溶质切;可选 source / random
VAL_FRACTION = 0.10               # val 占比;论文正文写的是 0.05,想贴正文改成 0.05
RANDOM_SEED = 3511

TRAINING_FPATH = Path("data/bigsoldb_dedup.parquet")   # [MOD-1]
TARGET_COL = "LogS(mol/L)"        # [MOD-3] 作者口径 log10(mol/L);换 ln(mole fraction) 见文末

MAX_EPOCHS = 100
PATIENCE = 20

SOLUTE_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS: list[str] = ["solvent_" + d for d in ALL_2D]


# =====================================================================
# 梯度标签(原样搬作者的 _f):标准化空间,只留 0 < grad < 1.0
# =====================================================================
def _f(r):
    if len(r["logS"]) == 1:
        return [np.nan]
    sorted_idxs = np.argsort(r["temperature"])
    unsort_idxs = np.argsort(sorted_idxs)
    grads = [
        i if (np.isfinite(i) and np.abs(i) < 1.0 and i > 0.0) else np.nan
        for i in np.gradient(
            [r["logS"][i] for i in sorted_idxs],
            [r["temperature"][i] for i in sorted_idxs],
        )
    ]
    return [grads[i] for i in unsort_idxs]


# 自定义指标(原样搬作者的)
def logS_within_0_7_percentage(truth, prediction, ignored=None, multitask=False):
    return (truth - prediction).abs().less_equal(0.7).count_nonzero() / prediction.size(dim=0)


def logS_within_1_0_percentage(truth, prediction, ignored=None, multitask=False):
    return (truth - prediction).abs().less_equal(1.0).count_nonzero() / prediction.size(dim=0)


SCORE_LOOKUP["regression"] = (
    logS_within_0_7_percentage,
    logS_within_1_0_percentage,
    root_mean_squared_error_loss,
    mean_absolute_error_score,
    weighted_mean_absolute_percentage_error_score,
    r2_score,
)


# =====================================================================
# [MOD-6] 保存单个 replicate 的划分到 JSON
#   索引口径:train_indexes / val_indexes 是【去掉 target 缺失行并 reset_index 之后】
#   那个 df 的行号;溶质列表是稳定标识,下游优先用它。
# =====================================================================
def save_split_json(out_dir, replicate, seed, df, train_indexes, val_indexes):
    train_solutes = sorted(df.loc[train_indexes, "solute_smiles"].unique().tolist())
    val_solutes = sorted(df.loc[val_indexes, "solute_smiles"].unique().tolist())
    payload = {
        "replicate": int(replicate),
        "random_seed": int(seed),
        "split_type": SPLIT_TYPE,
        "val_fraction": float(VAL_FRACTION),
        "target_col": TARGET_COL,
        "index_basis": "row index into parquet after dropping NaN-target rows and reset_index",
        "n_total_rows": int(len(df)),
        "n_train_rows": int(len(train_indexes)),
        "n_val_rows": int(len(val_indexes)),
        "n_train_solutes": len(train_solutes),
        "n_val_solutes": len(val_solutes),
        "train_solutes": train_solutes,
        "val_solutes": val_solutes,
        "train_indexes": [int(i) for i in train_indexes],
        "val_indexes": [int(i) for i in val_indexes],
    }
    fpath = out_dir / f"split_replicate{replicate}_seed{seed}.json"
    with open(fpath, "w") as fh:
        json.dump(payload, fh, indent=2)
    logger.info(f"[MOD-6] 划分已存: {fpath.name}  "
                f"(train {payload['n_train_solutes']} 溶质/{payload['n_train_rows']} 行, "
                f"val {payload['n_val_solutes']} 溶质/{payload['n_val_rows']} 行)")
    return fpath


def train_ensemble():
    _output_dir = Path(f"output/fastprop_{int(datetime.datetime.now(datetime.UTC).timestamp())}")
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    # ---- 读数据 ----
    df = pd.read_parquet(TRAINING_FPATH)
    n0 = len(df)

    # [MOD-3] 落实 target 列 + 丢缺失
    if TARGET_COL not in df.columns:
        raise KeyError(f"parquet 里没有 {TARGET_COL};实际有 {[c for c in df.columns if 'Solub' in c or 'LogS' in c]}")
    df["logS"] = df[TARGET_COL]
    n_na = int(df["logS"].isna().sum())
    if n_na:
        df = df[df["logS"].notna()].reset_index(drop=True)
        logger.warning(f"[MOD-3] 丢掉 target({TARGET_COL})缺失的 {n_na} 行,剩 {len(df)}")
    else:
        df = df.reset_index(drop=True)

    # NaN 有意不处理,交给 standard_scale 内部插补(见文件头说明)
    feat_cols = SOLUTE_COLUMNS + SOLVENT_COLUMNS
    n_nan_cells = int(df[feat_cols].isna().to_numpy().sum())
    logger.info(f"[data] 描述符 NaN 单元 {n_nan_cells} 个,交给 standard_scale 内部插补(不预处理)")

    # parquet 读回来这几列可能是 pyarrow-backed;强制转成 numpy object 字符串,
    # 否则 pd.unique(...) 给出 Arrow 数组,sklearn train_test_split 无法整数索引。
    for _c in ("solute_smiles", "solvent_smiles", "source"):
        df[_c] = np.asarray(df[_c], dtype=object)

    metadata_df_og = df[["solute_smiles", "solvent_smiles", "source"]]
    solubilities_og = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_og = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_og = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_og = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)
    logger.info(f"[data] {n0} -> {len(df)} 行,{metadata_df_og['solute_smiles'].nunique()} 溶质,"
                f"split={SPLIT_TYPE},target={TARGET_COL}")

    logger.info(f"Run 'tensorboard --logdir {_output_dir}/tensorboard_logs' to track training.")
    all_validation_results = []
    random_seed = RANDOM_SEED

    # ---- 内层:4 个 replicate,各自独立划分+初始化,训完各存一个 checkpoint ----
    for replicate_number in range(NUM_REPLICATES):
        logger.info(f"Training model {replicate_number+1} of {NUM_REPLICATES} ({random_seed=})")
        # 每个 replicate 从 og 克隆,避免就地缩放污染其它 replicate
        metadata_df = metadata_df_og.copy()
        solubilities = solubilities_og.detach().clone()
        temperatures = temperatures_og.detach().clone()
        solute_features = solute_features_og.detach().clone()
        solvent_features = solvent_features_og.detach().clone()

        # ---- [MOD-5] 90/10 划分:默认按溶质,同一溶质所有行整体进一边(无泄漏)----
        # 关键:np.asarray(..., dtype=object) 把 pd.unique 的结果强制成 numpy object,
        # 否则 parquet 的 pyarrow 后端会让 sklearn 无法整数索引而报错。
        if SPLIT_TYPE in ("solute", "source"):
            key = "solute_smiles" if SPLIT_TYPE == "solute" else "source"
            groups = np.asarray(pd.unique(metadata_df[key]), dtype=object)
            g_train, g_val = train_test_split(
                groups, random_state=random_seed, train_size=1 - VAL_FRACTION, test_size=VAL_FRACTION,
            )
            g_train, g_val = set(g_train.tolist()), set(g_val.tolist())
            key_vals = metadata_df[key].astype(object)
            train_indexes = metadata_df.index[key_vals.isin(g_train)].tolist()
            val_indexes = metadata_df.index[key_vals.isin(g_val)].tolist()
        else:  # random
            train_indexes, val_indexes = train_test_split(
                np.arange(len(metadata_df)),
                random_state=random_seed, train_size=1 - VAL_FRACTION, test_size=VAL_FRACTION,
            )
        _total = len(metadata_df)
        logger.info(f"train: {len(train_indexes)} ({len(train_indexes)/_total:.0%}) "
                    f"validation: {len(val_indexes)} ({len(val_indexes)/_total:.0%})")

        # [MOD-6] 存这个 replicate 的划分
        save_split_json(_output_dir, replicate_number, random_seed, df, train_indexes, val_indexes)

        # ---- 标准化:fit 在 train,apply 到 val(NaN/零方差由 standard_scale 内部处理)----
        solute_features[train_indexes], solute_feature_means, solute_feature_vars = standard_scale(solute_features[train_indexes])
        solute_scaler = partial(standard_scale, means=solute_feature_means, variances=solute_feature_vars)
        solute_features[val_indexes] = solute_scaler(solute_features[val_indexes])

        solvent_features[train_indexes], solvent_feature_means, solvent_feature_vars = standard_scale(solvent_features[train_indexes])
        # [MOD-4] 修 bug:用 solvent_feature_vars(原码误写成 solute_feature_vars)
        solvent_scaler = partial(standard_scale, means=solvent_feature_means, variances=solvent_feature_vars)
        solvent_features[val_indexes] = solvent_scaler(solvent_features[val_indexes])

        temperatures[train_indexes], temperature_means, temperature_vars = standard_scale(temperatures[train_indexes])
        temperature_scaler = partial(standard_scale, means=temperature_means, variances=temperature_vars)
        temperatures[val_indexes] = temperature_scaler(temperatures[val_indexes])

        solubilities[train_indexes], solubility_means, solubility_vars = standard_scale(solubilities[train_indexes])
        target_scaler = partial(standard_scale, means=solubility_means, variances=solubility_vars)
        solubilities[val_indexes] = target_scaler(solubilities[val_indexes])

        # ---- 梯度标签:标准化空间、按 (source,solvent,solute) 分组算有限差分 ----
        tgrads = pd.concat(
            (
                metadata_df,
                pd.DataFrame({
                    "logS": np.ravel(solubilities.numpy()),
                    "temperature": np.ravel(temperatures.numpy()),
                    "source_index": np.arange(len(temperatures)),
                }),
            ),
            axis=1,
        )
        tgrads = tgrads.groupby(["source", "solvent_smiles", "solute_smiles"])[["logS", "temperature", "source_index"]].aggregate(list)
        tgrads["logSgradT"] = tgrads.apply(_f, axis=1)
        tgrads = tgrads.explode(["logSgradT", "source_index"]).sort_values(by="source_index")
        tgrads = tgrads["logSgradT"].to_numpy(dtype=np.float32)
        _mask = np.isnan(tgrads)
        logger.warning(f"Masking {np.count_nonzero(_mask)} of {len(_mask)} gradients!")
        logger.info(f"{np.count_nonzero(tgrads > 0)} of {len(tgrads)} were positive!")
        tgrads = torch.tensor(tgrads, dtype=torch.float32).unsqueeze(-1)

        # ---- dataloader(test 为空:全量 train+val,内部不测)----
        train_dataloader = fastpropDataLoader(
            SolubilityDataset(
                solute_features[train_indexes], solvent_features[train_indexes],
                temperatures[train_indexes], solubilities[train_indexes], tgrads[train_indexes],
            ),
            batch_size=256, shuffle=True,
        )
        val_dataloader = fastpropDataLoader(
            SolubilityDataset(
                solute_features[val_indexes], solvent_features[val_indexes],
                temperatures[val_indexes], solubilities[val_indexes], tgrads[val_indexes],
            ),
            batch_size=4096,
        )
        test_dataloader = fastpropDataLoader(SolubilityDataset([], [], [], [], []))

        # ---- 模型:作者最优 fastprop-sobolev 那套超参 ----
        model = fastpropSolubility(
            num_features=1613,
            learning_rate=0.0001,
            input_activation="clamp3",
            activation_fxn="leakyrelu",
            hidden_size=3000,
            num_layers=2,
            target_means=solubility_means, target_vars=solubility_vars,
            solute_means=solute_feature_means, solute_vars=solute_feature_vars,
            solvent_means=solvent_feature_means, solvent_vars=solvent_feature_vars,
            temperature_means=temperature_means, temperature_vars=temperature_vars,
        )

        test_results, validation_results = train_and_test(
            _output_dir, model,
            train_dataloader, val_dataloader, test_dataloader,
            MAX_EPOCHS, PATIENCE,
            quiet=False, inference_mode=False,   # inference_mode=False:让 val 也能跑 Sobolev
        )
        all_validation_results.append(validation_results[0])

        random_seed += 1
        del model

    # ---- 汇总 4 个 replicate 的 validation 指标 ----
    validation_results_df = pd.DataFrame.from_records(all_validation_results)
    logger.info("Validation results (4 replicates):\n%s",
                validation_results_df.describe().transpose().to_string())
    logger.info(f"[done] 4 个 checkpoint + 4 个 split JSON 在 {_output_dir} —— 把该目录指给 test.py")
    return validation_results_df


if __name__ == "__main__":
    # 想把 target 换成 ln(mole fraction)(你自己的实验支,不是作者口径):
    #   读完 df 后把 [MOD-3] 那段换成:
    #       df["logS"] = np.log(df["Solubility(mole_fraction)"])
    #       df = df[df["logS"].notna() & np.isfinite(df["logS"])].reset_index(drop=True)
    #   地板/汇报也要一并换到 ln 单位。
    train_ensemble()

"""
[08/14/2026 10:46:55 PM __main__] INFO: Validation results (4 replicates):
                                                          count      mean       std       min       25%       50%       75%       max
validation_mse_scaled_loss                                  4.0  0.701790  0.021686  0.677915  0.687502  0.701339  0.715627  0.726567
validation_logS_scaled_loss                                 4.0  0.593732  0.030300  0.555930  0.576120  0.598810  0.616422  0.621379
validation_dlogSdT_scaled_loss                              4.0  0.108058  0.010326  0.097211  0.103194  0.106518  0.111382  0.121985
validation_logS_within_0_7_percentage                       4.0  0.644778  0.030625  0.608090  0.625596  0.648445  0.667627  0.674134
validation_logS_within_1_0_percentage                       4.0  0.797058  0.033191  0.754304  0.779123  0.804215  0.822151  0.825497
validation_root_mean_squared_error_loss                     4.0  0.860587  0.022738  0.835614  0.844218  0.862666  0.879036  0.881402
validation_mean_absolute_error_score                        4.0  0.646090  0.020932  0.621812  0.632693  0.647219  0.660616  0.668111
validation_weighted_mean_absolute_percentage_error_score    4.0  0.375518  0.039674  0.323661  0.354905  0.385277  0.405889  0.407857
validation_r2_score                                         4.0  0.450529  0.050810  0.401848  0.415819  0.442088  0.476798  0.516093
[08/14/2026 10:46:55 PM __main__] INFO: [done] 4 个 checkpoint + 4 个 split JSON 在 output/fastprop_1786714874 —— 把该目录指给 test.py
"""