"""
train_lnx.py - ln(mole fraction) 训练支,结构照搬 train_mine.py:4 模型 ensemble,
BigSolDB 全量当 train+val,内部不测(外部集 test 单独跑 test_lnx.py)。

相对 train_mine.py 的差异(每处标 [LNX-n]),其余逐行一致:
  [LNX-1] target 从 LogS(mol/L) 换成 ln(mole fraction):
            df["logS"] = np.log(df["Solubility(mole_fraction)"])
          mole_fraction 全正无 NaN,理论上 0 丢弃(Option B,尽量保留数据);
          忽略 mol/L / LogS 的缺失(它们那 ~1796 个 NaN 与本支无关)。
  [LNX-2] split JSON 里的 target_col 记为 ln(mole fraction),供 finetune / test 对齐口径。

  划分仍按 solute 90/10、4 个 replicate 各自独立划分+初始化、各存一个 checkpoint + 一个 split JSON。
  超参、scaler 逻辑(含 [MOD-4] solvent 修正)、梯度标签 _f、分组口径全部与 train_mine 相同。
  scale_factor=10 写死在 classes.py 的 _custom_loss,不动。

跑法:
    DISABLE_CUSTOM_LOSS=0 python train_lnx.py      # Sobolev 开(默认)
    DISABLE_CUSTOM_LOSS=1 python train_lnx.py      # 纯 MSE
训完 4 个 checkpoint + 4 个 split JSON 落在 output/lnx_<时间戳>/,把该目录指给 test_lnx.py。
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
from sklearn.model_selection import train_test_split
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
NUM_REPLICATES = 4
SPLIT_TYPE = "solute"             # 按溶质切;可选 source / random
VAL_FRACTION = 0.10
RANDOM_SEED = 3511

TRAINING_FPATH = Path("../../data/bigsoldb_dedup.parquet")   # TODO: 改成你的路径
TARGET_DESC = "ln(Solubility(mole_fraction))"          # [LNX-2] 仅作记录

MAX_EPOCHS = 200
PATIENCE = 30

SOLUTE_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS: list[str] = ["solvent_" + d for d in ALL_2D]


# =====================================================================
# 梯度标签(原样搬 _f):标准化空间,只留 0 < grad < 1.0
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


# 自定义指标(阈值 0.7/1.0 现在是 ln 单位,按约定保留不改)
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
# 保存单个 replicate 的划分到 JSON(与 train_mine 一致,target_col 记 ln 口径)
# =====================================================================
def save_split_json(out_dir, replicate, seed, df, train_indexes, val_indexes):
    train_solutes = sorted(df.loc[train_indexes, "solute_smiles"].unique().tolist())
    val_solutes = sorted(df.loc[val_indexes, "solute_smiles"].unique().tolist())
    payload = {
        "replicate": int(replicate),
        "random_seed": int(seed),
        "split_type": SPLIT_TYPE,
        "val_fraction": float(VAL_FRACTION),
        "target_col": TARGET_DESC,          # [LNX-2]
        "index_basis": "row index into parquet (ln x branch drops no rows)",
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
    logger.info(f"[LNX-2] 划分已存: {fpath.name}  "
                f"(train {payload['n_train_solutes']} 溶质/{payload['n_train_rows']} 行, "
                f"val {payload['n_val_solutes']} 溶质/{payload['n_val_rows']} 行)")
    return fpath


def train_ensemble():
    _output_dir = Path(f"../output/lnx_{int(datetime.datetime.now(datetime.UTC).timestamp())}")
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    # ---- 读数据 ----
    df = pd.read_parquet(TRAINING_FPATH)
    n0 = len(df)

    # [LNX-1] target = ln(mole fraction),保留全部行
    if "Solubility(mole_fraction)" not in df.columns:
        raise KeyError("parquet 里没有 Solubility(mole_fraction) 列")
    df["logS"] = np.log(df["Solubility(mole_fraction)"])
    n_bad = int((~np.isfinite(df["logS"])).sum())
    if n_bad:
        df = df[np.isfinite(df["logS"])].reset_index(drop=True)
        logger.warning(f"[LNX-1] 丢掉 {n_bad} 行非有限 ln(x)(理论上应为 0),剩 {len(df)}")
    else:
        df = df.reset_index(drop=True)
    logger.info(f"[LNX-1] target=ln(mole_fraction), rows {n0} -> {len(df)}, "
                f"ln x range [{df['logS'].min():.2f}, {df['logS'].max():.2f}]")

    feat_cols = SOLUTE_COLUMNS + SOLVENT_COLUMNS
    n_nan_cells = int(df[feat_cols].isna().to_numpy().sum())
    logger.info(f"[data] 描述符 NaN 单元 {n_nan_cells} 个,交给 standard_scale 内部插补(不预处理)")

    # pyarrow-backed 字符串列转 object,否则 sklearn 无法整数索引
    for _c in ("solute_smiles", "solvent_smiles", "source"):
        df[_c] = np.asarray(df[_c], dtype=object)

    metadata_df_og = df[["solute_smiles", "solvent_smiles", "source"]]
    solubilities_og = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_og = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_og = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_og = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)
    logger.info(f"[data] {n0} -> {len(df)} 行,{metadata_df_og['solute_smiles'].nunique()} 溶质,"
                f"split={SPLIT_TYPE},target={TARGET_DESC}")

    logger.info(f"Run 'tensorboard --logdir {_output_dir}/tensorboard_logs' to track training.")
    all_validation_results = []
    random_seed = RANDOM_SEED

    # ---- 内层:4 个 replicate,各自独立划分+初始化,训完各存一个 checkpoint ----
    for replicate_number in range(NUM_REPLICATES):
        logger.info(f"Training model {replicate_number+1} of {NUM_REPLICATES} ({random_seed=})")
        metadata_df = metadata_df_og.copy()
        solubilities = solubilities_og.detach().clone()
        temperatures = temperatures_og.detach().clone()
        solute_features = solute_features_og.detach().clone()
        solvent_features = solvent_features_og.detach().clone()

        # ---- 90/10 划分:默认按溶质,同一溶质整体进一边(无泄漏)----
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

        save_split_json(_output_dir, replicate_number, random_seed, df, train_indexes, val_indexes)

        # ---- 标准化:fit 在 train,apply 到 val ----
        solute_features[train_indexes], solute_feature_means, solute_feature_vars = standard_scale(solute_features[train_indexes])
        solute_scaler = partial(standard_scale, means=solute_feature_means, variances=solute_feature_vars)
        solute_features[val_indexes] = solute_scaler(solute_features[val_indexes])

        solvent_features[train_indexes], solvent_feature_means, solvent_feature_vars = standard_scale(solvent_features[train_indexes])
        # [MOD-4] 用 solvent_feature_vars(原码误写成 solute_feature_vars)
        solvent_scaler = partial(standard_scale, means=solvent_feature_means, variances=solvent_feature_vars)
        solvent_features[val_indexes] = solvent_scaler(solvent_features[val_indexes])

        temperatures[train_indexes], temperature_means, temperature_vars = standard_scale(temperatures[train_indexes])
        temperature_scaler = partial(standard_scale, means=temperature_means, variances=temperature_vars)
        temperatures[val_indexes] = temperature_scaler(temperatures[val_indexes])

        solubilities[train_indexes], solubility_means, solubility_vars = standard_scale(solubilities[train_indexes])
        target_scaler = partial(standard_scale, means=solubility_means, variances=solubility_vars)
        solubilities[val_indexes] = target_scaler(solubilities[val_indexes])

        # ---- 梯度标签:标准化空间,按 (source,solvent,solute) 分组有限差分 ----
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

        # ---- 模型:作者最优 fastprop-sobolev 超参 ----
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

    # ---- 汇总 4 个 replicate 的 validation 指标(ln 单位)----
    validation_results_df = pd.DataFrame.from_records(all_validation_results)
    logger.info("Validation results (4 replicates, ln units):\n%s",
                validation_results_df.describe().transpose().to_string())
    logger.info(f"[done] 4 个 checkpoint + 4 个 split JSON 在 {_output_dir} —— 把该目录指给 test_lnx.py")
    return validation_results_df


if __name__ == "__main__":
    train_ensemble()