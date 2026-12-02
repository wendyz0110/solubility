"""
finetune.py — 分支一微调：以 pretrain 权重为起点，在真实 BigSolDB(dedup) 上训练 4-replicate ensemble

与 train_mine.py 的关系
--------------------------------------------------------------------
  逻辑/结构与 train_mine.py【逐字一致】（4 replicate、按溶质 90/10、Sobolev loss、
  standard_scale、log10(mol/L) target、空 test、train_and_test 存 ckpt），只有三处不同：

  [FT-1] 划分不自己算：从 train_mine 那次跑存下的 split JSON 缓存读回 train/val 行号，
         保证 baseline 与 finetune 用【完全相同的折】，apples-to-apples。
  [FT-2] 初始权重不是随机：每个 replicate 建好模型（用【真实数据】重算的 scaler 构造）后，
         从 PRETRAIN_CKPT 灌入网络权重 fnn.*；scaler buffer 按名剔除，保留真实数据统计量。
  [FT-3] 不做任何 test：test_dataloader 为空（train_mine 本来就是空 test）。只训练 + 存 4 个
         checkpoint，SolProp/Leeds 评估回头用 test.py 单独对这 4 个 ckpt 做。

产物：output/finetune_<ts>/ 下 4 个 checkpoint（train_and_test 存）+ 4 个 split JSON（自带存档）。
      把该目录指给 test.py 即可。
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
# 配置（与 train_mine.py 对齐；新增 SPLITS_DIR / PRETRAIN_CKPT）
# =====================================================================
NUM_REPLICATES = 4
SPLIT_TYPE = "solute"
VAL_FRACTION = 0.10
RANDOM_SEED = 3511                 # 必须与 train_mine 那次一致：决定加载哪几个 split JSON

TRAINING_FPATH = Path("../../data/bigsoldb_dedup.parquet")   # 和 train_mine 同一份 parquet
TARGET_COL = "LogS(mol/L)"                              # 分支一：log10(mol/L)

# [FT-1] 存有 4 个 split JSON 的目录（train_mine 那次的 output 目录）
SPLITS_DIR = Path("../output/fastprop_1786714874")
# [FT-2] 预训练权重（pretrain 存的 total-loss 最低 ckpt）
PRETRAIN_CKPT = Path("../output/pretrain_1786802488/pretrain_best.ckpt")

MAX_EPOCHS = 200
PATIENCE = 30

SOLUTE_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS: list[str] = ["solvent_" + d for d in ALL_2D]


# =====================================================================
# 梯度标签（原样搬 train_mine 的 _f：真实数据，标准化空间，只留 0 < grad < 1.0）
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


# 自定义指标（原样搬）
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


# pretrain ckpt 里属于“标准化统计量”的 buffer 键：加载权重时按名剔除，保留真实数据 scaler。
SCALER_BUFFER_KEYS = {
    "solute_means", "solute_vars",
    "solvent_means", "solvent_vars",
    "temperature_means", "temperature_vars",
    "target_means", "target_vars",
    "feature_means", "feature_vars",
}


# =====================================================================
# [FT-1] 从 JSON 缓存读回某个 replicate 的划分
# =====================================================================
def load_split_json(splits_dir, replicate, seed, df):
    fpath = Path(splits_dir) / f"split_replicate{replicate}_seed{seed}.json"
    with open(fpath) as fh:
        rec = json.load(fh)
    # 一致性校验：行数 / target / 划分类型
    assert rec["n_total_rows"] == len(df), (
        f"行数不匹配：JSON n_total_rows={rec['n_total_rows']} 但 parquet={len(df)}；"
        f"多半 parquet 版本或行序变了，行号无法对齐。"
    )
    assert rec["target_col"] == TARGET_COL, (
        f"target_col 不一致：JSON={rec['target_col']} 本脚本={TARGET_COL}"
    )
    train_indexes = [int(i) for i in rec["train_indexes"]]
    val_indexes = [int(i) for i in rec["val_indexes"]]
    # 行序对齐校验：按行号取出的溶质集合应与 JSON 记录完全一致
    assert set(df.loc[train_indexes, "solute_smiles"].unique()) == set(rec["train_solutes"]), (
        f"replicate {replicate}: 按 train_indexes 取出的溶质与 JSON 记录不符（parquet 行序变了？）"
    )
    assert set(df.loc[val_indexes, "solute_smiles"].unique()) == set(rec["val_solutes"]), (
        f"replicate {replicate}: 按 val_indexes 取出的溶质与 JSON 记录不符"
    )
    # 冒烟：solute 划分下 train/val 无溶质泄漏
    leak = set(df.loc[train_indexes, "solute_smiles"].unique()) & set(df.loc[val_indexes, "solute_smiles"].unique())
    assert not leak, f"replicate {replicate}: train/val 溶质泄漏 {list(leak)[:5]}"
    logger.info(f"[FT-1] replicate {replicate} 划分自 {fpath.name} 载入："
                f"train {len(train_indexes)} 行 / val {len(val_indexes)} 行")
    return train_indexes, val_indexes


# 为让 finetune 输出目录自成一体（test.py 可直接指过来），把加载到的划分再存一份
def save_split_json(out_dir, replicate, seed, df, train_indexes, val_indexes):
    payload = {
        "replicate": int(replicate), "random_seed": int(seed),
        "split_type": SPLIT_TYPE, "val_fraction": float(VAL_FRACTION), "target_col": TARGET_COL,
        "loaded_from": str(SPLITS_DIR / f"split_replicate{replicate}_seed{seed}.json"),
        "n_total_rows": int(len(df)),
        "n_train_rows": int(len(train_indexes)), "n_val_rows": int(len(val_indexes)),
        "train_solutes": sorted(df.loc[train_indexes, "solute_smiles"].unique().tolist()),
        "val_solutes": sorted(df.loc[val_indexes, "solute_smiles"].unique().tolist()),
        "train_indexes": [int(i) for i in train_indexes],
        "val_indexes": [int(i) for i in val_indexes],
    }
    fpath = out_dir / f"split_replicate{replicate}_seed{seed}.json"
    with open(fpath, "w") as fh:
        json.dump(payload, fh, indent=2)
    return fpath


# =====================================================================
# [FT-2] 加载预训练网络权重（过滤掉虚拟数据 scaler buffer）
# =====================================================================
def load_pretrained_weights(model: fastpropSolubility, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    # 结构超参必须与 pretrain 一致，否则 fnn 权重形状对不上
    hp = ckpt.get("hyper_parameters", {}) or {}
    for key, expect in (("num_features", 1613), ("hidden_size", 3000), ("num_layers", 2),
                        ("input_activation", "clamp3"), ("activation_fxn", "leakyrelu")):
        if key in hp and hp[key] != expect:
            raise ValueError(f"pretrain 结构超参不一致：{key}={hp[key]} != 期望 {expect}")
    weights = {k: v for k, v in sd.items() if k not in SCALER_BUFFER_KEYS}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected:
        raise RuntimeError(f"加载 pretrain 出现 unexpected keys（结构不符）：{list(unexpected)[:8]}")
    missing_nonscaler = [k for k in missing if k not in SCALER_BUFFER_KEYS]
    if missing_nonscaler:
        raise RuntimeError(f"加载 pretrain 后仍有未赋值的网络权重：{missing_nonscaler[:8]}")
    logger.info(f"[FT-2] 从 {ckpt_path.name} 迁移 {len(weights)} 个权重张量；"
                f"保留真实数据 scaler（跳过 {len(missing) - len(missing_nonscaler)} 个 buffer）。")


# =====================================================================
# 主流程：加载 pretrain 权重 -> 按记录折在真实数据上微调 4 个 replicate
# =====================================================================
def finetune_ensemble():
    if not PRETRAIN_CKPT.exists():
        raise FileNotFoundError(f"找不到预训练权重 {PRETRAIN_CKPT}；先跑 pretrain.py。")

    _output_dir = Path(f"output/finetune_{int(datetime.datetime.now(datetime.UTC).timestamp())}")
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    # ---- 读数据（与 train_mine 逐字一致）----
    df = pd.read_parquet(TRAINING_FPATH)
    n0 = len(df)
    if TARGET_COL not in df.columns:
        raise KeyError(f"parquet 里没有 {TARGET_COL}")
    df["logS"] = df[TARGET_COL]
    n_na = int(df["logS"].isna().sum())
    if n_na:
        df = df[df["logS"].notna()].reset_index(drop=True)
        logger.warning(f"丢掉 target({TARGET_COL})缺失的 {n_na} 行,剩 {len(df)}")
    else:
        df = df.reset_index(drop=True)

    feat_cols = SOLUTE_COLUMNS + SOLVENT_COLUMNS
    n_nan_cells = int(df[feat_cols].isna().to_numpy().sum())
    logger.info(f"[data] 描述符 NaN 单元 {n_nan_cells} 个,交给 standard_scale 内部插补")

    for _c in ("solute_smiles", "solvent_smiles", "source"):
        df[_c] = np.asarray(df[_c], dtype=object)

    metadata_df_og = df[["solute_smiles", "solvent_smiles", "source"]]
    solubilities_og = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_og = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_og = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_og = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)
    logger.info(f"[data] {n0} -> {len(df)} 行,{metadata_df_og['solute_smiles'].nunique()} 溶质,"
                f"split={SPLIT_TYPE},target={TARGET_COL}")

    all_validation_results = []
    random_seed = RANDOM_SEED

    for replicate_number in range(NUM_REPLICATES):
        logger.info(f"Finetuning model {replicate_number+1} of {NUM_REPLICATES} ({random_seed=})")
        metadata_df = metadata_df_og.copy()
        solubilities = solubilities_og.detach().clone()
        temperatures = temperatures_og.detach().clone()
        solute_features = solute_features_og.detach().clone()
        solvent_features = solvent_features_og.detach().clone()

        # ---- [FT-1] 划分从 JSON 缓存读，不自己算 ----
        train_indexes, val_indexes = load_split_json(SPLITS_DIR, replicate_number, random_seed, df)
        save_split_json(_output_dir, replicate_number, random_seed, df, train_indexes, val_indexes)

        # ---- 标准化：fit 在 train,apply 到 val（与 train_mine 逐字一致）----
        solute_features[train_indexes], solute_feature_means, solute_feature_vars = standard_scale(solute_features[train_indexes])
        solute_scaler = partial(standard_scale, means=solute_feature_means, variances=solute_feature_vars)
        solute_features[val_indexes] = solute_scaler(solute_features[val_indexes])

        solvent_features[train_indexes], solvent_feature_means, solvent_feature_vars = standard_scale(solvent_features[train_indexes])
        solvent_scaler = partial(standard_scale, means=solvent_feature_means, variances=solvent_feature_vars)
        solvent_features[val_indexes] = solvent_scaler(solvent_features[val_indexes])

        temperatures[train_indexes], temperature_means, temperature_vars = standard_scale(temperatures[train_indexes])
        temperature_scaler = partial(standard_scale, means=temperature_means, variances=temperature_vars)
        temperatures[val_indexes] = temperature_scaler(temperatures[val_indexes])

        solubilities[train_indexes], solubility_means, solubility_vars = standard_scale(solubilities[train_indexes])
        target_scaler = partial(standard_scale, means=solubility_means, variances=solubility_vars)
        solubilities[val_indexes] = target_scaler(solubilities[val_indexes])

        # ---- 梯度标签：标准化空间,按 (source,solvent,solute) 分组（真实数据 -> 保留 source）----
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

        # ---- dataloader（test 为空 -> 不做 test）----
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

        # ---- 模型：与 train_mine 逐字一致，scaler 用【真实数据】统计量 ----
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

        # ---- [FT-2] 起点权重来自 pretrain（scaler buffer 保留真实数据统计量）----
        load_pretrained_weights(model, PRETRAIN_CKPT)

        # ---- 训练 + 存 ckpt（test 为空 -> 无 test）----
        test_results, validation_results = train_and_test(
            _output_dir, model,
            train_dataloader, val_dataloader, test_dataloader,
            MAX_EPOCHS, PATIENCE,
            quiet=False, inference_mode=False,
        )
        all_validation_results.append(validation_results[0])

        random_seed += 1
        del model

    validation_results_df = pd.DataFrame.from_records(all_validation_results)
    logger.info("Validation results (4 replicates):\n%s",
                validation_results_df.describe().transpose().to_string())
    logger.info(f"[done] 4 个 finetune checkpoint + 4 个 split JSON 在 {_output_dir} —— 把该目录指给 test.py")
    return validation_results_df


if __name__ == "__main__":
    finetune_ensemble()