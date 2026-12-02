"""
train_lnx.py - ln(mole fraction) baseline,基于 train_mine.py 的逻辑和结构改写。

与 train_mine.py 的差异(每处标 [LNX-n] / [EVAL-n]):
  [LNX-1] target 改成 ln(mole fraction):df["logS"] = np.log(df["Solubility(mole_fraction)"]).
          mole_fraction 全正无 NaN,保留全部 74,595 行(Option B);忽略 mol/L / LogS 的缺失。
  [LNX-2] 划分仍按 solute 切(无泄漏)。

  [EVAL-1] 评估结构变了:train/val/test 全在 BigSolDB 内部完成。
           每个 replicate 用自己的 seed(=RANDOM_SEED+i):
             · solute 级 80/20 切 train_pool / test
             · 在 train_pool 里 solute 级 90/10 切 train / val
           三个集合按溶质完全不相交(无泄漏)。train+val 训练+早停,test 直接测。
  [EVAL-2] 每个 replicate 存:
             · predictions_replicate{i}.csv  (逐样本 y_true / y_pred,真单位 ln x)
             · metrics_replicate{i}.csv       (test 集各项 metric,来自 train_and_test 的 test_step)
             · split_replicate{i}.json        (train/val/test 三套 solute 列表 + 行号,供 finetune 复用)
             · checkpoint_replicate{i}.ckpt   (best,复制成清晰命名)
           最后存 summary_metrics.csv(4 个 replicate 的 mean/std)。

  其余(架构、超参、scaler 逻辑含 [MOD-4] solvent 修正、梯度标签 _f、按 (source,solvent,solute) 分组)
  与 train_mine.py 保持一致。scale_factor=10 写死在 classes.py 的 _custom_loss,不动。

跑法:
    DISABLE_CUSTOM_LOSS=0 python train_lnx.py      # Sobolev 开(默认)
    DISABLE_CUSTOM_LOSS=1 python train_lnx.py      # 纯 MSE
"""

import datetime
import json
import logging
import os
import shutil
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from fastprop.data import fastpropDataLoader, standard_scale, inverse_standard_scale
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
RANDOM_SEED = 3511                # replicate i 用 seed = RANDOM_SEED + i

TEST_FRACTION = 0.20              # [EVAL-1] solute 级 train_pool/test = 80/20
VAL_FRACTION_IN_POOL = 0.10       # [EVAL-1] train_pool 内 train/val = 90/10
# → 溶质占比:train 72% / val 8% / test 20%

TRAINING_FPATH = Path("../../data/bigsoldb_dedup.parquet")  
TARGET_COL = "ln(Solubility(mole_fraction))"           # 仅作记录用;实际 target 见 [LNX-1]

MAX_EPOCHS = 200
PATIENCE = 30

SOLUTE_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS: list[str] = ["solvent_" + d for d in ALL_2D]


# =====================================================================
# 梯度标签(原样搬 train_mine 的 _f):标准化空间,只留 0 < grad < 1.0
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


# 自定义指标(原样搬 train_mine 的;阈值 0.7/1.0 现在是 ln 单位,按约定保留不改)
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
# [EVAL-1] 三路溶质划分:80/20 train_pool/test,pool 内 90/10 train/val
# =====================================================================
def three_way_solute_split(metadata_df, seed):
    solutes = np.asarray(pd.unique(metadata_df["solute_smiles"]), dtype=object)
    pool, test = train_test_split(
        solutes, train_size=1 - TEST_FRACTION, test_size=TEST_FRACTION, random_state=seed,
    )
    train, val = train_test_split(
        pool, train_size=1 - VAL_FRACTION_IN_POOL, test_size=VAL_FRACTION_IN_POOL, random_state=seed,
    )
    train, val, test = set(train.tolist()), set(val.tolist()), set(test.tolist())
    key = metadata_df["solute_smiles"].astype(object)
    train_idx = metadata_df.index[key.isin(train)].tolist()
    val_idx = metadata_df.index[key.isin(val)].tolist()
    test_idx = metadata_df.index[key.isin(test)].tolist()
    # 无泄漏自检:三套溶质互斥
    assert not (train & val) and not (train & test) and not (val & test), "solute leakage across splits!"
    return train_idx, val_idx, test_idx


# =====================================================================
# [EVAL-2] 存 split JSON(记录 train/val/test 三套溶质 + 行号)
#   索引口径:去掉 target 缺失行并 reset_index 之后那个 df 的行号。
#   ln(x) branch 不丢行,所以这里就是 parquet 原始行号。
# =====================================================================
def save_split_json(out_dir, replicate, seed, df, train_idx, val_idx, test_idx):
    def solutes_of(idx):
        return sorted(df.loc[idx, "solute_smiles"].unique().tolist())
    payload = {
        "replicate": int(replicate),
        "random_seed": int(seed),
        "split_type": "solute",
        "test_fraction": float(TEST_FRACTION),
        "val_fraction_in_pool": float(VAL_FRACTION_IN_POOL),
        "target_col": TARGET_COL,
        "index_basis": "row index into parquet (ln x branch drops no rows)",
        "n_total_rows": int(len(df)),
        "n_train_rows": len(train_idx), "n_val_rows": len(val_idx), "n_test_rows": len(test_idx),
        "train_solutes": solutes_of(train_idx),
        "val_solutes": solutes_of(val_idx),
        "test_solutes": solutes_of(test_idx),
        "train_indexes": [int(i) for i in train_idx],
        "val_indexes": [int(i) for i in val_idx],
        "test_indexes": [int(i) for i in test_idx],
    }
    fpath = out_dir / f"split_replicate{replicate}_seed{seed}.json"
    with open(fpath, "w") as fh:
        json.dump(payload, fh, indent=2)
    logger.info(f"[EVAL-2] split 已存: {fpath.name}  "
                f"(train {len(payload['train_solutes'])}溶质/{len(train_idx)}行, "
                f"val {len(payload['val_solutes'])}溶质/{len(val_idx)}行, "
                f"test {len(payload['test_solutes'])}溶质/{len(test_idx)}行)")


# =====================================================================
# 逐样本预测(真单位 ln x):用 predict_step,喂【原始未缩放】特征
# =====================================================================
def predict_real_units(model, solute_raw, solvent_raw, temp_raw, batch_size=4096):
    """手动复刻 classes.py 的 predict_step:用 model 的 buffer 缩放【原始】输入 → forward
    → inverse_standard_scale 回真单位。不走 lightning.Trainer,避免 pytorch_lightning /
    lightning.pytorch 两套 LightningModule 命名空间冲突。"""
    model.eval()
    device = next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for i in range(0, len(solute_raw), batch_size):
            sol = standard_scale(solute_raw[i:i+batch_size].to(device), model.solute_means, model.solute_vars)
            slv = standard_scale(solvent_raw[i:i+batch_size].to(device), model.solvent_means, model.solvent_vars)
            tmp = standard_scale(temp_raw[i:i+batch_size].to(device), model.temperature_means, model.temperature_vars)
            logits = model.forward((sol, slv, tmp))
            out = inverse_standard_scale(logits, model.target_means, model.target_vars)
            preds.append(out.detach().float().cpu().reshape(-1))
    return torch.cat(preds).numpy()


def train_ensemble():
    _output_dir = Path(f"../output/lnx_{int(datetime.datetime.now(datetime.UTC).timestamp())}")
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)

    # ---- 读数据 ----  
    df = pd.read_parquet(TRAINING_FPATH)
    n0 = len(df)

    # [LNX-1] target = ln(mole fraction),保留全部行
    df["logS"] = np.log(df["Solubility(mole_fraction)"])
    n_bad = int((~np.isfinite(df["logS"])).sum())
    if n_bad:
        df = df[np.isfinite(df["logS"])].reset_index(drop=True)
        logger.warning(f"[LNX-1] 丢掉 {n_bad} 行非有限 ln(x)(理论上应为 0),剩 {len(df)}")
    else:
        df = df.reset_index(drop=True)
    logger.info(f"[LNX-1] target=ln(mole_fraction), rows {n0} -> {len(df)}, "
                f"ln x range [{df['logS'].min():.2f}, {df['logS'].max():.2f}]")

    # pyarrow-backed 字符串列转 object,否则 sklearn 无法整数索引
    for _c in ("solute_smiles", "solvent_smiles", "source"):
        df[_c] = np.asarray(df[_c], dtype=object)

    metadata_df_og = df[["solute_smiles", "solvent_smiles", "source"]]
    solubilities_og = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_og = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_og = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_og = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)
    logger.info(f"[data] {len(df)} 行, {metadata_df_og['solute_smiles'].nunique()} 溶质")

    all_test_metrics = []

    for replicate_number in range(NUM_REPLICATES):
        seed = RANDOM_SEED + replicate_number
        seed_everything(seed)   # 每个 replicate 独立可复现(划分 + 权重初始化)
        logger.info(f"===== Replicate {replicate_number+1}/{NUM_REPLICATES} (seed={seed}) =====")

        # 从 og 克隆,避免就地缩放污染
        metadata_df = metadata_df_og.copy()
        solubilities = solubilities_og.detach().clone()
        temperatures = temperatures_og.detach().clone()
        solute_features = solute_features_og.detach().clone()
        solvent_features = solvent_features_og.detach().clone()

        # ---- [EVAL-1] 三路溶质划分 ----
        train_idx, val_idx, test_idx = three_way_solute_split(metadata_df, seed)
        _tot = len(metadata_df)
        logger.info(f"train {len(train_idx)}({len(train_idx)/_tot:.0%}) "
                    f"val {len(val_idx)}({len(val_idx)/_tot:.0%}) "
                    f"test {len(test_idx)}({len(test_idx)/_tot:.0%})")
        save_split_json(_output_dir, replicate_number, seed, df, train_idx, val_idx, test_idx)

        # ---- 标准化:fit 在 train,apply 到 val 和 test ----
        solute_features[train_idx], solute_means, solute_vars = standard_scale(solute_features[train_idx])
        solute_scaler = partial(standard_scale, means=solute_means, variances=solute_vars)
        solute_features[val_idx] = solute_scaler(solute_features[val_idx])
        solute_features[test_idx] = solute_scaler(solute_features[test_idx])

        solvent_features[train_idx], solvent_means, solvent_vars = standard_scale(solvent_features[train_idx])
        # [MOD-4] 用 solvent_vars(train_mine 已修的 bug,原码误用 solute_vars)
        solvent_scaler = partial(standard_scale, means=solvent_means, variances=solvent_vars)
        solvent_features[val_idx] = solvent_scaler(solvent_features[val_idx])
        solvent_features[test_idx] = solvent_scaler(solvent_features[test_idx])

        temperatures[train_idx], temperature_means, temperature_vars = standard_scale(temperatures[train_idx])
        temperature_scaler = partial(standard_scale, means=temperature_means, variances=temperature_vars)
        temperatures[val_idx] = temperature_scaler(temperatures[val_idx])
        temperatures[test_idx] = temperature_scaler(temperatures[test_idx])

        solubilities[train_idx], solubility_means, solubility_vars = standard_scale(solubilities[train_idx])
        target_scaler = partial(standard_scale, means=solubility_means, variances=solubility_vars)
        solubilities[val_idx] = target_scaler(solubilities[val_idx])
        solubilities[test_idx] = target_scaler(solubilities[test_idx])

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
        tgrads = torch.tensor(tgrads, dtype=torch.float32).unsqueeze(-1)

        # ---- dataloaders(test 传【已缩放】特征,走 test_step 出真单位 metric)----
        train_dl = fastpropDataLoader(
            SolubilityDataset(solute_features[train_idx], solvent_features[train_idx],
                              temperatures[train_idx], solubilities[train_idx], tgrads[train_idx]),
            batch_size=256, shuffle=True,
        )
        val_dl = fastpropDataLoader(
            SolubilityDataset(solute_features[val_idx], solvent_features[val_idx],
                              temperatures[val_idx], solubilities[val_idx], tgrads[val_idx]),
            batch_size=4096,
        )
        test_dl = fastpropDataLoader(
            SolubilityDataset(solute_features[test_idx], solvent_features[test_idx],
                              temperatures[test_idx], solubilities[test_idx], tgrads[test_idx]),
            batch_size=4096,
        )

        # ---- 模型:作者最优 fastprop-sobolev 超参 ----
        model = fastpropSolubility(
            num_features=1613,
            learning_rate=0.0001,
            input_activation="clamp3",
            activation_fxn="leakyrelu",
            hidden_size=3000,
            num_layers=2,
            target_means=solubility_means, target_vars=solubility_vars,
            solute_means=solute_means, solute_vars=solute_vars,
            solvent_means=solvent_means, solvent_vars=solvent_vars,
            temperature_means=temperature_means, temperature_vars=temperature_vars,
        )

        # ---- 训练 + 内部 test(inference_mode=False:Sobolev 需要 autograd)----
        ckpts_before = set(Path(_output_dir).rglob("*.ckpt"))
        test_results, validation_results = train_and_test(
            _output_dir, model, train_dl, val_dl, test_dl,
            MAX_EPOCHS, PATIENCE, quiet=False, inference_mode=False,
        )
        test_metric = dict(test_results[0])
        logger.info(f"[EVAL] replicate {replicate_number} test metrics: {test_metric}")

        # ---- 复制本 replicate 的 best checkpoint 成清晰命名(供 finetune 复用)----
        ckpts_new = sorted(set(Path(_output_dir).rglob("*.ckpt")) - ckpts_before,
                           key=lambda p: p.stat().st_mtime)
        best_ckpt = ckpts_new[-1] if ckpts_new else None
        if best_ckpt is not None:
            dst = _output_dir / f"checkpoint_replicate{replicate_number}_seed{seed}.ckpt"
            shutil.copy(best_ckpt, dst)
            logger.info(f"[EVAL-2] checkpoint 已复制: {dst.name}  (源 {best_ckpt.name})")

        # ---- 逐样本预测(真单位 ln x):predict_step 用【原始未缩放】特征 ----
        #   train_and_test 内部 trainer.test(ckpt_path='best') 会把 best 权重载回 model,
        #   故直接用 model 预测即可;下面用 test RMSE 交叉校验,若不符会告警。
        y_pred = predict_real_units(
            model,
            solute_features_og[test_idx], solvent_features_og[test_idx],
            temperatures_og[test_idx],
        )
        y_true = solubilities_og[test_idx].reshape(-1).numpy()

        pred_df = df.loc[test_idx, ["solute_smiles", "solvent_smiles", "source", "temperature"]].copy()
        pred_df["y_true_lnx"] = y_true
        pred_df["y_pred_lnx"] = y_pred
        pred_df["abs_err"] = np.abs(y_true - y_pred)
        pred_path = _output_dir / f"predictions_replicate{replicate_number}_seed{seed}.csv"
        pred_df.to_csv(pred_path, index=False)

        # 交叉校验:自算 RMSE 应与 train_and_test 的 test RMSE 吻合
        my_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        tt_rmse = next((v for k, v in test_metric.items() if "root_mean_squared" in k), None)
        if tt_rmse is not None and abs(my_rmse - float(tt_rmse)) > 1e-2:
            logger.warning(f"[CHECK] 预测 RMSE {my_rmse:.4f} 与 train_and_test test RMSE {float(tt_rmse):.4f} "
                           f"不符(>0.01)!可能 in-memory 权重不是 best;考虑改用 load_from_checkpoint(best_ckpt) 再预测。")
        else:
            logger.info(f"[CHECK] 预测 RMSE {my_rmse:.4f} 与 test RMSE 吻合 ✓")

        # ---- 存本 replicate 的 metrics CSV ----
        metric_row = {"replicate": replicate_number, "seed": seed,
                      "n_test_rows": len(test_idx),
                      "n_test_solutes": int(df.loc[test_idx, "solute_smiles"].nunique()),
                      **test_metric}
        pd.DataFrame([metric_row]).to_csv(
            _output_dir / f"metrics_replicate{replicate_number}_seed{seed}.csv", index=False)
        all_test_metrics.append(metric_row)

        del model

    # ---- summary:4 个 replicate 的 mean/std ----
    summary_df = pd.DataFrame(all_test_metrics)
    num_cols = summary_df.select_dtypes(include=[np.number]).columns.drop(["replicate", "seed"], errors="ignore")
    stats = summary_df[num_cols].agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    stats.to_csv(_output_dir / "summary_metrics.csv", index=False)
    logger.info("Test metrics summary (4 replicates):\n%s", stats.to_string(index=False))
    logger.info(f"[done] 全部产物在 {_output_dir}")
    return summary_df


if __name__ == "__main__":
    train_ensemble()