"""
finetune.py - 加载 pretrain 权重，在真实 BigSolDB 上按【已记录的 5 折划分】做 CV，评估微调效果

与 train.py（baseline CV）的关系
--------------------------------------------------------------------
  完全沿用 baseline 的 CV 评估逻辑（逐折 scaler、梯度标签、train_and_test、mean±std 汇总），
  只有两处不同：
    [FT-1] 划分不再自己算：直接读 cv_splits_*.json，按里面记录的 train/val/test 行号切分。
           -> 保证与 baseline 用的是【完全相同】的折，微调 vs 不微调可逐折对比。
    [FT-2] 每折建好模型后，先从 ../pretrain.ckpt 加载【网络权重】，再开始 fit。
           -> scaler buffer 不从 ckpt 拿：用【当折真实 train】重算（和 baseline 一样），
              加载时按名过滤掉 pretrain 里的虚拟数据 scaler，只灌 fnn.* 权重。

行号对齐（重要）
--------------------------------------------------------------------
  JSON 里的 train/val/test_rows 是相对【parquet 加载顺序】的整数行号。
  所以这里必须加载【同一个】parquet、且不排序/不过滤，行序才能对上。
  脚本会校验 len(df)==json.n_rows，并逐折核对 test 溶质与 JSON 记录一致，行序不符会直接报错。
"""

import os
import json
import datetime
import glob
import logging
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
from pytorch_lightning import seed_everything

from classes_clean import SolubilityDataset, fastpropSolubility

logger = init_logger(__name__)


def safe_standard_scale(x, means=None, variances=None):
    """[CLEAN] standard_scale 的除零保护版：variance≈0 的常数列把方差设为 1，防 NaN。"""
    if means is None:
        scaled, m, v = standard_scale(x)
        v = v.clone()
        v[v < 1e-12] = 1.0
        scaled = standard_scale(x, means=m, variances=v)
        return scaled, m, v
    else:
        return standard_scale(x, means=means, variances=variances)

# =====================================================================
# 配置区
# =====================================================================
N_FOLDS = 5
RANDOM_SEED = 3511                # 与 baseline / JSON 记录一致

# 真实数据（与 baseline 同一个 parquet；行序必须和生成 JSON 时相同）
TRAINING_FPATH = Path("../../data/bigsoldb_traintest_clean.parquet")  # [CLEAN] 与 baseline 同一 clean 文件

# [FT-1] 已记录的折划分（baseline 跑 CV 时落盘的那份）；按你实际存放位置改
SPLITS_FPATH = Path("../cv_splits_cleaned_solute_5fold_seed3511.json")  # [CLEAN] 复用 baseline clean 版划分

# [FT-2] 要加载的预训练权重
PRETRAIN_CKPT = Path("../output/pretrain_clean_30_1786516968/pretrain.ckpt")

MAX_EPOCHS = 200
PATIENCE = 30

OUTPUT_ROOT = Path("..")

# ---------------------------------------------------------------------
# Sobolev / 梯度 loss 开关（与 baseline 保持一致，才能公平对比）
# ---------------------------------------------------------------------
USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"

GRAD_MASK_QUANTILE = 0.999        # 每折在【当折 train】上算 |grad| 分位阈值

# [CLEAN] 从 clean 文件实际列名读；与 pretrain 的 virtual_clean 列集必须一致
def _read_desc_columns(parquet_path):
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(parquet_path).schema_arrow.names
    sol = [c for c in cols if c.startswith("solute_") and c != "solute_smiles"]
    slv = [c for c in cols if c.startswith("solvent_") and c != "solvent_smiles"]
    return sol, slv

SOLUTE_COLUMNS, SOLVENT_COLUMNS = _read_desc_columns(TRAINING_FPATH)
N_SOLUTE = len(SOLUTE_COLUMNS)    # 清洗后 = 1361
N_SOLVENT = len(SOLVENT_COLUMNS)  # 清洗后 = 1189

# =====================================================================
# [PRED] 收集每折 test 预测(真实 logS 单位),供下游 EMD 等分析
#   predict_step 接收【原始未标准化】特征,内部用模型 buffer 标准化,并 inverse_standard_scale
#   -> 输出真实 logS。因此无需在外部手动对齐标准化。
# =====================================================================
def _reload_best_ckpt_into(model, fold_dir):
    """把本折 best checkpoint 权重灌回 model(train_and_test 内部虽会重载 best 用于 test,
    这里显式再灌一次,确保预测用的就是 best-epoch 权重)。"""
    cks = [c for c in Path(fold_dir).glob("checkpoints/*.ckpt") if "last" not in c.name.lower()]
    if not cks:
        logger.warning(f"[pred] {fold_dir} 下未找到 best ckpt,用当前 model 权重预测")
        return
    best = max(cks, key=lambda c: c.stat().st_mtime)
    sd = torch.load(best, map_location="cpu")
    model.load_state_dict(sd.get("state_dict", sd))
    logger.info(f"[pred] 载入 best ckpt 用于预测: {best.name}")


def _collect_test_predictions(model, df, test_idx, fold_idx, batch=4096):
    model.eval()
    su = torch.tensor(df[SOLUTE_COLUMNS].to_numpy()[test_idx], dtype=torch.float32)
    sv = torch.tensor(df[SOLVENT_COLUMNS].to_numpy()[test_idx], dtype=torch.float32)
    Tp = torch.tensor(df["temperature"].to_numpy()[test_idx], dtype=torch.float32).unsqueeze(-1)
    preds = []
    for i in range(0, len(test_idx), batch):
        sl = slice(i, i + batch)
        dummy = torch.zeros((Tp[sl].shape[0], 1))
        p = model.predict_step(((su[sl], sv[sl], Tp[sl]), dummy, dummy))   # -> 真实 logS
        preds.append(np.asarray(p.squeeze(-1).detach().cpu()))
    preds = np.concatenate(preds)
    out = df.iloc[test_idx][["solute_smiles", "solvent_smiles", "source", "temperature"]].copy()
    out["logS_true"] = df["logS"].to_numpy()[test_idx]
    out["logS_pred"] = preds
    out["fold"] = fold_idx
    return out


# pretrain ckpt 里属于“标准化统计量”的 buffer 键：加载权重时按名【剔除】，
# 保留当折真实数据重算的 scaler。feature_means/vars 本模型用不到（为 None），一并列入无害。
SCALER_BUFFER_KEYS = {
    "solute_means", "solute_vars",
    "solvent_means", "solvent_vars",
    "temperature_means", "temperature_vars",
    "target_means", "target_vars",
    "feature_means", "feature_vars",
}

# =====================================================================
# 自定义指标（从 baseline 原样搬来；train_and_test 会在 val/test 时调用）
# =====================================================================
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
# [GRAD] Sobolev 温度梯度标签构造（与 baseline 逐字一致）
# =====================================================================
def compute_gradient_labels(metadata_df, scaled_logS, scaled_temp, train_idx):
    n = len(metadata_df)
    tgrads = metadata_df.copy()
    tgrads["logS"] = np.ravel(scaled_logS)
    tgrads["temperature"] = np.ravel(scaled_temp)
    tgrads["source_index"] = np.arange(n)

    def _grad_of_group(r):
        if len(r["logS"]) == 1:
            return [np.nan]
        order = np.argsort(r["temperature"])
        unorder = np.argsort(order)
        y = np.asarray(r["logS"])[order]
        T = np.asarray(r["temperature"])[order]
        g = np.gradient(y, T)
        return [g[i] for i in unorder]

    grouped = tgrads.groupby(["source", "solvent_smiles", "solute_smiles"])[
        ["logS", "temperature", "source_index"]
    ].aggregate(list)
    grouped["grad"] = grouped.apply(_grad_of_group, axis=1)
    exploded = grouped.explode(["grad", "source_index"]).sort_values("source_index")
    grads = exploded["grad"].to_numpy(dtype=np.float32)

    train_grads = grads[train_idx]
    finite_train = train_grads[np.isfinite(train_grads)]
    thr = np.quantile(np.abs(finite_train), GRAD_MASK_QUANTILE)

    mask = ~np.isfinite(grads) | (np.abs(grads) >= thr)
    grads[mask] = np.nan

    n_masked = int(np.isnan(grads).sum())
    n_neg = int(np.nansum(grads < 0))
    logger.info(f"[grad] mask阈值(|grad|<{thr:.3f}, train {GRAD_MASK_QUANTILE:.1%}分位) | "
                f"置NaN {n_masked}/{n} ({n_masked/n:.1%}) | 保留的负梯度 {n_neg}")

    return grads.reshape(-1, 1)

# =====================================================================
# [FT-1] 读取已记录的折划分
# =====================================================================
def load_recorded_folds(df: pd.DataFrame, metadata_df: pd.DataFrame):
    """
    从 SPLITS_FPATH 读回 5 折的 train/val/test 行号，并做行序对齐校验。
    返回 fold_indexes: list[(train_idx, val_idx, test_idx)]，均为 int numpy 数组。
    """
    with open(SPLITS_FPATH) as fh:
        rec = json.load(fh)

    # ---- 一致性校验：行数、折数、种子、划分类型 ----
    assert rec["n_rows"] == len(df), (
        f"行数不匹配：JSON n_rows={rec['n_rows']} 但 parquet={len(df)}。"
        f"多半是 parquet 版本/行序不一致，行号无法对齐。"
    )
    if rec.get("n_folds") != N_FOLDS:
        logger.warning(f"JSON n_folds={rec.get('n_folds')} 与本脚本 N_FOLDS={N_FOLDS} 不同，以 JSON 为准。")
    logger.info(f"[splits] 读入 {SPLITS_FPATH} | split_type={rec.get('split_type')} "
                f"seed={rec.get('random_seed')} n_rows={rec['n_rows']}")

    fold_indexes = []
    for f in rec["folds"]:
        train_idx = np.asarray(f["train_rows"], dtype=int)
        val_idx = np.asarray(f["val_rows"], dtype=int)
        test_idx = np.asarray(f["test_rows"], dtype=int)

        # ---- 行序对齐校验：按行号取出的 test 溶质应与 JSON 记录的 test_solutes 完全一致 ----
        actual_test_solutes = set(metadata_df.iloc[test_idx]["solute_smiles"].unique())
        recorded_test_solutes = set(f["test_solutes"])
        assert actual_test_solutes == recorded_test_solutes, (
            f"Fold {f['fold']} 行序对齐失败：按 test_rows 取出的溶质集合与 JSON 记录不符。"
            f"请确认加载的是生成该 JSON 时的同一个 parquet，且未排序/未过滤。"
        )
        # ---- 冒烟：solute 划分下 test 溶质不该出现在 train/val ----
        train_solutes = set(metadata_df.iloc[train_idx]["solute_smiles"].unique())
        val_solutes = set(metadata_df.iloc[val_idx]["solute_smiles"].unique())
        leak = actual_test_solutes & (train_solutes | val_solutes)
        assert not leak, f"Fold {f['fold']} solute leakage: {list(leak)[:5]}..."

        fold_indexes.append((train_idx, val_idx, test_idx))

    return fold_indexes


# =====================================================================
# [FT-2] 加载预训练网络权重（过滤掉虚拟数据 scaler buffer）
# =====================================================================
def load_pretrained_weights(model: fastpropSolubility, ckpt_path: Path):
    """
    只把 pretrain 的网络权重（fnn.*）灌进【已用真实数据 scaler 构造好的】model。
    scaler buffer 按名剔除 -> 保留 model 构造时写入的真实数据统计量。
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)   # Lightning ckpt 权重在 "state_dict" 下

    # 可选：核对预训练时的网络结构超参与当前一致，防止 fnn 权重形状对不上
    hp = ckpt.get("hyper_parameters", {}) or {}
    # [CLEAN] 清洗后结构超参换成非对称维度；只校验 pretrain ckpt 里存在的键
    for key, expect in (("num_features_solute", N_SOLUTE), ("num_features_solvent", N_SOLVENT),
                        ("hidden_size", 3000), ("num_layers", 2),
                        ("input_activation", "clamp3"), ("activation_fxn", "leakyrelu")):
        if key in hp and hp[key] != expect:
            raise ValueError(f"pretrain 结构超参不一致：{key}={hp[key]} != 期望 {expect}；"
                             f"finetune 模型结构必须与 pretrain 相同。")

    weights = {k: v for k, v in sd.items() if k not in SCALER_BUFFER_KEYS}
    missing, unexpected = model.load_state_dict(weights, strict=False)

    # unexpected：ckpt 里有、模型里没有的键 -> 结构不符，必须为空
    if unexpected:
        raise RuntimeError(f"加载 pretrain 出现 unexpected keys（结构不符）：{list(unexpected)[:8]}")
    # missing：应当【恰好】是被我们剔除的 scaler buffer（它们保留真实数据值），不应包含任何 fnn.* 权重
    missing_nonscaler = [k for k in missing if k not in SCALER_BUFFER_KEYS]
    if missing_nonscaler:
        raise RuntimeError(f"加载 pretrain 后仍有未赋值的网络权重（未从 ckpt 灌入）：{missing_nonscaler[:8]}")

    n_transferred = len(weights)
    logger.info(f"[FT-2] 从 {ckpt_path} 迁移 {n_transferred} 个权重张量；"
                f"保留真实数据 scaler（跳过 {len(missing) - len(missing_nonscaler)} 个 scaler buffer）。")


# =====================================================================
# 主流程：加载 pretrain -> 按记录折做 5 折 CV
# =====================================================================
def run_finetune_cv():
    _output_dir = OUTPUT_ROOT / "output" / f"finetune_cv_{int(datetime.datetime.now(datetime.UTC).timestamp())}"
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    if not PRETRAIN_CKPT.exists():
        raise FileNotFoundError(f"找不到预训练权重 {PRETRAIN_CKPT}；请先跑 pretrain.py。")

    # ---- 加载真实数据（与 baseline 同）----
    df = pd.read_parquet(TRAINING_FPATH)
    logger.info(f"Loaded {len(df)} rows, {df['solute_smiles'].nunique()} solutes, "
                f"{df['solvent_smiles'].nunique()} solvents.")
    for _col in ("solute_smiles", "solvent_smiles", "source"):
        df[_col] = df[_col].astype("object")

    metadata_df = df[["solute_smiles", "solvent_smiles", "source"]].reset_index(drop=True)
    solubilities_all = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_all = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_all = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_all = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)

    # ---- [FT-1] 读记录折（含行序对齐校验）----
    fold_indexes = load_recorded_folds(df, metadata_df)

    # ---- 逐折：真实数据 scaler -> 加载 pretrain 权重 -> 训练 + test 评估 ----
    all_test_results = []
    all_pred_dfs = []
    baseline_rmses = []

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(fold_indexes):
        logger.info(f"===== [FT] Fold {fold_idx+1}/{len(fold_indexes)} | "
                    f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} =====")

        _fold_dir = _output_dir / f"fold_{fold_idx}"
        os.makedirs(_fold_dir, exist_ok=True)

        # 每折从全量克隆，避免就地缩放污染其它折
        solubilities = solubilities_all.detach().clone()
        temperatures = temperatures_all.detach().clone()
        solute_features = solute_features_all.detach().clone()
        solvent_features = solvent_features_all.detach().clone()

        # ---- 标准化：用【当折真实 train】算统计量，套到 val/test（与 baseline 完全一致）----
        solute_features[train_idx], solute_means, solute_vars = safe_standard_scale(solute_features[train_idx])
        solute_scaler = partial(safe_standard_scale, means=solute_means, variances=solute_vars)
        solute_features[val_idx] = solute_scaler(solute_features[val_idx])
        solute_features[test_idx] = solute_scaler(solute_features[test_idx])

        solvent_features[train_idx], solvent_means, solvent_vars = safe_standard_scale(solvent_features[train_idx])
        solvent_scaler = partial(safe_standard_scale, means=solvent_means, variances=solvent_vars)
        solvent_features[val_idx] = solvent_scaler(solvent_features[val_idx])
        solvent_features[test_idx] = solvent_scaler(solvent_features[test_idx])

        temperatures[train_idx], temp_means, temp_vars = safe_standard_scale(temperatures[train_idx])
        temp_scaler = partial(safe_standard_scale, means=temp_means, variances=temp_vars)
        temperatures[val_idx] = temp_scaler(temperatures[val_idx])
        temperatures[test_idx] = temp_scaler(temperatures[test_idx])

        solubilities[train_idx], sol_means, sol_vars = safe_standard_scale(solubilities[train_idx])
        target_scaler = partial(safe_standard_scale, means=sol_means, variances=sol_vars)
        solubilities[val_idx] = target_scaler(solubilities[val_idx])
        solubilities[test_idx] = target_scaler(solubilities[test_idx])

        # ---- 梯度标签（标准化空间；mask 阈值仅用当折 train）----
        if USE_GRADIENT_LOSS:
            grad_np = compute_gradient_labels(
                metadata_df, solubilities.numpy(), temperatures.numpy(), train_idx,
            )
            grad_labels = torch.tensor(grad_np, dtype=torch.float32)
        else:
            grad_labels = torch.zeros_like(solubilities)

        # ---- dataloader ----
        train_dataloader = fastpropDataLoader(
            SolubilityDataset(
                solute_features[train_idx], solvent_features[train_idx],
                temperatures[train_idx], solubilities[train_idx], grad_labels[train_idx],
            ),
            batch_size=256, shuffle=True,
        )
        val_dataloader = fastpropDataLoader(
            SolubilityDataset(
                solute_features[val_idx], solvent_features[val_idx],
                temperatures[val_idx], solubilities[val_idx], grad_labels[val_idx],
            ),
            batch_size=4096,
        )
        test_dataloader = fastpropDataLoader(
            SolubilityDataset(
                solute_features[test_idx], solvent_features[test_idx],
                temperatures[test_idx], solubilities[test_idx], grad_labels[test_idx],
            ),
            batch_size=4096,
        )

        # ---- 实例化模型（结构/超参与 baseline、pretrain 逐项一致；scaler 用当折真实统计量）----
        model = fastpropSolubility(
            num_features_solute=N_SOLUTE, num_features_solvent=N_SOLVENT,  # [CLEAN] 非对称维度
            learning_rate=0.0001,
            input_activation="clamp3",
            activation_fxn="leakyrelu",
            hidden_size=3000,
            num_layers=2,
            target_means=sol_means, target_vars=sol_vars,
            solute_means=solute_means, solute_vars=solute_vars,
            solvent_means=solvent_means, solvent_vars=solvent_vars,
            temperature_means=temp_means, temperature_vars=temp_vars,
        )

        # ---- [FT-2] 加载 pretrain 网络权重（保留真实 scaler）----
        load_pretrained_weights(model, PRETRAIN_CKPT)

        # ---- 训练并在 test 折评估（train_and_test 与 baseline 相同）----
        test_results, validation_results = train_and_test(
            _fold_dir, model,
            train_dataloader, val_dataloader, test_dataloader,
            MAX_EPOCHS, PATIENCE,
            quiet=False, inference_mode=False,
        )
        fold_metrics = test_results[0]
        fold_metrics["fold"] = fold_idx
        all_test_results.append(fold_metrics)
        logger.info(f"[FT fold {fold_idx}] test metrics: {fold_metrics}")

        # ---- mean-guessing 地板线（原始未缩放空间）----
        train_mean_logS = df["logS"].iloc[train_idx].mean()
        test_true_logS = df["logS"].iloc[test_idx].to_numpy()
        baseline_rmse = float(np.sqrt(np.mean((test_true_logS - train_mean_logS) ** 2)))
        baseline_rmses.append(baseline_rmse)
        logger.info(f"[FT fold {fold_idx}] mean-guessing baseline RMSE = {baseline_rmse:.4f}")

        # ---- [PRED] 存本折 test 预测(真实 logS 单位),供下游 EMD 分析 ----
        _reload_best_ckpt_into(model, _fold_dir)
        _fold_pred = _collect_test_predictions(model, df, test_idx, fold_idx)
        all_pred_dfs.append(_fold_pred)
        _rmse_dump = float(np.sqrt(np.mean((_fold_pred["logS_true"] - _fold_pred["logS_pred"]) ** 2)))
        _rmse_metric = float(fold_metrics["test_root_mean_squared_error_loss"])
        logger.info(f"[pred fold {fold_idx}] dumped-RMSE {_rmse_dump:.4f} vs metric {_rmse_metric:.4f}"
                    + ("" if abs(_rmse_dump - _rmse_metric) < 0.02 else "  <-- 不一致,检查预测口径!"))

        del model

    # ---- 汇总：5 折 mean ± std ----
    results_df = pd.DataFrame.from_records(all_test_results)
    summary = results_df.drop(columns=["fold"]).describe().transpose()[["mean", "std"]]
    logger.info("\n===== [FT] CV summary (test folds) =====\n%s", summary.to_string())
    logger.info(f"mean-guessing baseline RMSE: {np.mean(baseline_rmses):.4f} "
                f"± {np.std(baseline_rmses):.4f}")

    results_df.to_csv(_output_dir / "finetune_cv_fold_metrics.csv", index=False)
    pd.concat(all_pred_dfs, ignore_index=True).to_csv(_output_dir / "test_predictions.csv", index=False)
    logger.info(f"[pred] 已保存 test_predictions.csv (%d 行)" % sum(len(d) for d in all_pred_dfs))
    summary.to_csv(_output_dir / "finetune_cv_summary.csv")
    return results_df, summary


if __name__ == "__main__":
    run_finetune_cv()