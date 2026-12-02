"""
使用描述符清洗后的traintest parquet进行训练
max epoch上升到200
patience上升到30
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
from sklearn.model_selection import GroupKFold, train_test_split as sk_train_test_split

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

from classes_clean import SolubilityDataset, fastpropSolubility

logger = init_logger(__name__)

def safe_standard_scale(x, means=None, variances=None):
    """[CLEAN-4] standard_scale 的除零保护版：对 variance≈0 的常数列把方差设为 1，
    避免 (x-mean)/sqrt(0) 产生 NaN。清洗后某折 train 子集仍可能出现常数列。"""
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
N_FOLDS = 5                       # [CHANGE-3] K 折数
VAL_FRACTION = 0.10               # [CHANGE-4] 每折内部从训练折里切多少当 val
SPLIT_TYPE = "solute"             # solute（主实验） / random（冒烟测试） / source（对照）
RANDOM_SEED = 3511                # 固定随机性，保证可复现

# [CHANGE-1] 换成 parquet；路径按你本地实际位置改
TRAINING_FPATH = Path("../../data/bigsoldb_traintest_clean.parquet")  # [CLEAN-1]

MAX_EPOCHS = 200                  # 原脚本用 100
PATIENCE = 30                     # 早停 patience，原脚本用 20

# ---------------------------------------------------------------------
# [CHANGE-12] 所有产物的落点根目录
#
# 脚本在 fastsolv_model/ 里运行，但我们希望产物（output 目录 + 划分文件）
# 落到上一级 benchmark_fastsolv/ 底下，让代码目录保持干净。
# ".." 就是上一级；以后想改落点只改这一行即可。
OUTPUT_ROOT = Path("..")          # -> benchmark_fastsolv/
# 若想让产物就留在脚本旁边，把这行改成 Path(".") 即可。
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# [CHANGE-8] Sobolev / 梯度 loss 的显式开关
#
#   USE_GRADIENT_LOSS = False -> 纯 MSE（_plain_loss），第一版就用这个
#   USE_GRADIENT_LOSS = True  -> 启用 Sobolev 梯度 loss（_custom_loss）
#
# 说明：模型 classes.py 里 training/validation/test_step 都调 _loss，
# _loss 读环境变量 DISABLE_CUSTOM_LOSS 决定走纯 MSE 还是带梯度的版本。
# 这里把那个环境变量“显式写死”，避免依赖命令行、避免忘记设置。
#
# 将来加回梯度 loss 的完整步骤（现在不用做，留作路标）：
#   1) 先对虚拟/真实数据的 dlogS/dT 做 verification（分布、mask 阈值、ln 尺度）
#   2) 用 verify 过的梯度替换下面折循环里的 dummy_grad（那段有 [GRAD-HOOK] 标注）
#   3) 把这里改成 True
USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"

# [GRAD] Sobolev 梯度标签构造参数（来自 gradient_verification.ipynb 的结论）
#   - 梯度在【标准化空间】算，和模型 autograd 侧尺度一致
#   - mask 用 |grad| 的分位数阈值（不照搬原代码硬编码 1.0，那对 ln 尺度形同虚设）
#   - 不额外 mask 负值：极端负值会被绝对值分位阈值切掉，温和负值（可能真实）保留
GRAD_MASK_QUANTILE = 0.999        # 每折在【当折 train】上算此分位作为 |grad| 上界

# 划分文件的落盘位置 [CHANGE-9]（放到 OUTPUT_ROOT 下）
SPLITS_OUT_FPATH = OUTPUT_ROOT / f"cv_splits_cleaned_{SPLIT_TYPE}_{N_FOLDS}fold_seed{RANDOM_SEED}.json"  # [CLEAN-5]

# [CLEAN-2] 清洗后 solute/solvent 描述符列不再是全量 ALL_2D，从 clean 文件实际列名读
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



# =====================================================================
# 自定义指标（从原 train.py 原样搬来）
# =====================================================================
def logS_within_0_7_percentage(truth, prediction, ignored=None, multitask=False):
    """预测误差 <= 0.7 的样本占比"""
    return (truth - prediction).abs().less_equal(0.7).count_nonzero() / prediction.size(dim=0)


def logS_within_1_0_percentage(truth, prediction, ignored=None, multitask=False):
    """预测误差 <= 1.0 的样本占比"""
    return (truth - prediction).abs().less_equal(1.0).count_nonzero() / prediction.size(dim=0)


# 把自定义指标注册进 fastprop 的评分体系，训练/验证/测试时会自动计算
SCORE_LOOKUP["regression"] = (
    logS_within_0_7_percentage,
    logS_within_1_0_percentage,
    root_mean_squared_error_loss,
    mean_absolute_error_score,
    weighted_mean_absolute_percentage_error_score,
    r2_score,
)


# =====================================================================
# 划分逻辑
# =====================================================================
def make_cv_folds(metadata_df: pd.DataFrame):
    """
    生成 K 折划分（外层：test 折）。返回一个 list，每个元素是
    (trainval_row_indexes, test_row_indexes)，都是相对 df 的整数行号。

    [CHANGE-3] 按 SPLIT_TYPE 决定分组单位：
      - solute：GroupKFold，同一溶质整体进同一折 -> 测未见分子外推
      - source：GroupKFold，同一文献整体进同一折 -> 跨来源泛化（对照用）
      - random：普通 KFold（行级随机）-> 测插值，只建议做冒烟测试
    """
    n = len(metadata_df)
    all_rows = np.arange(n)

    if SPLIT_TYPE in ("solute", "source"):
        group_col = "solute_smiles" if SPLIT_TYPE == "solute" else "source"
        groups = metadata_df[group_col].to_numpy()
        # GroupKFold 保证同一 group 不会被拆到不同折；注意它本身不吃随机种子，
        # 折的分配是确定性的（由 group 出现顺序决定），这对可复现反而是好事。
        gkf = GroupKFold(n_splits=N_FOLDS)
        folds = [(train_idx, test_idx) for train_idx, test_idx in gkf.split(all_rows, groups=groups)]
    else:  # random
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        folds = [(train_idx, test_idx) for train_idx, test_idx in kf.split(all_rows)]

    return folds


def split_trainval(metadata_df: pd.DataFrame, trainval_idx: np.ndarray, seed: int):
    """
    [CHANGE-4] 在一折的 trainval（K-1 折）内部，再切出 val（早停用）和 train。
    val 的切分也按 solute 分组（和外层一致），避免同一溶质既在 train 又在 val。
    返回 (train_row_indexes, val_row_indexes)，仍是相对原 df 的整数行号。
    """
    sub = metadata_df.iloc[trainval_idx]

    if SPLIT_TYPE == "solute":
        # 在这一折出现过的溶质里，切一部分溶质专门当 val
        unique_solutes = pd.unique(sub["solute_smiles"])
        solutes_train, solutes_val = sk_train_test_split(
            unique_solutes, test_size=VAL_FRACTION, random_state=seed
        )
        train_mask = sub["solute_smiles"].isin(solutes_train).to_numpy()
    elif SPLIT_TYPE == "source":
        unique_src = pd.unique(sub["source"])
        src_train, src_val = sk_train_test_split(
            unique_src, test_size=VAL_FRACTION, random_state=seed
        )
        train_mask = sub["source"].isin(src_train).to_numpy()
    else:  # random
        train_mask = np.ones(len(sub), dtype=bool)
        _, val_local = sk_train_test_split(
            np.arange(len(sub)), test_size=VAL_FRACTION, random_state=seed
        )
        train_mask[val_local] = False

    train_idx = trainval_idx[train_mask]
    val_idx = trainval_idx[~train_mask]
    return train_idx, val_idx

# =====================================================================
# [GRAD] Sobolev 温度梯度标签构造
# =====================================================================
def compute_gradient_labels(metadata_df, scaled_logS, scaled_temp, train_idx):
    """
    在【标准化空间】构造 dlogS/dT 标签，逻辑与 gradient_verification.ipynb 确认的一致。

    参数
    ----
    metadata_df : 含 source / solvent_smiles / solute_smiles 三列，行序与全量 df 对齐
    scaled_logS : 已标准化的 logS，1D numpy（长度 = 全量行数）
    scaled_temp : 已标准化的温度，1D numpy（长度 = 全量行数）
    train_idx   : 当折 train 的行索引，用来【仅在 train 上】定 mask 阈值，避免用 val/test 信息

    返回
    ----
    grads : shape (N, 1) 的 float32 numpy，被 mask 或无法计算处为 NaN。
            训练时 _custom_loss 用 nanmean 自动忽略 NaN。

    要点
    ----
    - 按 (source, solvent, solute) 分组：保证一条曲线来自同一测量体系，避免跨实验室
      偏差污染斜率（详见分组讨论）。
    - 组内按温度排序做 np.gradient 有限差分，再排回原行序（用 source_index 对齐）。
    - mask：|grad| >= 【train 上算的 GRAD_MASK_QUANTILE 分位数】的点置 NaN。
      极端值（含极端负值，如噪声导致的 -4.5）被绝对值阈值切掉；温和负值保留。
    - 单点组返回 NaN（无法差分）。
    """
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
    # 排回原始行序
    exploded = grouped.explode(["grad", "source_index"]).sort_values("source_index")
    grads = exploded["grad"].to_numpy(dtype=np.float32)

    # mask 阈值只用【当折 train】的梯度算，避免泄漏 val/test 信息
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
# 主流程
# =====================================================================
def run_cv():
    _output_dir = OUTPUT_ROOT / "output" / f"cv_{SPLIT_TYPE}_{int(datetime.datetime.now(datetime.UTC).timestamp())}"
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    # ---- 加载数据 [CHANGE-1] ----
    df = pd.read_parquet(TRAINING_FPATH)
    logger.info(f"Loaded {len(df)} rows, {df['solute_smiles'].nunique()} solutes, "
                f"{df['solvent_smiles'].nunique()} solvents.")

    # [FIX] pandas 3.x + PyArrow 后端读 parquet 时，字符串列会是 string[pyarrow] 类型，
    # sklearn 的 train_test_split 用整数数组对它做花式索引时不兼容（TypeError）。
    # 把分组要用到的字符串列显式转成普通 numpy object 类型，一劳永逸。
    for _col in ("solute_smiles", "solvent_smiles", "source"):
        df[_col] = df[_col].astype("object")

    metadata_df = df[["solute_smiles", "solvent_smiles", "source"]].reset_index(drop=True)
    # 全量张量（后面每折从这里按索引取；缩放在折内做，不在这里做）
    solubilities_all = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures_all = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features_all = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features_all = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)

    # ---- 生成 K 折 ----
    folds = make_cv_folds(metadata_df)

    # ---- [CHANGE-9] 先把完整划分存下来（在训练之前就落盘，保证可复现/可审计）----
    splits_record = {
        "split_type": SPLIT_TYPE,
        "n_folds": N_FOLDS,
        "random_seed": RANDOM_SEED,
        "val_fraction": VAL_FRACTION,
        "n_rows": len(df),
        "folds": [],
    }
    # 同时按折收集 train/val/test 索引，供训练循环直接使用
    fold_indexes = []
    for fold_idx, (trainval_idx, test_idx) in enumerate(folds):
        train_idx, val_idx = split_trainval(metadata_df, trainval_idx, seed=RANDOM_SEED + fold_idx)
        fold_indexes.append((train_idx, val_idx, test_idx))

        # 记录：既存行索引（直接可用），也存 solute 列表（人类可读、换数据顺序也能复原）
        test_solutes = sorted(metadata_df.iloc[test_idx]["solute_smiles"].unique().tolist())
        train_solutes = sorted(metadata_df.iloc[train_idx]["solute_smiles"].unique().tolist())
        val_solutes = sorted(metadata_df.iloc[val_idx]["solute_smiles"].unique().tolist())
        splits_record["folds"].append({
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "train_rows": train_idx.astype(int).tolist(),
            "val_rows": val_idx.astype(int).tolist(),
            "test_rows": test_idx.astype(int).tolist(),
            "train_solutes": train_solutes,
            "val_solutes": val_solutes,
            "test_solutes": test_solutes,
        })
        # 冒烟检查：solute 划分下，test 溶质绝不该出现在 train/val 里
        if SPLIT_TYPE == "solute":
            leak = set(test_solutes) & (set(train_solutes) | set(val_solutes))
            assert not leak, f"Fold {fold_idx} solute leakage: {list(leak)[:5]}..."

    with open(SPLITS_OUT_FPATH, "w") as fh:
        json.dump(splits_record, fh)
    logger.info(f"[splits] wrote fold definitions to {SPLITS_OUT_FPATH}")

    # ---- 逐折训练 + 评估 ----
    all_test_results = []
    all_pred_dfs = []
    baseline_rmses = []  # [CHANGE-10] mean-guessing 地板线

    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(fold_indexes):
        logger.info(f"===== Fold {fold_idx+1}/{N_FOLDS} | "
                    f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} =====")

        # [CHANGE-11] 每折独立输出目录：checkpoint 物理隔离，杜绝跨折加载到错误权重
        _fold_dir = _output_dir / f"fold_{fold_idx}"
        os.makedirs(_fold_dir, exist_ok=True)

        # 每折都从全量克隆一份，避免就地缩放污染其它折 [CHANGE-7]
        solubilities = solubilities_all.detach().clone()
        temperatures = temperatures_all.detach().clone()
        solute_features = solute_features_all.detach().clone()
        solvent_features = solvent_features_all.detach().clone()

        # ---- 标准化：用【当折 train】算统计量，套到 val 和 test [CHANGE-7] ----
        # [CLEAN-4] 全部换成 safe_standard_scale（除零保护，防子集常数列再生 NaN）
        solute_features[train_idx], solute_means, solute_vars = safe_standard_scale(solute_features[train_idx])
        solute_scaler = partial(safe_standard_scale, means=solute_means, variances=solute_vars)
        solute_features[val_idx] = solute_scaler(solute_features[val_idx])
        solute_features[test_idx] = solute_scaler(solute_features[test_idx])

        # [CHANGE-6] 修 bug：这里用 solvent_vars（原代码误写成 solute 的方差）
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

        # [GRAD-HOOK] 梯度标签的接入点
        # 梯度在【标准化空间】算（logS 和温度都已 z-score），与模型 autograd 侧尺度一致。
        # mask 阈值仅用【当折 train】的梯度定（当折 train 每折不同 -> 每折重算），防泄漏。
        if USE_GRADIENT_LOSS:
            grad_np = compute_gradient_labels(
                metadata_df,
                solubilities.numpy(),      # 已标准化的 logS（全量，train/val/test 行都缩放过了）
                temperatures.numpy(),      # 已标准化的温度
                train_idx,
            )
            grad_labels = torch.tensor(grad_np, dtype=torch.float32)
        else:
            # 纯 MSE：_plain_loss 不看梯度标签，传 zeros 占位
            grad_labels = torch.zeros_like(solubilities)

        # ---- 建 dataloader（train/val/test 都有了）[CHANGE-5] ----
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

        # ---- 实例化模型（超参用论文给的最优 fastprop-sobolev 那套；第一版 loss 走纯 MSE）----
        model = fastpropSolubility(
            num_features_solute=N_SOLUTE, num_features_solvent=N_SOLVENT,  # [CLEAN-3] 非对称维度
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

        # ---- 训练并在 test 折上评估 [CHANGE-5] ----
        # train_and_test 返回 (test_results, validation_results)，都是 list[dict]
        test_results, validation_results = train_and_test(
            _fold_dir, model,   # [CHANGE-11] 每折独立目录
            train_dataloader, val_dataloader, test_dataloader,
            MAX_EPOCHS, PATIENCE,
            quiet=False, inference_mode=False,
        )
        fold_metrics = test_results[0]
        fold_metrics["fold"] = fold_idx
        all_test_results.append(fold_metrics)
        logger.info(f"[fold {fold_idx}] test metrics: {fold_metrics}")

        # ---- [CHANGE-10] mean-guessing 地板线：用本折 train 的 logS 均值猜整个 test 折 ----
        # 注意在【原始未缩放】空间算，才能和真实 logS 对齐
        train_mean_logS = df["logS"].iloc[train_idx].mean()
        test_true_logS = df["logS"].iloc[test_idx].to_numpy()
        baseline_rmse = float(np.sqrt(np.mean((test_true_logS - train_mean_logS) ** 2)))
        baseline_rmses.append(baseline_rmse)
        logger.info(f"[fold {fold_idx}] mean-guessing baseline RMSE = {baseline_rmse:.4f}")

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
    logger.info("\n===== CV summary (test folds) =====\n%s", summary.to_string())
    logger.info(f"mean-guessing baseline RMSE: {np.mean(baseline_rmses):.4f} "
                f"± {np.std(baseline_rmses):.4f}")

    results_df.to_csv(_output_dir / "cv_fold_metrics.csv", index=False)
    pd.concat(all_pred_dfs, ignore_index=True).to_csv(_output_dir / "test_predictions.csv", index=False)
    logger.info(f"[pred] 已保存 test_predictions.csv (%d 行)" % sum(len(d) for d in all_pred_dfs))
    summary.to_csv(_output_dir / "cv_summary.csv")
    return results_df, summary


if __name__ == "__main__":
    # 冒烟测试建议：把 SPLIT_TYPE 改成 "random"，N_FOLDS 临时设 2、MAX_EPOCHS 设 5，
    # 先确认 pipeline 跑通、RMSE 合理、能打赢地板线；通过后再改回 solute 跑正式 5 折。
    run_cv()

    """
    注意: run_cv保留的checkpoints是每个fold的checkpoint, 不是最终的, 能够用来预测新的
    溶质溶剂SMILES溶解度的模型; 对于我们去对比no-pretrain vs. pretrain那个更好的任务来讲这一步是不想要的
    如果后续需要这样一个最终模型, 那么就只需要：用全部数据（不再留 test 折）跑一次训练 (因为评估已经做完，不再需要留数据做评估，把 100% 数据都喂进去能得到最强的模型)
    然后保存这个模型的checkpoint 为 final_model
    """