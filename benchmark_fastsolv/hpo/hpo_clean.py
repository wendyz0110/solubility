"""
hpo.py - 简单 HPO：在 bigsoldb_hpo.parquet 上做 grouped-3-fold(by solute) 网格搜索

设计（和自检阶段讨论一致）：
  - 输入直接就是 split 脚本产出的 bigsoldb_hpo.parquet（120 溶质、9636 行，
    已从下游 5 折 traintest 里隔离，且这批溶质也已从 HPO 阶段虚拟数据里排除）。
  - 模型结构与原文 fastprop-sobolev 完全一致：单塔 fastpropSolubility，
    固定 clamp3 + leakyrelu + 1613 特征。本轮只在这个结构上“下放几个数字”，
    网格化 learning_rate × hidden_size × num_layers 这几个标准 DL 超参。
  - Sobolev 梯度 loss 保持开启，scale_factor 就用 classes.py 里硬编码的 10，
    本轮完全不碰它（先 keep=10，λ 留到最后单独校准）。
  - 选参依据 = 每个配置在 3 折 held-out 折上的 test RMSE（真实 ln(mole fraction)
    单位）的折间均值，最小化。RMSE 用真实单位，便于日后和 aleatoric limit 对齐。
  - 两段式省算力（8GB MacBook Air）：先在单折(fold 0)上粗筛全部配置，留 TOP_K，
    再对 TOP_K 跑完整 3 折。COARSE_PREFILTER=False 可关掉，直接全配置跑 3 折。

复用你现有代码：
  - classes.fastpropSolubility：模型（结构不变）
  - train.compute_gradient_labels：已验证的标准化空间梯度标签构造（含当折 train 分位 mask）
    注意：import train 会顺带把自定义 SCORE_LOOKUP 注册进 fastprop（RMSE / within-1.0 等）。

产物：
  - hpo_folds_seed{SEED}.json：3 折 solute 划分（可复现/可审计）
  - hpo_results.csv：每个配置的折间 mean±std（RMSE / MAE / within-1.0），按 RMSE 升序
  - 日志里打印 best 配置

不做的事：这里不训练“最终模型”。HPO 只负责选超参；选定后锁死，去
  bigsoldb_traintest.parquet 上跑 baseline vs pretrain+finetune 的 5 折报告。
  因此每次训练的 checkpoint 都是一次性的，跑完即删（REMOVE_RUN_OUTPUT=True）。
"""

import os
import json
import shutil
import logging
import datetime
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, train_test_split as sk_train_test_split

from fastprop.data import fastpropDataLoader, standard_scale
from fastprop.defaults import ALL_2D, _init_loggers, init_logger
from fastprop.model import train_and_test
from lightning.pytorch import seed_everything

# classes.py / train.py 在平级的 fastsolv_model/ 里
_CODE_DIR = (Path(__file__).resolve().parent.parent / "fastsolv_model").resolve()
sys.path.insert(0, str(_CODE_DIR))

from classes_clean import SolubilityDataset, fastpropSolubility
# import train 顺带注册 SCORE_LOOKUP（RMSE/within-1.0 等），并拿到已验证的梯度标签构造器
from train import compute_gradient_labels


def safe_standard_scale(x, means=None, variances=None):
    """standard_scale 的除零保护版：对 variance≈0 的常数列，把方差设为 1，
    避免 (x-mean)/sqrt(0) 产生 NaN（清洗后子集仍可能出现常数列）。
    行为与 fastprop.standard_scale 一致：给 means/variances 时套用，否则现算并返回统计量。"""
    if means is None:
        scaled, m, v = standard_scale(x)
        v = v.clone()
        v[v < 1e-12] = 1.0
        # 用修正后的 v 重新缩放，保证与后续 val/holdout 一致
        scaled = standard_scale(x, means=m, variances=v)
        return scaled, m, v
    else:
        return standard_scale(x, means=means, variances=variances)

logger = init_logger(__name__)

# =====================================================================
# 配置区
# =====================================================================
HPO_FPATH = Path(__file__).resolve().parent / "bigsoldb_hpo_clean.parquet"
N_HPO_FOLDS = 3
VAL_FRACTION = 0.10  # 每折 trainval 内再按 solute 切出的早停 val 比例
RANDOM_SEED = 3511

# HPO 阶段用更省的训练预算（比正式 5 折报告小），只为在配置间做相对排序
MAX_EPOCHS = 100
PATIENCE = 20

# Sobolev 梯度 loss：保持开启，scale_factor 用 classes.py 硬编码的 10（本轮不碰）
USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"

# 结构固定项：与原文 fastprop-sobolev 一致，本轮不搜
FIXED = dict(
    input_activation="clamp3",
    activation_fxn="leakyrelu",
)

# 搜索网格：在原文最优值附近“下放几个数字”
#   lr          原文 1e-4 -> 扫低/中/高一档
#   hidden_size 原文 3000 -> 上下各一档
#   num_layers  原文 2    -> 加一个 3
GRID = {
    "learning_rate": [3e-5, 1e-4, 3e-4],
    "hidden_size":   [2000, 3000, 3400],
    "num_layers":    [2, 3],
}

# 两段式：先单折粗筛，留 TOP_K 再跑完整 3 折
COARSE_PREFILTER = True
TOP_K = 4

# 选参目标（最小化），真实 ln(mole fraction) 单位下的 held-out RMSE
OBJECTIVE = "test_root_mean_squared_error_loss"
# 附带汇报的指标
EXTRA_METRICS = ["test_mean_absolute_error_score", "test_logS_within_1_0_percentage"]

REMOVE_RUN_OUTPUT = True      # 每次训练产物跑完即删（HPO 不需要保留 checkpoint）
OUTPUT_ROOT = Path("..")

# 清洗后 solute/solvent 描述符列不再是全量 ALL_2D，从 clean 文件实际列名取
def _read_desc_columns(parquet_path):
    import pyarrow.parquet as pq
    cols = pq.ParquetFile(parquet_path).schema_arrow.names
    sol = [c for c in cols if c.startswith("solute_") and c != "solute_smiles"]
    slv = [c for c in cols if c.startswith("solvent_") and c != "solvent_smiles"]
    return sol, slv

SOLUTE_COLUMNS, SOLVENT_COLUMNS = _read_desc_columns(HPO_FPATH)
N_SOLUTE = len(SOLUTE_COLUMNS)
N_SOLVENT = len(SOLVENT_COLUMNS)

# =====================================================================
# 划分：3 折 GroupKFold(by solute)，每折再按 solute carve 早停 val
# =====================================================================
def build_folds(metadata_df: pd.DataFrame):
    """返回 list[(train_idx, val_idx, holdout_idx)]，均为相对 df 的整数行号。
    holdout = 该折 held-out 的 1/3 溶质（选参依据）；train/val 从其余 2/3 里按 solute 切。"""
    n = len(metadata_df)
    groups = metadata_df["solute_smiles"].to_numpy()
    gkf = GroupKFold(n_splits=N_HPO_FOLDS)   # 确定性，不吃种子，同一溶质整体进同一折

    folds = []
    for fold_idx, (trainval_idx, holdout_idx) in enumerate(gkf.split(np.arange(n), groups=groups)):
        sub = metadata_df.iloc[trainval_idx]
        uniq_sol = pd.unique(sub["solute_smiles"])
        sol_train, sol_val = sk_train_test_split(
            uniq_sol, test_size=VAL_FRACTION, random_state=RANDOM_SEED + fold_idx
        )
        train_mask = sub["solute_smiles"].isin(sol_train).to_numpy()
        train_idx = trainval_idx[train_mask]
        val_idx = trainval_idx[~train_mask]
        folds.append((train_idx, val_idx, holdout_idx))

        # 冒烟：三段溶质两两互斥
        s_tr = set(metadata_df.iloc[train_idx]["solute_smiles"])
        s_va = set(metadata_df.iloc[val_idx]["solute_smiles"])
        s_ho = set(metadata_df.iloc[holdout_idx]["solute_smiles"])
        assert not (s_tr & s_va), f"fold {fold_idx}: train/val 溶质泄漏"
        assert not (s_tr & s_ho), f"fold {fold_idx}: train/holdout 溶质泄漏"
        assert not (s_va & s_ho), f"fold {fold_idx}: val/holdout 溶质泄漏"
    return folds

# =====================================================================
# 单折训练 + 在 holdout 上取指标
# =====================================================================
def evaluate_on_fold(df, metadata_df, tensors_all, fold, config, run_dir):
    sol_all, temp_all, su_all, sv_all = tensors_all
    train_idx, val_idx, holdout_idx = fold
    os.makedirs(run_dir, exist_ok=True)

    # 每次从全量克隆，避免就地缩放污染
    solub = sol_all.detach().clone()
    temp = temp_all.detach().clone()
    su = su_all.detach().clone()
    sv = sv_all.detach().clone()

    # 标准化：用【当折 train】统计量，套到 val 和 holdout（safe 版含除零保护）
    su[train_idx], su_m, su_v = safe_standard_scale(su[train_idx])
    su[val_idx] = safe_standard_scale(su[val_idx], means=su_m, variances=su_v)
    su[holdout_idx] = safe_standard_scale(su[holdout_idx], means=su_m, variances=su_v)

    sv[train_idx], sv_m, sv_v = safe_standard_scale(sv[train_idx])
    sv[val_idx] = safe_standard_scale(sv[val_idx], means=sv_m, variances=sv_v)
    sv[holdout_idx] = safe_standard_scale(sv[holdout_idx], means=sv_m, variances=sv_v)

    temp[train_idx], t_m, t_v = safe_standard_scale(temp[train_idx])
    temp[val_idx] = safe_standard_scale(temp[val_idx], means=t_m, variances=t_v)
    temp[holdout_idx] = safe_standard_scale(temp[holdout_idx], means=t_m, variances=t_v)

    solub[train_idx], y_m, y_v = safe_standard_scale(solub[train_idx])
    solub[val_idx] = safe_standard_scale(solub[val_idx], means=y_m, variances=y_v)
    solub[holdout_idx] = safe_standard_scale(solub[holdout_idx], means=y_m, variances=y_v)

    # 梯度标签（标准化空间，mask 阈值只用当折 train；solute 分组 CV 下梯度不跨折）
    if USE_GRADIENT_LOSS:
        grad_np = compute_gradient_labels(metadata_df, solub.numpy(), temp.numpy(), train_idx)
        grad = torch.tensor(grad_np, dtype=torch.float32)
    else:
        grad = torch.zeros_like(solub)

    train_dl = fastpropDataLoader(
        SolubilityDataset(su[train_idx], sv[train_idx], temp[train_idx], solub[train_idx], grad[train_idx]),
        batch_size=256, shuffle=True,
    )
    val_dl = fastpropDataLoader(
        SolubilityDataset(su[val_idx], sv[val_idx], temp[val_idx], solub[val_idx], grad[val_idx]),
        batch_size=4096,
    )
    holdout_dl = fastpropDataLoader(
        SolubilityDataset(su[holdout_idx], sv[holdout_idx], temp[holdout_idx], solub[holdout_idx], grad[holdout_idx]),
        batch_size=4096,
    )

    model = fastpropSolubility(
        **FIXED, **config,
        num_features_solute=N_SOLUTE, num_features_solvent=N_SOLVENT,
        target_means=y_m, target_vars=y_v,
        solute_means=su_m, solute_vars=su_v,
        solvent_means=sv_m, solvent_vars=sv_v,
        temperature_means=t_m, temperature_vars=t_v,
    )
    test_results, _ = train_and_test(
        run_dir, model, train_dl, val_dl, holdout_dl,
        MAX_EPOCHS, PATIENCE, quiet=True, inference_mode=False,
    )
    metrics = dict(test_results[0])
    del model
    if REMOVE_RUN_OUTPUT:
        shutil.rmtree(run_dir, ignore_errors=True)
    return metrics


def _config_id(config):
    return f"lr{config['learning_rate']:g}_h{config['hidden_size']}_L{config['num_layers']}"


def run_config_over_folds(df, metadata_df, tensors_all, folds, config, out_root, fold_ids):
    """在指定折上跑一个配置，返回折间 mean±std 汇总。"""
    per_fold = []
    for fi in fold_ids:
        run_dir = out_root / _config_id(config) / f"fold{fi}"
        m = evaluate_on_fold(df, metadata_df, tensors_all, folds[fi], config, run_dir)
        per_fold.append(m)
        logger.info(f"  [{_config_id(config)}] fold{fi} "
                    f"RMSE={m.get(OBJECTIVE, float('nan')):.4f}")
    rec = dict(config)
    for key, label in [(OBJECTIVE, "rmse")] + [(k, k.replace("test_", "")) for k in EXTRA_METRICS]:
        vals = [m[key] for m in per_fold if key in m]
        rec[f"{label}_mean"] = float(np.mean(vals)) if vals else float("nan")
        rec[f"{label}_std"] = float(np.std(vals)) if vals else float("nan")
    return rec


# =====================================================================
# 主流程
# =====================================================================
def main():
    seed_everything(RANDOM_SEED)
    stamp = int(datetime.datetime.now(datetime.UTC).timestamp())
    out_root = OUTPUT_ROOT / "hpo_output" / f"hpo_{stamp}"
    os.makedirs(out_root, exist_ok=True)
    _init_loggers(out_root)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    # ---- 加载 HPO 数据 ----
    df = pd.read_parquet(HPO_FPATH)
    for col in ("solute_smiles", "solvent_smiles", "source"):
        df[col] = df[col].astype("object")
    metadata_df = df[["solute_smiles", "solvent_smiles", "source"]].reset_index(drop=True)
    logger.info(f"HPO data: {len(df)} rows, {df['solute_smiles'].nunique()} solutes, "
                f"USE_GRADIENT_LOSS={USE_GRADIENT_LOSS} (scale_factor=10 fixed in classes.py)")

    tensors_all = (
        torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1),
        torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1),
        torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32),
        torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32),
    )

    # ---- 3 折划分并落盘 ----
    folds = build_folds(metadata_df)
    folds_record = {"n_folds": N_HPO_FOLDS, "seed": RANDOM_SEED, "val_fraction": VAL_FRACTION, "folds": []}
    for fi, (tr, va, ho) in enumerate(folds):
        folds_record["folds"].append({
            "fold": fi,
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_holdout": int(len(ho)),
            "holdout_solutes": sorted(metadata_df.iloc[ho]["solute_smiles"].unique().tolist()),
        })
        logger.info(f"fold {fi}: train={len(tr)} val={len(va)} holdout={len(ho)} "
                    f"(holdout solutes={metadata_df.iloc[ho]['solute_smiles'].nunique()})")
    folds_fpath = out_root / f"hpo_folds_seed{RANDOM_SEED}.json"
    with open(folds_fpath, "w") as fh:
        json.dump(folds_record, fh)
    logger.info(f"[folds] wrote {folds_fpath}")

    # ---- 生成配置列表 ----
    keys = list(GRID.keys())
    configs = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    logger.info(f"total configs in grid: {len(configs)}")

    # ---- 可选粗筛：单折(fold 0)扫全部配置，留 TOP_K ----
    if COARSE_PREFILTER and len(configs) > TOP_K:
        logger.info(f"===== COARSE prefilter on fold 0 ({len(configs)} configs) =====")
        coarse = []
        for ci, cfg in enumerate(configs):
            run_dir = out_root / "coarse" / f"{_config_id(cfg)}"
            m = evaluate_on_fold(df, metadata_df, tensors_all, folds[0], cfg, run_dir)
            score = m.get(OBJECTIVE, float("inf"))
            coarse.append((cfg, score))
            logger.info(f"  coarse [{_config_id(cfg)}] fold0 RMSE={score:.4f}")
        coarse.sort(key=lambda x: x[1])
        configs = [c for c, _ in coarse[:TOP_K]]
        logger.info(f"coarse kept top-{TOP_K}: {[_config_id(c) for c in configs]}")
        fold_ids = list(range(N_HPO_FOLDS))
    else:
        fold_ids = list(range(N_HPO_FOLDS))

    # ---- 完整 3 折评估选定配置 ----
    logger.info(f"===== full {N_HPO_FOLDS}-fold on {len(configs)} configs =====")
    records = []
    for ci, cfg in enumerate(configs):
        logger.info(f"[{ci+1}/{len(configs)}] {_config_id(cfg)}")
        rec = run_config_over_folds(df, metadata_df, tensors_all, folds, cfg, out_root, fold_ids)
        records.append(rec)
        logger.info(f"  -> RMSE {rec['rmse_mean']:.4f} ± {rec['rmse_std']:.4f}")

    results = pd.DataFrame.from_records(records).sort_values("rmse_mean").reset_index(drop=True)
    results_fpath = out_root / "hpo_results.csv"
    results.to_csv(results_fpath, index=False)
    logger.info("\n===== HPO results (sorted by mean holdout RMSE) =====\n%s", results.to_string())
    best = results.iloc[0]
    logger.info(f"\nBEST config: lr={best['learning_rate']:g} hidden_size={int(best['hidden_size'])} "
                f"num_layers={int(best['num_layers'])} | RMSE={best['rmse_mean']:.4f}±{best['rmse_std']:.4f}")
    logger.info(f"[results] wrote {results_fpath}")
    return results


if __name__ == "__main__":
    main()