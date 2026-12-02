"""
test_finetune.py — 我们自己预训练过的外部集评估：SolProp + Leeds 前后各跑一遍。

对齐作者 test.py 的逻辑，改动：
  - 读我们的 parquet（SolProp 一个；Leeds 合并成一个带 leeds_solvent 列），不是作者的 4 个 CSV
  - Leeds 既给三溶剂分项、也给合并总值（对齐原文 0.95）
  - 打印我们的结果后，紧跟原文 FASTPROP 参考值 + 差距
  - mac 安全：执行体在 main() + __main__ 下；checkpoint 只认 *.ckpt（滤掉 .DS_Store）；默认 CPU
  - 不 fillna、不外部 scale：喂原始描述符，模型 predict_step 内部自缩放 + 反缩放（standard_scale 会填 NaN）
  - 加预测值 NaN 断言做保险

输出的 CSV：
  逐行预测：solprop_predictions.csv, leeds_predictions.csv
  指标汇总：solprop_metrics.csv（1 行），leeds_metrics.csv（合并 + 三溶剂，共 4 行）
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastprop.data import fastpropDataLoader
from fastprop.defaults import ALL_2D
from pytorch_lightning import Trainer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr

from classes import SolubilityDataset, fastpropSolubility

# ============ config（按需改）============
CHECKPOINT_DIR = Path("../output/finetune_1786804346/checkpoints")   # finetune.py 产出的 4 个 ckpt 目录（改成你的时间戳）
SOLPROP_PARQUET = Path("../../data/solprop_test.parquet")
LEEDS_PARQUET = Path("../../data/leeds_fastprop.parquet")
ACCELERATOR = "cpu"          # 1500 行秒出，CPU 最省事；想用 mac GPU 改 "mps" 或 "auto"
SAVE_PREDICTIONS = True      # 存每个数据集的逐行预测 CSV
SAVE_METRICS = True          # 存 metrics 指标汇总
RUN_LABEL = "finetune"       # 输出文件名前缀，避免覆盖 baseline 的结果
# 可选：baseline 的 metrics CSV（baseline test 那次的产物），用来直接算 pretrain 带来的 lift；找不到就跳过
BASELINE_SOLPROP_METRICS = Path("../output/solprop_metrics.csv")
BASELINE_LEEDS_METRICS = Path("../output/leeds_metrics.csv")
# ========================================

SOLUTE_COLUMNS = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS = ["solvent_" + d for d in ALL_2D]

# 原文 FASTPROP（solution）在两个外部集上的公布值，用来对比
PAPER_REF = {
    "SolProp": {"rmse": 0.83, "within_1": 0.781},   # 截图确认：RMSE 0.83 / %logS±1 78.1%
    "Leeds":   {"rmse": 0.95, "within_1": 0.738},   # 原文 Leeds 合并值
}


def load_ensemble(checkpoint_dir: Path):
    ckpts = sorted(p for p in checkpoint_dir.iterdir() if p.suffix == ".ckpt")  # 滤掉 .DS_Store 等
    if not ckpts:
        raise FileNotFoundError(f"{checkpoint_dir} 里没有 *.ckpt")
    models = [fastpropSolubility.load_from_checkpoint(c) for c in ckpts]
    print(f"[ensemble] 载入 {len(models)} 个模型: {[c.name for c in ckpts]}")
    return models


def predict_ensemble(df: pd.DataFrame, models, trainer):
    """喂原始描述符（不 fillna、不 scale），返回 4 模型平均的原始 logS 预测。"""
    solubilities = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32)
    solvent_features = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32)
    dataloader = fastpropDataLoader(
        SolubilityDataset(
            solute_features, solvent_features, temperatures,
            solubilities, torch.zeros_like(solubilities),
        ),
        batch_size=len(solubilities),
    )
    # 0: 行  1: 预测  2: 每个模型
    all_pred = np.stack(
        [torch.vstack(trainer.predict(m, dataloader)).numpy(force=True) for m in models],
        axis=2,
    )
    pred = all_pred.mean(axis=2).ravel()
    std = all_pred.std(axis=2).ravel()
    assert not np.isnan(pred).any(), (
        "预测出现 NaN！说明模型 predict 没把输入 NaN 填掉——需要检查 classes.py 的 predict/forward。"
    )
    return pred, std


def compute_metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    truth = np.asarray(truth, dtype=float)
    pred = np.asarray(pred, dtype=float)
    r, _ = pearsonr(truth, pred)
    mse = mean_squared_error(truth, pred)
    abs_err = np.abs(truth - pred)
    return {
        "n": len(truth),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(truth, pred)),
        "r": float(r),
        "within_0.7": float(np.mean(abs_err <= 0.7)),
        "within_1.0": float(np.mean(abs_err <= 1.0)),
    }


def print_block(name: str, m: dict, ref):
    print(f"\n===== {name} (n={m['n']}) =====")
    print(f"  RMSE       : {m['rmse']:.4f}")
    print(f"  MAE        : {m['mae']:.4f}")
    print(f"  Pearson r  : {m['r']:.4f}")
    print(f"  within 0.7 : {m['within_0.7']*100:.1f}%")
    print(f"  within 1.0 : {m['within_1.0']*100:.1f}%")
    if ref is not None:
        d_rmse = m["rmse"] - ref["rmse"]
        d_w1 = m["within_1.0"] - ref["within_1"]
        print(f"  --- 原文 FASTPROP 参考 ---")
        print(f"  RMSE       : {ref['rmse']:.2f}      (我们 - 原文 = {d_rmse:+.3f})")
        print(f"  within 1.0 : {ref['within_1']*100:.1f}%   (我们 - 原文 = {d_w1*100:+.1f} pt)")


def summary_row(label: str, m: dict, ref) -> dict:
    """把一个 metrics dict 摊平成一行 summary（带原文参考和差距，没参考的留空）。"""
    row = {
        "dataset": label,
        "n": m["n"],
        "rmse": round(m["rmse"], 4),
        "mae": round(m["mae"], 4),
        "pearson_r": round(m["r"], 4),
        "within_0.7": round(m["within_0.7"], 4),
        "within_1.0": round(m["within_1.0"], 4),
    }
    if ref is not None:
        row["paper_rmse"] = ref["rmse"]
        row["paper_within_1.0"] = ref["within_1"]
        row["rmse_minus_paper"] = round(m["rmse"] - ref["rmse"], 4)
        row["within_1.0_minus_paper"] = round(m["within_1.0"] - ref["within_1"], 4)
    else:
        row["paper_rmse"] = ""
        row["paper_within_1.0"] = ""
        row["rmse_minus_paper"] = ""
        row["within_1.0_minus_paper"] = ""
    return row


def maybe_save_predictions(df, pred, std, out_name):
    if not SAVE_PREDICTIONS:
        return
    smiles = df["solvent_smiles"].astype(str) + "." + df["solute_smiles"].astype(str)
    out = pd.DataFrame({
        "smiles": smiles.values,
        "logS_true": df["logS"].values,
        "temperature": df["temperature"].values,
        "logS_pred": pred,
        "stdev": std,
    })
    out.to_csv(out_name, index=False)
    print(f"  [saved] {out_name}")



def compare_to_baseline(m_solprop, m_leeds):
    """若找得到 baseline 的 metrics CSV，打印 finetune - baseline 的 lift（核心结论）。"""
    for label, ref_path, m in (("SolProp", BASELINE_SOLPROP_METRICS, m_solprop),
                               ("Leeds",   BASELINE_LEEDS_METRICS,   m_leeds)):
        if not Path(ref_path).exists():
            print(f"[lift] 未找到 baseline {label} metrics ({ref_path})，跳过")
            continue
        row = pd.read_csv(ref_path).iloc[0]   # solprop 1 行；leeds 第 1 行是 combined
        d_rmse = m["rmse"] - float(row["rmse"])
        d_w1 = m["within_1.0"] - float(row["within_1.0"])
        print(f"\n[lift] {label}  finetune vs baseline:")
        print(f"    RMSE      {m['rmse']:.4f} vs {float(row['rmse']):.4f}   (Δ={d_rmse:+.4f}, 越负越好)")
        print(f"    within1.0 {m['within_1.0']*100:.1f}% vs {float(row['within_1.0'])*100:.1f}%   (Δ={d_w1*100:+.1f} pt, 越正越好)")


def main():
    trainer = Trainer(logger=False, enable_progress_bar=False, accelerator=ACCELERATOR, devices=1)
    models = load_ensemble(CHECKPOINT_DIR)

    # ---------- SolProp ----------
    solprop = pd.read_parquet(SOLPROP_PARQUET)
    pred, std = predict_ensemble(solprop, models, trainer)
    m_solprop = compute_metrics(solprop["logS"].to_numpy(), pred)
    print_block("SolProp", m_solprop, PAPER_REF["SolProp"])
    maybe_save_predictions(solprop, pred, std, f"../output/{RUN_LABEL}_solprop_predictions.csv")

    if SAVE_METRICS:
        pd.DataFrame([summary_row("SolProp", m_solprop, PAPER_REF["SolProp"])]).to_csv(
            f"../output/{RUN_LABEL}_solprop_metrics.csv", index=False
        )
        print(f"  [saved] {RUN_LABEL}_solprop_metrics.csv")

    # ---------- Leeds（合并 + 三溶剂分项）----------
    leeds = pd.read_parquet(LEEDS_PARQUET)
    pred, std = predict_ensemble(leeds, models, trainer)
    m_leeds = compute_metrics(leeds["logS"].to_numpy(), pred)
    print_block("Leeds (合并)", m_leeds, PAPER_REF["Leeds"])
    maybe_save_predictions(leeds, pred, std, f"../output/{RUN_LABEL}_leeds_predictions.csv")

    leeds_rows = [summary_row("Leeds (combined)", m_leeds, PAPER_REF["Leeds"])]
    if "leeds_solvent" in leeds.columns:
        leeds = leeds.copy()
        leeds["_pred"] = pred
        for name, sub in leeds.groupby("leeds_solvent"):
            mm = compute_metrics(sub["logS"].to_numpy(), sub["_pred"].to_numpy())
            print_block(f"Leeds - {name}", mm, None)
            leeds_rows.append(summary_row(f"Leeds - {name}", mm, None))

    if SAVE_METRICS:
        pd.DataFrame(leeds_rows).to_csv(f"../output/{RUN_LABEL}_leeds_metrics.csv", index=False)
        print(f"  [saved] {RUN_LABEL}_leeds_metrics.csv")

    # ---------- finetune vs baseline lift ----------
    compare_to_baseline(m_solprop, m_leeds)


if __name__ == "__main__":
    main()