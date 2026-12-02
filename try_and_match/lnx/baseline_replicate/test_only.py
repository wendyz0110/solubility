"""
test_lnx_solprop.py — ln(mole fraction) 模型的外部集评估,只测 SolProp。

结构照搬 test_mine.py,关键区别:
  · 读 solprop_lnx_test.parquet(由 process_solprop.py 生成,含 ln_mole_fraction 列)
  · truth 用 ln_mole_fraction(SolProp 原始摩尔分数取 ln,零密度、零 Formula A)
  · 模型本就预测 ln(x)(predict_step 反缩放到训练 target 单位 = ln x),直接同空间比
  · 只测 SolProp(去掉 Leeds —— Leeds 没有摩尔分数版,那条要走密度换算,另说)

⚠️ 单位:本表所有指标都是 ln(mole fraction) 口径。原文 SolProp RMSE 0.83 是
   log10(mol/L),与此【不同量、不同底】,不能直接比。PAPER_REF 里给的是近似 ln 锚点
   (0.83×ln10≈1.911,稀释近似),仅作粗略参照;真正的对照是 ln(x) baseline vs finetune。

其余对齐 test_mine.py:mac 安全、只认 *.ckpt、默认 CPU、喂原始描述符(predict_step 自缩放)、
预测 NaN 断言。

输出:
  solprop_lnx_predictions.csv(逐行 ln_true / ln_pred / stdev)
  solprop_lnx_metrics.csv(1 行指标汇总)
"""

import math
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

# ============ config(按需改)============
CHECKPOINT_DIR = Path("../output/lnx_train_1787036511/checkpoints")   # train_lnx.py 产出的 4 个 ckpt 目录
SOLPROP_PARQUET = Path("../../data/solprop_lnx_test.parquet")
TRUTH_COL = "ln_mole_fraction"          # ln(x) 支的真值列
ACCELERATOR = "cpu"                     # 秒出;想用 mac GPU 改 "mps" 或 "auto"
SAVE_PREDICTIONS = True
SAVE_METRICS = True
# ========================================

SOLUTE_COLUMNS = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS = ["solvent_" + d for d in ALL_2D]

LN10 = math.log(10.0)
# 原文 FASTPROP(solution)在 SolProp 上的公布值 —— 原文单位 log10(mol/L)!
# rmse_ln_approx 是把它 ×ln10 得到的【近似】ln 锚点(稀释极限,非精确可比)。
PAPER_REF = {
    "SolProp": {"rmse_log10": 0.83, "rmse_ln_approx": 0.83 * LN10, "within_1": 0.781},
}


def load_ensemble(checkpoint_dir: Path):
    ckpts = sorted(p for p in checkpoint_dir.iterdir() if p.suffix == ".ckpt")  # 滤掉 .DS_Store 等
    if not ckpts:
        raise FileNotFoundError(f"{checkpoint_dir} 里没有 *.ckpt")
    models = [fastpropSolubility.load_from_checkpoint(c) for c in ckpts]
    print(f"[ensemble] 载入 {len(models)} 个模型: {[c.name for c in ckpts]}")
    return models


def predict_ensemble(df: pd.DataFrame, models, trainer):
    """喂原始描述符(不 fillna、不 scale),返回 4 模型平均的 ln(x) 预测。
    predict_step 内部自缩放 + 反缩放到训练 target 单位(= ln mole fraction)。"""
    truth = torch.tensor(df[TRUTH_COL].to_numpy(), dtype=torch.float32).unsqueeze(-1)  # 占位,predict 不用
    temperatures = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32)
    solvent_features = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(dtype=np.float32), dtype=torch.float32)
    dataloader = fastpropDataLoader(
        SolubilityDataset(
            solute_features, solvent_features, temperatures,
            truth, torch.zeros_like(truth),
        ),
        batch_size=len(truth),
    )
    # 0: 行  1: 预测  2: 每个模型
    all_pred = np.stack(
        [torch.vstack(trainer.predict(m, dataloader)).numpy(force=True) for m in models],
        axis=2,
    )
    pred = all_pred.mean(axis=2).ravel()
    std = all_pred.std(axis=2).ravel()
    assert not np.isnan(pred).any(), (
        "预测出现 NaN!说明模型 predict 没把输入 NaN 填掉——检查 classes.py 的 predict/forward。"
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
    print(f"\n===== {name} (n={m['n']})  [单位: ln(mole fraction)] =====")
    print(f"  RMSE       : {m['rmse']:.4f}")
    print(f"  MAE        : {m['mae']:.4f}")
    print(f"  Pearson r  : {m['r']:.4f}")
    print(f"  within 0.7 : {m['within_0.7']*100:.1f}%")
    print(f"  within 1.0 : {m['within_1.0']*100:.1f}%")
    if ref is not None:
        print(f"  --- 原文 FASTPROP 参考(注意单位不同,仅粗略参照)---")
        print(f"  原文 RMSE   : {ref['rmse_log10']:.2f}  [log10(mol/L)]")
        print(f"  ≈ ln 锚点   : {ref['rmse_ln_approx']:.3f}  [×ln10,稀释近似]  "
              f"(我们 - 近似锚点 = {m['rmse']-ref['rmse_ln_approx']:+.3f})")


def summary_row(label: str, m: dict, ref) -> dict:
    row = {
        "dataset": label,
        "unit": "ln(mole_fraction)",
        "n": m["n"],
        "rmse": round(m["rmse"], 4),
        "mae": round(m["mae"], 4),
        "pearson_r": round(m["r"], 4),
        "within_0.7": round(m["within_0.7"], 4),
        "within_1.0": round(m["within_1.0"], 4),
    }
    if ref is not None:
        row["paper_rmse_log10"] = ref["rmse_log10"]
        row["paper_rmse_ln_approx"] = round(ref["rmse_ln_approx"], 4)
        row["paper_within_1.0"] = ref["within_1"]
        row["rmse_minus_ln_anchor"] = round(m["rmse"] - ref["rmse_ln_approx"], 4)
    else:
        row["paper_rmse_log10"] = ""
        row["paper_rmse_ln_approx"] = ""
        row["paper_within_1.0"] = ""
        row["rmse_minus_ln_anchor"] = ""
    return row


def maybe_save_predictions(df, pred, std, out_name):
    if not SAVE_PREDICTIONS:
        return
    smiles = df["solvent_smiles"].astype(str) + "." + df["solute_smiles"].astype(str)
    out = pd.DataFrame({
        "smiles": smiles.values,
        "ln_mole_fraction_true": df[TRUTH_COL].values,
        "temperature": df["temperature"].values,
        "ln_mole_fraction_pred": pred,
        "stdev": std,
    })
    out.to_csv(out_name, index=False)
    print(f"  [saved] {out_name}")


def main():
    trainer = Trainer(logger=False, enable_progress_bar=False, accelerator=ACCELERATOR, devices=1)
    models = load_ensemble(CHECKPOINT_DIR)

    # ---------- SolProp(ln mole fraction,零密度)----------
    solprop = pd.read_parquet(SOLPROP_PARQUET)
    pred, std = predict_ensemble(solprop, models, trainer)
    m_solprop = compute_metrics(solprop[TRUTH_COL].to_numpy(), pred)
    print_block("SolProp", m_solprop, PAPER_REF["SolProp"])
    maybe_save_predictions(solprop, pred, std, "../output/solprop_lnx_predictions.csv")

    if SAVE_METRICS:
        pd.DataFrame([summary_row("SolProp", m_solprop, PAPER_REF["SolProp"])]).to_csv(
            "../output/solprop_lnx_metrics.csv", index=False
        )
        print("  [saved] solprop_lnx_metrics.csv")


if __name__ == "__main__":
    main()