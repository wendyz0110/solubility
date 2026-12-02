"""
pretrain.py - 用【分片式】虚拟数据（COSMO-SAC 生成, ln(x) 单位）做全量预训练。

与旧版 pretrain 的区别（都因新数据而改）
--------------------------------------------------------------------
  [改1] 输入是分片目录 pretrain_input/part_*.parquet（不是单个 parquet）。
        本脚本流式读所有分片合并进内存。注意：合并后含描述符的全量 DataFrame
        很大（~868 万行 x 3232 列 float32），需要足够内存；见文件尾"内存"说明。
  [改2] target 单位是 ln(mole fraction)，不是 log10(mol/L)。语义变了，
        但代码里 logS 列名沿用（对齐 classes.py / 下游引用），值即 ln(x)。
  [改3] 温度梯度 loss 的分组/mask 决策沿用旧版（去 source、mask=none），
        但【必须先跑 verify_temperature_gradient.py 确认新数据的梯度特性】
        再决定 GRAD_MASK_MODE。

模型结构、训练流程、scaler 处理、checkpoint 逻辑：完全照抄旧版，一行不改。
"""

import os
import json
import glob
import datetime
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import TensorBoardLogger

from fastprop.data import fastpropDataLoader, standard_scale
from fastprop.defaults import ALL_2D, _init_loggers, init_logger

from classes import SolubilityDataset, fastpropSolubility

logger = init_logger(__name__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# 配置区
# =====================================================================
RANDOM_SEED = 3511

# [改1] 分片目录（build_virtual_training_data.py 的产物）
SHARD_DIR = Path("../pretrain_input")
SHARD_GLOB = "part_*.parquet"
# 冒烟测试：只读前 N 个分片（None = 全读）。正式跑设 None。
LIMIT_SHARDS = None

MAX_EPOCHS = 2
OUTPUT_ROOT = Path("../output")

# ---- Sobolev / 温度梯度 loss 开关 ----
USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"

# [差异1] 梯度分组键：虚拟数据去 source
GRADIENT_GROUP_KEYS = ["solvent_smiles", "solute_smiles"]
# [差异2] mask 策略：先跑 verify 脚本，确认无噪声后用 "none"
GRAD_MASK_MODE = "none"           # "none" | "quantile"
GRAD_MASK_QUANTILE = 0.999

SOLUTE_COLUMNS = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS = ["solvent_" + d for d in ALL_2D]

# =====================================================================
# 回调
# =====================================================================
class LossHistory(pl.Callback):
    def __init__(self):
        super().__init__()
        self.history = {}

    def on_train_epoch_end(self, trainer, pl_module):
        for key in ("train_mse_scaled_loss", "train_logS_scaled_loss", "train_dlogSdT_scaled_loss"):
            v = trainer.callback_metrics.get(key)
            if v is not None:
                self.history.setdefault(key, []).append(float(v))

    def save_plot(self, out_path):
        if not self.history:
            logger.warning("[plot] 没收集到 loss，跳过")
            return
        plt.figure(figsize=(8, 5))
        for key, vals in self.history.items():
            plt.plot(range(1, len(vals) + 1), vals, marker=".", label=key)
        plt.xlabel("epoch"); plt.ylabel("scaled loss")
        plt.title("Pretrain train loss"); plt.legend(); plt.grid(True, alpha=0.3)
        plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
        logger.info(f"[plot] loss 曲线 -> {out_path}")


class BestLossCheckpoint(pl.Callback):
    def __init__(self, out_path):
        super().__init__()
        self.out_path = Path(out_path)
        self.best = float("inf"); self.best_epoch = -1
        self.epoch_means = []; self._batch_losses = []

    def on_train_epoch_start(self, trainer, pl_module):
        self._batch_losses = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *a, **k):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        try:
            self._batch_losses.append(float(loss))
        except (TypeError, ValueError):
            pass

    def on_train_epoch_end(self, trainer, pl_module):
        if not self._batch_losses:
            return
        epoch_loss = float(np.mean(self._batch_losses))
        self.epoch_means.append(epoch_loss)
        if epoch_loss < self.best:
            self.best = epoch_loss
            self.best_epoch = int(trainer.current_epoch)
            trainer.save_checkpoint(self.out_path)
            logger.info(f"[best-ckpt] epoch {trainer.current_epoch} "
                        f"新最低 loss {epoch_loss:.4f} -> {self.out_path}")


# =====================================================================
# [改1] 读分片合并
# =====================================================================
def load_sharded_virtual_data():
    parts = sorted(glob.glob(str(SHARD_DIR / SHARD_GLOB)))
    if not parts:
        raise SystemExit(f"[错误] {SHARD_DIR}/{SHARD_GLOB} 没找到分片")
    if LIMIT_SHARDS is not None:
        parts = parts[:LIMIT_SHARDS]
        logger.info(f"[冒烟] 只读前 {LIMIT_SHARDS} 个分片")
    logger.info(f"[读取] 合并 {len(parts)} 个分片...")
    frames = [pd.read_parquet(p) for p in parts]
    df = pd.concat(frames, ignore_index=True)
    logger.info(f"[读取] 合并后 {len(df):,} 行")
    return df


# =====================================================================
# [GRAD] 温度梯度标签（照抄旧版逻辑）
# =====================================================================
def compute_gradient_labels(metadata_df, scaled_logS, scaled_temp, mask_basis_idx):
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
        if len(np.unique(T)) < 2:
            return [np.nan] * len(r["logS"])
        g = np.gradient(y, T)
        return [g[i] for i in unorder]

    grouped = tgrads.groupby(GRADIENT_GROUP_KEYS)[
        ["logS", "temperature", "source_index"]].aggregate(list)
    grouped["grad"] = grouped.apply(_grad_of_group, axis=1)
    exploded = grouped.explode(["grad", "source_index"]).sort_values("source_index")
    grads = exploded["grad"].to_numpy(dtype=np.float32)

    if GRAD_MASK_MODE == "quantile":
        basis = grads[mask_basis_idx]
        finite = basis[np.isfinite(basis)]
        thr = np.quantile(np.abs(finite), GRAD_MASK_QUANTILE)
        grads[np.abs(grads) >= thr] = np.nan
        desc = f"quantile>={GRAD_MASK_QUANTILE:.1%}({thr:.3f})"
    elif GRAD_MASK_MODE == "none":
        desc = "none(仅单点=NaN)"
    else:
        raise ValueError(f"未知 GRAD_MASK_MODE {GRAD_MASK_MODE!r}")

    n_curves = int(grouped.shape[0])
    n_nan = int(np.isnan(grads).sum())
    n_neg = int(np.nansum(grads < 0))
    logger.info(f"[grad] 分组={GRADIENT_GROUP_KEYS} 曲线 {n_curves} | "
                f"mask={desc} | NaN {n_nan}/{n}({n_nan/n:.1%}) | 负梯度 {n_neg}")
    return grads.reshape(-1, 1)


# =====================================================================
# 主流程（照抄旧版，只换数据来源）
# =====================================================================
def run_pretrain():
    _output_dir = OUTPUT_ROOT / f"pretrain_{int(datetime.datetime.now(datetime.UTC).timestamp())}"
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    df = load_sharded_virtual_data()
    logger.info(f"[pretrain] {len(df)} rows, {df['solute_smiles'].nunique()} solutes, "
                f"{df['solvent_smiles'].nunique()} solvents.")

    for _col in ["solute_smiles", "solvent_smiles"]:
        df[_col] = df[_col].astype("object")

    metadata_df = df[["solute_smiles", "solvent_smiles"]].reset_index(drop=True)

    solubilities = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)

    n = len(df)
    all_idx = np.arange(n)

    solute_features, solute_means, solute_vars = standard_scale(solute_features)
    solvent_features, solvent_means, solvent_vars = standard_scale(solvent_features)
    temperatures, temp_means, temp_vars = standard_scale(temperatures)
    solubilities, sol_means, sol_vars = standard_scale(solubilities)

    if USE_GRADIENT_LOSS:
        grad_np = compute_gradient_labels(
            metadata_df, solubilities.numpy(), temperatures.numpy(), all_idx)
        grad_labels = torch.tensor(grad_np, dtype=torch.float32)
    else:
        grad_labels = torch.zeros_like(solubilities)

    train_dataloader = fastpropDataLoader(
        SolubilityDataset(
            solute_features, solvent_features, temperatures, solubilities, grad_labels),
        batch_size=256, shuffle=True,
    )

    model = fastpropSolubility(
        num_features=1613, learning_rate=0.0001,
        input_activation="clamp3", activation_fxn="leakyrelu",
        hidden_size=3000, num_layers=2,
        target_means=sol_means, target_vars=sol_vars,
        solute_means=solute_means, solute_vars=solute_vars,
        solvent_means=solvent_means, solvent_vars=solvent_vars,
        temperature_means=temp_means, temperature_vars=temp_vars,
    )

    tb = TensorBoardLogger(_output_dir, name="tensorboard_logs", default_hp_metric=False)
    loss_history = LossHistory()
    best_ckpt = BestLossCheckpoint(_output_dir / "pretrain_best.ckpt")
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS, enable_progress_bar=True, enable_model_summary=True,
        logger=tb, log_every_n_steps=1, enable_checkpointing=False,
        callbacks=[loss_history, best_ckpt],
    )

    from time import perf_counter
    t0 = perf_counter()
    trainer.fit(model, train_dataloader)
    logger.info(f"[pretrain] 用时 {datetime.timedelta(seconds=perf_counter()-t0)}")

    loss_history.save_plot(Path("pretrain_loss_curve.png"))
    loss_history.save_plot(_output_dir / "pretrain_loss_curve.png")

    ckpt_path = _output_dir / "pretrain.ckpt"
    trainer.save_checkpoint(ckpt_path)
    logger.info(f"[pretrain] 末尾 ckpt -> {ckpt_path}")
    logger.info(f"[pretrain] 最低-loss ckpt (epoch {best_ckpt.best_epoch}, "
                f"loss {best_ckpt.best:.4f}) -> {best_ckpt.out_path}  ← finetune 用这个")

    meta = {
        "shard_dir": str(SHARD_DIR), "n_shards_used": LIMIT_SHARDS,
        "n_rows": int(n),
        "n_solutes": int(df["solute_smiles"].nunique()),
        "n_solvents": int(df["solvent_smiles"].nunique()),
        "max_epochs": MAX_EPOCHS,
        "use_gradient_loss": USE_GRADIENT_LOSS,
        "gradient_group_keys": GRADIENT_GROUP_KEYS,
        "grad_mask_mode": GRAD_MASK_MODE,
        "random_seed": RANDOM_SEED,
        "model_hparams": {"num_features": 1613, "learning_rate": 0.0001,
                          "input_activation": "clamp3", "activation_fxn": "leakyrelu",
                          "hidden_size": 3000, "num_layers": 2},
        "target_unit": "ln(mole fraction) [虚拟数据 SLE 解]",
        "scaler_note": "ckpt scaler buffer 为虚拟数据统计量；finetune 须用真实数据重算覆盖。",
        "ckpt_path": str(ckpt_path),
        "best_ckpt_path": str(best_ckpt.out_path),
        "best_epoch": best_ckpt.best_epoch,
        "best_train_loss": best_ckpt.best,
        "epoch_mean_losses": best_ckpt.epoch_means,
    }
    with open(_output_dir / "pretrain_meta.json", "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    logger.info(f"[pretrain] meta -> {_output_dir / 'pretrain_meta.json'}")
    return best_ckpt.out_path


if __name__ == "__main__":
    run_pretrain()