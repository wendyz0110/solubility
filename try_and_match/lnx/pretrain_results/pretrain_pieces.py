"""
pretrain_pieces.py - 分段式（流式）预训练，让 868 万虚拟数据在有限内存上跑完（不 OOM）。

为什么要流式
--------------------------------------------------------------------
  全量 load 版把 868 万行 x 3226 描述符一次性读进内存（~112GB / 峰值 240G+），撑爆内存必崩。
  流式版【不预先全 load】：训练时每个 batch 从磁盘分片实时读，内存里永远只有
  当前 batch（~200 条曲线 ≈ 2000 行 ≈ 25MB），算完即丢。全部数据仍逐 batch
  过一遍、逐 batch 累积更新权重——最终 checkpoint 与全量 load 版【等价】。

两趟设计（关键）
--------------------------------------------------------------------
  第 1 趟【只算 scaler 统计量】：流式扫所有分片，累积 mean/var（Welford/合并公式），
    只把描述符列分批读入，不同时持有全量。得到 solute/solvent/temp/target 的
    means & vars —— 这是 checkpoint 里 scaler buffer 的来源，finetune 要重算覆盖。
  第 2 趟【流式训练】：IterableDataset 按 (溶质,溶剂) 曲线分组，每 ~200 条曲线
    凑一个 batch（保证整条温度曲线不被拆开 -> Sobolev 梯度能算），标准化后喂模型。

Sobolev 梯度
--------------------------------------------------------------------
  梯度标签在【每个 batch 内部】按 (溶质,溶剂) 分组、有限差分现算（同 verify 脚本口径），
  因为整条曲线在同一 batch，所以能算。分组去 source、mask=none（已由 verify 支撑）。

产物：与旧 pretrain 完全一致的 checkpoint（fnn 权重 + scaler buffer + 超参）。

先冒烟：LIMIT_SHARDS=2 + MAX_EPOCHS=2，确认 loss 下降、ckpt 能存能读，再跑全量。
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
from torch.utils.data import IterableDataset, DataLoader

import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import TensorBoardLogger

from fastprop.defaults import ALL_2D, _init_loggers, init_logger

from classes import fastpropSolubility

logger = init_logger(__name__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# 配置
# =====================================================================
RANDOM_SEED = 3511

SHARD_DIR = Path("pretrain_input")
SHARD_GLOB = "part_*.parquet"
LIMIT_SHARDS = None            # 冒烟设 2；正式 None

MAX_EPOCHS = 50
OUTPUT_ROOT = Path("output")

CURVES_PER_BATCH = 200         # 每 batch 约 200 条曲线（≈2000 行）
BATCH_READ_SHARDS = 4          # 第2趟每次读几个分片进内存做曲线分组（内存/效率权衡）

USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"
GRADIENT_GROUP_KEYS = ["solvent_smiles", "solute_smiles"]
GRAD_MASK_MODE = "none"

SOLUTE_COLUMNS = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS = ["solvent_" + d for d in ALL_2D]
GROUP_META = ["solute_smiles", "solvent_smiles"]
N_DESC = len(ALL_2D)           # 1613


# =====================================================================
# 第 1 趟：流式算 scaler 统计量（不全 load）
# =====================================================================
class RunningStats:
    """在线累积 mean/var（按列），支持分批 update。"""
    def __init__(self, dim):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.M2 = np.zeros(dim, dtype=np.float64)

    def update(self, x):  # x: (rows, dim)
        x = np.asarray(x, dtype=np.float64)
        b = x.shape[0]
        if b == 0:
            return
        bmean = x.mean(axis=0)
        bvar = x.var(axis=0)
        delta = bmean - self.mean
        tot = self.n + b
        self.mean += delta * (b / tot)
        self.M2 += bvar * b + (delta ** 2) * (self.n * b / tot)
        self.n = tot

    def finalize(self):
        var = self.M2 / self.n if self.n > 0 else self.M2
        return (torch.tensor(self.mean, dtype=torch.float32),
                torch.tensor(var, dtype=torch.float32))


def compute_scalers(parts):
    """流式扫分片，算 solute/solvent/temp/target 的 means & vars。"""
    logger.info("[scaler] 第1趟：流式计算标准化统计量...")
    s_sol = RunningStats(N_DESC)
    s_solv = RunningStats(N_DESC)
    s_temp = RunningStats(1)
    s_tgt = RunningStats(1)
    for i, p in enumerate(parts):
        df = pd.read_parquet(p)
        s_sol.update(df[SOLUTE_COLUMNS].to_numpy(dtype=np.float64))
        s_solv.update(df[SOLVENT_COLUMNS].to_numpy(dtype=np.float64))
        s_temp.update(df[["temperature"]].to_numpy(dtype=np.float64))
        s_tgt.update(df[["logS"]].to_numpy(dtype=np.float64))
        logger.info(f"[scaler]   分片 {i+1}/{len(parts)}")
    return (s_sol.finalize(), s_solv.finalize(),
            s_temp.finalize(), s_tgt.finalize())


# =====================================================================
# 第 2 趟：曲线分组的流式 IterableDataset
# =====================================================================
def _standardize(x, mean, var):
    return (x - mean) / torch.sqrt(var + 1e-8)


def _grad_of_curve(y, T):
    """一条曲线的有限差分梯度（标准化空间），返回与输入等长的 list。"""
    if len(y) == 1 or len(np.unique(T)) < 2:
        return [np.nan] * len(y)
    order = np.argsort(T)
    unorder = np.argsort(order)
    g = np.gradient(np.asarray(y)[order], np.asarray(T)[order])
    return [g[i] for i in unorder]


class CurveStreamDataset(IterableDataset):
    """
    流式按曲线分组产出 batch。每次读入 BATCH_READ_SHARDS 个分片，
    按 (溶质,溶剂) 分组，每凑够 CURVES_PER_BATCH 条曲线 yield 一个 batch。
    保证整条曲线不被拆 -> Sobolev 梯度可算。
    """
    def __init__(self, parts, scalers, shuffle=True):
        super().__init__()
        self.parts = parts
        self.scalers = scalers
        self.shuffle = shuffle

    def __iter__(self):
        (sol_m, sol_v), (solv_m, solv_v), (t_m, t_v), (tgt_m, tgt_v) = self.scalers
        parts = list(self.parts)
        if self.shuffle:
            np.random.shuffle(parts)

        # 分批读分片（避免一次全load）
        for blk_start in range(0, len(parts), BATCH_READ_SHARDS):
            blk = parts[blk_start: blk_start + BATCH_READ_SHARDS]
            df = pd.concat([pd.read_parquet(p) for p in blk], ignore_index=True)

            # 按曲线分组
            groups = list(df.groupby(GROUP_META, sort=False))
            if self.shuffle:
                np.random.shuffle(groups)

            buf_rows = []      # 累积的行 DataFrame 片段
            n_curves = 0
            for _, g in groups:
                buf_rows.append(g)
                n_curves += 1
                if n_curves >= CURVES_PER_BATCH:
                    yield self._make_batch(pd.concat(buf_rows),
                                           sol_m, sol_v, solv_m, solv_v,
                                           t_m, t_v, tgt_m, tgt_v)
                    buf_rows = []
                    n_curves = 0
            if buf_rows:  # 尾批
                yield self._make_batch(pd.concat(buf_rows),
                                       sol_m, sol_v, solv_m, solv_v,
                                       t_m, t_v, tgt_m, tgt_v)

    def _make_batch(self, bdf, sol_m, sol_v, solv_m, solv_v, t_m, t_v, tgt_m, tgt_v):
        # 特征张量 + 标准化
        solute = torch.tensor(bdf[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
        solvent = torch.tensor(bdf[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)
        temp = torch.tensor(bdf["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
        tgt = torch.tensor(bdf["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)

        solute = _standardize(solute, sol_m, sol_v)
        solvent = _standardize(solvent, solv_m, solv_v)
        temp_s = _standardize(temp, t_m, t_v)
        tgt_s = _standardize(tgt, tgt_m, tgt_v)

        # 梯度标签：batch 内按曲线算（标准化空间）
        if USE_GRADIENT_LOSS:
            meta = bdf[GROUP_META].reset_index(drop=True)
            ys = tgt_s.numpy().ravel()
            Ts = temp_s.numpy().ravel()
            meta = meta.assign(_y=ys, _T=Ts, _i=np.arange(len(meta)))
            grad = np.full(len(meta), np.nan, dtype=np.float32)
            for _, gidx in meta.groupby(GROUP_META, sort=False).groups.items():
                idx = np.asarray(list(gidx))
                gvals = _grad_of_curve(ys[idx], Ts[idx])
                grad[idx] = gvals
            grad_t = torch.tensor(grad, dtype=torch.float32).unsqueeze(-1)
        else:
            grad_t = torch.zeros_like(tgt_s)

        # 返回和 classes.py SolubilityDataset.__getitem__ 相同的结构
        return (solute, solvent, temp_s), tgt_s, grad_t


def _identity_collate(x):
    # 每个 "样本" 已经是一个完整 batch（IterableDataset yield 的），不再堆叠
    return x[0]


# =====================================================================
# 回调（照抄旧版）
# =====================================================================
class LossHistory(pl.Callback):
    def __init__(self):
        super().__init__(); self.history = {}

    def on_train_epoch_end(self, trainer, pl_module):
        for key in ("train_mse_scaled_loss", "train_logS_scaled_loss", "train_dlogSdT_scaled_loss"):
            v = trainer.callback_metrics.get(key)
            if v is not None:
                self.history.setdefault(key, []).append(float(v))

    def save_plot(self, out_path):
        if not self.history:
            return
        plt.figure(figsize=(8, 5))
        for key, vals in self.history.items():
            plt.plot(range(1, len(vals) + 1), vals, marker=".", label=key)
        plt.xlabel("epoch"); plt.ylabel("scaled loss"); plt.title("Pretrain loss")
        plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(out_path, dpi=150); plt.close()
        logger.info(f"[plot] -> {out_path}")


class BestLossCheckpoint(pl.Callback):
    def __init__(self, out_path):
        super().__init__(); self.out_path = Path(out_path)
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
        m = float(np.mean(self._batch_losses))
        self.epoch_means.append(m)
        if m < self.best:
            self.best = m; self.best_epoch = int(trainer.current_epoch)
            trainer.save_checkpoint(self.out_path)
            logger.info(f"[best-ckpt] epoch {trainer.current_epoch} loss {m:.4f} -> {self.out_path}")


# =====================================================================
# 主流程
# =====================================================================
def run_pretrain():
    _output_dir = OUTPUT_ROOT / f"pretrain_{int(datetime.datetime.now(datetime.timezone.utc).timestamp())}"
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    parts = sorted(glob.glob(str(SHARD_DIR / SHARD_GLOB)))
    if not parts:
        raise SystemExit(f"[错误] {SHARD_DIR}/{SHARD_GLOB} 无分片")
    if LIMIT_SHARDS is not None:
        parts = parts[:LIMIT_SHARDS]
        logger.info(f"[冒烟] 只用前 {LIMIT_SHARDS} 个分片")
    logger.info(f"[pretrain] {len(parts)} 个分片")

    # ---- 第1趟：scaler ----
    scalers = compute_scalers(parts)
    (sol_m, sol_v), (solv_m, solv_v), (t_m, t_v), (tgt_m, tgt_v) = scalers
    logger.info(f"[scaler] target mean={tgt_m.item():.4f} var={tgt_v.item():.4f} | "
                f"temp mean={t_m.item():.4f} var={t_v.item():.4f}")

    # ---- 第2趟：流式训练 ----
    dataset = CurveStreamDataset(parts, scalers, shuffle=True)
    train_loader = DataLoader(dataset, batch_size=1, collate_fn=_identity_collate,
                              num_workers=0)

    model = fastpropSolubility(
        num_features=1613, learning_rate=0.0001,
        input_activation="clamp3", activation_fxn="leakyrelu",
        hidden_size=3000, num_layers=2,
        target_means=tgt_m, target_vars=tgt_v,
        solute_means=sol_m, solute_vars=sol_v,
        solvent_means=solv_m, solvent_vars=solv_v,
        temperature_means=t_m, temperature_vars=t_v,
    )

    tb = TensorBoardLogger(_output_dir, name="tensorboard_logs", default_hp_metric=False)
    loss_history = LossHistory()
    best_ckpt = BestLossCheckpoint(_output_dir / "pretrain_best.ckpt")
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS, enable_progress_bar=True, enable_model_summary=True,
        logger=tb, log_every_n_steps=10, enable_checkpointing=False,
        callbacks=[loss_history, best_ckpt],
    )

    from time import perf_counter
    t0 = perf_counter()
    trainer.fit(model, train_loader)
    logger.info(f"[pretrain] 用时 {datetime.timedelta(seconds=perf_counter()-t0)}")

    loss_history.save_plot(Path("pretrain_loss_curve.png"))
    loss_history.save_plot(_output_dir / "pretrain_loss_curve.png")

    ckpt_path = _output_dir / "pretrain.ckpt"
    trainer.save_checkpoint(ckpt_path)
    logger.info(f"[pretrain] 末尾 ckpt -> {ckpt_path}")
    logger.info(f"[pretrain] 最低-loss ckpt (epoch {best_ckpt.best_epoch}, "
                f"loss {best_ckpt.best:.4f}) -> {best_ckpt.out_path}  ← finetune 用这个")

    meta = {
        "shard_dir": str(SHARD_DIR), "n_shards": len(parts),
        "curves_per_batch": CURVES_PER_BATCH,
        "max_epochs": MAX_EPOCHS,
        "use_gradient_loss": USE_GRADIENT_LOSS,
        "gradient_group_keys": GRADIENT_GROUP_KEYS, "grad_mask_mode": GRAD_MASK_MODE,
        "random_seed": RANDOM_SEED,
        "model_hparams": {"num_features": 1613, "learning_rate": 0.0001,
                          "input_activation": "clamp3", "activation_fxn": "leakyrelu",
                          "hidden_size": 3000, "num_layers": 2},
        "target_unit": "ln(mole fraction) [虚拟数据 SLE 解]",
        "scaler_note": "ckpt scaler buffer 为虚拟数据统计量；finetune 须用真实数据重算覆盖。",
        "ckpt_path": str(ckpt_path), "best_ckpt_path": str(best_ckpt.out_path),
        "best_epoch": best_ckpt.best_epoch, "best_train_loss": best_ckpt.best,
        "epoch_mean_losses": best_ckpt.epoch_means,
    }
    with open(_output_dir / "pretrain_meta.json", "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    logger.info(f"[pretrain] meta -> {_output_dir/'pretrain_meta.json'}")
    return best_ckpt.out_path


if __name__ == "__main__":
    run_pretrain()
