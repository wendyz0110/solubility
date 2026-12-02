"""
pretrain.py - 用虚拟数据（COSMO-SAC 生成）做一次【全量预训练】，产出 pretrain checkpoint

与 train.py（CV 评估脚本）的关系
--------------------------------------------------------------------
  - 模型结构：完全复用 classes.py 的 fastpropSolubility，一行不改（照抄 baseline）
  - [去掉 CV]：不做 GroupKFold、不切 val/test、不逐折评估、不算 mean±std
  - 只做一次「全量虚拟数据」训练：
        scaler 用【全量】算 -> 全量标准化 -> 全量喂进一个 dataloader
        -> 跑固定 MAX_EPOCHS -> 存权重
  - 温度梯度 loss：沿用 train.py 的 compute_gradient_labels，但针对虚拟数据做了两处调整
    （分组去 source、mask 关掉；理由见下）

与 baseline 有意的两处差异（都由虚拟数据的 gradient verification 支撑）
--------------------------------------------------------------------
  [差异 1] 梯度分组去 source
    baseline（真实数据）按 (source, solvent, solute) 分组，是为避免【跨实验室系统偏差】
    污染有限差分斜率。虚拟数据每个点由【同一套 COSMO-SAC 物理】解出，无实验室、无标定偏差；
    parquet 里的 source 是 merge 描述符时从 BigSolDB 继承的“假来源”，按它分组只会把本该
    是一条的虚拟曲线切碎（凭空造假单点、把密网格拆稀）。
    => GRADIENT_GROUP_KEYS = ["solvent_smiles", "solute_smiles"]（source 列保留、只是忽略）。

  [差异 2] 不做统计分位 mask（GRAD_MASK_MODE = "none"）
    baseline 用 |grad| 的 0.999 分位切极端值，目的是切【实验测量噪声】放大的伪斜率。
    虚拟数据的 gradient verification（virtual_fastprop.parquet）显示：
      - 负梯度 0.00%（解析曲线严格单调，无 sign 噪声）
      - 极端梯度仅 0.10%，其中 32% 落在曲线端点（近熔点合法陡升，非噪声）
      - 物理梯度 99.9 分位仅 0.13，无爆炸值；标准化换算系数 7.24 与实测吻合
    => 无噪声可切；盲套 0.999 分位只会删掉物理真实的最陡斜率（近熔点信号），纯损失信号。
       边界/物理有效性问题在【上游】用 sle_converged / T<=pTm-buffer 守卫过滤，不在此按数值切。

产物
--------------------------------------------------------------------
  - pretrain checkpoint（Lightning .ckpt）：含 fnn 权重 + scaler buffer + 超参
  - 一个 pretrain_meta.json：记录行数/超参/epoch/梯度开关/分组键/mask模式，便于审计

给 finetune 脚本的提醒（重要，别踩坑）
--------------------------------------------------------------------
  这个 ckpt 里的 scaler buffer（solute/solvent/temperature/target 的 means & vars）
  是【虚拟数据】的统计量。finetune 在真实数据上时：
    - 网络权重（self.fnn 等）从这里加载 -> 这是 pretrain 的价值所在
    - scaler buffer 必须用【真实训练数据】重算并覆盖，绝不能沿用虚拟数据的统计量
  推荐做法：finetune 先按真实数据重算 scaler、构造带真实 buffer 的新模型实例，
  再用 load_state_dict(strict=False) 只把网络层权重灌进去（或加载后立即覆盖 buffer）。

冒烟测试建议：MAX_EPOCHS 临时设 2~3，确认 loss 正常下降、ckpt 能存能读，再跑正式预训练。
"""

import os
import json
import datetime
import logging
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pytorch_lightning as pl                       # 和 fastprop 内部同一 lightning 命名空间
from pytorch_lightning import seed_everything
from pytorch_lightning.loggers import TensorBoardLogger

from fastprop.data import fastpropDataLoader, standard_scale
from fastprop.defaults import ALL_2D, _init_loggers, init_logger

from classes import SolubilityDataset, fastpropSolubility

logger = init_logger(__name__)


# =====================================================================
# [PLOT] 逐 epoch 收集 train loss，训练结束画曲线（只新增，不改训练逻辑）
# =====================================================================
import matplotlib
matplotlib.use("Agg")   # 无显示环境也能存图
import matplotlib.pyplot as plt


class LossHistory(pl.Callback):
    """逐 epoch 收集 train 侧的三个 loss 分项（存在哪个收哪个）。"""
    def __init__(self):
        super().__init__()
        self.history = {}   # key -> list[float]（按 epoch）

    def on_train_epoch_end(self, trainer, pl_module):
        for key in ("train_mse_scaled_loss", "train_logS_scaled_loss", "train_dlogSdT_scaled_loss"):
            v = trainer.callback_metrics.get(key)
            if v is not None:
                self.history.setdefault(key, []).append(float(v))

    def save_plot(self, out_path):
        if not self.history:
            logger.warning("[plot] 没收集到任何 loss，跳过画图")
            return
        plt.figure(figsize=(8, 5))
        for key, vals in self.history.items():
            plt.plot(range(1, len(vals) + 1), vals, marker=".", label=key)
        plt.xlabel("epoch")
        plt.ylabel("scaled loss")
        plt.title("Pretrain train loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        logger.info(f"[plot] loss 曲线已保存 -> {out_path}")


class BestLossCheckpoint(pl.Callback):
    """按【每个 epoch 的 total loss 均值】存最低点 checkpoint（机制保证不停在尖峰上）。

    不改 classes.py：直接累加每个 batch 的 training_step 返回 loss，epoch 末取均值。
    比读 callback_metrics 的 last-step 值更稳（那是最后一个 batch 的瞬时值）。
    trainer.save_checkpoint 手动调用，不依赖 enable_checkpointing。
    """
    def __init__(self, out_path):
        super().__init__()
        self.out_path = Path(out_path)
        self.best = float("inf")
        self.best_epoch = -1
        self.epoch_means = []          # 逐 epoch total loss 均值（也可入图）
        self._batch_losses = []

    def on_train_epoch_start(self, trainer, pl_module):
        self._batch_losses = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, *args, **kwargs):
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
            logger.info(f"[best-ckpt] epoch {trainer.current_epoch} 新最低 train loss "
                        f"{epoch_loss:.4f} -> {self.out_path}")


# =====================================================================
# 配置区
# =====================================================================
RANDOM_SEED = 3511                # 与 baseline 一致，固定随机性

# 虚拟数据 parquet（分支一：描述符抄自 bigsoldb_dedup.parquet，schema 完全一致；
# logS 列存的是 log10(mol/L) 单位的“虚拟溶解度”，与 BigSolDB LogS(mol/L) 同口径）
PRETRAIN_FPATH = Path("../virtual_data/virtual_fastprop_logS.parquet")   # build_virtual_training_data.py 的产物

MAX_EPOCHS = 50                   # 无 val 集 -> 无早停，跑满这个 epoch 数（先 50，看 loss 曲线再上下调）

# 产物落点：和 baseline 一样，产物落到上一级目录，保持代码目录干净
OUTPUT_ROOT = Path("output")

# ---------------------------------------------------------------------
# Sobolev / 温度梯度 loss 开关（照抄 baseline：当前 True）
#   classes.py 的 _loss 读环境变量 DISABLE_CUSTOM_LOSS 决定走纯 MSE 还是带梯度版本。
#   这里显式写死，避免依赖命令行 / 避免忘记设置。
# ---------------------------------------------------------------------
USE_GRADIENT_LOSS = True
os.environ["DISABLE_CUSTOM_LOSS"] = "0" if USE_GRADIENT_LOSS else "1"

# [GRAD][差异 1] 梯度分组键：虚拟数据【去 source】，按 (solvent, solute) 定义一条曲线。
GRADIENT_GROUP_KEYS = ["solvent_smiles", "solute_smiles"]

# [GRAD][差异 2] mask 策略：虚拟数据【无测量噪声】-> 默认不做统计分位 mask。
#   verification 依据见文件头“差异 2”。如需还原 baseline 行为，把 GRAD_MASK_MODE 设成 "quantile"。
GRAD_MASK_MODE = "none"           # "none"(虚拟, 推荐) | "quantile"(还原 baseline 行为)
GRAD_MASK_QUANTILE = 0.999        # 仅当 GRAD_MASK_MODE == "quantile" 时生效

# 描述符列名：1613 个描述符分别加 solute_ / solvent_ 前缀（和 parquet 列名对齐）
SOLUTE_COLUMNS: list[str] = ["solute_" + d for d in ALL_2D]
SOLVENT_COLUMNS: list[str] = ["solvent_" + d for d in ALL_2D]


# =====================================================================
# [GRAD] Sobolev 温度梯度标签构造（虚拟数据版）
#
# 与 train.py 同名函数的两处差异：
#   (1) 分组键 = GRADIENT_GROUP_KEYS（去 source）
#   (2) GRAD_MASK_MODE == "none" 时不做统计分位 mask（无噪声可切）
#
# TODO 路标（回头再做）：
#   虚拟数据温度网格加密后（~4K 规则间距），有限差分逼近更准；若将来发现极窄 ΔT 导致
#   数值放大，正确的保险是【上游最小 ΔT 守卫】+ sle_converged 过滤，而非在此按梯度大小切。
# =====================================================================
def compute_gradient_labels(metadata_df, scaled_logS, scaled_temp, mask_basis_idx):
    """
    在【标准化空间】构造 dlogS/dT 标签。

    与 train.py 中同名函数的差异：
      - 按 GRADIENT_GROUP_KEYS = (solvent_smiles, solute_smiles) 分组，【不含 source】
      - GRAD_MASK_MODE == "none" 时，只保留单点组的 NaN，不做统计分位 mask

    参数
    ----
    metadata_df   : 至少含 solvent_smiles / solute_smiles 两列，行序与全量 df 对齐
    scaled_logS   : 已标准化的 logS，1D numpy（长度 = 全量行数）
    scaled_temp   : 已标准化的温度，1D numpy（长度 = 全量行数）
    mask_basis_idx: 仅 GRAD_MASK_MODE=="quantile" 时用来定阈值的行索引子集
                    （预训练无 CV 折 -> 传全量 np.arange(n)）；"none" 模式下忽略。

    返回
    ----
    grads : (N, 1) float32 numpy，被 mask 或无法计算处为 NaN；训练时 _custom_loss 用 nanmean 忽略。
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

    grouped = tgrads.groupby(GRADIENT_GROUP_KEYS)[
        ["logS", "temperature", "source_index"]
    ].aggregate(list)
    grouped["grad"] = grouped.apply(_grad_of_group, axis=1)
    exploded = grouped.explode(["grad", "source_index"]).sort_values("source_index")
    grads = exploded["grad"].to_numpy(dtype=np.float32)

    # 单点组已在 _grad_of_group 里记为 NaN。下面只处理“额外”的统计 mask。
    if GRAD_MASK_MODE == "quantile":
        # baseline 行为：按 mask_basis_idx 子集的 |grad| 分位切极端值（真实数据用来切噪声）
        basis_grads = grads[mask_basis_idx]
        finite_basis = basis_grads[np.isfinite(basis_grads)]
        thr = np.quantile(np.abs(finite_basis), GRAD_MASK_QUANTILE)
        grads[np.abs(grads) >= thr] = np.nan
        _mask_desc = f"quantile |grad|>={GRAD_MASK_QUANTILE:.1%}分位({thr:.3f})"
    elif GRAD_MASK_MODE == "none":
        # 虚拟默认：无噪声 -> 不做统计 mask，只保留单点组的 NaN
        _mask_desc = "none (仅单点组=NaN)"
    else:
        raise ValueError(f"未知 GRAD_MASK_MODE: {GRAD_MASK_MODE!r}（应为 'none' 或 'quantile'）")

    n_curves = int(grouped.shape[0])
    n_singleton = int(sum(len(v) == 1 for v in grouped["logS"]))
    n_nan = int(np.isnan(grads).sum())
    n_neg = int(np.nansum(grads < 0))
    logger.info(f"[grad] 分组键={GRADIENT_GROUP_KEYS} | 曲线数 {n_curves}（单点 {n_singleton}）")
    logger.info(f"[grad] mask={_mask_desc} | NaN {n_nan}/{n} ({n_nan/n:.1%}) | 负梯度 {n_neg}")

    return grads.reshape(-1, 1)


# =====================================================================
# 主流程：一次全量预训练
# =====================================================================
def run_pretrain():
    _output_dir = OUTPUT_ROOT / f"pretrain_{int(datetime.datetime.now(datetime.UTC).timestamp())}"
    os.makedirs(_output_dir, exist_ok=True)
    _init_loggers(_output_dir)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    seed_everything(RANDOM_SEED)

    # ---- 加载虚拟数据 ----
    df = pd.read_parquet(PRETRAIN_FPATH)
    logger.info(f"[pretrain] Loaded {len(df)} virtual rows, "
                f"{df['solute_smiles'].nunique()} solutes, {df['solvent_smiles'].nunique()} solvents.")

    # [FIX] 与 baseline 同：pyarrow 后端的 string 列转成普通 object，避免下游花式索引报错。
    #   虚拟侧不依赖 source（梯度按 solute/solvent 分组），source 存在就一并转、不存在也不报错。
    _obj_cols = ["solute_smiles", "solvent_smiles"]
    if "source" in df.columns:
        _obj_cols.append("source")
    for _col in _obj_cols:
        df[_col] = df[_col].astype("object")

    # 梯度分组只需要 solute/solvent 两列（不含 source）
    metadata_df = df[["solute_smiles", "solvent_smiles"]].reset_index(drop=True)

    # ---- 全量张量 ----
    solubilities = torch.tensor(df["logS"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    temperatures = torch.tensor(df["temperature"].to_numpy(), dtype=torch.float32).unsqueeze(-1)
    solute_features = torch.tensor(df[SOLUTE_COLUMNS].to_numpy(), dtype=torch.float32)
    solvent_features = torch.tensor(df[SOLVENT_COLUMNS].to_numpy(), dtype=torch.float32)

    n = len(df)
    all_idx = np.arange(n)

    # ---- 标准化：全量算 scaler，全量套用（无 train/val/test 之分）----
    #      与 baseline 每折的缩放方式完全一致，只是这里“训练集=全量”。
    solute_features, solute_means, solute_vars = standard_scale(solute_features)
    solvent_features, solvent_means, solvent_vars = standard_scale(solvent_features)
    temperatures, temp_means, temp_vars = standard_scale(temperatures)
    solubilities, sol_means, sol_vars = standard_scale(solubilities)

    # ---- 梯度标签（分组去 source；mask 模式见 GRAD_MASK_MODE）----
    if USE_GRADIENT_LOSS:
        grad_np = compute_gradient_labels(
            metadata_df,
            solubilities.numpy(),   # 已标准化 logS
            temperatures.numpy(),   # 已标准化温度
            all_idx,                # 无 CV 折 -> 全量当 mask 基准（"none" 模式下不使用）
        )
        grad_labels = torch.tensor(grad_np, dtype=torch.float32)
    else:
        grad_labels = torch.zeros_like(solubilities)  # 纯 MSE 时占位，_plain_loss 不看它

    # ---- 单一 dataloader：全量、shuffle（batch_size 与 baseline train 一致）----
    train_dataloader = fastpropDataLoader(
        SolubilityDataset(
            solute_features, solvent_features, temperatures, solubilities, grad_labels,
        ),
        batch_size=256, shuffle=True,
    )

    # ---- 实例化模型（类 + 超参与 baseline 折内实例化逐项对齐）----
    #      scaler buffer 用【虚拟数据全量】的统计量；finetune 时须用真实数据重算并覆盖。
    model = fastpropSolubility(
        num_features=1613,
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

    # ---- 训练器：无 val / 无 test / 无早停；结束时手动存 ckpt ----
    tensorboard_logger = TensorBoardLogger(_output_dir, name="tensorboard_logs", default_hp_metric=False)
    loss_history = LossHistory()   # [PLOT] 逐 epoch 收集 loss
    best_ckpt = BestLossCheckpoint(_output_dir / "pretrain_best.ckpt")  # 存 total loss 最低 epoch
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        enable_progress_bar=True,
        enable_model_summary=True,
        logger=tensorboard_logger,
        log_every_n_steps=1,
        enable_checkpointing=False,   # 不按 val 指标存 -> 关掉自动 checkpoint，末尾手动存
        callbacks=[loss_history, best_ckpt],
    )

    from time import perf_counter
    t0 = perf_counter()
    trainer.fit(model, train_dataloader)   # 只传 train loader -> Lightning 自动跳过 validation
    logger.info(f"[pretrain] 训练用时 {datetime.timedelta(seconds=perf_counter() - t0)}")

    # [PLOT] 存 loss 曲线：当前目录一份 + 输出目录一份（便于归档）
    loss_history.save_plot(Path("pretrain_loss_curve.png"))
    loss_history.save_plot(_output_dir / "pretrain_loss_curve.png")

    # ---- 保存 pretrain checkpoint（Lightning 格式：权重 + buffer + 超参）----
    # 末尾 epoch 的权重（可能停在尖峰上，仅作存档）
    ckpt_path = _output_dir / "pretrain.ckpt"
    trainer.save_checkpoint(ckpt_path)
    best_ckpt_path = best_ckpt.out_path
    logger.info(f"[pretrain] 末尾 checkpoint -> {ckpt_path}")
    logger.info(f"[pretrain] 最低-loss checkpoint (epoch {best_ckpt.best_epoch}, "
                f"loss {best_ckpt.best:.4f}) -> {best_ckpt_path}  ← finetune 用这个")

    # ---- 附带元信息，便于审计 / finetune 加载时对齐 ----
    meta = {
        "pretrain_fpath": str(PRETRAIN_FPATH),
        "n_rows": int(n),
        "n_solutes": int(df["solute_smiles"].nunique()),
        "n_solvents": int(df["solvent_smiles"].nunique()),
        "max_epochs": MAX_EPOCHS,
        "use_gradient_loss": USE_GRADIENT_LOSS,
        "gradient_group_keys": GRADIENT_GROUP_KEYS,   # 虚拟侧去 source 的分组决策
        "grad_mask_mode": GRAD_MASK_MODE,             # 虚拟侧 mask 决策（"none"）
        "grad_mask_quantile": GRAD_MASK_QUANTILE if GRAD_MASK_MODE == "quantile" else None,
        "random_seed": RANDOM_SEED,
        "model_hparams": {
            "num_features": 1613, "learning_rate": 0.0001,
            "input_activation": "clamp3", "activation_fxn": "leakyrelu",
            "hidden_size": 3000, "num_layers": 2,
        },
        "target_unit": "log10(mol/L) (分支一, 与 BigSolDB LogS(mol/L) 同口径, 公式A)",
        "scaler_note": "ckpt 内 scaler buffer 为【虚拟数据】统计量；finetune 须用真实数据重算并覆盖。",
        "ckpt_path": str(ckpt_path),
        "best_ckpt_path": str(best_ckpt_path),        # ← finetune 用这个（total loss 最低 epoch）
        "best_epoch": best_ckpt.best_epoch,
        "best_train_loss": best_ckpt.best,
        "epoch_mean_losses": best_ckpt.epoch_means,   # 逐 epoch total loss 均值，便于复查
    }
    meta_path = _output_dir / "pretrain_meta.json"
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    logger.info(f"[pretrain] 元信息已保存 -> {meta_path}")

    return best_ckpt_path


if __name__ == "__main__":
    run_pretrain()