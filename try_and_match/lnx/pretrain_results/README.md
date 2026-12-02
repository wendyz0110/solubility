# Pretrain 运行说明（流式版）

用虚拟溶解度数据（COSMO-SAC 生成，868 万行）对 fastprop 溶解度模型做预训练，
产出一个 checkpoint 供后续 finetune 加载。

## 为什么用流式版

数据 868 万行 × 3226 描述符，一次性全部读进内存需要 240G+，会 OOM。
`pretrain_streaming.py` 改为【流式】：每个 batch 从分片实时读，内存峰值只有
几十 G（可调），不 OOM。训练逻辑、产物、checkpoint 与全量版等价。

## 目录结构

同一文件夹下：

```
.
├── pretrain_input/          # 44 个 part_*.parquet（训练数据）
├── pretrain_streaming.py    # 主脚本（跑这个）
├── classes.py               # 模型定义（被 import）
└── requirements.txt         # 依赖
```

脚本从同级 `pretrain_input/` 读数据，输出到同级自动创建的 `output/`。

## 环境

Linux + NVIDIA A800 (CUDA GPU)，Python 3.8~3.11。

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 应输出 True
```

torch 优先用平台预装的 CUDA 版本。

## 运行

```bash
python pretrain_streaming.py
```

**建议先冒烟**：把脚本里 `LIMIT_SHARDS = None` 改成 `2`、`MAX_EPOCHS = 50` 改成 `2`，
跑一遍确认能加载、loss 下降、ckpt 能存；再改回 `None` / `50` 跑正式。

## 内存 / 速度调节

脚本里 `BATCH_READ_SHARDS`（当前 4）= 第 2 趟每次读几个分片进内存。
- 内存紧张 → 调小（如 1~2）。
- 内存充裕、想更快 → 调大（如 8）。每 +1 约多占 ~3G。
128G 单账号配额下，4~8 都安全。

## 产物

在 `output/pretrain_<时间戳>/` 下：

- `pretrain_best.ckpt`  ← **finetune 用这个**（train loss 最低的 epoch）
- `pretrain.ckpt`         末尾 epoch 权重
- `pretrain_meta.json`    行数 / 超参 / epoch 等
- `pretrain_loss_curve.png`  loss 曲线

跑完把整个 `output/pretrain_<时间戳>/` 目录发回即可（ckpt 只有几十~百来 MB）。

## 注意

- loss 曲线里有 `logS`（值项）和 `dlogSdT`（温度梯度项）两条线；若梯度项明显
  压过值项，可能要调 `classes.py` 里 `_custom_loss` 的 `_scale_factor`（当前 10）。
- checkpoint 里的 scaler 是虚拟数据统计量；finetune 时须用真实数据重算覆盖。
