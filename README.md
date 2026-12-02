# 溶解度预测：用 COSMO-SAC 虚拟数据预训练

本项目想回答一个问题：**先用物理模型（COSMO-SAC + SLE）生成的大规模虚拟溶解度数据做预训练，再在真实实验数据上微调，能不能比直接用真实数据从头训练的模型更好，特别是对没见过的溶质。**

- 模型：FASTSOLV / fastprop 风格的 MLP。输入是溶质和溶剂的 Mordred 2D 描述符（各 1613 个）加温度，Sobolev loss 同时监督 ln(x) 和 d ln(x)/dT。
- 真实数据：BigSolDB v2.1（去重后 74,595 行，约 1,004 个溶质、166 个溶剂）。
- 外部测试：SolProp（mole fraction 子集，4,360 行）。
- 目标单位：**ln(摩尔分数)**。为了兼容代码，parquet 里这一列仍然叫 `logS`。

> 仓库里文件夹很多，是因为每次实验都复制一份代码再改一小部分。**接手只需要看下面"当前主线"一节列出的文件。** 其他文件夹是历史实验，看结论就够了。

---

## 1. 当前状态（一句话版）

最后一轮把虚拟数据扩充到了 **957 溶质 × 948 溶剂 × 10 个温度点 ≈ 868 万行**。数据已全部生成，但**在 A800 上的预训练失败了（loss 全是 NaN）**，微调脚本也还没写。接手要做的是：**修好预训练 → 写 ln(x) 微调 → 和 baseline 对比。**

---

## 2. 当前主线：从这里开始看

### 2.1 流程总览

```
① 溶质池 + 溶剂池
② 配对 → 溶剂沸点 → 温度扩充
③ COSMO-SAC SLE 求解（≈30 小时）
④ Mordred 描述符 → 44 个分片
⑤ 流式预训练                  ← ❌ 卡在这里
⑥ 在 BigSolDB 上微调（ln x）   ← ❌ 脚本是空的
⑦ SolProp 外部评估，和 baseline 对比
```

| 步骤 | 脚本 | 输入 → 输出 | 状态 |
|---|---|---|---|
| ① 溶质池 | `virtual_data_expansion_998/solute_prop_2.py` | BigSolDB + SolProp → `solute_props.csv`（957 个溶质，含预测的 Tm、Hfus） | ✅ |
| ① 溶剂池 | `virtual_data_expansion_998/solvent_clean.py` | `data/unified_molecular_data.csv` → `data/solvent_expansion.csv`（948 个溶剂） | ✅ |
| ② 配对 | `virtual_data_expansion_998/build_pairs.py` | → `sle_pairs.csv`（90.7 万对） | ✅ |
| ② 溶剂沸点 | `virtual_data_expansion_998/boiling_point_model/solvent_boiling.py` | 在 `sle_pairs.csv` 里加一列 `solvent_Tboil_K`（Wagner 蒸汽压模型） | ✅ |
| ② 温度扩充 | `virtual_data_expansion_998/add_temperature.py` | → `sle_input_expanded.parquet`（每对 10 个点，步长 5K，Tmax = min(0.98·Tm, 0.98·Tb)） | ✅ |
| ③ SLE 求解 | `virtual_data_expansion_998/sle_core.py` + `generate_pSol_parallel.py`（单进程版是 `generate_pSol.py`） | → `virtual_output/virtual_solubility_results.parquet` | ✅ 868 万行收敛 |
| ④ 描述符 | `virtual_data_expansion_998/build_virtual_training_data.py` | → `pretrain_input/part_*.parquet`（44 个分片） | ✅ |
| ⑤ 预训练 | `pretrain_share_result/pretrain_pieces.py` + `classes.py` | 分片 → `output/pretrain_<时间戳>/pretrain_best.ckpt` | ❌ 见 3.1 |
| ⑥ 微调 | `try_and_match/lnx/baseline_replicate/finetune.py` | — | ❌ 文件为空，见 3.2 |
| ⑦ 外部评估 | `try_and_match/lnx/baseline_replicate/test_only.py` | ckpt 目录 + `solprop_lnx_test.parquet` → 指标 CSV | ✅ |

所有脚本都**在脚本所在目录下运行**（`cd` 进去再 `python xxx.py`）。配置写在脚本开头的大写变量里，没有命令行参数。

### 2.2 对比基准：ln(x) baseline（已完成）

直接在 BigSolDB 上从头训练，作为预训练+微调的对照组。

| 实验 | 脚本 | 结果目录 | 指标（ln 单位） |
|---|---|---|---|
| 内部测试（溶质级 80/20，4 个 replicate） | `train_test_baseline.py` | `try_and_match/lnx/output/lnx_train_test_1786955631/` | RMSE **1.936 ± 0.095**，R² 0.38 |
| 全量训练 + SolProp 外部测试 | `train_only.py` → `test_only.py` | `try_and_match/lnx/output/lnx_train_1787036511/`、`solprop_lnx_metrics.csv` | SolProp RMSE **1.939**，Pearson r 0.617 |

> ⚠️ `lnx_train_1787036511` 的 4 个模型里，`repetition-1` 在第 0 个 epoch 验证 loss 就最低，之后触发了早停，基本没怎么训练。它被平均进 SolProp 的预测里，可能把 baseline 拉低了一点。做对比时可以考虑重训这一个，或者只用另外 3 个。

微调后的结果要和这两行比，而且**必须用相同的划分**：split JSON 已经在对应目录里。

---

## 3. 接手要做的事

### 3.1 修好预训练（第 ⑤ 步）

9 月 15 日在 A800 上跑完了 50 个 epoch（12 小时 50 分），但 `pretrain_meta.json` 里**每个 epoch 的平均 loss 都是 NaN**，`best_epoch = -1`，所以产出的 checkpoint 不能用。log 是 `pretrain_share_result/log-0915`。

**最可疑的原因：流式版没有处理 NaN/inf。**

- 原来能正常工作的非流式版（`try_and_match/lnx/baseline_replicate/pretrain.py`）用的是 fastprop 的 `standard_scale`。它会用 `nanmean` 算均值，把 NaN 填成列均值，缩放后再用 `nan_to_num` 把 NaN/inf 置零。
- 流式版 `pretrain_pieces.py` 为了省内存，自己写了 `RunningStats` 和 `_standardize`，**这两步都没有处理 NaN/inf**：只要某列有一个 NaN，这一列的均值就是 NaN。
- 虚拟数据生成时（`build_virtual_training_data.py`）也没有对 Mordred 描述符做 fillna，也没有套用 `benchmark_fastsolv/data_cleaning/drop_cols.txt` 那份 drop list。

另外，loss 曲线上 logS 项和总 loss 一直没有画出来，只有梯度项零星出现（最高到 737），说明 NaN 是从输入或预测里来的，**不只是** `scale_factor=10` 太大的问题。

**建议步骤：**

1. 抽几个分片检查：`solute_*`、`solvent_*`、`temperature`、`logS` 里有没有 NaN/inf。
2. 在 `RunningStats.update` 和 `_standardize` 里补上和 fastprop `standard_scale` 一样的处理：nanmean、NaN 填均值、缩放后 `nan_to_num(posinf=0, neginf=0)`。
3. 冒烟测试：`LIMIT_SHARDS = 2`、`MAX_EPOCHS = 2`。确认 logS 项和梯度项都是有限值、loss 在下降，并且 `pretrain_best.ckpt` 能存下来。
4. 再看梯度项和值项的比例。新数据的标准化换算系数是 16.96（旧数据是 7.24），如果梯度项明显压过值项，就调小 `classes.py` 里 `_custom_loss` 的 `_scale_factor`。还有一个怀疑点：新的温度网格（Tmax−45K，不设下限）里有一些很低温的外推点。
5. 正式跑（`LIMIT_SHARDS = None`、`MAX_EPOCHS = 50`）。8 GB 内存的笔记本跑不动，需要大内存 GPU 机器；运行说明见 `pretrain_share_result/README.md`。

> 注：`pretrain_share_result/README.md` 里写的脚本名是 `pretrain_streaming.py`，实际文件叫 `pretrain_pieces.py`。

### 3.2 写 ln(x) 微调（第 ⑥ 步）

`try_and_match/lnx/baseline_replicate/finetune.py` 目前是空文件。**模板**是 logS 分支跑通过的 `try_and_match/logS/baseline_replicate/finetune.py`，它做了三件事：

- 从 baseline 存下的 split JSON 读回划分，保证和 baseline 用同样的折；
- 每个 replicate 先用**真实数据**重算 scaler 来构建模型，再从预训练 ckpt 只加载网络权重 `fnn.*`。scaler buffer 按 `SCALER_BUFFER_KEYS` 剔除，不能用虚拟数据的统计量；
- 只训练、存 4 个 ckpt，评估交给单独的测试脚本。

改成 ln(x) 版需要：

- target 改成 `np.log(df["Solubility(mole_fraction)"])`，和 `train_only.py` 的 `[LNX-1]` 保持一致；
- `SPLITS_DIR` 指向 `../output/lnx_train_1787036511`；
- `PRETRAIN_CKPT` 指向 3.1 跑出来的 `pretrain_best.ckpt`；
- 检查日志里的 `[FT-2] 从 ... 迁移 N 个权重张量；保留真实数据 scaler（跳过 K 个 buffer）`，K 必须大于 0。

然后把 `test_only.py` 的 `CHECKPOINT_DIR` 指向微调输出目录，跑 SolProp，和 baseline 的 1.939 比较。如果还想在内部测试上对比，就按同样的思路，对照 `train_test_baseline.py` 和 `lnx_train_test_1786955631` 的划分来做。

### 3.3 下一轮：接入 21,797 个新溶质（还没开始）

根目录的 `sigma_to_compute_results.csv` 里有 **21,797 个新溶质的 sigma profile，已经全部算完**（3 个失败）。它们来自 47k 熔点数据集，按 Tm > 298 K 和 MW 的中间 50% 筛选，筛选脚本在 `virtual_data_expansion_998/Tm_47k/`。**这批数据目前没有任何下游脚本在用。**

它的意义：现在的虚拟数据用的是 BigSolDB/SolProp 自己的溶质，存在结构性泄漏。之前 logS 分支的实验正是因此出现了内部验证提升、外部测试没有提升的结果。用 BigSolDB 以外的溶质生成虚拟数据，可以从根本上避开这个问题。

要接入的话，大致是：

1. 用 Tm/Hfus 子模型（`virtual_data_expansion_998/submodels/`）给新溶质补上 pTm、pHfus；
2. 在 `generate_pSol.py` 的 sigma 查找表里加上这个文件；
3. 和现有 948 个溶剂配对（溶剂沸点直接复用 `sle_pairs.csv` 里的值）；
4. 沿 ②–⑤ 再走一遍。

**注意：数据量会是现在的 20 倍以上，要先想清楚抽样策略和算力。** 同时要补一个完整的泄漏过滤，把 SolProp 和 Leeds 评估集里出现的溶质从新溶质池里去掉。

---

## 4. 已完成的历史实验（看结论即可）

| 文件夹 | 内容 | 结论 |
|---|---|---|
| `benchmark_fastsolv/` | 最早复现 FASTSOLV 论文、HPO、第一版虚拟数据的预训练和微调（5 折交叉验证） | HPO 找不出显著更好的配置，因此采用论文原参数（lr 1e-4、hidden 3000、2 层、clamp3、leakyrelu）。描述符清洗的 drop list 在 `data_cleaning/` |
| `pretrain_data/` | 第一版虚拟数据（约 7 万行，只用 BigSolDB 已有的溶质-溶剂对）及 sigma profile 计算 | 打通了 SLE 求解和预训练的流程 |
| `T_expansion/` | 给第一版虚拟数据扩充温度点 | 被 998 这一轮取代 |
| `try_and_match/logS/` | log10(mol/L) 单位下的 baseline 与预训练+微调对照（4 个 replicate） | 内部验证 RMSE 0.861 → **0.796**（4/4 个 replicate 都有提升）；但外部测试**没有提升**（SolProp 0.842 → 0.844，Leeds 0.892 → 0.892）。原因是虚拟数据包含了验证集的溶质（结构性泄漏）。baseline 本身复现了论文水平（论文：SolProp 0.83、Leeds 0.95） |
| `try_and_match/lnx/` | 改用 ln(x) 单位；baseline 结果见 2.2 | **当前主线的一部分** |

其他文件：

- `cosmo_sac/`：COSMO-SAC 原始 notebook 和一份 chemprop_VP，和 `virtual_data_expansion_998/boiling_point_model/` 重复，以后者为准。
- `try_and_match/lnx/pretrain_results/`：和 `pretrain_share_result/` 内容完全一样。
- `暂时没用/`：可以忽略。
- `solubility模型技术概要.docx`：技术概要文档。

---

## 5. 数据与权重获取

模型权重和大数据文件没有放进 git，**请联系作者通过微信获取**以下压缩包。这些包是按仓库内的相对路径打的，**在仓库根目录解压后，文件会自动落到脚本期望的位置**。

| 压缩包 | 大小 | 内容 | 用途 |
|---|---|---|---|
| `1_baseline_ckpts.tar` | 856 MB | `try_and_match/lnx/output/lnx_train_1787036511/checkpoints/`（4 个 ckpt） | ln(x) baseline，对比基准 |
| `2_data.tar` | 47 MB | `try_and_match/data/bigsoldb_dedup.parquet`、`solprop_lnx_test.parquet` | 微调训练集、外部测试集 |
| `3_pretrain_input.tar.part_aa` / `_ab` / `_ac` | 900 + 900 + 56 MB | `pretrain_share_result/pretrain_input/`（44 个分片） | 预训练数据（第 ⑤ 步直接用） |
| `4_virtual_raw.tar` | 394 MB | `virtual_output/virtual_solubility_results.parquet`、`sle_pairs.csv`、`sle_input_expanded.parquet`、沸点模型权重 `saved_models/` | 在数据层面修 NaN 时从第 ④ 步重跑；下一轮复用溶剂沸点 |
| `SHA256SUMS.txt` | — | 校验码 | |

```bash
cd solubility                                   # 仓库根目录
shasum -a 256 -c /path/to/SHA256SUMS.txt        # 先校验
tar -xf /path/to/1_baseline_ckpts.tar
tar -xf /path/to/2_data.tar
cat /path/to/3_pretrain_input.tar.part_* | tar -xf -
tar -xf /path/to/4_virtual_raw.tar
```

没有分享的：`benchmark_fastsolv/` 和 `try_and_match/logS/` 下的历史 ckpt，以及 9 月 15 日那次无效的预训练 ckpt。需要的话可以重新训练。

---

## 6. 环境

- `environment.yml`：作者本地的 conda 环境（macOS，Python 3.11），在 Linux 上可能要删掉版本号后的 build 字符串。
- `pretrain_share_result/requirements.txt`：在 Linux GPU 上跑预训练用的最小依赖（fastprop 1.2.2、pytorch-lightning、rdkit、mordredcommunity 等）。
- 沸点模型依赖仓库里自带的 chemprop 修改版（`boiling_point_model/chemprop_VP/`），**不要用 pip 装的 chemprop**。`solvent_boiling.py` 里的 `CUSTOM_CHEMPROP_DIR` 是写死的本机路径，用之前要改。

---

## 7. 踩过的坑

- **单位**：log10(mol/L) 和 ln(x) 之间不是乘一个常数就能换算，需要溶剂密度。论文的 RMSE 0.83 是 log10(mol/L) 单位，不能直接和 ln(x) 的结果比。
- **SMILES**：全程用 RDKit canonical isomeric SMILES 做键。IK14 不是一一对应的，几何异构体会映射到同一个 IK14。
- **描述符清洗**：真实数据删掉了 676 列（全 NaN、常数列、NaN 比例超过 90%），剩下的 NaN 填 0。虚拟数据也必须用同一份 drop list，否则权重维度对不上。
- **Sobolev 梯度**：梯度过滤阈值是在标准化空间里定义的，不能拿物理单位的梯度去比。虚拟数据的温度梯度已经验证过：负梯度占 0.0007%，极端梯度都出现在接近熔点的曲线端点，所以用 `GRAD_MASK_MODE='none'`。
- **对照实验**：baseline 和预训练两条支路的超参数必须锁定成一样的，不能各自做 HPO。
- **泄漏**：就算虚拟标签来自物理模型，只要模型训练时见过测试溶质的描述符，"对没见过的分子的泛化能力"这个问题就已经被污染了。
