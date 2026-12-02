"""
build_virtual_training_data.py  (温度扩充版 + 过滤)

把 BigSolDB 的 fastprop 描述符贴到【已扩温的】虚拟 COSMO-SAC/SLE 数据上，
输出 target=虚拟 ln(mole-fraction solubility) 的预训练 parquet。

【输入要求】必须是扩温后的 *results* CSV（含 sle_converged / pTm_K / temperature /
  ln_x_solubility），即 expand_temperature_and_solve.py 的产物
  virtual_solubility_results_expanded.csv。
  注意：sle_input_expanded.csv 缺 sle_converged，不能直接喂进来。

两处关键点
--------------------------------------------------------------------
1) 按 (solute, solvent) 合并、不按温度
   扩温新增的温度点在 BigSolDB 里没有对应 T 行；而 Mordred 描述符【与温度无关】
   （已实测：同一对所有温度下 solute_*/solvent_* 恒定）。故按对合并，把描述符贴给
   该对的所有温度点，temperature/logS 取自虚拟侧。

2) 贴描述符【之前】做完过滤（过滤在带 pTm_K 的 CSV 上做，parquet 里没有 pTm 列）
     (a) sle_converged == True        —— 丢未收敛
     (b) ln_x_solubility 有限          —— 丢 NaN/inf 标签
     (c) T <= pTm - TM_BUFFER_K        —— 物理有效性：熔点之上无固相，SLE 失效
   TM_BUFFER_K 默认 0 -> 即 T <= pTm（纯物理兜底；实测砍 0 行，因为无点在熔点之上）。
   若想连近熔点缓冲区一起砍，设 TM_BUFFER_K = 15（会砍掉近熔点的老 measured 点）。
   说明：扩温新增的点已被扩温脚本硬卡在 pTm-15K 以下，(c) 永远不会动到新点，
        它只可能影响老的 measured 点。

产物 schema 与 bigsoldb_fastprop_clean.parquet 完全一致（列序也对齐）。

[CLEAN] 描述符来源改成 bigsoldb_fastprop_clean.parquet（删 676 死列 + 填 0）。
  这样扩温虚拟集的特征列集/顺序与 baseline 的 traintest_clean、以及非扩温
  virtual_fastprop_clean 完全一致（solute 1361 + solvent 1189），
  finetune 载入 pretrain 权重时维度才对得上。
  第 5 步的 schema_order 用 fastprop_df.columns 决定列序，换 clean 后自动对齐 clean 列序。
  虚拟标签(ln_x_solubility)是 SLE 算出来的，与描述符无关，不受清洗影响。
"""

import numpy as np
import pandas as pd
from rdkit import Chem

# 输入：扩温后的 results CSV（expand_temperature_and_solve.py 的产物）
VIRTUAL_CSV = "virtual_solubility_results_expanded.csv"
FASTPROP_PARQUET = "../data/bigsoldb_fastprop_clean.parquet"   # [CLEAN] 清洗后描述符（删676列+填0，2550维）
OUT_PARQUET = "../data/virtual_fastprop_expanded_clean.parquet"   # [CLEAN] 扩温+清洗后虚拟集

VIRTUAL_TARGET = "ln_x_solubility"     # 虚拟 target 列

# ---- 过滤参数 ----
TM_BUFFER_K = 0.0                      # 保留 T <= pTm - TM_BUFFER_K；0 -> T <= pTm


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else s  # fall back to raw


# ------------------------------------------------------------
# 1) 载入虚拟结果
# ------------------------------------------------------------
virtual_df = pd.read_csv(VIRTUAL_CSV)
print(f"Loaded virtual data: {len(virtual_df)}")

for req in ("solute_smiles", "solvent_smiles", "temperature", VIRTUAL_TARGET):
    if req not in virtual_df.columns:
        raise ValueError(f"输入缺必需列 '{req}'（应喂扩温后的 results CSV）")

# ------------------------------------------------------------
# 2) 贴描述符【之前】做完过滤（带 pTm 的 CSV 上做）
# ------------------------------------------------------------
n = len(virtual_df)
print("\n---- 过滤漏斗 ----")

# (a) 收敛
if "sle_converged" not in virtual_df.columns:
    raise ValueError("缺 'sle_converged' 列：请喂 results CSV（含求解诊断），"
                     "而非 sle_input_*.csv。")
virtual_df = virtual_df[virtual_df["sle_converged"] == True]        # noqa: E712
print(f"(a) sle_converged==True   : {len(virtual_df):>7d}  (砍 {n-len(virtual_df)})")
n = len(virtual_df)

# (b) target 有限
virtual_df = virtual_df[np.isfinite(virtual_df[VIRTUAL_TARGET])]
print(f"(b) 有限 {VIRTUAL_TARGET:<11}: {len(virtual_df):>7d}  (砍 {n-len(virtual_df)})")
n = len(virtual_df)

# (c) 熔点有效性 T <= pTm - TM_BUFFER_K
if "pTm_K" not in virtual_df.columns:
    raise ValueError("缺 'pTm_K' 列，无法做熔点过滤：请喂含 pTm_K 的 results CSV。")
virtual_df = virtual_df[virtual_df["temperature"] <= virtual_df["pTm_K"] - TM_BUFFER_K]
_label = "T<=pTm" if TM_BUFFER_K == 0 else f"T<=pTm-{TM_BUFFER_K:.0f}K"
print(f"(c) {_label:<18}: {len(virtual_df):>7d}  (砍 {n-len(virtual_df)})")
print(f"---- 过滤后可用: {len(virtual_df)} ----\n")

# ------------------------------------------------------------
# 3) 载入描述符表
# ------------------------------------------------------------
fastprop_df = pd.read_parquet(FASTPROP_PARQUET)
print(f"Loaded descriptor dataframe: {len(fastprop_df)}")

# ------------------------------------------------------------
# 4) 规范化 SMILES 作为【按对】合并键（不含温度）
# ------------------------------------------------------------
for d in (virtual_df, fastprop_df):
    d["_sk"] = d["solute_smiles"].map(canon)
    d["_vk"] = d["solvent_smiles"].map(canon)
pair_keys = ["_sk", "_vk"]

# ------------------------------------------------------------
# 5) 每对一行的描述符块（描述符 T-无关，取首行）；右侧丢 smiles/temperature/logS
# ------------------------------------------------------------
pair_desc = fastprop_df.drop_duplicates(subset=pair_keys, keep="first")
drop_from_right = [c for c in ["solute_smiles", "solvent_smiles", "temperature", "logS"]
                   if c in pair_desc.columns]
right = pair_desc.drop(columns=drop_from_right)     # source + 描述符 + _sk,_vk

left = virtual_df[pair_keys + ["solute_smiles", "solvent_smiles", "temperature", VIRTUAL_TARGET]]

merged = left.merge(right, on=pair_keys, how="left",
                    validate="many_to_one", indicator=True)

# ------------------------------------------------------------
# 6) 校验每个虚拟样本都匹配到描述符（用 merge 指示器，不用 isna）
#    注：clean 描述符已填 0、不再含 NaN，但仍必须用 indicator——它区分的是
#    "有没有匹配上"(_merge!='both')，与某列值是否为 0 无关。
# ------------------------------------------------------------
unmatched = (merged["_merge"] != "both").sum()
print(f"Unmatched virtual samples: {unmatched}/{len(merged)}")
if unmatched > 0:
    miss = (merged.loc[merged["_merge"] != "both", ["solute_smiles", "solvent_smiles"]]
            .drop_duplicates())
    miss.to_csv("virtual_fastprop_unmatched.csv", index=False)
    raise ValueError(
        f"{unmatched} virtual samples 无匹配描述符对 "
        f"(见 virtual_fastprop_unmatched.csv)。检查 SMILES 规范化。"
    )

# ------------------------------------------------------------
# 7) 虚拟 target -> logS；清理辅助列；列序对齐 bigsoldb schema
# ------------------------------------------------------------
merged["logS"] = merged[VIRTUAL_TARGET]
merged = merged.drop(columns=[VIRTUAL_TARGET, "_merge"] + pair_keys)

schema_order = [c for c in fastprop_df.columns if c not in ("_sk", "_vk")]
schema_order = [c for c in schema_order if c in merged.columns]
extra = [c for c in merged.columns if c not in schema_order]
merged = merged[schema_order + extra]

merged.to_parquet(OUT_PARQUET, index=False)
print(f"Saved virtual pretraining dataset: {len(merged)} samples "
      f"({merged['solute_smiles'].nunique()} solutes, "
      f"{merged['solvent_smiles'].nunique()} solvents) -> {OUT_PARQUET}")