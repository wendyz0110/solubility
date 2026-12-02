"""
build_virtual_training_data.py  (分支一: log10 mol/L)

把虚拟 COSMO-SAC/SLE 结果做成预训练 parquet：
  1. 用公式 A 把虚拟摩尔分数 x_solubility 换成 logS = log10(mol/L)
        S = 1000 * x * rho_solvent / ((1-x) * M_solvent)
        logS = log10(S)
     rho 按溶剂【名字】查密度表 + 对 T 线性插值；M_solvent 用 RDKit 从 SMILES 算。
     -> 溶剂不在密度表里的行会被丢掉（density limitation）。
  2. 描述符不重算：虚拟 (solute,solvent,T) 是 dedup parquet 的子集，
     按 (规范solute, 规范solvent, round温度) merge 把描述符搬过来。
  3. 报出密度限制后 & merge 后剩多少溶质/溶剂/总行。

target `logS` = 虚拟 log10(mol/L)，和 BigSolDB 的 LogS(mol/L) 同一套换算（公式 A，残差~0.003）。
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# ==================== 路径 / 配置 (按需改) ====================
VIRTUAL_CSV = "virtual_solubility_results.csv"
DEDUP_PARQUET = "../../data/bigsoldb_dedup.parquet"        # 带描述符 + Solvent 名 + solvent_smiles
DENSITY_CSV = "../../data/BigSolDBv2.1_densities.csv"
OUT_PARQUET = "virtual_fastprop_logS.parquet"   # 分支一预训练集

X_COL = "x_solubility"          # 虚拟摩尔分数（公式 A 的 x）
T_DECIMALS = 2                  # 温度 round 后 merge
# dedup / virtual 列名
SOLUTE_SMI, SOLVENT_SMI, T_COL = "solute_smiles", "solvent_smiles", "temperature"
SOLVENT_NAME_COL = "Solvent"    # dedup 里的溶剂名列（密度表按名字匹配）
# 密度表列名
D_SOLVENT, D_T, D_RHO = "Solvent", "Temperature_K", "Density_g/cm^3"
# merge 时要从右侧丢掉的真实溶解度列（别 shadow 我们的虚拟 logS）
REAL_TARGET_COLS = ["Solubility(mole_fraction)", "Solubility(mol/L)", "LogS(mol/L)", "logS"]
# ============================================================


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def build_density_lookup(dens):
    dens = dens[[D_SOLVENT, D_T, D_RHO]].copy()
    dens[D_T] = pd.to_numeric(dens[D_T], errors="coerce")
    dens[D_RHO] = pd.to_numeric(dens[D_RHO], errors="coerce")   # 处理 "0,866" 那种脏值
    dens[D_SOLVENT] = dens[D_SOLVENT].astype(str).str.strip().str.lower()
    dens = dens.dropna(subset=[D_SOLVENT, D_T, D_RHO])
    dens = dens.groupby([D_SOLVENT, D_T], as_index=False)[D_RHO].mean()
    lut = {}
    for name, g in dens.groupby(D_SOLVENT):
        g = g.sort_values(D_T)
        lut[name] = (g[D_T].to_numpy(float), g[D_RHO].to_numpy(float))
    return lut


def density_at(lut, name, T):
    if name not in lut:
        return np.nan
    Ts, rhos = lut[name]
    if len(Ts) == 1:
        return rhos[0]
    return float(np.interp(T, Ts, rhos))   # 端点外 clamp


def main():
    # ---------- 虚拟数据：保留收敛 + 有限 x ----------
    v = pd.read_csv(VIRTUAL_CSV)
    n0 = len(v)
    if "sle_converged" in v.columns:
        v = v[v["sle_converged"] == True]  # noqa: E712
    v[X_COL] = pd.to_numeric(v[X_COL], errors="coerce")
    v = v[np.isfinite(v[X_COL]) & (v[X_COL] > 0) & (v[X_COL] < 1)].reset_index(drop=True)
    print(f"[virtual] {n0} -> {len(v)} 可用行（收敛 + 0<x<1）")
    print(f"          唯一溶质 {v[SOLUTE_SMI].map(canon).nunique()}，"
          f"唯一溶剂 {v[SOLVENT_SMI].map(canon).nunique()}")

    # ---------- 溶剂 SMILES -> 名字（从 dedup 建，密度表按名字查）----------
    dd_names = pd.read_parquet(DEDUP_PARQUET, columns=[SOLVENT_SMI, SOLVENT_NAME_COL])
    dd_names["_vk"] = dd_names[SOLVENT_SMI].map(canon)
    dd_names["_name"] = dd_names[SOLVENT_NAME_COL].astype(str).str.strip().str.lower()
    smi2name = (dd_names.dropna(subset=["_vk"])
                .drop_duplicates("_vk").set_index("_vk")["_name"].to_dict())

    # ---------- 密度 + 摩尔质量 ----------
    lut = build_density_lookup(pd.read_csv(DENSITY_CSV))
    v["_vk"] = v[SOLVENT_SMI].map(canon)
    v["_solvent_name"] = v["_vk"].map(smi2name)
    v["_rho"] = [density_at(lut, nm, t) for nm, t in zip(v["_solvent_name"], v[T_COL])]
    mm_cache = {vk: (Descriptors.MolWt(Chem.MolFromSmiles(vk)) if vk else np.nan)
                for vk in v["_vk"].dropna().unique()}
    v["_Ms"] = v["_vk"].map(mm_cache)

    # ---------- density limitation：丢掉查不到密度的行 ----------
    covered = v["_rho"].notna() & v["_Ms"].notna()
    n_drop = int((~covered).sum())
    dropped_solvents = sorted(v.loc[~covered, "_vk"].dropna().map(
        lambda k: v.loc[v["_vk"] == k, "_solvent_name"].iloc[0] if pd.notna(
            v.loc[v["_vk"] == k, "_solvent_name"].iloc[0]) else k).unique())
    v = v[covered].reset_index(drop=True)
    print(f"\n[density limitation] 丢掉 {n_drop} 行（溶剂不在密度表 / 无摩尔质量）")

    # ---------- 公式 A ----------
    x = v[X_COL].to_numpy(float)
    S = 1000.0 * x * v["_rho"].to_numpy(float) / ((1.0 - x) * v["_Ms"].to_numpy(float))
    v["logS"] = np.log10(S)
    v = v[np.isfinite(v["logS"])].reset_index(drop=True)

    print(f"[after density] 剩 {len(v)} 行 | "
          f"唯一溶质 {v[SOLUTE_SMI].map(canon).nunique()} | "
          f"唯一溶剂 {v[SOLVENT_SMI].map(canon).nunique()}")

    # ---------- merge 描述符（从 dedup parquet）----------
    fp = pd.read_parquet(DEDUP_PARQUET)
    for d in (v, fp):
        d["_sk"] = d[SOLUTE_SMI].map(canon)
        d["_vk"] = d[SOLVENT_SMI].map(canon)
        d["_tk"] = d[T_COL].round(T_DECIMALS)
    keys = ["_sk", "_vk", "_tk"]
    fp_u = fp.drop_duplicates(subset=keys, keep="first")
    right = fp_u.drop(columns=[c for c in REAL_TARGET_COLS if c in fp_u.columns])
    left = v[keys + ["logS"]]
    merged = left.merge(right, on=keys, how="left", validate="one_to_one", indicator=True)

    unmatched = int((merged["_merge"] != "both").sum())
    print(f"\n[descriptor merge] 未匹配到描述符的虚拟行: {unmatched}/{len(merged)}")
    if unmatched:
        merged.loc[merged["_merge"] != "both", keys].to_csv("virtual_unmatched.csv", index=False)
        raise ValueError(f"{unmatched} 行没匹配到描述符（见 virtual_unmatched.csv）；"
                         f"检查 SMILES 或 T_DECIMALS。")

    merged = merged.drop(columns=["_merge"] + keys)

    # ---------- 最终汇总 ----------
    print("\n" + "=" * 52)
    print("最终分支一预训练集（密度限制后）")
    print("=" * 52)
    print(f"  总行数  : {len(merged)}")
    print(f"  唯一溶质: {merged[SOLUTE_SMI].map(canon).nunique()}")
    print(f"  唯一溶剂: {merged[SOLVENT_SMI].map(canon).nunique()}")
    print(f"  logS 范围: {merged['logS'].min():.2f} ~ {merged['logS'].max():.2f}")
    merged.to_parquet(OUT_PARQUET, index=False)
    print(f"  saved -> {OUT_PARQUET}")


if __name__ == "__main__":
    main()

"""====================================================
最终分支一预训练集（密度限制后）
====================================================
  总行数  : 49349
  唯一溶质: 646
  唯一溶剂: 68
  logS 范围: -13.50 ~ 3.75
  saved -> virtual_fastprop_logS.parquet
  """