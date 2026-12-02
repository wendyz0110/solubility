import os
import re
import json
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

from sle_core import solve_sle, clear_gamma_cache


# ============================================================
# Config -- edit paths/column names here
# ============================================================

# ---- sigma 来源（四张表，格式各不相同，本脚本内部合并检索，不预先去重）----
# 溶剂 sigma：solvent_expansion.csv（无 volume，volume 回 cosmo_profiles 查）
# 溶质 sigma：分散在 sigma_smiles / cosmo_profiles / solprop_sigma_profile
SOLVENT_EXPANSION_CSV = "data/solvent_expansion.csv"
SIGMA_SMILES_CSV = "data/sigma_smiles.csv"
COSMO_PROFILES_CSV = "data/cosmo_profiles.csv"
SOLPROP_SIGMA_CSV = "data/solprop_sigma_profile.csv"

# ---- SLE 输入（温度扩充后的 parquet）----
SLE_INPUT_PARQUET = "sle_input_expanded.parquet"

# ---- 输出目录：分片 + 合并结果都放这里，支持断点续算 ----
OUTPUT_DIR = "virtual_output"
# 每个分片文件名：part_00000.parquet, part_00001.parquet, ...
# 分片索引 = chunk 序号，对应输入固定行区间 [i*CHUNK, (i+1)*CHUNK)，
# 因此"分片存在"== "该行区间已算完"，重跑时天然幂等、可安全跳过。
PART_PREFIX = "part_"
# 全部分片算完后合并成的大 parquet（也放在 OUTPUT_DIR 里）
MERGED_PARQUET = "virtual_solubility_results.parquet"
MISSING_CSV = "virtual_solubility_missing.csv"

# SLE_INPUT 列名
COL_SOLUTE_SMILES = "solute_smiles"
COL_SOLVENT_SMILES = "solvent_smiles"
COL_T = "temperature"
COL_RHS = "sle_rhs"
COL_OUT_LNGAMMA = "ln_gamma"
COL_OUT_LNX = "ln_x_solubility"

# 分块大小：5 万一块。断点续算的粒度 = 一块（Ctrl+C 最多丢当前这块）。
CHUNK_SIZE = 50_000
PROGRESS_EVERY = 10_000


# ============================================================
# SMILES canonicalization
# ============================================================
def canonical_smiles(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _sigma_columns_wide(df):
    """定位 51 个 sigma_profile 宽列，按 bin index 0..50 排序。"""
    cols = [c for c in df.columns if c.startswith("sigma_profile") and c != "sigma_profile_a2"]

    def bin_idx(c):
        m = re.search(r"sigma_profile(\d+)", c)
        return int(m.group(1)) if m else 10**9

    cols = sorted(cols, key=bin_idx)
    if len(cols) != 51:
        raise ValueError(f"expected 51 sigma columns, found {len(cols)}: {cols[:5]}...")
    return cols


def _valid(prof, vol):
    """profile / volume 合法性检查。"""
    return (np.isfinite(prof).all() and prof.sum() > 0
            and np.isfinite(vol) and vol > 0)


# ============================================================
# 统一 sigma 表：合并四个来源，key = canonical SMILES -> (prof[51], vol)
# ============================================================
def build_sigma_table():
    """
    合并四张 sigma 表成一个 dict：canonical_smiles -> (profile[51] A^2, volume A^3)。

    优先级（先加入者优先，后面碰撞跳过）：
      1) sigma_smiles.csv       宽格式 + volume + status
      2) cosmo_profiles.csv     宽格式 + volume（也提供溶剂 volume 回查）
      3) solprop_sigma_profile  JSON 打包格式 + vcosmo_a3
      4) solvent_expansion.csv  宽格式，无 volume -> 从 cosmo_profiles 回查

    不预先去重；碰撞时保留先加入的。
    """
    table = {}
    stats = {}

    # 先建 cosmo_profiles 的 volume 查询表（供 solvent_expansion 回查）
    cp_raw = pd.read_csv(COSMO_PROFILES_CSV)
    cp_spcols = _sigma_columns_wide(cp_raw)
    cp_vol_lookup = {}
    for _, row in cp_raw.iterrows():
        k = canonical_smiles(row["smiles"])
        if k is not None and "volume in_A^3" in cp_raw.columns:
            cp_vol_lookup[k] = float(row["volume in_A^3"])

    def add_wide(path, smiles_col, vol_col, status_col=None, error_col=None,
                 vol_lookup=None):
        df = pd.read_csv(path, encoding="utf-8-sig")
        spcols = _sigma_columns_wide(df)
        n_ok = n_bad = n_col = 0
        # status 过滤
        if status_col and status_col in df.columns:
            df = df[df[status_col].astype(str).str.lower().isin(["ok", "completed"])]
        if error_col and error_col in df.columns:
            df = df[df[error_col].isna() | (df[error_col].astype(str).str.strip() == "")]
        for _, row in df.iterrows():
            k = canonical_smiles(row[smiles_col])
            if k is None:
                n_bad += 1; continue
            prof = row[spcols].to_numpy(dtype=float)
            if vol_col and vol_col in df.columns:
                vol = float(row[vol_col])
            elif vol_lookup is not None:
                vol = vol_lookup.get(k, np.nan)  # 回查
            else:
                vol = np.nan
            if not _valid(prof, vol):
                n_bad += 1; continue
            if k in table:
                n_col += 1; continue
            table[k] = (prof, vol)
            n_ok += 1
        stats[path] = (n_ok, n_bad, n_col)

    def add_packed(path, smiles_col, packed_col, vol_col,
                   status_col=None, error_col=None):
        """solprop 格式：sigma 是 JSON 打包的 51 值字符串。"""
        df = pd.read_csv(path, encoding="utf-8-sig")
        n_ok = n_bad = n_col = 0
        if status_col and status_col in df.columns:
            df = df[df[status_col].astype(str).str.lower().str.startswith("completed")]
        for _, row in df.iterrows():
            k = canonical_smiles(row[smiles_col])
            if k is None:
                n_bad += 1; continue
            try:
                prof = np.asarray(json.loads(row[packed_col]), dtype=float)
            except Exception:
                n_bad += 1; continue
            if prof.shape[0] != 51:
                n_bad += 1; continue
            vol = float(row[vol_col]) if vol_col in df.columns else np.nan
            if not _valid(prof, vol):
                n_bad += 1; continue
            if k in table:
                n_col += 1; continue
            table[k] = (prof, vol)
            n_ok += 1
        stats[path] = (n_ok, n_bad, n_col)

    # 按优先级加入
    add_wide(SIGMA_SMILES_CSV, "smiles", "volume in_A^3",
             status_col="sigma_status", error_col="sigma_error")
    add_wide(COSMO_PROFILES_CSV, "smiles", "volume in_A^3")
    add_packed(SOLPROP_SIGMA_CSV, "smiles", "sigma_profile_a2", "vcosmo_a3",
               status_col="calculation_status", error_col="calculation_error")
    add_wide(SOLVENT_EXPANSION_CSV, "smiles_canonical", None,
             status_col="data_status", vol_lookup=cp_vol_lookup)

    print(f"[sigma] 合并后唯一 canonical SMILES: {len(table)}")
    for path, (n_ok, n_bad, n_col) in stats.items():
        print(f"  {path}: +{n_ok} 新增 | {n_bad} 跳过 | {n_col} 碰撞(保留先入)")
    return table


# ============================================================
# 覆盖率报告
# ============================================================
def report_coverage(solute_keys, solvent_keys, table):
    ms = {k for k in solute_keys if k not in table}
    mv = {k for k in solvent_keys if k not in table}
    print(f"[coverage] 溶质: {len(solute_keys)-len(ms)}/{len(solute_keys)} 覆盖（缺 {len(ms)}）")
    print(f"[coverage] 溶剂: {len(solvent_keys)-len(mv)}/{len(solvent_keys)} 覆盖（缺 {len(mv)}）")
    return ms, mv


# ============================================================
# Main -- 分块处理 + 断点续算
# ============================================================
def _process_chunk(df_chunk, table, sol_canon, solv_canon):
    """
    处理一个 chunk 的 DataFrame，返回填好结果列的副本 + 该块的 missing 行列表。
    df_chunk 需保留原始行序（每块对应固定行区间）。
    """
    m = len(df_chunk)
    sol_arr = df_chunk[COL_SOLUTE_SMILES].to_numpy()
    solv_arr = df_chunk[COL_SOLVENT_SMILES].to_numpy()
    T_arr = df_chunk[COL_T].to_numpy()
    rhs_arr = df_chunk[COL_RHS].to_numpy()
    global_pos = df_chunk.index.to_numpy()  # 原始全局行号，用于 missing 记录

    x_res = np.full(m, np.nan)
    lnx_res = np.full(m, np.nan)
    lng_res = np.full(m, np.nan)
    conv_res = np.zeros(m, dtype=bool)
    iter_res = np.full(m, -1, dtype=int)
    missing_rows = []

    for j in range(m):
        try:
            sk = sol_canon.get(sol_arr[j])
            vk = solv_canon.get(solv_arr[j])
            if sk not in table or vk not in table:
                missing_rows.append({
                    "pos": int(global_pos[j]),
                    "solute_smiles": sol_arr[j],
                    "solvent_smiles": solv_arr[j],
                    "reason": "solute" if sk not in table else "solvent",
                })
                continue
            solute_prof, solute_vol = table[sk]
            solvent_prof, solvent_vol = table[vk]
            profs = np.array([solute_prof, solvent_prof])
            volumes = np.array([solute_vol, solvent_vol])
            result = solve_sle(T_arr[j], rhs_arr[j], profs, volumes)
            x_res[j] = result["x_solubility"]
            lnx_res[j] = result["ln_x_solubility"]
            lng_res[j] = result["ln_gamma"]
            conv_res[j] = result["converged"]
            iter_res[j] = result["iterations"]
        except Exception as e:  # noqa: BLE001 -- 保住整块，别因单行崩掉
            missing_rows.append({
                "pos": int(global_pos[j]),
                "solute_smiles": sol_arr[j],
                "solvent_smiles": solv_arr[j],
                "reason": f"error:{type(e).__name__}",
            })

    out = df_chunk.copy()
    out[COL_OUT_LNGAMMA] = lng_res
    out[COL_OUT_LNX] = lnx_res
    out["x_solubility"] = x_res
    out["sle_converged"] = conv_res
    out["sle_iterations"] = iter_res
    return out, missing_rows


def _part_path(idx):
    return os.path.join(OUTPUT_DIR, f"{PART_PREFIX}{idx:05d}.parquet")


def _missing_path(idx):
    return os.path.join(OUTPUT_DIR, f"{PART_PREFIX}{idx:05d}_missing.csv")


def merge_parts(n_chunks):
    """全部分片算完后，合并成一个大 parquet + 一个 missing.csv。"""
    print("\n[合并] 拼接所有分片...")
    parts = []
    for i in range(n_chunks):
        p = _part_path(i)
        if os.path.exists(p):
            parts.append(pd.read_parquet(p))
    merged = pd.concat(parts, ignore_index=True)
    merged_out = os.path.join(OUTPUT_DIR, MERGED_PARQUET)
    merged.to_parquet(merged_out, index=False)

    # 合并 missing
    miss_parts = []
    for i in range(n_chunks):
        mp = _missing_path(i)
        if os.path.exists(mp):
            miss_parts.append(pd.read_csv(mp))
    if miss_parts:
        miss_all = pd.concat(miss_parts, ignore_index=True)
        miss_all.to_csv(os.path.join(OUTPUT_DIR, MISSING_CSV), index=False)

    n_all = len(merged)
    n_conv = int(merged["sle_converged"].sum())
    n_nan = int(merged[COL_OUT_LNX].isna().sum())
    print(f"[合并完成] {merged_out}: {n_all:,} 行")
    print(f"           收敛 {n_conv:,} | 未收敛 {n_all-n_conv-n_nan:,} | NaN(缺sigma/报错) {n_nan:,}")
    if miss_parts:
        print(f"           缺失明细 {len(miss_all):,} 行 -> {OUTPUT_DIR}/{MISSING_CSV}")

    print("\n" + "=" * 60)
    print("最终 parquet 结构")
    print("=" * 60)
    print(merged.dtypes.to_string())
    print("\n前 5 行:")
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(merged.head().to_string(index=False))
    return merged


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    table = build_sigma_table()

    df_all = pd.read_parquet(SLE_INPUT_PARQUET)
    n = len(df_all)
    n_chunks = (n + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"[读取] {SLE_INPUT_PARQUET}: {n:,} 行 -> {n_chunks} 块（每块 {CHUNK_SIZE:,}）")
    for c in (COL_SOLUTE_SMILES, COL_SOLVENT_SMILES, COL_T, COL_RHS):
        if c not in df_all.columns:
            raise ValueError(f"缺列 '{c}'")

    sol_canon = {s: canonical_smiles(s) for s in df_all[COL_SOLUTE_SMILES].unique()}
    solv_canon = {s: canonical_smiles(s) for s in df_all[COL_SOLVENT_SMILES].unique()}
    report_coverage(set(sol_canon.values()) - {None},
                    set(solv_canon.values()) - {None}, table)

    clear_gamma_cache()

    # ---- 断点续算：扫描已完成分片，跳过 ----
    done = [i for i in range(n_chunks) if os.path.exists(_part_path(i))]
    if done:
        print(f"[续算] 发现 {len(done)}/{n_chunks} 个分片已完成，跳过它们")

    for i in range(n_chunks):
        if os.path.exists(_part_path(i)):
            continue  # 已算过，跳过（幂等）
        start, end = i * CHUNK_SIZE, min((i + 1) * CHUNK_SIZE, n)
        df_chunk = df_all.iloc[start:end]  # 保留原始 index 作全局行号
        print(f"[块 {i+1}/{n_chunks}] 行 {start:,}~{end:,} 处理中...")

        out_chunk, miss = _process_chunk(df_chunk, table, sol_canon, solv_canon)

        # 原子写盘：先写临时文件再改名，避免 Ctrl+C 写到一半留下损坏分片
        tmp = _part_path(i) + ".tmp"
        out_chunk.to_parquet(tmp, index=False)
        os.replace(tmp, _part_path(i))
        if miss:
            pd.DataFrame(miss).to_csv(_missing_path(i), index=False)

        n_conv = int(out_chunk["sle_converged"].sum())
        print(f"  -> 已写 {_part_path(i)} | 收敛 {n_conv:,}/{len(out_chunk):,} | 缺失 {len(miss)}")

    # 全部块完成 -> 合并
    remaining = [i for i in range(n_chunks) if not os.path.exists(_part_path(i))]
    if remaining:
        print(f"\n[未完成] 还剩 {len(remaining)} 块未算（可能被中断）。"
              f"重跑本脚本会从这些块继续，不重算已完成的。")
    else:
        merge_parts(n_chunks)


if __name__ == "__main__":
    main()