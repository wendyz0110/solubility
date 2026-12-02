"""
expand_temperature_and_solve.py

温度网格扩充 —— 以【已算好的 virtual_solubility_results.csv】为基础，最小计算量地加密温度点。

为什么从 results.csv 出发（计算量最小）
--------------------------------------------------------------------
  results.csv 已含每个 (solute, solvent) 对的：老温度点 + 老解
  （ln_x_solubility / ln_gamma / x_solubility / sle_converged ...），
  还有 pTm_K / pHfus_J_mol —— 足够【重算新点的 sle_rhs】。
  所以：老点原样保留、不重算；只对【新插入的温度】算 sle_rhs 再解一次 SLE。

两类对，两条分支
--------------------------------------------------------------------
  (1) 非单点对（>=2 个温度点）—— gap-filling 加密
      老点全保留；只在【相邻老点之间】、间隔 > STEP_K 的缝隙里均匀插点，
      保证间距 <= STEP_K。新点被夹在两个真实点之间 = 可信区间内插值。
      只在物理有效窗口 [Tmin, min(Tmax, pTm - TM_BUFFER_K)] 内加密；不外推。
      point_origin = "interpolated"

  (2) 单点对（仅 1 个温度点 T0）—— 围绕 T0 造一小段曲线
      单点没有天然窗口，也无法在两点间插值。做法：以 T0 为中心，
      按 STEP_K 上下各扩 SINGLE_PT_N_SIDE 个点（默认 ±3 -> 共 7 点，~30K 跨度），
      并保证每个点 < pTm - TM_BUFFER_K（熔点上界）。
      贴近 T0（实验发生地，溶剂确为液态）可避开溶剂沸点风险。
      注意性质：这是"以单个锚点让 COSMO-SAC 生成一小段曲线"，比 (1) 的可信插值
      更依赖模型的温度依赖预测 —— 故单独标记，便于 verification / 消融分析。
      point_origin = "single_pt_generated"

新点的 sle_rhs
--------------------------------------------------------------------
  sle_rhs(T) = -(pHfus / R) * (1/T - 1/pTm)      R = 8.31446 J/(mol K)
  （已对现有行核验，最大误差 ~5e-6；pTm/pHfus 每溶质唯一）

产物
--------------------------------------------------------------------
  virtual_solubility_results_expanded.csv —— 与输入同列 + 一列 point_origin
      point_origin ∈ {measured, interpolated, single_pt_generated}
"""

import re
import numpy as np
import pandas as pd
from rdkit import Chem

from sle_core_copy import solve_sle, clear_gamma_cache # sle_core文件照搬无温度扩充阶段的脚本

# ============================================================
# Config
# ============================================================
INPUT_CSV = "../pretrain_data/virtual_solubility_results.csv"          # 已算好的老结果
SIGMA_CSV = "../pretrain_data/sigma_smiles.csv"                        # 所有分子的 sigma profile
OUTPUT_CSV = "virtual_solubility_results_expanded.csv"

STEP_K = 5.0            # 目标相邻温度间距（两分支统一）
TM_BUFFER_K = 15.0      # 熔点缓冲：新点上界 = min(Tmax_old, pTm - TM_BUFFER_K)
SINGLE_PT_N_SIDE = 3    # 单点对：以 T0 为中心，上下各扩几个点（±3 -> 共 7 点）
R_GAS = 8.31446         # J/(mol K)，与上游构造 sle_rhs 一致（已核验）
T_DECIMALS = 2
PROGRESS_EVERY = 2000

# 输入 CSV 列名
COL_SOLUTE = "solute_smiles"
COL_SOLVENT = "solvent_smiles"
COL_T = "temperature"
COL_PTM = "pTm_K"
COL_PHFUS = "pHfus_J_mol"
COL_RHS = "sle_rhs"
COL_LNG = "ln_gamma"
COL_LNX = "ln_x_solubility"
COL_X = "x_solubility"
COL_CONV = "sle_converged"
COL_ITER = "sle_iterations"
SOLUTE_CONST_COLS = ["solute_ik14", "solute_mw"]   # 每溶质恒定、随新点带过去（存在才带）

# sigma CSV 列名
SMILES_COL = "smiles"
VOLUME_COL = "volume in_A^3"
STATUS_COL = "sigma_status"
ERROR_COL = "sigma_error"


# ============================================================
# sigma 表加载（与 generate_virtual_solubility.py 同一套逻辑）
# ============================================================
def canonical_smiles(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _sigma_columns(df):
    cols = [c for c in df.columns if c.startswith("sigma_profile")]

    def bin_idx(c):
        m = re.search(r"sigma_profile(\d+)", c)
        return int(m.group(1)) if m else 10**9

    cols = sorted(cols, key=bin_idx)
    if len(cols) != 51:
        raise ValueError(f"expected 51 sigma_profile columns, found {len(cols)}")
    return cols


def load_sigma_table(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    if SMILES_COL not in df.columns:
        raise ValueError(f"'{SMILES_COL}' not in {path}")
    spcols = _sigma_columns(df)
    if STATUS_COL in df.columns:
        df = df[df[STATUS_COL].astype(str).str.lower() == "ok"]
    if ERROR_COL in df.columns:
        df = df[df[ERROR_COL].isna() | (df[ERROR_COL].astype(str).str.strip() == "")]
    table = {}
    for _, row in df.iterrows():
        key = canonical_smiles(row[SMILES_COL])
        if key is None:
            continue
        prof = row[spcols].to_numpy(dtype=float)
        vol = float(row[VOLUME_COL])
        if (not np.isfinite(prof).all() or prof.sum() <= 0
                or not np.isfinite(vol) or vol <= 0):
            continue
        if key in table:
            continue
        table[key] = (prof, vol)
    print(f"[sigma] {len(table)} unique canonical SMILES loaded")
    return table


# ============================================================
# 分支 (1)：非单点对 gap-filling
# ============================================================
def plan_multi(old_temps, pTm, step=STEP_K, buffer=TM_BUFFER_K):
    """相邻老点之间、两端都在 [Tmin, min(Tmax, pTm-buffer)] 内、间隔>step 时插点。"""
    T = np.sort(np.unique(np.asarray(old_temps, dtype=float)))
    if len(T) < 2:
        return []
    Tmin, Tmax = T[0], T[-1]
    window_top = min(Tmax, pTm - buffer)
    if not np.isfinite(window_top) or window_top <= Tmin:
        return []
    new = []
    for a, b in zip(T[:-1], T[1:]):
        if a >= Tmin and b <= window_top and (b - a) > step:
            k = int(np.ceil((b - a) / step)) - 1
            for j in range(1, k + 1):
                new.append(round(a + (b - a) * j / (k + 1), T_DECIMALS))
    return sorted(set(new) - set(np.round(T, T_DECIMALS)))


# ============================================================
# 分支 (2)：单点对，围绕 T0 上下各扩 n_side 个点，卡 pTm-buffer 上界
# ============================================================
def plan_single(T0, pTm, step=STEP_K, n_side=SINGLE_PT_N_SIDE, buffer=TM_BUFFER_K):
    top = pTm - buffer
    pts = []
    for j in range(-n_side, n_side + 1):
        if j == 0:
            continue                       # T0 已存在
        T = round(float(T0) + step * j, T_DECIMALS)
        if 0.0 < T < top:                  # 守住熔点上界（下侧无额外 floor）
            pts.append(T)
    return sorted(pts)


# ============================================================
# Main
# ============================================================
def main():
    table = load_sigma_table(SIGMA_CSV)

    df = pd.read_csv(INPUT_CSV)
    n_pairs = df.groupby([COL_SOLUTE, COL_SOLVENT]).ngroups
    print(f"[input] {len(df)} rows, {n_pairs} (solute,solvent) pairs")
    for c in (COL_SOLUTE, COL_SOLVENT, COL_T, COL_PTM, COL_PHFUS):
        if c not in df.columns:
            raise ValueError(f"required column '{c}' missing from {INPUT_CSV}")

    df_old = df.copy()
    df_old["point_origin"] = "measured"

    solute_const = (df.groupby(COL_SOLUTE)
                      .agg({COL_PTM: "first", COL_PHFUS: "first",
                            **{c: "first" for c in SOLUTE_CONST_COLS if c in df.columns}}))
    sol_canon = {s: canonical_smiles(s) for s in df[COL_SOLUTE].unique()}
    solv_canon = {s: canonical_smiles(s) for s in df[COL_SOLVENT].unique()}

    clear_gamma_cache()

    new_rows = []
    stats = {"multi_pairs": 0, "single_pairs": 0, "skipped_sigma": 0,
             "new_multi": 0, "new_single": 0, "new_converged": 0, "solved": 0}

    for (sol, solv), sub in df.groupby([COL_SOLUTE, COL_SOLVENT]):
        pTm = float(solute_const.loc[sol, COL_PTM])
        pHfus = float(solute_const.loc[sol, COL_PHFUS])
        if not (np.isfinite(pTm) and np.isfinite(pHfus)):
            continue

        old_T = sub[COL_T].to_numpy()
        n_unique = len(np.unique(np.round(old_T, T_DECIMALS)))

        # 选分支
        if n_unique >= 2:
            new_temps = plan_multi(old_T, pTm)
            origin = "interpolated"
        else:
            new_temps = plan_single(float(old_T[0]), pTm)
            origin = "single_pt_generated"
        if not new_temps:
            continue

        # sigma 覆盖（无 profile 则无法解新点；老点仍保留）
        sk = sol_canon.get(sol)
        vk = solv_canon.get(solv)
        if sk not in table or vk not in table:
            stats["skipped_sigma"] += 1
            continue

        solute_prof, solute_vol = table[sk]
        solvent_prof, solvent_vol = table[vk]
        profs = np.array([solute_prof, solvent_prof])
        volumes = np.array([solute_vol, solvent_vol])
        const_extra = {c: sub[c].iloc[0] for c in SOLUTE_CONST_COLS if c in sub.columns}

        for T in new_temps:
            rhs = -(pHfus / R_GAS) * (1.0 / T - 1.0 / pTm)
            res = solve_sle(T, rhs, profs, volumes)
            stats["solved"] += 1
            if res["converged"]:
                stats["new_converged"] += 1
            new_rows.append({
                COL_SOLUTE: sol, COL_SOLVENT: solv, COL_T: T,
                COL_PTM: pTm, COL_PHFUS: pHfus, COL_RHS: rhs,
                COL_LNG: res["ln_gamma"], COL_LNX: res["ln_x_solubility"],
                COL_X: res["x_solubility"], COL_CONV: res["converged"],
                COL_ITER: res["iterations"], "point_origin": origin,
                **const_extra,
            })
            if stats["solved"] % PROGRESS_EVERY == 0:
                print(f"  solved {stats['solved']} new points...")

        if origin == "interpolated":
            stats["multi_pairs"] += 1
            stats["new_multi"] += len(new_temps)
        else:
            stats["single_pairs"] += 1
            stats["new_single"] += len(new_temps)

    df_new = pd.DataFrame(new_rows)
    out = pd.concat([df_old, df_new], ignore_index=True, sort=False)
    out = out.sort_values([COL_SOLUTE, COL_SOLVENT, COL_T]).reset_index(drop=True)
    out.to_csv(OUTPUT_CSV, index=False)

    print("\n==================== 扩温汇总 ====================")
    print(f"老点(measured)                 : {len(df_old)}")
    print(f"新点·非单点对(interpolated)     : {stats['new_multi']}  (加密了 {stats['multi_pairs']} 对)")
    print(f"新点·单点对(single_pt_generated): {stats['new_single']}  (救回了 {stats['single_pairs']} 对)")
    print(f"新点收敛                        : {stats['new_converged']}/{stats['solved']}")
    print(f"因缺 sigma 未扩的对             : {stats['skipped_sigma']}（老点仍保留）")
    print(f"合计                            : {len(out)}  ({len(out)/len(df_old):.2f}x)")
    print(f"输出                            -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
