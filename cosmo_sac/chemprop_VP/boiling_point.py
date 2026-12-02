"""
反推: 给定 P = 101 kPa (大气压强), 用 Wagner25-EE (mfp-sum, molecule split) 模型
反推水(H2O)的沸点 T(K / C)

做法: 在沸点附近(360~390K)生成一组密集温度点, 批量预测lnP(T), 然后用插值
求出 lnP(T) = ln(101000) 对应的 T, 即为模型反推出的101kPa下的沸点

Part 1: 生成密集温度网格的测试CSV, (手动)运行模型预测的命令
Part 2: 读取预测结果, 插值反推沸点, 并与真实参考值对比

真实参考值: 101kPa = 101000 Pa, 比标准大气压101325Pa略低,
            对应的真实沸点会比100C略低 (约99.95~99.97C左右)
"""

import os
import math
import numpy as np
import pandas as pd

WATER_SMILES = "O"

TARGET_P_PA = 101_000.0      # 目标压强 101 kPa
TARGET_LNP = math.log(TARGET_P_PA)

# 沸点附近的密集网格 (K), 步长0.5K
# 注: 由于模型在373.15K处预测的P已远高于101kPa(系统性偏高),
#     需要把下边界往低温扩大才能覆盖到目标lnP
T_GRID = np.arange(300.0, 390.0 + 0.001, 0.5)

TEST_CSV = "data/water_boiling_search_test.csv"
OUTPUT_CSV = "data/water_boiling_search_output.csv"

# ---------------------------------------------------------------------------
# IAPWS 参考公式 (用于跟反推结果对比)
# ---------------------------------------------------------------------------
def psat_liquid_Pa(T):
    """IAPWS-IF97 Region4 液-气饱和蒸气压公式, 适用 273.15K <= T <= 647.096K"""
    n = [0.11670521452767e4, -0.72421316703206e6, -0.17073846940092e2,
         0.12020824702470e5, -0.32325550322333e7, 0.14915108613530e2,
         -0.48232657361591e4, 0.40511340542057e6, -0.23855557567849,
         0.65017534844798e3]
    theta = T + n[8] / (T - n[9])
    A = theta**2 + n[0] * theta + n[1]
    B = n[2] * theta**2 + n[3] * theta + n[4]
    C = n[5] * theta**2 + n[6] * theta + n[7]
    p_MPa = (2 * C / (-B + math.sqrt(B**2 - 4 * A * C)))**4
    return p_MPa * 1e6  # Pa

# 二分法求根
def find_T_for_target_P(psat_func, target_P, T_lo=360.0, T_hi=390.0, tol=1e-4):
    """简单二分法, 在[T_lo, T_hi]内找到 psat_func(T) = target_P 的 T"""
    f_lo = psat_func(T_lo) - target_P
    f_hi = psat_func(T_hi) - target_P
    if f_lo * f_hi > 0:
        raise ValueError("区间内没有找到根, 请调整T_lo/T_hi范围")
    for _ in range(100):
        T_mid = (T_lo + T_hi) / 2
        f_mid = psat_func(T_mid) - target_P
        if abs(f_mid) < tol:
            return T_mid
        if f_lo * f_mid < 0:
            T_hi = T_mid
            f_hi = f_mid
        else:
            T_lo = T_mid
            f_lo = f_mid
    return (T_lo + T_hi) / 2

# ---------------------------------------------------------------------------
# Part 1: 生成测试CSV
# ---------------------------------------------------------------------------
def part1_generate_grid():
    print("=" * 60)
    print("Part 1: 生成沸点搜索用的密集温度网格")
    print(f"目标压强 P = {TARGET_P_PA:,.1f} Pa  (ln P = {TARGET_LNP:.6f})")
    print(f"温度网格: {T_GRID[0]} ~ {T_GRID[-1]} K, 步长 {T_GRID[1]-T_GRID[0]} K, "
          f"共 {len(T_GRID)} 个点")
    print("=" * 60)

    df = pd.DataFrame({"smiles": [WATER_SMILES] * len(T_GRID), "T(K)": T_GRID})
    os.makedirs(os.path.dirname(TEST_CSV), exist_ok=True)
    df.to_csv(TEST_CSV, index=False)
    print(f"\n已生成 {TEST_CSV} ({len(df)} 行)")
    print("\n请运行以下命令进行预测, 然后重新运行本脚本:\n")
    print(
        f"python predict.py \\\n"
        f"    --checkpoint_dir saved_models/molecule_split/Wagner_mols \\\n"
        f"    --test_path {TEST_CSV} \\\n"
        f"    --preds_path {OUTPUT_CSV} \\\n"
        f"    --no_features_scaling \\\n"
        f"    --predict_only"
    )

# ---------------------------------------------------------------------------
# Part 2: 插值反推沸点
# ---------------------------------------------------------------------------
def part2_invert_boiling_point():
    print("\n" + "=" * 60)
    print("Part 2: 插值反推 101kPa 对应的沸点")
    print("=" * 60)

    df = pd.read_csv(OUTPUT_CSV)
    lnP_col = [c for c in df.columns if "lnP" in c][0]

    df = df.sort_values("T(K)").reset_index(drop=True)
    T_vals = df["T(K)"].values
    lnP_vals = df[lnP_col].values

    if not (lnP_vals.min() <= TARGET_LNP <= lnP_vals.max()):
        print("⚠️ 警告: 目标 lnP 不在预测的 lnP 范围内, 可能需要扩大温度网格范围")
        print(f"预测 lnP 范围: [{lnP_vals.min():.6f}, {lnP_vals.max():.6f}]")
        print(f"目标 lnP = {TARGET_LNP:.6f}")
        return

    # 用模型预测出的 lnP(T) 曲线做线性插值, 反推 T
    T_model_boil = np.interp(TARGET_LNP, lnP_vals, T_vals)

    # 真实参考值: 用IAPWS公式二分求根
    T_ref_boil = find_T_for_target_P(psat_liquid_Pa, TARGET_P_PA,
                                      T_lo=T_vals.min(), T_hi=T_vals.max())

    print(f"\n模型反推 (101kPa) 的沸点:  T = {T_model_boil:.4f} K "
          f"= {T_model_boil - 273.15:.4f} C")
    print(f"IAPWS参考 (101kPa) 的沸点: T = {T_ref_boil:.4f} K "
          f"= {T_ref_boil - 273.15:.4f} C")
    print(f"\n差值: {T_model_boil - T_ref_boil:+.4f} K "
          f"({(T_model_boil - T_ref_boil):+.4f} C)")

    # 对照: 标准沸点 100C = 373.15K 对应 101325 Pa, 与101kPa非常接近
    print("\n(参考: 标准大气压101325Pa下, 水的沸点定义为100C/373.15K; "
          "101kPa比101325Pa略低, 真实沸点应比100C略低一点点)")


def main():
    if os.path.exists(OUTPUT_CSV):
        part2_invert_boiling_point()
    else:
        part1_generate_grid()

if __name__ == "__main__":
    main()