"""
验证脚本: 对比Wagner25-EE模型预测的水(H2O)蒸气压 与 真实参考值。

Part 1: 检查output.csv里已有的水的预测(来自sample_test.csv的随机温度点),
        与标准蒸汽表/IAPWS参考值对比, 算出误差(差值+比例)。

Part 2: 单独生成T=373.15K(100C)的测试样本, 预测后与1atm(101325 Pa)对比
        ——这是最经典、最容易验证的基准点(水的标准沸点)。
"""

import os
import math
import pandas as pd

OUTPUT_CSV = "data/output.csv"
WATER_TEST_CSV = "data/water_test.csv"
WATER_OUTPUT_CSV = "data/water_output.csv"

WATER_SMILES = "O"

# ---------------------------------------------------------------------------
# 已知的真实参考值
# 来源：标准蒸汽表 / IAPWS-IF97 (Saul & Wagner 1987)
# 373.15K (100C) 是精确值（1atm的定义点）
# 453K (180C) 和 627.7K (354.5C) 是从标准蒸汽表插值得到的近似值
# ---------------------------------------------------------------------------
REFERENCE_PSAT = {
    # T(K) : (P_ref in Pa, 来源说明)
    373.15: (101325.0, "1 atm, 精确值 (水的标准沸点定义)"),
    453.05: (1_002_800.0, "标准蒸汽表 180C 附近, 近似值"),
    627.68: (17_500_000.0, "标准蒸汽表 354.5C 附近(接近临界点647.1K/22.06MPa), 近似值"),
}

def compare_to_reference(T, lnP_pred):
    """给定T和模型预测的lnP, 与REFERENCE_PSAT里最接近的T做对比"""
    P_pred = math.exp(lnP_pred)

    # 找到最接近的参考温度
    closest_T = min(REFERENCE_PSAT.keys(), key=lambda t: abs(t - T))
    P_ref, note = REFERENCE_PSAT[closest_T]

    diff = P_pred - P_ref
    ratio = P_pred / P_ref

    print(f"\n--- T = {T:.2f} K ---")
    print(f"模型预测 lnP        = {lnP_pred:.6f}")
    print(f"模型预测 P          = {P_pred:,.2f} Pa")
    print(f"参考值   P_ref      = {P_ref:,.2f} Pa   ({note}, 参考T={closest_T}K)")
    print(f"差值     P - P_ref  = {diff:,.2f} Pa")
    print(f"比值     P / P_ref  = {ratio:.4f}")
    print(f"相对误差            = {(ratio - 1) * 100:.2f}%")

# ---------------------------------------------------------------------------
# Part 1: 检查output.csv里已有的水数据
# ---------------------------------------------------------------------------
def part1_check_existing_output():
    print("=" * 60)
    print("Part 1: output.csv 中已有的水数据 vs 标准参考值")
    print("=" * 60)

    if not os.path.exists(OUTPUT_CSV):
        print(f"{OUTPUT_CSV} 不存在，跳过Part 1。")
        return

    df = pd.read_csv(OUTPUT_CSV)
    water_rows = df[df["smiles"] == WATER_SMILES]

    if len(water_rows) == 0:
        print(f"{OUTPUT_CSV} 中没有找到水(smiles=='{WATER_SMILES}')的记录。")
        return

    lnP_col = [c for c in df.columns if "lnP" in c][0]

    for _, row in water_rows.iterrows():
        compare_to_reference(row["T(K)"], row[lnP_col])


# ---------------------------------------------------------------------------
# Part 2: T=373.15K (100C) 的标准沸点验证
# ---------------------------------------------------------------------------
def part2_boiling_point_check():
    print("\n" + "=" * 60)
    print("Part 2: 水在100C(373.15K)的预测 vs 1atm(101325 Pa)")
    print("=" * 60)

    if os.path.exists(WATER_OUTPUT_CSV):
        df = pd.read_csv(WATER_OUTPUT_CSV)
        lnP_col = [c for c in df.columns if "lnP" in c][0]
        for _, row in df.iterrows():
            compare_to_reference(row["T(K)"], row[lnP_col])
        return

    # 还没跑过，生成测试文件并提示
    df = pd.DataFrame({"smiles": [WATER_SMILES], "T(K)": [373.15]})
    df.to_csv(WATER_TEST_CSV, index=False)
    print(f"\n已生成 {WATER_TEST_CSV}：")
    print(df)
    print("\n请运行以下命令进行预测, 然后重新运行本脚本:\n")
    print(
        f"python predict.py \\\n"
        f"    --checkpoint_dir saved_models/molecule_split/Wagner_mols \\\n"
        f"    --test_path {WATER_TEST_CSV} \\\n"
        f"    --preds_path {WATER_OUTPUT_CSV} \\\n"
        f"    --no_features_scaling \\\n"
        f"    --predict_only"
    )


def main():
    part1_check_existing_output()
    part2_boiling_point_check()


if __name__ == "__main__":
    main()