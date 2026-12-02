"""
验证脚本 v3: 在论文 Table 1 的三个基准还原温度 (Tr = 0.4 / 0.65 / 0.9)
基础上, 额外增加水在 100C (373.15K, 标准沸点, 1atm=101325Pa) 这个最经典的
基准点, 一起跑 Wagner25-EE (mfp-sum, molecule split) 模型, 与 IAPWS 参考
蒸气压对比, 并把论文 Table 1 中 mfp-sum Wagner EE 在三个 Tr 点的 AARD
作为对照 (AARD 本身就是比例, 如 0.234 表示 23.4%, 不是 0.234%)。

Part 1: 反推 Tr 对应的温度点 (Tc(水)=647.096K, IAPWS), 加上 100C 这个固定点
Part 2: 生成预测输入CSV, 打印运行 predict.py 的命令
Part 3: 读取预测结果, 用IAPWS公式算参考值, 计算相对偏差(比例形式),
        与论文AARD(同样是比例形式)对比
"""

import os
import math
import pandas as pd

WATER_SMILES = "O"
TC_WATER = 647.096  # K, IAPWS 水的临界温度

TEST_CSV = "data/water_Tr_test.csv"
OUTPUT_CSV = "data/water_Tr_output.csv"

# 测试点列表: 论文Table1的三个Tr基准点 + 额外的100C标准沸点
# paper_aard 来自 Table1, mfp-sum Wagner EE 列 (本身是比例, 0.234=23.4%)
# 沸点这个额外点论文里没有对应的AARD, 设为 None
TEST_POINTS = [
    {"label": "Tr=0.40",        "Tr": 0.40, "T": 0.40 * TC_WATER,  "paper_aard": 1.598},
    {"label": "Tr=0.65",        "Tr": 0.65, "T": 0.65 * TC_WATER,  "paper_aard": 0.453},
    {"label": "Tr=0.90",        "Tr": 0.90, "T": 0.90 * TC_WATER,  "paper_aard": 0.234},
    {"label": "100C (标准沸点)", "Tr": 373.15 / TC_WATER, "T": 373.15, "paper_aard": None},
]


# ---------------------------------------------------------------------------
# IAPWS 参考公式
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
    return p_MPa * 1e6  # 转成 Pa


def psub_ice_Pa(T):
    """IAPWS 冰(Ih)升华压力公式, 适用 ~50K <= T <= 273.16K"""
    Tt = 273.16
    pt = 611.657  # Pa, 三相点压力
    a = [-0.212144006e2, 0.273203819e2, -0.610598130e1]
    b = [0.00333333333, 0.120666667e1, 0.170333333e1]
    theta = T / Tt
    s = sum(a[i] * theta**b[i] for i in range(3))
    return pt * math.exp((Tt / T) * s)


def reference_psat(T):
    """根据T选择液-气饱和蒸气压公式还是冰升华压力公式, 返回 (P_ref_Pa, 说明)"""
    if T >= 273.15:
        return psat_liquid_Pa(T), "IAPWS-IF97 液-气饱和蒸气压公式"
    else:
        return psub_ice_Pa(T), "IAPWS 冰升华压力公式 (T低于三相点273.16K)"


# ---------------------------------------------------------------------------
# Part 1: 生成测试点列表
# ---------------------------------------------------------------------------
def part1_show_test_points():
    print("=" * 60)
    print("Part 1: 测试点一览")
    print(f"Tc(水) = {TC_WATER} K (IAPWS)")
    print("=" * 60)
    rows = []
    for pt in TEST_POINTS:
        T = pt["T"]
        note = ""
        if T < 273.15:
            note = "  注意: 低于三相点(273.16K), 处于冰的升华区, 参考值将用升华公式"
        print(f"{pt['label']:14s} (Tr={pt['Tr']:.4f})  ->  T = {T:.4f} K "
              f"({T - 273.15:.2f} C){note}")
        rows.append({"smiles": WATER_SMILES, "T(K)": T})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part 2: 生成测试CSV
# ---------------------------------------------------------------------------
def part2_generate_test_csv(df):
    print("\n" + "=" * 60)
    print("Part 2: 生成预测输入文件")
    print("=" * 60)
    os.makedirs(os.path.dirname(TEST_CSV), exist_ok=True)
    df.to_csv(TEST_CSV, index=False)
    print(f"已生成 {TEST_CSV}:")
    print(df)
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
# Part 3: 模型预测 vs IAPWS参考值 vs 论文Table1 AARD
# ---------------------------------------------------------------------------
def part3_compare():
    print("\n" + "=" * 60)
    print("Part 3: 模型预测 vs IAPWS参考值 vs 论文Table1 AARD (mfp-sum Wagner EE)")
    print("注意: AARD本身就是比例 (0.234 表示 23.4%, 不是 0.234%)")
    print("=" * 60)

    df = pd.read_csv(OUTPUT_CSV)
    lnP_col = [c for c in df.columns if "lnP" in c][0]

    # 假设输出CSV的行顺序与TEST_POINTS对应的输入顺序一致 (predict.py保持输入行顺序)
    for pt, (_, row) in zip(TEST_POINTS, df.iterrows()):
        T = row["T(K)"]
        lnP_pred = row[lnP_col]
        P_pred = math.exp(lnP_pred)
        P_ref, note = reference_psat(T)

        rel_dev = P_pred / P_ref - 1  # 比例形式, 不乘100

        print(f"\n--- {pt['label']} (Tr={pt['Tr']:.4f}, T = {T:.2f} K) ---")
        print(f"模型预测 lnP(Pa)        = {lnP_pred:.6f}")
        print(f"模型预测 P              = {P_pred:,.3f} Pa")
        print(f"参考值   P_ref          = {P_ref:,.3f} Pa   ({note})")
        print(f"相对偏差 P_pred/P_ref-1 = {rel_dev:+.4f}  (即 {rel_dev*100:+.2f}%)")
        if pt["paper_aard"] is not None:
            print(f"论文 Table1 mfp-sum Wagner EE AARD @ Tr={pt['Tr']:.2f} "
                  f"= {pt['paper_aard']:.3f}  (即 {pt['paper_aard']*100:.1f}%)")
        else:
            print("(论文Table1中没有这个点对应的AARD基准, 仅作为额外参考)")


def main():
    if os.path.exists(OUTPUT_CSV):
        part3_compare()
    else:
        df = part1_show_test_points()
        part2_generate_test_csv(df)


if __name__ == "__main__":
    main()