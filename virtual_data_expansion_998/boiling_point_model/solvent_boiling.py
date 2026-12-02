#!/usr/bin/env python3
"""
solvent_boiling.py

用 COSMO_SAC_VLE_LLE_chemprop.ipynb 第四部分【已验证】的 chemprop v1 代码，
对 sle_pairs.csv 里每个唯一溶剂算沸点 T_boil (K)，追加列写回。

模型加载 / lnP 预测部分【原样照搬 notebook cell 17-18】。
关键：本脚本顶部用 sys.path 强制加载 cosmo_sac/chemprop_VP 下的【定制版】
    chemprop（支持 temperatures 参数），而非 conda 里的标准 chemprop。
    这是让 notebook 代码能跑通的前提——标准版会报 temperatures 参数不认。
    另：删掉了 notebook 里的 '--predict_only'（某些版本不认，删除不影响加载）。

沸点求解【改进】：notebook cell 20 用 T=0 起步 +0.1 线性扫到 760mmHg，
    对 948 个溶剂太慢。这里改成 brentq 在 log 空间反解 P_sat(T)=P_target，
    数值等价但快得多。

只对【唯一】溶剂算沸点（948 个），再按 solvent_smiles 映射回 90 万+ 行，
    因为沸点是溶剂固有属性，与配对溶质无关。

依赖：chemprop v1, scipy, rdkit, pandas
"""

import os
import sys
import math
import argparse
from functools import lru_cache
from collections import OrderedDict

# ============================================================
# 关键：强制使用本地【定制版】chemprop（支持 temperatures 参数）
# ============================================================
# 标准 pip 安装的 chemprop 不认 MoleculeDatapoint(temperatures=...)，
# 会报 "unexpected keyword argument 'temperatures'"。
# 蒸气压 Wagner 模型依赖的是 cosmo_sac/chemprop_VP/ 下的定制源码
# （data/data.py 第 60 行有 temperatures 参数）。
# 这一行把该目录插到 sys.path 最前面，保证 import chemprop 加载的是它，
# 而不是 conda 环境里的标准版。必须在 import chemprop 之前执行。
#
# CUSTOM_CHEMPROP_DIR 指到【chemprop 包的父目录】(即 chemprop_VP)，
# 不是 chemprop_VP/chemprop 本身。
# TODO: 确认这个路径相对你运行位置正确；也可以写成绝对路径。
CUSTOM_CHEMPROP_DIR = os.path.expanduser(
    "~/Desktop/solubility/virtual_data_expansion_998/boiling_point_model/chemprop_VP"
)
sys.path.insert(0, CUSTOM_CHEMPROP_DIR)

import pandas as pd
from scipy.optimize import brentq

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

# ---- chemprop imports（现在会从上面的定制目录加载）----
from chemprop.args import PredictArgs
from chemprop.train import load_model
from chemprop.train.predict import predict
from chemprop.data import MoleculeDatapoint, MoleculeDataset, MoleculeDataLoader

# 启动时自检：确认加载的确实是定制版（含 temperatures 支持），否则早点报错
import inspect as _inspect
if "temperatures" not in _inspect.signature(MoleculeDatapoint.__init__).parameters:
    raise SystemExit(
        "[错误] 加载到的 chemprop 不支持 temperatures 参数——"
        f"说明没用上定制版。检查 CUSTOM_CHEMPROP_DIR: {CUSTOM_CHEMPROP_DIR}\n"
        f"实际加载的 chemprop: {__import__('chemprop').__file__}"
    )
print(f"[chemprop] 使用定制版: {__import__('chemprop').__file__}")


# ============================================================
# 配置
# ============================================================

CHECKPOINT_DIR = "chemprop_VP/saved_models/molecule_split/Wagner_mols"

# 沸点判据目标压力（Pa）。notebook 用 760 mmHg = 1 atm = 101325 Pa。
# TODO: 若要用 1 bar，改成 100000。
P_TARGET_PA = 101325.0

# 安全余量：下游上限 = SAFETY_FRAC * T_boil（乘在开尔文上）
SAFETY_FRAC = 0.95

# brentq 搜索区间（K）
T_SEARCH_LOW = 150.0
T_SEARCH_HIGH = 700.0

# ---- I/O ----
INPUT_PATH = "../sle_pairs.csv"
OUTPUT_PATH = "../sle_pairs.csv"
SOLVENT_COL = "solvent_smiles"
TBOIL_COL = "solvent_Tboil_K"


# ============================================================
# 模型加载 + lnP 预测（照搬 notebook cell 18，仅删 --predict_only）
# ============================================================

_args = PredictArgs().parse_args([
    "--checkpoint_dir", CHECKPOINT_DIR,
    "--test_path", "/dev/null",
    "--preds_path", "/dev/null",
    "--no_features_scaling",
    # "--predict_only",   # 当前 chemprop v1 版本不认此参数，已删除
])
_args, _train_args, _models, _scalers, _, _ = load_model(_args, generator=False)


@lru_cache(maxsize=4096)
def _predict_lnP(smiles: str, T_kelvin: float) -> float:
    """内存中构造单点，跑 Wagner ensemble(10 模型)，返回平均 lnP (Pa)。"""
    dp = MoleculeDatapoint(smiles=[smiles],
                           row=OrderedDict({"smiles": smiles}),
                           temperatures=[T_kelvin])
    dataset = MoleculeDataset([dp])
    loader = MoleculeDataLoader(dataset=dataset, batch_size=1, num_workers=0)

    total = 0.0
    for model, scaler_list in zip(_models, _scalers):
        scaler, _, _, _, T_scaler = scaler_list
        if T_scaler is not None:
            dataset.reset_features_and_targets()
            dataset.set_ts(T_scaler.transform(dataset.temperatures()).tolist())
        total += predict(model=model, data_loader=loader, scaler=scaler)[0][0]
    return total / len(_models)


# ============================================================
# 反解沸点（brentq 替代 notebook 的线性扫描）
# ============================================================

def predict_boiling_point(smiles: str,
                          p_target_pa: float = P_TARGET_PA,
                          t_low: float = T_SEARCH_LOW,
                          t_high: float = T_SEARCH_HIGH):
    """P_sat(T)=p_target 的 T。log 空间 brentq 求根。失败返回 None。"""
    ln_target = math.log(p_target_pa)

    def f(T):
        return _predict_lnP(smiles, T) - ln_target

    if f(t_low) * f(t_high) > 0:
        return None  # 沸点不在搜索区间
    return brentq(f, t_low, t_high, xtol=0.1)


def canonicalize(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None


# ============================================================
# 批量：唯一溶剂算沸点 -> 映射回全表
# ============================================================

def compute_unique_boiling(unique_smiles):
    result = {}
    n = len(unique_smiles)
    print(f"[沸点] 对 {n} 个唯一溶剂求沸点...")
    for idx, smi in enumerate(unique_smiles, 1):
        cano = canonicalize(smi)
        if cano is None:
            result[smi] = None
        else:
            try:
                result[smi] = predict_boiling_point(cano)
            except Exception as e:  # noqa
                # 打出真实异常，别再吞掉
                print(f"  [warn] {smi}: {type(e).__name__}: {e}")
                result[smi] = None
        if idx % 25 == 0 or idx == n:
            done = sum(v is not None for v in result.values())
            print(f"  ...{idx}/{n}（成功 {done}）")
    return result


def add_boiling_column(input_path, output_path, solvent_col):
    df = pd.read_csv(input_path)
    if solvent_col not in df.columns:
        raise SystemExit(f"[错误] 找不到溶剂列 '{solvent_col}'。实际列: {list(df.columns)}")

    uniq = df[solvent_col].dropna().unique().tolist()
    print(f"[读取] {input_path}: {len(df):,} 行, 唯一溶剂 {len(uniq)} 个")

    tboil_map = compute_unique_boiling(uniq)

    n_ok = sum(v is not None for v in tboil_map.values())
    if n_ok == 0:
        raise SystemExit("[错误] 没有任何溶剂成功算出沸点——检查上面的异常信息，"
                         "多半是 chemprop 版本 / checkpoint 路径问题。已中止，不写文件。")

    # map 回全表；round 前先转成可空 float，避免 None 触发 round 崩溃
    df[TBOIL_COL] = df[solvent_col].map(tboil_map).astype("float64").round(2)

    n_missing = df[TBOIL_COL].isna().sum()
    n_solv_missing = sum(v is None for v in tboil_map.values())
    df.to_csv(output_path, index=False)
    print(f"[完成] 写出 {output_path}")
    print(f"        追加列 '{TBOIL_COL}'；缺沸点溶剂 {n_solv_missing}/{len(uniq)} 个，"
          f"影响 {n_missing:,} 行")


def selftest():
    """常见溶剂验证：水~373K, 乙醇~351K, 甲苯~384K。"""
    for name, smi, ref in [("water", "O", 373.15),
                           ("ethanol", "CCO", 351.4),
                           ("toluene", "Cc1ccccc1", 383.8)]:
        tb = predict_boiling_point(smi)
        if tb is None:
            print(f"  {name:8s}: 求根失败")
        else:
            print(f"  {name:8s}: 预测 {tb:.1f}K  参考 {ref:.1f}K  偏差 {tb-ref:+.1f}K")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=INPUT_PATH)
    ap.add_argument("--out", dest="out", default=OUTPUT_PATH)
    ap.add_argument("--solvent-col", default=SOLVENT_COL)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
    else:
        add_boiling_column(args.inp, args.out, args.solvent_col)


if __name__ == "__main__":
    main()