#!/usr/bin/env python3
"""
verify_temperature_gradient.py

在【正式预训练前】验证虚拟数据的温度梯度 (dlogS/dT) 特性，为 pretrain.py 的
Sobolev 梯度 loss 决策（分组键、mask 策略）提供依据。

背景
----
pretrain 用 Sobolev loss：除了拟合 logS 本身，还约束模型对温度的导数 dŷ/dT
逼近数据的有限差分梯度。虚拟数据换了单位（ln x）和温度网格后，旧的验证结论
（负梯度%、极端梯度%、标准化换算系数）需要重新确认，否则 mask 策略可能不对。

本脚本【只读 4 列】(solute_smiles/solvent_smiles/logS/temperature)，不碰描述符，
所以能把所有分片流式读进来也不占多少内存。

产出（打印 + 可选存 json）：
  1) 每条 (solvent,solute) 曲线的有限差分梯度分布
  2) 负梯度占比（解析 SLE 曲线应严格单调 -> 期望接近 0）
  3) 极端梯度占比 + 是否落在曲线端点（近熔点合法陡升 vs 数值噪声）
  4) 标准化空间的换算系数（物理梯度 -> 标准化梯度），供 loss scale 对照
  5) 单点组统计（无法算梯度的曲线）
"""

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ---- 配置 ----
SHARD_DIR = Path("../pretrain_input")          # 分片目录（按你的实际路径改）
SHARD_GLOB = "part_*.parquet"
OUT_JSON = Path("gradient_verification.json")

# 与 pretrain 一致的分组键（虚拟数据去 source）
GROUP_KEYS = ["solvent_smiles", "solute_smiles"]
TARGET_COL = "logS"          # 值为 ln(x)
TEMP_COL = "temperature"

EXTREME_QUANTILE = 0.999     # 定义"极端梯度"的分位（仅用于统计，不做 mask）


def load_shards():
    """流式读所有分片的 4 个必要列，拼成一个 DataFrame。"""
    parts = sorted(glob.glob(str(SHARD_DIR / SHARD_GLOB)))
    if not parts:
        raise SystemExit(f"[错误] {SHARD_DIR}/{SHARD_GLOB} 没找到分片")
    cols = GROUP_KEYS + [TARGET_COL, TEMP_COL]
    frames = []
    for p in parts:
        frames.append(pd.read_parquet(p, columns=cols))
    df = pd.concat(frames, ignore_index=True)
    print(f"[读取] {len(parts)} 分片 -> {len(df):,} 行, 列 {cols}")
    return df


def compute_physical_gradients(df):
    """
    对每条 (solvent,solute) 曲线，用有限差分算【物理空间】dlogS/dT。
    返回：grads(与 df 行对齐的一维数组，单点/端点按 np.gradient 规则), 曲线统计。
    """
    n = len(df)
    work = df[GROUP_KEYS].copy()
    work["y"] = df[TARGET_COL].to_numpy()
    work["T"] = df[TEMP_COL].to_numpy()
    work["idx"] = np.arange(n)

    def _grad_of_group(r):
        if len(r["y"]) == 1:
            return [np.nan]
        order = np.argsort(r["T"])
        unorder = np.argsort(order)
        y = np.asarray(r["y"])[order]
        T = np.asarray(r["T"])[order]
        # 温度可能有重复点（同温多次）——np.gradient 要求严格递增，去重保护
        if len(np.unique(T)) < 2:
            return [np.nan] * len(r["y"])
        g = np.gradient(y, T)
        return [g[i] for i in unorder]

    grouped = work.groupby(GROUP_KEYS)[["y", "T", "idx"]].aggregate(list)
    grouped["grad"] = grouped.apply(_grad_of_group, axis=1)

    # 记录每条曲线的端点位置（用于判断极端梯度是否在边界）
    is_endpoint = np.zeros(n, dtype=bool)
    for _, r in grouped.iterrows():
        idxs = np.asarray(r["idx"])
        Ts = np.asarray(r["T"])
        if len(idxs) >= 2:
            order = np.argsort(Ts)
            is_endpoint[idxs[order[0]]] = True   # 最低温端
            is_endpoint[idxs[order[-1]]] = True  # 最高温端

    exploded = grouped.explode(["grad", "idx"]).sort_values("idx")
    grads = exploded["grad"].to_numpy(dtype=np.float64)

    n_curves = int(grouped.shape[0])
    n_singleton = int(sum(len(v) == 1 for v in grouped["y"]))
    return grads, is_endpoint, n_curves, n_singleton


def main():
    df = load_shards()
    n = len(df)

    grads, is_endpoint, n_curves, n_singleton = compute_physical_gradients(df)

    finite = np.isfinite(grads)
    g_finite = grads[finite]
    n_nan = int((~finite).sum())

    # --- 基本分布 ---
    print("\n" + "=" * 60)
    print("温度梯度验证 (dlogS/dT, 物理空间)")
    print("=" * 60)
    print(f"曲线数 (solvent,solute): {n_curves}（单点曲线 {n_singleton}）")
    print(f"可算梯度点: {finite.sum():,}/{n:,} | NaN(单点/退化) {n_nan:,} ({n_nan/n:.2%})")
    print()
    print("梯度分布 (物理):")
    for q in [0, 1, 50, 99, 99.9, 100]:
        print(f"  {q:5.1f}%: {np.percentile(g_finite, q):+.4f}")
    print(f"  mean {g_finite.mean():+.4f} | std {g_finite.std():.4f}")

    # --- 负梯度（SLE 曲线应严格单调递增：T升 -> 溶解度升 -> logS 升，故 grad>0）---
    n_neg = int((g_finite < 0).sum())
    print()
    print(f"[单调性] 负梯度点: {n_neg:,}/{len(g_finite):,} ({n_neg/len(g_finite):.4%})")
    print("  （解析 SLE 曲线应严格单调，负梯度接近 0 才正常；偏高说明数据有问题）")

    # --- 极端梯度 + 是否在端点 ---
    thr = np.quantile(np.abs(g_finite), EXTREME_QUANTILE)
    extreme_mask = np.abs(grads) >= thr
    extreme_mask &= finite
    n_extreme = int(extreme_mask.sum())
    n_extreme_endpoint = int((extreme_mask & is_endpoint).sum())
    print()
    print(f"[极端梯度] |grad| >= {EXTREME_QUANTILE:.1%}分位 ({thr:.4f}): "
          f"{n_extreme:,} ({n_extreme/len(g_finite):.4%})")
    if n_extreme:
        print(f"  其中落在曲线端点(近熔点/最低温): {n_extreme_endpoint} "
              f"({n_extreme_endpoint/n_extreme:.1%})")
        print("  （端点占比高 -> 极端值多是近熔点合法陡升，非噪声 -> 不该 mask）")

    # --- 标准化换算系数 ---
    #   pretrain 里梯度是在【标准化空间】算的：grad_scaled = grad_phys * (std_T / std_y)
    #   这个系数供你对照 loss 里的 _scale_factor 是否合理。
    std_y = df[TARGET_COL].std()
    std_T = df[TEMP_COL].std()
    conv = std_T / std_y
    print()
    print(f"[标准化换算] std(logS)={std_y:.4f} | std(T)={std_T:.4f}")
    print(f"  物理梯度 -> 标准化梯度 换算系数 (std_T/std_y): {conv:.4f}")
    print(f"  标准化空间梯度 99.9%分位: "
          f"{np.percentile(np.abs(g_finite)*conv, 99.9):.4f}")

    # --- 结论建议 ---
    print()
    print("=" * 60)
    print("建议")
    print("=" * 60)
    neg_pct = n_neg / len(g_finite)
    endpoint_pct = (n_extreme_endpoint / n_extreme) if n_extreme else 0
    if neg_pct < 0.001:
        print("✓ 负梯度极低 -> 曲线单调，无 sign 噪声")
    else:
        print(f"⚠ 负梯度 {neg_pct:.2%} 偏高 -> 检查数据是否有非单调/异常")
    if endpoint_pct > 0.2:
        print("✓ 极端梯度多在端点 -> 近熔点合法陡升，建议 GRAD_MASK_MODE='none'")
    else:
        print("? 极端梯度端点占比低 -> 可能有数值噪声，考虑 mask 或上游 ΔT 守卫")

    # --- 存 json ---
    meta = {
        "n_rows": n, "n_curves": n_curves, "n_singleton": n_singleton,
        "n_nan_grad": n_nan,
        "neg_gradient_frac": neg_pct,
        "extreme_quantile": EXTREME_QUANTILE,
        "extreme_threshold": float(thr),
        "n_extreme": n_extreme,
        "extreme_at_endpoint_frac": endpoint_pct,
        "std_logS": float(std_y), "std_T": float(std_T),
        "standardize_conversion": float(conv),
        "grad_phys_pctiles": {str(q): float(np.percentile(g_finite, q))
                              for q in [0, 1, 50, 99, 99.9, 100]},
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"\n[保存] 验证结果 -> {OUT_JSON}")


if __name__ == "__main__":
    main()