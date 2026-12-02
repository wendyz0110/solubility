#!/usr/bin/env python3
"""
peek_parquet.py — 像 df.head(5) 一样快速看一个 parquet 文件。

用法: 改下面配置区的 PATH 然后直接跑
    python peek_parquet.py
"""

import pandas as pd

# =====================================================================
# 配置区 —— 改这几行就行
# =====================================================================
PATH = "../../try_and_match/data/bigsoldb_dedup.parquet"   # parquet 文件路径
ROWS = 1                            # 打印前几行
COL_PREFIX = None                    # 只看某前缀的列, 如 "solute_" / "sigma_profile"; None = 全部
ALL_COLS = True                     # True = 不折叠列完整打印(宽表会刷屏)
# =====================================================================


def main():
    df = pd.read_parquet(PATH)

    # ---- 基本信息 ----
    print(f"文件      : {PATH}")
    print(f"形状 shape: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"内存占用  : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    # ---- 可选: 按前缀筛列 ----
    view = df
    if COL_PREFIX:
        cols = [c for c in df.columns if str(c).startswith(COL_PREFIX)]
        if not cols:
            print(f"[警告] 没有列以 '{COL_PREFIX}' 开头")
            return
        view = df[cols]
        print(f"筛列    : 前缀 '{COL_PREFIX}' -> {len(cols)} 列")

    # ---- 表头 + dtype ----
    print("\n--- 列名 & dtype ---")
    with pd.option_context("display.max_rows", None):
        print(view.dtypes)

    # ---- head ----
    print(f"\n--- head({ROWS}) ---")
    with pd.option_context(
        "display.width", None,
        "display.max_columns", (None if ALL_COLS else 20),
        "display.max_colwidth", 40,
    ):
        print(view.head(ROWS))


if __name__ == "__main__":
    main()