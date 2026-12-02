"""
clean_descriptors.py - 清洗描述符 + 填 0，产出可训练的 clean parquet

最终方案（自检阶段确认）：
  1) 删死列：用 drop_cols.txt（全 NaN / 常数 / nan_frac>0.9，共 676 列）
  2) 填 0：剩余列的 NaN 填 0
       - 描述符 NaN 语义 = "该结构不存在" = 0，是结构性零而非统计缺失，
         所以填 0 而非中位数；填 0 是常数、无泄漏、无需每折重算。
  说明：不再做"全量填0后常数"的兜底——全量层面没被删的列必有非零方差，
        填0不会让它在全量变常数。真正的隐患是【某折 train 子集】上可能出现
        常数列(除零)，那属于标准化环节的健壮性问题，在 train/hpo 的
        standard_scale 处单独加除零保护，不在这里删列。

产出：
  - bigsoldb_fastprop_clean.parquet / bigsoldb_hpo_clean.parquet /
    bigsoldb_traintest_clean.parquet
    （溶质划分完全不动，只删列 + 填 0；列名顺序与原文件一致，仅少了被删列）
  - keep_columns.json：最终保留描述符列（solute/solvent 分开）+ 各自维度，
    供下游 train/hpo 取列、以及改 classes.py（路线 A）用
  - 每个产物自检：描述符区【全文件】NaN=0（子集常数列由标准化补丁处理，不在此报错）

内存：全量 ~2.5GB、容器 <4GB，全程流式（按行 batch），不整表载入。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ---- 输入 ----
FULL_IN = Path("../../data/bigsoldb_fastprop.parquet")
HPO_IN = Path("../hpo/bigsoldb_hpo.parquet")
TT_IN = Path("../../data/bigsoldb_traintest.parquet")
DROP_TXT = Path("drop_cols.txt")

# ---- 输出 ----
FULL_OUT = Path("../../data/bigsoldb_fastprop_clean.parquet")
HPO_OUT = Path("../hpo/bigsoldb_hpo_clean.parquet")
TT_OUT = Path("../../data/bigsoldb_traintest_clean.parquet")
KEEP_JSON = Path("keep_columns.json")

META_MAYBE = ["solute_smiles", "source", "solvent_smiles", "logS", "temperature"]
BATCH_ROWS = 4000


def is_desc(c: str) -> bool:
    return c.startswith(("solute_", "solvent_")) and not c.endswith("_smiles")


def resolve_keep(reference_parquet, drop_set):
    """用参考文件(全量)的列顺序，定出保留的描述符列（保持原顺序）。"""
    cols = pq.ParquetFile(reference_parquet).schema_arrow.names
    desc = [c for c in cols if is_desc(c)]
    keep_desc = [c for c in desc if c not in drop_set]
    return keep_desc


def clean_one(in_path: Path, out_path: Path, keep_desc, keep_set):
    """流式：保留 META + keep_desc；描述符列 null 和 float-NaN 都填 0；列顺序不变。"""
    pf = pq.ParquetFile(in_path)
    src_cols = pf.schema_arrow.names
    meta_present = [c for c in META_MAYBE if c in src_cols]
    # 保持“原文件里的相对顺序”：meta 按原顺序 + 描述符按 keep_desc 顺序
    out_cols = [c for c in src_cols if c in meta_present] + [c for c in keep_desc if c in src_cols]

    writer = None
    try:
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=out_cols):
            tbl = pa.Table.from_batches([batch])
            arrays, names = [], []
            for name in out_cols:
                col = tbl.column(name)
                if name in keep_set:
                    # 先填 arrow null，再把 float NaN 也换成 0
                    a = np.asarray(pc.fill_null(col, 0.0), dtype=np.float32)
                    a = np.nan_to_num(a, nan=0.0)
                    arrays.append(pa.array(a, type=pa.float32()))
                else:
                    arrays.append(col)
                names.append(name)
            out_tbl = pa.table(arrays, names=names)
            if writer is None:
                writer = pq.ParquetWriter(out_path, out_tbl.schema)
            writer.write_table(out_tbl)
    finally:
        if writer is not None:
            writer.close()


def verify(path: Path, keep_desc):
    """自检：全文件描述符区 NaN 必须为 0。（子集常数列不在此判定，由标准化补丁处理）"""
    pf = pq.ParquetFile(path)
    n = 0
    s1 = np.zeros(len(keep_desc)); s2 = np.zeros(len(keep_desc)); n_nan = 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=keep_desc):
        arr = np.column_stack([np.asarray(batch.column(i), dtype=np.float64) for i in range(len(keep_desc))])
        n_nan += int(np.isnan(arr).sum())
        s1 += np.nansum(arr, axis=0); s2 += np.nansum(arr * arr, axis=0); n += arr.shape[0]
    mean = s1 / n; var = s2 / n - mean * mean
    n_const_full = int((var < 1e-12).sum())  # 仅报告，不报错（全量应为 0；子集常数属正常）
    ok = (n_nan == 0)
    print(f"  [verify] {path.name}: rows={n} desc={len(keep_desc)} | NaN={n_nan} "
          f"| 本文件常数列={n_const_full} " + ("OK" if ok else "  <-- NaN 未清零!"))
    return ok


def main():
    drop_set = set(l.strip() for l in open(DROP_TXT) if l.strip())
    if not FULL_IN.exists():
        raise FileNotFoundError(f"需要全量文件作为列顺序基准: {FULL_IN}")

    keep_desc = resolve_keep(FULL_IN, drop_set)
    keep_set = set(keep_desc)
    n_sol = sum(c.startswith("solute_") for c in keep_desc)
    n_slv = sum(c.startswith("solvent_") for c in keep_desc)
    print(f"[drop] 删除 {len(drop_set)} 列 | 保留描述符 {len(keep_desc)} = solute {n_sol} + solvent {n_slv}")

    with open(KEEP_JSON, "w") as fh:
        json.dump({
            "keep_desc": keep_desc,
            "keep_solute": [c for c in keep_desc if c.startswith("solute_")],
            "keep_solvent": [c for c in keep_desc if c.startswith("solvent_")],
            "n_solute": n_sol, "n_solvent": n_slv,
        }, fh)
    print(f"[keep] wrote {KEEP_JSON}")

    for in_p, out_p in [(FULL_IN, FULL_OUT), (HPO_IN, HPO_OUT), (TT_IN, TT_OUT)]:
        if not in_p.exists():
            print(f"[skip] {in_p.name} 不存在"); continue
        print(f"[clean] {in_p.name} -> {out_p.name}")
        clean_one(in_p, out_p, keep_desc, keep_set)
        verify(out_p, keep_desc)

    print("\n" + "=" * 56)
    print("下游（路线 A）改 classes.py 需要的维度：")
    print(f"  N_SOLUTE  = {n_sol}")
    print(f"  N_SOLVENT = {n_slv}")
    print("  keep_columns.json 里有精确列名，train/hpo 取列时改用它，")
    print("  不要再用 ALL_2D 全量列名（否则会 KeyError）。")
    print("=" * 56)


if __name__ == "__main__":
    main()