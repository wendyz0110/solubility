#!/usr/bin/env python3
"""
generate_virtual_solubility_parallel.py

generate_virtual_solubility.py 的 2 进程并行版。

核心逻辑完全复用单进程版（sigma 表合并、SLE 求解、断点续算、原子写盘、
合并），这里只把"180 个块"分发给 2 个 worker 并行处理。

与单进程版【完全兼容】：
  - 共用同一个 virtual_output/ 目录和同样的分片命名 part_00000.parquet ...
  - 同样"分片已存在就跳过"，所以你单进程已经算好的 part 不会浪费，
    切到并行版会自动接着算剩下的块。
  - 原子写盘（.tmp -> os.replace）保证 Ctrl+C 不留损坏分片。

为什么按块分发而不是按行：
  每块自带固定行区间和确定的输出文件名，worker 之间互不干涉、无需通信，
  某块失败/中断只影响那一块，天然幂等。这是并行化最省心的切法。

内存（8GB 注意）：每个 worker 独立加载一份 sigma 字典（约几十 MB）。
  2 worker 内存翻倍但绝对量小，8GB 可承受。不建议在此机器上开更多进程。
"""

import os
import multiprocessing as mp

import pandas as pd

# 复用单进程版的全部函数与常量
import generate_pSol as G


N_WORKERS = 3  # 并行进程数（按需改；8GB 内存建议 <=2）


# 每个 worker 进程内的全局状态（fork 后各自持有一份，避免每块重复加载）
_W = {"table": None, "df_all": None, "sol_canon": None, "solv_canon": None}


def _worker_init(sle_input_path):
    """
    worker 进程初始化：加载 sigma 表 + 输入 parquet + canonical 映射。
    每个 worker 只做一次，之后处理多个块时复用。
    """
    table = G.build_sigma_table()
    df_all = pd.read_parquet(sle_input_path)
    sol_canon = {s: G.canonical_smiles(s)
                 for s in df_all[G.COL_SOLUTE_SMILES].unique()}
    solv_canon = {s: G.canonical_smiles(s)
                  for s in df_all[G.COL_SOLVENT_SMILES].unique()}
    G.clear_gamma_cache()
    _W.update(table=table, df_all=df_all,
              sol_canon=sol_canon, solv_canon=solv_canon)
    print(f"[worker {os.getpid()}] 初始化完成")


def _worker_chunk(i):
    """处理第 i 块。已存在分片则跳过。返回 (块号, 状态字符串)。"""
    part = G._part_path(i)
    if os.path.exists(part):
        return (i, "skip(已存在)")

    df_all = _W["df_all"]
    n = len(df_all)
    start, end = i * G.CHUNK_SIZE, min((i + 1) * G.CHUNK_SIZE, n)
    df_chunk = df_all.iloc[start:end]

    out_chunk, miss = G._process_chunk(
        df_chunk, _W["table"], _W["sol_canon"], _W["solv_canon"])

    # 原子写盘
    tmp = part + ".tmp"
    out_chunk.to_parquet(tmp, index=False)
    os.replace(tmp, part)
    if miss:
        pd.DataFrame(miss).to_csv(G._missing_path(i), index=False)

    n_conv = int(out_chunk["sle_converged"].sum())
    return (i, f"收敛 {n_conv:,}/{len(out_chunk):,} | 缺失 {len(miss)}")


def main():
    os.makedirs(G.OUTPUT_DIR, exist_ok=True)

    # 主进程先算总块数 + 覆盖率报告（用一次性加载，worker 里会各自再加载）
    df_all = pd.read_parquet(G.SLE_INPUT_PARQUET)
    n = len(df_all)
    n_chunks = (n + G.CHUNK_SIZE - 1) // G.CHUNK_SIZE
    print(f"[读取] {G.SLE_INPUT_PARQUET}: {n:,} 行 -> {n_chunks} 块"
          f"（每块 {G.CHUNK_SIZE:,}，{N_WORKERS} 进程并行）")

    # 待算的块（跳过已完成）
    todo = [i for i in range(n_chunks) if not os.path.exists(G._part_path(i))]
    done = n_chunks - len(todo)
    if done:
        print(f"[续算] {done}/{n_chunks} 块已完成，剩 {len(todo)} 块待算")
    if not todo:
        print("[全部已完成] 直接合并")
        G.merge_parts(n_chunks)
        return

    # 用进程池：initializer 让每个 worker 只加载一次 sigma 表/输入
    ctx = mp.get_context("spawn")  # spawn 更稳（macOS 默认，避免 fork 副作用）
    with ctx.Pool(processes=N_WORKERS,
                  initializer=_worker_init,
                  initargs=(G.SLE_INPUT_PARQUET,)) as pool:
        # imap_unordered：谁先算完谁先返回，实时打印进度
        for done_count, (i, status) in enumerate(
                pool.imap_unordered(_worker_chunk, todo), 1):
            print(f"[块 {i} 完成] {status}  "
                  f"（进度 {done_count}/{len(todo)}）")

    # 全部块算完 -> 合并
    remaining = [i for i in range(n_chunks) if not os.path.exists(G._part_path(i))]
    if remaining:
        print(f"\n[未完成] 还剩 {len(remaining)} 块（可能被中断）。"
              f"重跑本脚本会从这些块继续。")
    else:
        G.merge_parts(n_chunks)


if __name__ == "__main__":
    main()