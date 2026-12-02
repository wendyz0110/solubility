import pandas as pd, numpy as np

df = pd.read_parquet("bigsoldb_dedup.parquet")
print("shape:", df.shape)

cols = list(df.columns)
# 粗分类
meta_like = [c for c in cols if any(k in c.lower() for k in
    ["smiles","solvent","solute","temp","source","logs","mole_fraction","mol/l","cas","name","group"])]
desc_like = [c for c in cols if c not in meta_like]

print("\n--- 元信息 / 目标 / 分组 相关列 ---")
for c in meta_like:
    print(f"  {c:35s} {str(df[c].dtype):10s} nNaN={df[c].isna().sum()}")

print(f"\n--- 疑似描述符列: {len(desc_like)} 个 ---")
print("  head:", desc_like[:8])
print("  tail:", desc_like[-8:])

# 关键判断
print("\n--- 关键检查 ---")
has_x   = any("mole_fraction" in c.lower() for c in cols)
has_desc= len(desc_like) > 50   # fastprop 用 Mordred 2D,通常上千列
print("  mole_fraction 列存在:", has_x, " → ln(x) 可零成本派生" if has_x else " → 需从 mol/L+密度反推(不理想)")
print("  描述符已内嵌:", has_desc, f"({len(desc_like)} 列)" if has_desc else " → 需要重贴")