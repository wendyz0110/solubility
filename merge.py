import pandas as pd
from pathlib import Path


# ============================================================
# 1. 文件路径
# ============================================================

BIGSOLDB_PATH = Path("data/BigSolDBv2.1_raw.csv")
VIRTUAL_PATH = Path("暂时没用/virtual_data_benchmark.csv")

OUTPUT_PATH = Path("merged_solubility_mol_fraction.csv")

# ============================================================
# 2. 读取 BigSolDB
# ============================================================

bigsol = pd.read_csv(BIGSOLDB_PATH, low_memory=False)

# 按照 BigSolDB 中的实际列名进行选择和重命名
bigsol = bigsol.rename(
    columns={
        "SMILES_Solute": "solute_smiles",
        "SMILES_Solvent": "solvent_smiles",
        "Temperature_K": "temperature",
        "Solubility(mole_fraction)": "solubility_mol_fraction",
    }
)

required_bigsol_columns = [
    "solute_smiles",
    "solvent_smiles",
    "temperature",
    "solubility_mol_fraction",
]

missing_bigsol_columns = [
    col for col in required_bigsol_columns
    if col not in bigsol.columns
]

if missing_bigsol_columns:
    raise KeyError(
        f"BigSolDB 缺少以下必要列：{missing_bigsol_columns}\n"
        f"当前实际列名为：\n{bigsol.columns.tolist()}"
    )

bigsol = bigsol[required_bigsol_columns].copy()

# BigSolDB 截图中没有明确看到统一的 source 列，
# 因此将这个文件的数据来源标记为 BigSolDBv2.1
bigsol["source"] = "BigSolDBv2.1"


# ============================================================
# 3. 读取 virtual benchmark
# ============================================================

virtual = pd.read_csv(VIRTUAL_PATH, low_memory=False)

virtual = virtual.rename(
    columns={
        "temperature": "temperature",
        "solubility_mol_fraction": "solubility_mol_fraction",
    }
)

required_virtual_columns = [
    "solute_smiles",
    "solvent_smiles",
    "temperature",
    "solubility_mol_fraction",
    "source",
]

missing_virtual_columns = [
    col for col in required_virtual_columns
    if col not in virtual.columns
]

if missing_virtual_columns:
    raise KeyError(
        f"virtual_data_benchmark 缺少以下必要列："
        f"{missing_virtual_columns}\n"
        f"当前实际列名为：\n{virtual.columns.tolist()}"
    )

virtual = virtual[required_virtual_columns].copy()


# ============================================================
# 4. 合并前的数据清洗
# ============================================================

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # SMILES 和 source 统一转成字符串，并去除首尾空格
    for col in ["solute_smiles", "solvent_smiles", "source"]:
        df[col] = df[col].astype("string").str.strip()

    # 温度和溶解度转为数值
    # 无法转换的内容会变成 NaN
    df["temperature"] = pd.to_numeric(
        df["temperature"],
        errors="coerce"
    )

    df["solubility_mol_fraction"] = pd.to_numeric(
        df["solubility_mol_fraction"],
        errors="coerce"
    )

    # 去除必要字段缺失的行
    df = df.dropna(
        subset=[
            "solute_smiles",
            "solvent_smiles",
            "temperature",
            "solubility_mol_fraction",
        ]
    )

    # 去除空 SMILES
    df = df[
        df["solute_smiles"].ne("")
        & df["solvent_smiles"].ne("")
    ].copy()

    return df


bigsol = clean_dataframe(bigsol)
virtual = clean_dataframe(virtual)


# ============================================================
# 5. 合并两个数据集
# ============================================================

merged = pd.concat(
    [bigsol, virtual],
    axis=0,
    ignore_index=True
)


# ============================================================
# 6. source 聚合函数
# ============================================================

def combine_sources(series: pd.Series) -> str:
    """
    将同一个溶质-溶剂-温度组合涉及的所有 source 合并。

    例如：
        BigSolDBv2.1
        Reaxys

    最终得到：
        BigSolDBv2.1 | Reaxys
    """
    sources = (
        series
        .dropna()
        .astype(str)
        .str.strip()
    )

    sources = [
        source
        for source in sources
        if source and source.lower() != "nan"
    ]

    # 去重并排序，确保输出稳定
    unique_sources = sorted(set(sources))

    return " | ".join(unique_sources)


# ============================================================
# 7. 按键去重
# ============================================================

group_keys = [
    "solute_smiles",
    "solvent_smiles",
    "temperature",
]

result = (
    merged
    .groupby(
        group_keys,
        as_index=False,
        dropna=False,
        sort=False,
    )
    .agg(
        solubility_mol_fraction=(
            "solubility_mol_fraction",
            "median",
        ),
        source=(
            "source",
            combine_sources,
        ),
    )
)


# ============================================================
# 8. 排序并保存
# ============================================================

result = result.sort_values(
    by=[
        "solute_smiles",
        "solvent_smiles",
        "temperature",
    ],
    kind="stable",
).reset_index(drop=True)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

result.to_csv(
    OUTPUT_PATH,
    index=False,
)


# ============================================================
# 9. 输出统计信息
# ============================================================

print("=" * 60)
print("合并完成")
print("=" * 60)

print(f"BigSolDB 清洗后行数：{len(bigsol):,}")
print(f"Virtual 清洗后行数：{len(virtual):,}")
print(f"合并前总行数：{len(merged):,}")
print(f"去重后总行数：{len(result):,}")
print(f"聚合/删除的重复行数：{len(merged) - len(result):,}")
print(f"输出文件：{OUTPUT_PATH.resolve()}")

print("\n输出列：")
print(result.columns.tolist())

print("\n前 5 行：")
print(result.head())