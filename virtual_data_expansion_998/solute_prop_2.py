"""solute_prop.py — 生成溶质性质表 (BigSolDB + SolProp 并集) 并填充 MW / Hfus / Tm 预测

流程:
  (0) 计算所有候选溶质 MW; MW 筛选【只对 BigSolDB】:
        B_mw        = BigSolDB 里 MW <= MW_MAX 的溶质
        solprop_sub = SolProp unique 溶质 − B_mw   (SolProp 不做 MW 筛选)
        溶质来源     = B_mw ∪ solprop_sub  (canonical + ik14 去重, 记 source + MW)
      注: 同时出现在两库的大分子(MW>MW_MAX)会被 BigSolDB 筛掉、但经 SolProp 救回,
          归 source=solprop; 纯 BigSolDB 独有的大分子才真正删除。
  (1) Hfus: joblib RF 模型, 批量预测 -> pHfus_J_mol (J/mol), 物理过滤 5-100 kJ/mol
  (2) Tm:   GCN 图神经网络, 逐分子预测 -> pTm_K (K), 物理过滤 150-700 K
  (3) 完整性过滤: pHfus 和 pTm 必须都有效, 任一缺失的行直接删除。

用法: python solute_prop.py   (工作目录 = pretrain_data)
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ================= 配置 =================
BIGSOLDB_PATH = "../benchmark_fastsolv/data_prep/BigSolDBv2.1_cleaned.csv" 
SOLPROP_PATH  = "../try_and_match/data/CombiSolu-Exp.csv"                                         
OUT_PATH      = "solute_props.csv"

# 两个来源里溶质 SMILES 的列名 (两者恰好同名, 但仍暴露成变量以防日后不同)
BIG_SOLUTE_COL = "solute_smiles"
SP_SOLUTE_COL  = "solute_smiles"

# MW 筛选: 删掉 MW >= MW_MAX 的溶质 (保留 MW < MW_MAX)
MW_MAX = 300.0

# --- Hfus (joblib RF) ---
HFUS_MODEL_PATH = "submodels/rf_hfus_RF_4900.joblib"
HFUS_TO_J_MOL = 1000.0   # 模型输出 kJ/mol -> 1000.0 ; 已是 J/mol -> 1.0

# --- Tm (GCN) 三件套, 都在 Tm_model/ 子文件夹 ---
GRAPHNN_CODE_DIR = "submodels/Tm_model"                # graphnn 包的父目录
TM_WEIGHTS_PATH = "submodels/Tm_model/GCN"             # state_dict
TM_CONFIG_PATH = "submodels/Tm_model/GCN_config.json"  # 超参
TM_SCALER_DATA = "submodels/Tm_model/vae_train.csv"        # 重建 scaler 的 mp 列

# --- 物理合理性过滤区间 ---
HFUS_LO_JMOL, HFUS_HI_JMOL = 5_000.0, 100_000.0  # 有机固体熔化焓 5-100 kJ/mol
TM_LO, TM_HI = 150.0, 700.0                       # 有机固体熔点 150-700 K


# ================= 工具函数 =================
def canon(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


def ik14(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


def mol_wt(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Descriptors.MolWt(mol) if mol is not None else float("nan")


# ---------- Hfus: joblib RF ----------
def load_hfus_bundle(path):
    bundle = joblib.load(path)
    print(f"[Hfus] 已加载, 保存时间 {bundle.get('saved_at', '?')}, "
          f"特征维度 {len(bundle['feature_names'])}")
    return bundle


def predict_hfus(bundle, smiles_list):
    """返回 {smiles: 预测值}; 解析失败跳过, 描述符含 NaN -> 结果 NaN。"""
    model = bundle["model"]
    feats = bundle["feature_names"]
    all_desc = dict(Descriptors.descList)
    missing = [n for n in feats if n not in all_desc]
    if missing:
        raise ValueError(f"RDKit 缺少训练用描述符: {missing} (版本不一致?)")

    rows, ok = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        row = {}
        for n in feats:
            try:
                row[n] = all_desc[n](mol)
            except Exception:
                row[n] = float("nan")
        rows.append(row)
        ok.append(smi)
    if not rows:
        return {}
    X = pd.DataFrame(rows)[feats]
    nan_mask = X.isnull().any(axis=1).to_numpy()
    preds = model.predict(X.fillna(0.0))
    preds[nan_mask] = np.nan
    return dict(zip(ok, preds))


# ---------- Tm: GCN ----------
def load_tm_model():
    """重建 GCN 结构 -> 灌权重 -> 用训练数据 mp 列重建 scaler。"""
    import torch
    from sklearn.preprocessing import StandardScaler
    sys.path.append(os.path.abspath(GRAPHNN_CODE_DIR))
    from graphnn.models import GCN
    from graphnn.mol2graph import n_atom_features, n_bond_features

    with open(TM_CONFIG_PATH) as f:
        hparams = json.load(f)
    device = torch.device("cpu")
    model = GCN(hparams, n_atom_features(), n_bond_features()).to(device)
    model.load_state_dict(torch.load(TM_WEIGHTS_PATH, map_location=device))
    model.eval()
    mp = pd.read_csv(TM_SCALER_DATA)["mp"].values.reshape(-1, 1)
    scaler = StandardScaler().fit(mp)
    return model, scaler, device


def predict_tm_one(smiles, model, scaler, device):
    """单个 SMILES -> 熔点 (K); 失败返回 NaN。"""
    import torch
    from graphnn.mol2graph import mol2torchdata
    from torch_geometric.data import DataLoader as GeoDataLoader
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return float("nan")
    try:
        data = mol2torchdata(mol)
        data.y = torch.tensor([0.0], dtype=torch.float)
        loader = GeoDataLoader([data], batch_size=1, shuffle=False)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                y_scaled = model(batch).cpu().numpy().reshape(-1, 1)
        return float(scaler.inverse_transform(y_scaled).ravel()[0])
    except Exception:
        return float("nan")


# ============ (0) 骨架: MW 筛选只对 BigSolDB, SolProp 全保留 ============
def canon_unique(path, col, tag):
    """读一列 SMILES -> canonical 去重 -> 返回 canonical 集合 及坏 SMILES 列表。"""
    raw = pd.read_csv(path)[col].dropna().unique()
    good, bad = set(), []
    for smi in raw:
        cs = canon(smi)
        if cs is None:
            bad.append(smi)
        else:
            good.add(cs)
    print(f"[{tag}] 原始 unique {len(raw)} -> canonical unique {len(good)}"
          + (f" | {len(bad)} 个无法解析" if bad else ""))
    return good, bad


big_set, big_bad = canon_unique(BIGSOLDB_PATH, BIG_SOLUTE_COL, "BigSolDB")
sp_set,  sp_bad  = canon_unique(SOLPROP_PATH,  SP_SOLUTE_COL,  "SolProp")

# 所有候选分子的 MW (两库并集, 每个只算一次)
mw = {cs: mol_wt(cs) for cs in (big_set | sp_set)}

# MW 筛选【只对 BigSolDB】: 保留 MW <= MW_MAX
B_mw = {cs for cs in big_set if mw[cs] <= MW_MAX}
n_big_drop = len(big_set) - len(B_mw)

# SolProp 子集 = SolProp unique 溶质 − B_mw (SolProp 不做 MW 筛)
solprop_sub = sp_set - B_mw
# 其中因 MW>MW_MAX 被 BigSolDB 筛掉、但经 SolProp 救回的重叠大分子
rescued = {cs for cs in (solprop_sub & big_set) if mw[cs] > MW_MAX}

print(f"[MW][BigSolDB] 原 {len(big_set)} -> MW<= {MW_MAX:.0f} 保留 {len(B_mw)} "
      f"(删 {n_big_drop}, {100*n_big_drop/max(len(big_set),1):.1f}%)")
print(f"[SolProp] unique {len(sp_set)} -> sub集(−B_mw) {len(solprop_sub)} "
      f"| 其中 MW>{MW_MAX:.0f} 的 {sum(mw[c] > MW_MAX for c in solprop_sub)} 个全保留 "
      f"(含重叠救回 {len(rescued)} 个)")

# 组装: source=bigsoldb 来自 B_mw; source=solprop 来自 solprop_sub (两者不相交)
records = []
for cs in sorted(B_mw):
    records.append({"solute_smiles": cs, "solute_ik14": ik14(cs),
                    "source": "bigsoldb", "solute_mw": mw[cs]})
for cs in sorted(solprop_sub):
    records.append({"solute_smiles": cs, "solute_ik14": ik14(cs),
                    "source": "solprop", "solute_mw": mw[cs]})
props = pd.DataFrame(records)
print(f"[并集] 最终溶质 {len(props)} "
      f"(bigsoldb {len(B_mw)} + solprop {len(solprop_sub)}) | "
      f"骨架(ik14) {props['solute_ik14'].nunique()}")

props["pTm_K"] = np.nan
props["pHfus_J_mol"] = np.nan
props["status"] = ""

# ============ (1) Hfus ============
hfus_map = predict_hfus(load_hfus_bundle(HFUS_MODEL_PATH),
                        props["solute_smiles"].tolist())
props["pHfus_J_mol"] = props["solute_smiles"].map(hfus_map) * HFUS_TO_J_MOL

# --- 物理合理性过滤 (与 Tm 对称) ---
# 有机固体熔化焓基本在 5-100 kJ/mol; 区间外多为室温液/气态小分子, 置 NaN 排除。
hfus_bad = (props["pHfus_J_mol"].notna()
            & ~props["pHfus_J_mol"].between(HFUS_LO_JMOL, HFUS_HI_JMOL))
n_hfus_bad = int(hfus_bad.sum())
if n_hfus_bad:
    print(f"[Hfus][过滤] {n_hfus_bad} 个出界预测置 NaN:")
    print((props.loc[hfus_bad, ["solute_smiles", "pHfus_J_mol"]]
           .assign(kJ=lambda d: d.pHfus_J_mol / 1000)).to_string(index=False))
props.loc[hfus_bad, "pHfus_J_mol"] = np.nan

hfus_kj = props["pHfus_J_mol"] / 1000
print(f"[Hfus] 物理有效 {props['pHfus_J_mol'].notna().sum()}/{len(props)} | "
      f"范围 {hfus_kj.min():.1f}~{hfus_kj.max():.1f} kJ/mol")

# ============ (2) Tm ============
tm_model, tm_scaler, tm_device = load_tm_model()
print(f"[Tm] 模型加载完成, 逐个预测 {len(props)} 个溶质 (CPU, 稍慢)...")
props["pTm_K"] = [predict_tm_one(smi, tm_model, tm_scaler, tm_device)
                  for smi in props["solute_smiles"]]

# --- 物理合理性过滤: GCN 对个别分子会吐出非物理值 (甚至负开尔文!) ---
# 有机固体熔点基本落在 150-700 K; 区间外视为预测失败, 置 NaN。
# 不过滤会让垃圾 Tm 进 SLE (含 1/Tm 项), 产出灾难性的虚拟溶解度。
tm_bad = props["pTm_K"].notna() & ~props["pTm_K"].between(TM_LO, TM_HI)
n_tm_bad = int(tm_bad.sum())
if n_tm_bad:
    print(f"[Tm][过滤] {n_tm_bad} 个非物理预测 (范围外/负值) 置 NaN:")
    print(props.loc[tm_bad, ["solute_smiles", "pTm_K"]].to_string(index=False))
props.loc[tm_bad, "pTm_K"] = np.nan

n_tm_ok = int(props["pTm_K"].notna().sum())
print(f"[Tm] 物理有效 {n_tm_ok}/{len(props)} | "
      f"范围 {props['pTm_K'].min():.1f}~{props['pTm_K'].max():.1f} K")

# ============ status 汇总 ============
def _status(r):
    h, t = pd.isna(r["pHfus_J_mol"]), pd.isna(r["pTm_K"])
    return ("both_failed" if h and t else
            "hfus_failed" if h else "tm_failed" if t else "ok")
props["status"] = props.apply(_status, axis=1)
print("[status]\n" + props["status"].value_counts().to_string())

# ============ (3) 完整性过滤: pHfus 和 pTm 必须都有, 否则删行 ============
# 下游 SLE 同时需要 Hfus 和 Tm (含 1/Tm 项), 任一缺失的行无法使用, 直接剔除。
n_before = len(props)
props = props[props["pHfus_J_mol"].notna() & props["pTm_K"].notna()].reset_index(drop=True)
n_drop = n_before - len(props)
if n_drop:
    print(f"[完整性过滤] 删除 pHfus/pTm 不全的行 {n_drop}/{n_before}, "
          f"保留 {len(props)} (全部 status=ok)")

# ============ 存表 ============
props = props[["solute_smiles", "solute_ik14", "source", "solute_mw",
               "pTm_K", "pHfus_J_mol", "status"]]
props.to_csv(OUT_PATH, index=False)
print(f"\n已保存: {OUT_PATH} ({len(props)} 行)")
print(props.head(3).to_string())