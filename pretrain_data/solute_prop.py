"""solute_prop.py — 生成溶质性质表并填充 Hfus + Tm 预测

流程:
  (0) 从 BigSolDB 抽 unique 溶质, 加 canonical SMILES + InChIKey14, 建骨架
  (1) Hfus: joblib RF 模型, 批量预测 -> pHfus_J_mol
  (2) Tm:   GCN 图神经网络, 逐分子预测 -> pTm_K (已是开尔文)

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
BIGSOLDB_PATH = "../benchmark_fastsolv/data_prep/BigSolDBv2.1_cleaned.csv"  # 按需改
OUT_PATH = "solute_props.csv"

# --- Hfus (joblib RF) ---
HFUS_MODEL_PATH = "rf_hfus_RF_4900.joblib"
HFUS_TO_J_MOL = 1000.0   # 模型输出 kJ/mol -> 1000.0 ; 已是 J/mol -> 1.0

# --- Tm (GCN) 三件套, 都在 Tm_model/ 子文件夹 ---
GRAPHNN_CODE_DIR = "Tm_model"                    # graphnn 包的父目录
TM_WEIGHTS_PATH = "Tm_model/GCN"                 # state_dict
TM_CONFIG_PATH = "Tm_model/GCN_config.json"      # 超参
TM_SCALER_DATA = "Tm_model/vae_train.csv"        # 重建 scaler 的 mp 列


# ================= 工具函数 =================
def canon(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol) if mol is not None else None


def ik14(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(mol)[:14] if mol is not None else None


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


# ============ (0) 骨架 ============
big = pd.read_csv(BIGSOLDB_PATH)
raw = big["solute_smiles"].dropna().unique()
print(f"BigSolDB 原始 unique 溶质: {len(raw)}")

records, bad = [], []
for smi in raw:
    cs = canon(smi)
    if cs is None:
        bad.append(smi)
        continue
    records.append({"solute_smiles": cs, "solute_ik14": ik14(smi)})
props = (pd.DataFrame(records)
         .drop_duplicates(subset="solute_smiles").reset_index(drop=True))
if bad:
    print(f"[warn] {len(bad)} 个 SMILES 无法解析, 跳过: {bad[:5]}")
print(f"规范化后溶质: {len(props)} | 骨架(ik14): {props['solute_ik14'].nunique()}")

props["pTm_K"] = np.nan
props["pHfus_J_mol"] = np.nan
props["status"] = ""

# ============ (1) Hfus ============
hfus_map = predict_hfus(load_hfus_bundle(HFUS_MODEL_PATH),
                        props["solute_smiles"].tolist())
props["pHfus_J_mol"] = props["solute_smiles"].map(hfus_map) * HFUS_TO_J_MOL

# --- 物理合理性过滤 (与 Tm 对称) ---
# 有机固体熔化焓基本在 5-100 kJ/mol; 区间外多为室温液/气态小分子
# (环戊烷/丁烯等), 它们本就不适用固体 SLE 框架, 置 NaN 排除。
HFUS_LO_JMOL, HFUS_HI_JMOL = 5_000.0, 100_000.0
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
TM_LO, TM_HI = 150.0, 700.0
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

# ============ 存表 ============
props = props[["solute_smiles", "solute_ik14", "pTm_K", "pHfus_J_mol", "status"]]
props.to_csv(OUT_PATH, index=False)
print(f"\n已保存: {OUT_PATH} ({len(props)} 行)")
print(props.head(3).to_string())