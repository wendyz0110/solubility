"""worker.py — 终端多进程 σ-profile 计算
用法:  OMP_NUM_THREADS=1 python worker.py <worker_id> <num_workers>
例:    OMP_NUM_THREADS=1 python worker.py 0 8   # 第0号/共8个
"""
import os, sys, io, json, time
# 必须在 import pyscf/numpy 之前限制线程（否则设置不生效）
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
from pyscf import gto, dft
from pyscf.solvent import pcm
from pyscf.solvent.cosmors import get_sas_volume, write_cosmo_file

BOHR = 0.529177210903
SIGMA_GRID = np.linspace(-0.025, 0.025, 51)
CACHE_DIR = "sigma_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ===== 以下 A/B/C 函数与 notebook 逐字相同 =====
def smiles_to_xyz(smiles, num_conformers=20, seed=42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析: {smiles}")
    mol = Chem.AddHs(mol)
    cids = AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, randomSeed=seed,
                                      useBasicKnowledge=True, pruneRmsThresh=0.1)
    if len(cids) == 0:
        raise RuntimeError(f"构象生成失败: {smiles}")
    res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=1000)
    ok = [(c, e) for c, (nc, e) in enumerate(res) if nc == 0]
    if not ok:
        raise RuntimeError(f"MMFF 优化失败: {smiles}")
    cid = min(ok, key=lambda t: t[1])[0]
    conf = mol.GetConformer(cid)
    return "\n".join(f"{a.GetSymbol()} {conf.GetAtomPosition(a.GetIdx()).x:.6f} "
                     f"{conf.GetAtomPosition(a.GetIdx()).y:.6f} "
                     f"{conf.GetAtomPosition(a.GetIdx()).z:.6f}" for a in mol.GetAtoms())

def xyz_to_cosmo_text(xyz_string, basis="6-31G*", xc="b3lyp",
                      lebedev_order=29, sas_step=0.01, verbose=0):
    mol = gto.M(atom=xyz_string, basis=basis, verbose=verbose)
    cm = pcm.PCM(mol); cm.eps = float("inf"); cm.method = "C-PCM"
    cm.lebedev_order = lebedev_order
    mf = dft.RKS(mol, xc=xc).density_fit().PCM(cm)   # 与 notebook 一致
    mf.kernel()
    volume = get_sas_volume(mf.with_solvent.surface, sas_step)
    with io.StringIO() as out:
        write_cosmo_file(out, mf, volume=volume)
        return out.getvalue()

def parse_cosmo_text(text):
    rows, in_seg = [], False
    area_total = volume = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("$segment_information"): in_seg = True; continue
        if in_seg and s.startswith("$"): break
        if not in_seg:
            if s.startswith("area") and "=" in s:
                area_total = float(s.split("=")[1].split()[0]) * BOHR**2
            elif s.startswith("volume") and "=" in s:
                volume = float(s.split("=")[1].split()[0]) * BOHR**3
            continue
        if s.startswith("#") or not s: continue
        parts = s.split()
        if len(parts) == 9:
            rows.append([float(v) for v in parts])
    if not rows:
        raise ValueError("未解析到 segment")
    d = np.asarray(rows)
    return dict(coords=d[:, 2:5], charge=d[:, 5], area=d[:, 6],
                sigma=d[:, 7], area_total=area_total, volume=volume)

def cosmo_to_sigma_profile(seg, aeff=7.5):
    coords = seg["coords"] * BOHR
    area = seg["area"]; sigma_raw = seg["sigma"]
    reff2 = aeff / np.pi; rn2 = area / np.pi
    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)
    denom = rn2[None, :] + reff2
    w = (rn2[None, :] * reff2 / denom) * np.exp(-d2 / denom)
    sigma_avg = (w @ sigma_raw) / w.sum(axis=1)
    n_out = int(np.sum((sigma_avg < SIGMA_GRID[0]) | (sigma_avg > SIGMA_GRID[-1])))
    sc = np.clip(sigma_avg, SIGMA_GRID[0], SIGMA_GRID[-1])
    idx = np.abs(sc[:, None] - SIGMA_GRID[None, :]).argmin(axis=1)
    profile = np.zeros(len(SIGMA_GRID))
    np.add.at(profile, idx, area)
    assert abs(profile.sum() - area.sum()) < 1e-6 * max(1.0, area.sum()), "面积不守恒"
    return profile, n_out

def _cache_path(key):
    safe = "".join(c if c.isalnum() else "_" for c in str(key))[:120]
    return os.path.join(CACHE_DIR, f"{safe}.json")

def compute_one(smiles, key):
    path = _cache_path(key)
    if os.path.exists(path):
        return "cache"
    rec = {"key": key, "smiles": smiles, "status": "ok", "profile": None,
           "volume": None, "seconds": None, "error": None, "n_atoms": None,
           "n_segments": None, "charge_sum": None, "area_sum": None,
           "sigma_min": None, "sigma_max": None, "n_clipped": None}
    t0 = time.time()
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is not None: rec["n_atoms"] = Chem.AddHs(m).GetNumAtoms()
        seg = parse_cosmo_text(xyz_to_cosmo_text(smiles_to_xyz(smiles)))
        rec["n_segments"] = int(len(seg["area"]))
        rec["charge_sum"] = float(seg["charge"].sum())
        rec["area_sum"] = float(seg["area"].sum())
        rec["sigma_min"] = float(seg["sigma"].min())
        rec["sigma_max"] = float(seg["sigma"].max())
        prof, n_out = cosmo_to_sigma_profile(seg)
        rec["profile"] = prof.tolist(); rec["volume"] = float(seg["volume"])
        rec["n_clipped"] = n_out
    except Exception as e:
        rec["status"] = "failed"; rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 1)
    with open(path, "w") as f:
        json.dump(rec, f)
    return rec["status"]

# 每个进程实际计算多少个分子后就主动退出（释放内存）。
# 缓存秒过的不计入。外层 shell 的 while 循环会自动重启新进程。
CHUNK = 20

def main():
    wid, W = int(sys.argv[1]), int(sys.argv[2])
    mols = pd.read_csv("molecules_ordered.csv")
    mine = mols.iloc[wid::W].reset_index(drop=True)

    n_computed = 0        # 本进程实际算了几个（不含缓存）
    n_cache = 0           # 缓存秒过几个
    for i, row in mine.iterrows():
        print(
            f"[w{wid}/{W}] START {i+1}/{len(mine)} "
            f"{row['smiles'][:45]}",
            flush=True
        )

        t0 = time.time()
        status = compute_one(row["smiles"], row["key"])
        dt = time.time() - t0

        print(
            f"[w{wid}/{W}] DONE  {i+1}/{len(mine)} "
            f"{status:6s} {dt:6.1f}s "
            f"{row['smiles'][:45]}",
            flush=True
        )
        if status == "cache":
            n_cache += 1
        else:
            n_computed += 1
            print(f"[w{wid}/{W}] {i+1}/{len(mine)} {status:6s} {dt:6.1f}s "
                  f"{row['smiles'][:45]}", flush=True)
        # 实算满 CHUNK 个就退出，让外层循环重启新进程（内存归零）
        if n_computed >= CHUNK:
            print(f"[w{wid}/{W}] 本轮实算 {n_computed} 个，退出以释放内存"
                  f"（缓存跳过 {n_cache} 个）", flush=True)
            return

    # 循环正常走完 = 认领的分子全部有缓存了，本进程无事可做
    # 打印 ALLDONE 标记，外层循环靠它判断是否该停
    print(f"[w{wid}/{W}] ALLDONE 认领的 {len(mine)} 个全部完成"
          f"（实算 {n_computed}，缓存 {n_cache}）", flush=True)

if __name__ == "__main__":
    main()