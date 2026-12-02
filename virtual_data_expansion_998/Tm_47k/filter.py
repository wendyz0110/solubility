#!/usr/bin/env python3
"""
filter_solute_pool.py
=====================
Step 2 of building the melting-point solute pool for virtual-data generation.

Takes the canonicalized/deduplicated pool and applies two filters, reporting the
funnel (how many drop at each stage) and the final count.

Filter 1 -- solid at room temperature
    Keep Tm > RT_THRESHOLD_K (298.15 K).
    Rationale: solid-solubility / SLE modelling assumes the solute is a solid at
    the measurement temperature. Compounds melting below room temp are liquids
    at 25 C -> the SLE framework (and the melting-point driving-force term) does
    not apply.

Filter 2 -- middle 50% by molecular weight (IQR)
    Compute MW percentiles ON THE SURVIVORS OF FILTER 1, then keep molecules with
    Q_LOW-percentile <= MW <= Q_HIGH-percentile (default 25th..75th = central 50%).
    Rationale: DFT sigma-profile cost grows with molecular size; trimming the
    heaviest quartile removes the most expensive computations, and trimming the
    lightest quartile removes trivially small / volatile species.

    NOTE on "50%": with MW (a continuous quantity) the IQR keeps ~50% of molecules
    by count. The two reported bounds are the MW at the 25th and 75th percentiles.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger

# ----------------------------------------------------------------------------
# Paths & constants
# ----------------------------------------------------------------------------
INPUT_PATH  = "mp47k_canonical_dedup.csv"
OUTPUT_PATH = "mp47k_solute_pool_filtered.csv"

SMILES_COL = "smiles_canonical"
MP_COL     = "mp"
MW_COL     = "mw"

RT_THRESHOLD_K = 298.15          # filter 1: keep Tm strictly above this
Q_LOW, Q_HIGH  = 25, 75          # filter 2: MW percentile bounds (central 50%)

RDLogger.DisableLog("rdApp.*")


def molwt(smi):
    m = Chem.MolFromSmiles(str(smi))
    return Descriptors.MolWt(m) if m is not None else np.nan


def main():
    df = pd.read_csv(INPUT_PATH)
    n0 = len(df)
    print(f"[load] {n0} molecules from {INPUT_PATH}\n")

    # ----- Filter 1: solid at room temperature ------------------------------
    keep1 = df[MP_COL] > RT_THRESHOLD_K
    dropped1 = int((~keep1).sum())
    df = df[keep1].copy()
    n1 = len(df)
    print(f"[filter 1] Tm > {RT_THRESHOLD_K} K (solid at 25 C)")
    print(f"           dropped {dropped1:6d}  (liquid at RT)")
    print(f"           kept    {n1:6d}\n")

    # ----- Filter 2: middle 50% by molecular weight -------------------------
    df[MW_COL] = [molwt(s) for s in df[SMILES_COL]]
    bad_mw = int(df[MW_COL].isna().sum())
    if bad_mw:
        print(f"[warn] {bad_mw} molecules had unparseable SMILES for MW -> dropped")
        df = df[df[MW_COL].notna()].copy()

    mw_low, mw_high = np.percentile(df[MW_COL], [Q_LOW, Q_HIGH])
    keep2 = (df[MW_COL] >= mw_low) & (df[MW_COL] <= mw_high)
    dropped2 = int((~keep2).sum())
    df = df[keep2].copy()
    n2 = len(df)
    print(f"[filter 2] middle 50% by MW  (MW percentiles computed on filter-1 survivors)")
    print(f"           MW lower bound (P{Q_LOW}) : {mw_low:8.2f} g/mol")
    print(f"           MW upper bound (P{Q_HIGH}) : {mw_high:8.2f} g/mol")
    print(f"           dropped {dropped2:6d}  (lightest {Q_LOW}% + heaviest {100-Q_HIGH}%)")
    print(f"           kept    {n2:6d}\n")

    df.to_csv(OUTPUT_PATH, index=False)

    # ----- Funnel summary ---------------------------------------------------
    print("===== funnel =====")
    print(f"start                          : {n0:6d}")
    print(f"after Tm > {RT_THRESHOLD_K} K        : {n1:6d}   (-{dropped1})")
    print(f"after MW middle-50%            : {n2:6d}   (-{dropped2})")
    print(f"FINAL solute pool             : {n2:6d}   ({n2/n0*100:.1f}% of start)")
    print(f"\n[write] -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()