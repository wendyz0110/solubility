#!/usr/bin/env python3
"""
dedup_vs_computed_sigma.py
==========================
Step 3: from the filtered solute pool, remove molecules whose sigma profile has
already been computed, leaving only the SMILES that still need PySCF.

Handles TWO on-disk sigma formats automatically:
  (A) wide  : 51 columns sigma_profile0_in_A^2 .. sigma_profile50_in_A^2
              (sigma_smiles.csv, cosmo_profiles.csv)
  (B) string: one column `sigma_profile_a2` holding the profile as a list-string
              (solprop_sigma_profile.csv)

A molecule counts as "already computed" ONLY if its stored profile is COMPLETE:
  - profile parses to 51 values whose sum > 0, AND
  - a status column, if present, reads ok / completed*.
Incomplete/failed rows are NOT treated as computed (they'd need recomputation).

Both sides are re-canonicalized with the SAME RDKit recipe before the join.
"""

import ast
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# ----------------------------------------------------------------------------
# Paths & constants
# ----------------------------------------------------------------------------
POOL_PATH   = "mp47k_solute_pool_filtered.csv"
SIGMA_PATHS = ["../../pretrain_data/sigma_smiles.csv", "../data/cosmo_profiles.csv", "../solprop_sigma_profile.csv"]
OUTPUT_PATH = "sigma_to_compute_47k.csv"

POOL_SMILES_COL  = "smiles_canonical"
SIGMA_SMILES_COL = "smiles"
CANON_COL        = "smiles_canonical"

RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m is not None else None


def _parse_profile_string(s):
    try:
        v = ast.literal_eval(str(s))
        return list(v)
    except Exception:
        return None


def load_computed_set(path):
    """Return (set_of_canonical_smiles_with_COMPLETE_profile, report_dict)."""
    df = pd.read_csv(path)
    df.columns = [c.replace("\ufeff", "") for c in df.columns]

    wide_cols = [c for c in df.columns
                 if c.startswith("sigma_profile") and c != "sigma_profile_a2"]

    if len(wide_cols) >= 51:                       # format A: wide
        fmt = "wide"
        prof_ok = df[wide_cols].notna().all(axis=1) & (df[wide_cols].sum(axis=1) > 0)
    elif "sigma_profile_a2" in df.columns:         # format B: list-string
        fmt = "string"
        parsed = df["sigma_profile_a2"].apply(_parse_profile_string)
        prof_ok = parsed.apply(
            lambda v: v is not None and len(v) >= 51 and float(np.nansum(v)) > 0)
    else:
        raise ValueError(f"{path}: no recognizable sigma profile columns")

    status_col = next((c for c in ("sigma_status", "calculation_status")
                       if c in df.columns), None)
    complete = prof_ok.copy()
    if status_col:
        st = df[status_col].astype(str).str.lower()
        complete &= st.str.startswith("ok") | st.str.startswith("complet")

    df["_canon"] = [canon(s) for s in df[SIGMA_SMILES_COL]]
    parse_fail = int(df["_canon"].isna().sum())
    good = df[complete & df["_canon"].notna()]
    canon_set = set(good["_canon"])

    report = dict(path=path, fmt=fmt, rows=len(df),
                  incomplete=int((~complete).sum()), parse_fail=parse_fail,
                  unique_complete=len(canon_set))
    return canon_set, report


def main():
    pool = pd.read_csv(POOL_PATH)
    pool[CANON_COL] = [canon(s) for s in pool[POOL_SMILES_COL]]
    pool = pool[pool[CANON_COL].notna()].drop_duplicates(CANON_COL).copy()
    n_pool = len(pool)
    pool_canon = set(pool[CANON_COL])
    print(f"[pool] {POOL_PATH}: {n_pool} unique canonical solutes\n")

    computed = set()
    per_file = {}
    for p in SIGMA_PATHS:
        s, rep = load_computed_set(p)
        per_file[p] = s
        computed |= s
        print(f"[computed] {rep['path']}  (format={rep['fmt']})")
        print(f"           rows={rep['rows']} | incomplete={rep['incomplete']} "
              f"| parse_fail={rep['parse_fail']} | unique complete={rep['unique_complete']}")
        print(f"           of which in pool: {len(pool_canon & s)}\n")

    print(f"[computed] union across all files: {len(computed)} unique molecules")
    print(f"[computed] union found in pool   : {len(pool_canon & computed)}\n")

    covered = pool_canon & computed
    to_compute = pool[~pool[CANON_COL].isin(computed)].copy()
    n_to = len(to_compute)

    keep_cols = [CANON_COL] + [c for c in ["mp", "mw", "db_sources", "mp_n", "mp_range"]
                               if c in to_compute.columns]
    to_compute[keep_cols].to_csv(OUTPUT_PATH, index=False)

    print("===== funnel =====")
    print(f"unique solutes in pool          : {n_pool:6d}")
    print(f"already computed (complete)     : {len(covered):6d}   (-{len(covered)})")
    print(f"NEED new PySCF sigma            : {n_to:6d}")
    print(f"\n[write] {n_to} SMILES -> {OUTPUT_PATH}  (cols: {keep_cols})")


if __name__ == "__main__":
    main()