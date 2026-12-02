#!/usr/bin/env python3
"""
canonicalize_mp47k.py
=====================
Step 1 of building the melting-point solute pool for virtual-data generation.

What it does
------------
1. Parses every SMILES with RDKit and rewrites it to a *canonical isomeric*
   SMILES (same join key used everywhere else in the pipeline).
2. FLAGS multi-fragment rows (salts / co-crystals / mixtures) via `n_fragments`
   -- it does NOT strip fragments, because a salt's mp != the neutral parent's
   mp and COSMO-SAC sigma profiles are computed on neutral single molecules.
   Fragment handling is a deliberate step-2 decision.
3. Deduplicates on `smiles_canonical`, aggregating mp *robustly* (median) while
   retaining the full spread (n / std / min / max / range) for QC.
4. Preserves provenance (source DBs) and flags train/test split conflicts,
   which are a potential leakage signal.

Nothing is dropped silently: unparseable SMILES are written to FAILED_PATH.

Deliberately NOT done here (leave for later, documented decisions):
- fragment / salt stripping
- tautomer standardization (RDKit keeps tautomers distinct by default; this is
  intended -- e.g. fumaric vs maleic acid must stay separate, matching the
  SMILES-over-InChIKey14 rule)
- mp plausibility filtering / unit conversion (mp stays in Kelvin)
"""

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# ----------------------------------------------------------------------------
# Paths & constants
# ----------------------------------------------------------------------------
INPUT_PATH  = "47k.csv"
OUTPUT_PATH = "mp47k_canonical_dedup.csv"
FAILED_PATH = "mp47k_failed_smiles.csv"

SMILES_COL = "smiles"
MP_COL     = "mp"
DB_COL     = "db"
SPLIT_COL  = "train/test"          # True = train, False = test (as given)
CANON_COL  = "smiles_canonical"

# ----------------------------------------------------------------------------
# Canonicalization
# ----------------------------------------------------------------------------
RDLogger.DisableLog("rdApp.*")     # silence per-molecule parse warnings

def canonicalize(smi):
    """Return (canonical_isomeric_smiles, n_fragments) or (None, None) on failure."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, None
    n_frags = len(Chem.GetMolFrags(mol))
    canon = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return canon, n_frags


def main():
    df = pd.read_csv(INPUT_PATH)
    n_raw = len(df)
    print(f"[load] {n_raw} rows from {INPUT_PATH}")

    # --- canonicalize -------------------------------------------------------
    canon, nfrag = zip(*(canonicalize(s) for s in df[SMILES_COL]))
    df[CANON_COL]   = canon
    df["n_fragments"] = nfrag

    failed = df[df[CANON_COL].isna()].copy()
    if len(failed):
        failed[[SMILES_COL, MP_COL, DB_COL]].to_csv(FAILED_PATH, index=False)
    df = df[df[CANON_COL].notna()].copy()
    df["n_fragments"] = df["n_fragments"].astype(int)
    print(f"[canon] parsed OK: {len(df)} | failed: {len(failed)} "
          f"(written to {FAILED_PATH})" if len(failed) else
          f"[canon] parsed OK: {len(df)} | failed: 0")

    n_unique = df[CANON_COL].nunique()
    print(f"[dedup] {len(df)} rows -> {n_unique} unique canonical SMILES "
          f"({len(df) - n_unique} collapsed)")

    # --- aggregate per canonical SMILES ------------------------------------
    def agg_group(g):
        mp = g[MP_COL]
        splits = g[SPLIT_COL]
        return pd.Series({
            "smiles_example": g[SMILES_COL].iloc[0],
            "mp":        mp.median(),
            "mp_n":      int(mp.size),
            "mp_std":    float(mp.std(ddof=0)) if mp.size > 1 else 0.0,
            "mp_min":    float(mp.min()),
            "mp_max":    float(mp.max()),
            "mp_range":  float(mp.max() - mp.min()),
            "n_fragments": int(g["n_fragments"].iloc[0]),
            "db_sources": ";".join(sorted(g[DB_COL].unique())),
            "n_train":   int((splits == True).sum()),
            "n_test":    int((splits == False).sum()),
        })

    out = (df.groupby(CANON_COL, sort=False)
             .apply(agg_group, include_groups=False)
             .reset_index())

    out["split_conflict"] = (out["n_train"] > 0) & (out["n_test"] > 0)
    # leakage-safe resolved split: if the molecule ever appears in test, keep test
    out[SPLIT_COL] = out["n_test"].eq(0)   # True => train-only, False => appears in test

    # tidy column order
    out = out[[
        CANON_COL, "smiles_example", "mp",
        "mp_n", "mp_std", "mp_min", "mp_max", "mp_range",
        "n_fragments", "db_sources",
        "n_train", "n_test", "split_conflict", SPLIT_COL,
    ]]

    out.to_csv(OUTPUT_PATH, index=False)
    print(f"[write] {len(out)} unique molecules -> {OUTPUT_PATH}")

    # --- QC summary ---------------------------------------------------------
    print("\n===== QC summary =====")
    print(f"multi-fragment (salt/mixture) molecules : {(out['n_fragments'] > 1).sum()}")
    print(f"molecules seen >1 time (had duplicates) : {(out['mp_n'] > 1).sum()}")
    print(f"  of those, mp_range > 10 K            : {((out['mp_n']>1) & (out['mp_range']>10)).sum()}")
    print(f"  of those, mp_range > 25 K            : {((out['mp_n']>1) & (out['mp_range']>25)).sum()}")
    print(f"train/test split conflicts             : {out['split_conflict'].sum()}")
    print(f"mp (K) range across pool               : "
          f"{out['mp'].min():.2f} .. {out['mp'].max():.2f}")


if __name__ == "__main__":
    main()