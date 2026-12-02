#!/usr/bin/env python3
"""
build_missing_sigma_inputs.py

Purpose
-------
Find every unique solute/solvent molecule that appears in SolProp
(CombiSolu-Exp.csv) but does NOT yet have a COSMO sigma-profile in either of
our two on-hand sigma files (cosmo_profiles.csv, sigma_smiles.csv), and write
those SMILES to a single-column CSV as input for downstream sigma-profile
computation.

Method
------
All three sources are canonicalized to RDKit canonical **isomeric** SMILES
before any set comparison. This is mandatory: the sigma files store raw,
non-canonical SMILES, so comparing SolProp's canonical strings against their
raw strings would falsely flag already-covered molecules as "missing".

SMILES that RDKit cannot parse are NOT silently dropped -- they are written to
a separate failures CSV and counted in the report.

Output
------
- OUT_MISSING_PATH : one column `smiles` (canonical). If SPLIT_ROLE=True, an
                     extra `role` column marks solute / solvent / both.
- OUT_FAILURES_PATH: SMILES that failed RDKit parsing, with source + role.
"""

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

# Silence RDKit's per-molecule parse warnings; we track failures ourselves.
RDLogger.DisableLog("rdApp.*")

# ======================================================================
# CONFIG  -- adjust paths / column names here
# ======================================================================
SOLPROP_PATH      = "../try_and_match/data/CombiSolu-Exp.csv"
COSMO_PATH        = "data/cosmo_profiles.csv"
SIGMA_SMILES_PATH = "../pretrain_data/sigma_smiles.csv"

# SolProp columns holding the SMILES to extract
SOLUTE_COL   = "solute_smiles"
SOLVENT_COL  = "solvent_smiles"

# Output paths
OUT_MISSING_PATH  = "solprop_missing_sigma_inputs.csv"
OUT_FAILURES_PATH = "smiles_parse_failures.csv"

# Behavior flags
ISOMERIC   = True    # keep stereo/geometric isomers (fumaric vs maleic, etc.)
SPLIT_ROLE = False   # False -> single `smiles` column (merged solute+solvent)
                     # True  -> add `role` column: solute / solvent / both
# ======================================================================


def canonicalize(smi, isomeric=ISOMERIC):
    """Return RDKit canonical SMILES, or None if unparseable / empty."""
    if smi is None:
        return None
    smi = str(smi).strip()
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=isomeric)


def find_smiles_column(df, path):
    """Locate the SMILES column in a sigma file, tolerating a BOM prefix."""
    for c in df.columns:
        if c.lstrip("\ufeff").strip().lower() == "smiles":
            return c
    raise KeyError(f"No 'smiles' column found in {path}. Columns: {list(df.columns)[:5]}...")


def canon_series(values, source, role, failures):
    """
    Canonicalize an iterable of raw SMILES.
    Appends unparseable originals to `failures`; returns a set of canonicals.
    """
    out = set()
    for raw in values:
        can = canonicalize(raw)
        if can is None:
            if raw is not None and str(raw).strip():
                failures.append({"smiles_raw": raw, "source": source, "role": role})
        else:
            out.add(can)
    return out


def main():
    failures = []

    # ---- 1. SolProp: extract + canonicalize solute & solvent SMILES ----
    sp = pd.read_csv(SOLPROP_PATH)
    for col in (SOLUTE_COL, SOLVENT_COL):
        if col not in sp.columns:
            raise KeyError(f"Column '{col}' not in {SOLPROP_PATH}. "
                           f"Available: {list(sp.columns)}")

    solute_set  = canon_series(sp[SOLUTE_COL].dropna().unique(),  "solprop", "solute",  failures)
    solvent_set = canon_series(sp[SOLVENT_COL].dropna().unique(), "solprop", "solvent", failures)
    solprop_set = solute_set | solvent_set

    # ---- 2. Existing sigma-profile coverage (both files, canonicalized) ----
    cosmo = pd.read_csv(COSMO_PATH)
    cosmo_col = find_smiles_column(cosmo, COSMO_PATH)
    cosmo_set = canon_series(cosmo[cosmo_col].dropna().unique(), "cosmo_profiles", "sigma", failures)

    sig = pd.read_csv(SIGMA_SMILES_PATH, encoding="utf-8-sig")
    sig_col = find_smiles_column(sig, SIGMA_SMILES_PATH)
    sigma_smiles_set = canon_series(sig[sig_col].dropna().unique(), "sigma_smiles", "sigma", failures)

    have_set = cosmo_set | sigma_smiles_set

    # ---- 3. Set difference: in SolProp, not yet covered ----
    missing = solprop_set - have_set

    # ---- 4. Write output ----
    if SPLIT_ROLE:
        rows = []
        for s in sorted(missing):
            in_solute  = s in solute_set
            in_solvent = s in solvent_set
            role = "both" if (in_solute and in_solvent) else ("solute" if in_solute else "solvent")
            rows.append({"smiles": s, "role": role})
        out_df = pd.DataFrame(rows, columns=["smiles", "role"])
    else:
        out_df = pd.DataFrame({"smiles": sorted(missing)})

    out_df.to_csv(OUT_MISSING_PATH, index=False)

    fail_df = pd.DataFrame(failures, columns=["smiles_raw", "source", "role"]).drop_duplicates()
    if len(fail_df):
        fail_df.to_csv(OUT_FAILURES_PATH, index=False)

    # ---- Report ----
    print("=" * 60)
    print("SolProp -> missing sigma-profile inputs")
    print("=" * 60)
    print(f"SolProp unique solutes  (canon): {len(solute_set)}")
    print(f"SolProp unique solvents (canon): {len(solvent_set)}")
    print(f"SolProp unique molecules (canon, merged): {len(solprop_set)}")
    print("-" * 60)
    print(f"cosmo_profiles.csv   (canon): {len(cosmo_set)}")
    print(f"sigma_smiles.csv     (canon): {len(sigma_smiles_set)}")
    print(f"Existing coverage (union, canon): {len(have_set)}")
    print("-" * 60)
    print(f"MISSING (SolProp - coverage): {len(missing)}")
    print(f"  -> written to {OUT_MISSING_PATH}")
    if len(fail_df):
        print(f"Unparseable SMILES: {len(fail_df)} "
              f"(-> {OUT_FAILURES_PATH})")
    else:
        print("Unparseable SMILES: 0")
    print("=" * 60)


if __name__ == "__main__":
    main()