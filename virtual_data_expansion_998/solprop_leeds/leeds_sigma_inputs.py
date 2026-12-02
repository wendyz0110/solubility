#!/usr/bin/env python3
"""
build_combined_missing_sigma_inputs.py

Purpose
-------
Extend the SolProp "missing sigma-profile" list with Leeds molecules, producing
one combined CSV of every unique solute/solvent that still needs a COSMO
sigma-profile computed.

Leeds layout note
-----------------
The Leeds dataset is split into ONE FILE PER SOLVENT (acetone_solubility_data.csv,
benzene_..., ethanol_...). In each file the `SMILES` column is the **solute**;
the **solvent** is the filename, not a column. So solvent SMILES are supplied via
the LEEDS_SOLVENT_SMILES mapping below.

Dedup chain (all canonicalized to RDKit isomeric canonical first)
-----------------------------------------------------------------
    leeds_candidate = Leeds solutes  UNION  Leeds solvents
    have_set        = cosmo_profiles UNION  sigma_smiles          (already covered)
    solprop_missing = solprop_missing_sigma_inputs.csv            (from script 1)
    leeds_missing   = leeds_candidate  -  have_set  -  solprop_missing
    FINAL           = solprop_missing  UNION  leeds_missing

Outputs
-------
- OUT_COMBINED_PATH : one column `smiles` (canonical). If SPLIT_SOURCE=True, an
                      extra `source` column marks solprop / leeds / both.
- OUT_FAILURES_PATH : SMILES that failed RDKit parsing, with source + role.
"""

import os
import glob
import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

# ======================================================================
# CONFIG  -- adjust paths / column names here
# ======================================================================
# Existing sigma-profile coverage
COSMO_PATH = "data/cosmo_profiles.csv"
SIGMA_SMILES_PATH = "../pretrain_data/sigma_smiles.csv"

# SolProp missing list produced by build_missing_sigma_inputs.py
SOLPROP_MISSING_PATH = "solprop_missing_sigma_inputs.csv"
SOLPROP_MISSING_COL  = "smiles"

# Leeds per-solvent files. Glob is matched, then FILENAME_SUFFIX is stripped
# from each basename to derive the solvent name used to look up its SMILES.
LEEDS_GLOB      = "../try_and_match/data/*_solubility_data.csv"
FILENAME_SUFFIX = "_solubility_data.csv"
LEEDS_SOLUTE_COL = "SMILES"

# Map Leeds solvent name (derived from filename) -> solvent SMILES.
# Add entries here if you drop in more per-solvent Leeds files.
LEEDS_SOLVENT_SMILES = {
    "acetone": "CC(C)=O",
    "benzene": "c1ccccc1",
    "ethanol": "CCO",
}

# Outputs
OUT_COMBINED_PATH = "combined_missing_sigma_inputs.csv"
OUT_FAILURES_PATH = "combined_smiles_parse_failures.csv"

# Behavior flags
ISOMERIC     = True    # keep stereo/geometric isomers
SPLIT_SOURCE = False   # False -> single `smiles` column
                       # True  -> add `source` column: solprop / leeds / both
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
    """Locate the SMILES column, tolerating a BOM prefix and case."""
    for c in df.columns:
        if c.lstrip("\ufeff").strip().lower() == "smiles":
            return c
    raise KeyError(f"No 'smiles' column found in {path}. Columns: {list(df.columns)[:5]}...")


def canon_series(values, source, role, failures):
    """Canonicalize an iterable; record unparseables; return set of canonicals."""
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

    # ---- 1. Leeds solutes (SMILES column of every per-solvent file) ----
    leeds_files = sorted(glob.glob(LEEDS_GLOB))
    if not leeds_files:
        raise FileNotFoundError(f"No Leeds files matched glob '{LEEDS_GLOB}'.")

    leeds_solute_set = set()
    for f in leeds_files:
        df = pd.read_csv(f)
        col = find_smiles_column(df, f)  # tolerant to 'SMILES'/'smiles'
        leeds_solute_set |= canon_series(df[col].dropna().unique(), "leeds", "solute", failures)

    # ---- 2. Leeds solvents (filename -> SMILES mapping) ----
    leeds_solvent_set = set()
    unmapped_solvents = []
    for f in leeds_files:
        name = os.path.basename(f)
        if name.endswith(FILENAME_SUFFIX):
            name = name[: -len(FILENAME_SUFFIX)]
        smi = LEEDS_SOLVENT_SMILES.get(name)
        if smi is None:
            unmapped_solvents.append(name)  # do NOT silently drop
            continue
        leeds_solvent_set |= canon_series([smi], "leeds", "solvent", failures)

    leeds_candidate = leeds_solute_set | leeds_solvent_set

    # ---- 3. Existing sigma-profile coverage ----
    cosmo = pd.read_csv(COSMO_PATH)
    cosmo_set = canon_series(
        cosmo[find_smiles_column(cosmo, COSMO_PATH)].dropna().unique(),
        "cosmo_profiles", "sigma", failures)

    sig = pd.read_csv(SIGMA_SMILES_PATH, encoding="utf-8-sig")
    sigma_smiles_set = canon_series(
        sig[find_smiles_column(sig, SIGMA_SMILES_PATH)].dropna().unique(),
        "sigma_smiles", "sigma", failures)

    have_set = cosmo_set | sigma_smiles_set

    # ---- 4. SolProp missing list (re-canonicalize -> idempotent, same idiom) ----
    spm = pd.read_csv(SOLPROP_MISSING_PATH)
    solprop_missing_set = canon_series(
        spm[SOLPROP_MISSING_COL].dropna().unique(), "solprop_missing", "missing", failures)

    # ---- 5. Leeds-only new missing, then combine ----
    leeds_missing = leeds_candidate - have_set - solprop_missing_set
    final_set = solprop_missing_set | leeds_missing

    # ---- 6. Write output ----
    if SPLIT_SOURCE:
        rows = []
        for s in sorted(final_set):
            in_sp = s in solprop_missing_set
            in_ld = s in leeds_missing
            src = "both" if (in_sp and in_ld) else ("solprop" if in_sp else "leeds")
            rows.append({"smiles": s, "source": src})
        out_df = pd.DataFrame(rows, columns=["smiles", "source"])
    else:
        out_df = pd.DataFrame({"smiles": sorted(final_set)})

    out_df.to_csv(OUT_COMBINED_PATH, index=False)

    fail_df = pd.DataFrame(failures, columns=["smiles_raw", "source", "role"]).drop_duplicates()
    if len(fail_df):
        fail_df.to_csv(OUT_FAILURES_PATH, index=False)

    # ---- Report ----
    print("=" * 60)
    print("Combined SolProp + Leeds -> missing sigma-profile inputs")
    print("=" * 60)
    print(f"Leeds files: {[os.path.basename(f) for f in leeds_files]}")
    print(f"Leeds unique solutes  (canon): {len(leeds_solute_set)}")
    print(f"Leeds unique solvents (canon): {len(leeds_solvent_set)}")
    if unmapped_solvents:
        print(f"  !! solvent name(s) with no SMILES mapping (skipped): {unmapped_solvents}")
        print(f"     -> add them to LEEDS_SOLVENT_SMILES")
    print(f"Leeds candidate molecules (canon, merged): {len(leeds_candidate)}")
    print("-" * 60)
    print(f"Existing coverage (cosmo ∪ sigma_smiles, canon): {len(have_set)}")
    print(f"SolProp missing (loaded, canon): {len(solprop_missing_set)}")
    print("-" * 60)
    print(f"Leeds-only NEW missing (- coverage - solprop): {len(leeds_missing)}")
    print(f"FINAL combined missing: {len(final_set)}")
    print(f"  -> written to {OUT_COMBINED_PATH}")
    if len(fail_df):
        print(f"Unparseable SMILES: {len(fail_df)} (-> {OUT_FAILURES_PATH})")
    else:
        print("Unparseable SMILES: 0")
    print("=" * 60)


if __name__ == "__main__":
    main()