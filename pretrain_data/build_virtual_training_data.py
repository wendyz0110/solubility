"""
Attach the (already-computed) BigSolDB fastprop descriptors to the virtual
COSMO-SAC/SLE data, then save a pretraining parquet whose target `logS` is the
virtual ln(mole-fraction solubility).

We do NOT recompute descriptors: every virtual (solute, solvent) pair is a
subset of BigSolDB, so we copy the descriptor rows across by matching on
(solute_smiles, solvent_smiles, temperature).
"""

import numpy as np
import pandas as pd
from rdkit import Chem

VIRTUAL_CSV = "virtual_solubility_results.csv"
FASTPROP_PARQUET = "../data/bigsoldb_fastprop.parquet"
OUT_PARQUET = "../data/virtual_fastprop.parquet"

# target column produced by generate_virtual_solubility.py
VIRTUAL_TARGET = "ln_x_solubility"     
T_DECIMALS = 2    # round for temperature                     


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else s  # fall back to raw


# ------------------------------------------------------------
# Load virtual results and keep only usable rows
# ------------------------------------------------------------
virtual_df = pd.read_csv(VIRTUAL_CSV)
print(f"Loaded virtual data: {len(virtual_df)}")

# drop rows that never converged or have no finite target -- these must not
# leak into pretraining as NaN/garbage labels
before = len(virtual_df)
if "sle_converged" in virtual_df.columns:
    virtual_df = virtual_df[virtual_df["sle_converged"] == True]  # noqa: E712
virtual_df = virtual_df[np.isfinite(virtual_df[VIRTUAL_TARGET])]
print(f"Kept usable (converged, finite target): {len(virtual_df)}/{before}")

# ------------------------------------------------------------
# Load descriptor dataframe
# ------------------------------------------------------------
fastprop_df = pd.read_parquet(FASTPROP_PARQUET)
print(f"Loaded descriptor dataframe: {len(fastprop_df)}")

# ------------------------------------------------------------
# Build robust merge keys
#   - canonical SMILES on both sides (guards against raw-vs-canonical mismatch)
#   - rounded temperature (float equality is unreliable)
# Original solute_smiles/solvent_smiles/temperature columns are left untouched.
# ------------------------------------------------------------
for d in (virtual_df, fastprop_df):
    d["_sk"] = d["solute_smiles"].map(canon)
    d["_vk"] = d["solvent_smiles"].map(canon)
    d["_tk"] = d["temperature"].round(T_DECIMALS)

merge_keys = ["_sk", "_vk", "_tk"]

# Descriptors for a given (solute, solvent, T) are identical across replicate
# experimental rows, so collapse duplicates to make the match unambiguous.
n_dupe = fastprop_df.duplicated(subset=merge_keys).sum()
if n_dupe:
    print(f"fastprop has {n_dupe} duplicate keys (replicate measurements); "
          f"keeping first (descriptors identical within a key)")
fastprop_unique = fastprop_df.drop_duplicates(subset=merge_keys, keep="first")

# keep only the virtual key + target from the left side; take descriptors from
# the right side. Drop the right side's own logS so it can't shadow the target.
left = virtual_df[merge_keys + [VIRTUAL_TARGET]]
right = fastprop_unique.drop(columns=[c for c in ["logS"] if c in fastprop_unique.columns])

merged = left.merge(right, on=merge_keys, how="left",
                    validate="one_to_one", indicator=True)

# ------------------------------------------------------------
# Verify every virtual sample found a descriptor row.
# Use the merge indicator, NOT isna() -- Mordred descriptors legitimately
# contain NaN, so an all-column NaN check would false-positive.
# ------------------------------------------------------------
unmatched = (merged["_merge"] != "both").sum()
print(f"Unmatched virtual samples: {unmatched}/{len(merged)}")
if unmatched > 0:
    miss = merged.loc[merged["_merge"] != "both", ["_sk", "_vk", "_tk"]]
    miss.to_csv("virtual_fastprop_unmatched.csv", index=False)
    raise ValueError(
        f"{unmatched} virtual samples have no matching descriptor row "
        f"(see virtual_fastprop_unmatched.csv). Check SMILES strings and the "
        f"temperature rounding (T_DECIMALS)."
    )

# ------------------------------------------------------------
# Virtual target becomes logS; clean up helper columns
# ------------------------------------------------------------
merged["logS"] = merged[VIRTUAL_TARGET]
merged = merged.drop(columns=[VIRTUAL_TARGET, "_merge"] + merge_keys)

merged.to_parquet(OUT_PARQUET, index=False)
print(f"Saved virtual pretraining dataset: {len(merged)} samples -> {OUT_PARQUET}")