import re
import numpy as np
import pandas as pd

from rdkit import Chem

from sle_core import solve_sle, clear_gamma_cache


# ============================================================
# Config -- edit paths/column names here
# ============================================================
SIGMA_CSV = "sigma_smiles.csv"         
SLE_INPUT_CSV = "sle_input_filtered_300.csv"   # solute/solvent/T + sle_rhs (build_sle_input 的产物)
OUTPUT_CSV = "virtual_solubility_results.csv"
MISSING_CSV = "virtual_solubility_missing.csv"

# columns in SLE_INPUT_CSV
COL_SOLUTE_SMILES = "solute_smiles"
COL_SOLVENT_SMILES = "solvent_smiles"
COL_T = "temperature"
COL_RHS = "sle_rhs"
# these two existing (empty) columns are filled in place:
COL_OUT_LNGAMMA = "ln_gamma"
COL_OUT_LNX = "ln_x_solubility"

# columns in SIGMA_CSV
SMILES_COL = "smiles"
VOLUME_COL = "volume in_A^3"
STATUS_COL = "sigma_status"
ERROR_COL = "sigma_error"

PROGRESS_EVERY = 5000


# ============================================================
# Helpers
# ============================================================
def canonical_smiles(smiles):
    """RDKit canonical (isomeric) SMILES; None if unparseable."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def _sigma_columns(df):
    """The 51 sigma_profile columns ordered by bin index 0..50,
    independent of physical column order in the CSV."""
    cols = [c for c in df.columns if c.startswith("sigma_profile")]

    def bin_idx(c):
        m = re.search(r"sigma_profile(\d+)", c)
        return int(m.group(1)) if m else 10**9

    cols = sorted(cols, key=bin_idx)
    if len(cols) != 51:
        raise ValueError(
            f"expected 51 sigma_profile columns, found {len(cols)}: {cols[:5]}..."
        )
    return cols


def load_sigma_table(path):
    """
    Load the mentor sigma-profile CSV into a dict keyed by canonical SMILES:
        canonical_smiles -> (profile[51] raw area A^2, volume A^3)

    - reads with utf-8-sig (strips BOM on the `smiles` header)
    - keeps only sigma_status == 'ok' rows with empty sigma_error
    - keys by canonical SMILES so stereo/geometric isomers stay distinct
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    if SMILES_COL not in df.columns:
        raise ValueError(f"'{SMILES_COL}' not in {path}; got {list(df.columns)[:6]}")

    spcols = _sigma_columns(df)

    n_all = len(df)
    if STATUS_COL in df.columns:
        df = df[df[STATUS_COL].astype(str).str.lower() == "ok"]
    if ERROR_COL in df.columns:
        df = df[df[ERROR_COL].isna() | (df[ERROR_COL].astype(str).str.strip() == "")]
    n_ok = len(df)

    table = {}
    n_bad = 0
    n_collision = 0
    for _, row in df.iterrows():
        key = canonical_smiles(row[SMILES_COL])
        if key is None:
            n_bad += 1
            continue
        prof = row[spcols].to_numpy(dtype=float)
        vol = float(row[VOLUME_COL])
        if (not np.isfinite(prof).all() or prof.sum() <= 0
                or not np.isfinite(vol) or vol <= 0):
            n_bad += 1
            continue
        if key in table:
            n_collision += 1  # keep first; warn
            continue
        table[key] = (prof, vol)

    print(f"[sigma] rows: {n_all} total -> {n_ok} ok -> {len(table)} unique canonical SMILES")
    if n_bad:
        print(f"[sigma] skipped {n_bad} rows (unparseable SMILES / bad profile)")
    if n_collision:
        print(f"[sigma] {n_collision} canonical-SMILES collisions; kept first")
    return table


# ============================================================
# Coverage report -- catch the sigma-DB coverage constraint up front
# ============================================================
def report_coverage(solute_keys, solvent_keys, table):
    miss_solute = {k for k in solute_keys if k not in table}
    miss_solvent = {k for k in solvent_keys if k not in table}
    print(f"[coverage] solutes:  {len(solute_keys)-len(miss_solute)}/{len(solute_keys)}"
          f" covered ({len(miss_solute)} missing)")
    print(f"[coverage] solvents: {len(solvent_keys)-len(miss_solvent)}/{len(solvent_keys)}"
          f" covered ({len(miss_solvent)} missing)")
    return miss_solute, miss_solvent


# ============================================================
# Main
# ============================================================
def main():
    table = load_sigma_table(SIGMA_CSV)

    df = pd.read_csv(SLE_INPUT_CSV)
    print(f"Loaded SLE pairs: {len(df)}")
    for c in (COL_SOLUTE_SMILES, COL_SOLVENT_SMILES, COL_T, COL_RHS):
        if c not in df.columns:
            raise ValueError(f"required column '{c}' missing from {SLE_INPUT_CSV}")

    # canonicalize once per unique SMILES (cheap vs per-row)
    sol_canon = {s: canonical_smiles(s) for s in df[COL_SOLUTE_SMILES].unique()}
    solv_canon = {s: canonical_smiles(s) for s in df[COL_SOLVENT_SMILES].unique()}
    report_coverage(set(sol_canon.values()) - {None},
                    set(solv_canon.values()) - {None}, table)

    clear_gamma_cache()

    n = len(df)
    x_res = np.full(n, np.nan)
    lnx_res = np.full(n, np.nan)
    lng_res = np.full(n, np.nan)
    conv_res = np.zeros(n, dtype=bool)
    iter_res = np.full(n, -1, dtype=int)

    failed = 0
    missing_rows = []

    for pos, (_, row) in enumerate(df.iterrows()):
        try:
            sk = sol_canon.get(row[COL_SOLUTE_SMILES])
            vk = solv_canon.get(row[COL_SOLVENT_SMILES])

            if sk not in table or vk not in table:
                failed += 1
                missing_rows.append({
                    "pos": pos,
                    "solute_smiles": row[COL_SOLUTE_SMILES],
                    "solvent_smiles": row[COL_SOLVENT_SMILES],
                    "reason": "solute" if sk not in table else "solvent",
                })
                continue

            solute_prof, solute_vol = table[sk]
            solvent_prof, solvent_vol = table[vk]

            profs = np.array([solute_prof, solvent_prof])
            volumes = np.array([solute_vol, solvent_vol])

            result = solve_sle(row[COL_T], row[COL_RHS], profs, volumes)

            x_res[pos] = result["x_solubility"]
            lnx_res[pos] = result["ln_x_solubility"]   # solver's ln_x (no log(0))
            lng_res[pos] = result["ln_gamma"]
            conv_res[pos] = result["converged"]
            iter_res[pos] = result["iterations"]

        except Exception as e:  # noqa: BLE001 -- keep the batch alive
            failed += 1
            print(f"FAILED pos={pos}: "
                  f"{row.get(COL_SOLUTE_SMILES)} + {row.get(COL_SOLVENT_SMILES)} | {e}")

        if (pos + 1) % PROGRESS_EVERY == 0:
            print(f"Finished {pos+1}/{n}")

    # fill the existing (previously empty) columns in place ...
    df[COL_OUT_LNGAMMA] = lng_res
    df[COL_OUT_LNX] = lnx_res
    # ... plus diagnostics for QC
    df["x_solubility"] = x_res
    df["sle_converged"] = conv_res
    df["sle_iterations"] = iter_res

    df.to_csv(OUTPUT_CSV, index=False)
    if missing_rows:
        pd.DataFrame(missing_rows).to_csv(MISSING_CSV, index=False)

    n_conv = int(conv_res.sum())
    print(f"Done. converged {n_conv}/{n}; failed/missing {failed}/{n}")
    if missing_rows:
        print(f"Wrote {len(missing_rows)} uncovered pairs -> {MISSING_CSV}")


if __name__ == "__main__":
    main()