"""
split_hpo_traintest.py

Split bigsoldb_fastprop.parquet into two SOLUTE-DISJOINT parquet files:
  (1) bigsoldb_hpo.parquet       -- hyperparameter-search-only holdout
  (2) bigsoldb_traintest.parquet -- everything else, for the downstream 5-fold CV

Design:
  - Wall drawn at the SOLUTE level: a solute's ALL rows go to exactly one side.
  - HPO candidates restricted to solutes with >= MIN_ROWS_FOR_HPO measurements, so
    every HPO solute carries a usable temperature curve; smaller solutes are forced
    into traintest (absorbed later by GroupKFold).
  - HPO solutes chosen by STRATIFIED sampling on each solute's mean target. The
    target column `logS` in this parquet IS ln(mole fraction), so stratifying on the
    mean of `logS` == stratifying on mean ln(mole fraction). This aligns the
    label-difficulty distribution across the two files.
  - Output column names, order, and dtypes are identical to the input because both
    writers are initialized from the input file's own arrow schema.

MEMORY: file is ~2.5 GB in RAM, container < 4 GB. We never hold the full table:
  read 2 columns to decide the split, then stream the file in row batches.

NEXT STEP (required, not done here): the solutes in hpo_solutes.txt must also be
  excluded from any virtual COSMO-SAC pretraining data used during the HPO phase.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# ----------------------------- config -------------------------------------- #
IN_PATH = Path("../../data/bigsoldb_fastprop.parquet")
OUT_HPO = Path("bigsoldb_hpo.parquet") # hpo就留在当前的hpo folder
OUT_TRAINTEST = Path("../../data/bigsoldb_traintest.parquet") # traintest版本放到data folder
OUT_HPO_SOLUTES = Path("hpo_solutes.txt")

SOLUTE_COL = "solute_smiles"
TARGET_COL = "logS"  # in this parquet, logS == ln(mole fraction) 为了和下游代码对其

MIN_ROWS_FOR_HPO = 10
N_STRATA = 5
FRACTION_PER_STRATUM = 0.10  # bump to ~0.11 for HPO ~10% of ALL solutes
RANDOM_SEED = 3511
BATCH_ROWS = 4000
# --------------------------------------------------------------------------- #

def choose_hpo_solutes():
    light = pd.read_parquet(IN_PATH, columns=[SOLUTE_COL, TARGET_COL])
    per = light.groupby(SOLUTE_COL).agg(
        n=(TARGET_COL, "size"),
        mean_target=(TARGET_COL, "mean"),
    )
    eligible = per[per["n"] >= MIN_ROWS_FOR_HPO].copy()
    eligible["stratum"] = pd.qcut(
        eligible["mean_target"], q=N_STRATA, labels=False, duplicates="drop"
    )
    rng = np.random.default_rng(RANDOM_SEED)
    picked = []
    for _, grp in eligible.groupby("stratum"):
        k = max(int(round(FRACTION_PER_STRATUM * len(grp))), 1)
        picked.extend(rng.choice(grp.index.values, size=k, replace=False).tolist())
    return set(picked), per


def main():
    hpo_solutes, per = choose_hpo_solutes()

    pf = pq.ParquetFile(IN_PATH)
    schema = pf.schema_arrow

    writer_hpo = pq.ParquetWriter(OUT_HPO, schema)
    writer_tt = pq.ParquetWriter(OUT_TRAINTEST, schema)

    n_hpo_rows = n_tt_rows = 0
    seen_hpo, seen_tt = set(), set()
    try:
        for batch in pf.iter_batches(batch_size=BATCH_ROWS):
            tbl = pa.Table.from_batches([batch])
            solutes = tbl.column(SOLUTE_COL).to_pylist()
            mask = np.fromiter((s in hpo_solutes for s in solutes), dtype=bool, count=len(solutes))
            mask_pa = pa.array(mask)
            t_hpo = tbl.filter(mask_pa)
            t_tt = tbl.filter(pc.invert(mask_pa))
            if t_hpo.num_rows:
                writer_hpo.write_table(t_hpo)
                n_hpo_rows += t_hpo.num_rows
                seen_hpo.update(t_hpo.column(SOLUTE_COL).to_pylist())
            if t_tt.num_rows:
                writer_tt.write_table(t_tt)
                n_tt_rows += t_tt.num_rows
                seen_tt.update(t_tt.column(SOLUTE_COL).to_pylist())
    finally:
        writer_hpo.close()
        writer_tt.close()

    overlap = seen_hpo & seen_tt
    assert not overlap, f"SOLUTE LEAK: {len(overlap)} solutes in both files!"
    assert n_hpo_rows + n_tt_rows == pf.metadata.num_rows, "row count mismatch!"

    with open(OUT_HPO_SOLUTES, "w") as fh:
        fh.write("\n".join(sorted(hpo_solutes)))

    n_sol_total = len(per)
    n_rows_total = pf.metadata.num_rows
    hp_mean = per.loc[list(hpo_solutes), "mean_target"]
    tt_mean = per.drop(index=list(hpo_solutes))["mean_target"]
    print("=" * 60)
    print(f"total: {n_sol_total} solutes, {n_rows_total} rows")
    print("-" * 60)
    print(f"HPO       : {len(seen_hpo):>5} solutes ({len(seen_hpo)/n_sol_total:.1%} of all), "
          f"{n_hpo_rows:>6} rows ({n_hpo_rows/n_rows_total:.1%})")
    print(f"traintest : {len(seen_tt):>5} solutes ({len(seen_tt)/n_sol_total:.1%} of all), "
          f"{n_tt_rows:>6} rows ({n_tt_rows/n_rows_total:.1%})")
    print("-" * 60)
    print("label-distribution match (mean ln mole fraction):")
    print(f"  HPO       mean {hp_mean.mean():+.3f}  median {hp_mean.median():+.3f}")
    print(f"  traintest mean {tt_mean.mean():+.3f}  median {tt_mean.median():+.3f}")
    print("-" * 60)
    print(f"wrote {OUT_HPO}, {OUT_TRAINTEST}, {OUT_HPO_SOLUTES}")
    print("=" * 60)


if __name__ == "__main__":
    main()