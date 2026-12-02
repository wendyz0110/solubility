import pyarrow.parquet as pq
def desc(p):
    c = pq.ParquetFile(p).schema_arrow.names
    return {x for x in c if x.startswith(("solute_","solvent_")) and not x.endswith("_smiles")}
a = desc("../data/virtual_fastprop_expanded_clean.parquet")
b = desc("../data/bigsoldb_traintest_clean.parquet")
print("扩温虚拟 vs traintest 描述符一致:", a==b, "| 扩温虚拟:", len(a))