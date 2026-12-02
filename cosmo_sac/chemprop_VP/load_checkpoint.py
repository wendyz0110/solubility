import torch

path = "/Users/wendyzong/Desktop/simhei/vapor_pressure/chemprop_VP/saved_models/molecule_split/Wagner_mols/fold_0.pt"
ckpt = torch.load(path, map_location='cpu')

print(ckpt.keys())

args = ckpt['args']
print("equation:", args.equation)
print("fp_method:", args.fp_method)
print("Tconcat:", args.Tconcat)
print("task_names:", args.task_names)
print("T_scaler:", ckpt['T_scaler'])
print("data_scaler:", ckpt['data_scaler'])