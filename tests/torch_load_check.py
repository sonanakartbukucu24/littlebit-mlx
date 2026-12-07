"""Load an MLX-trained LittleBit checkpoint with the ORIGINAL PyTorch loader and print logits.

argv: <LittleBit repo> <checkpoint dir> <out.npy>
"""
import sys, argparse
from pathlib import Path
import numpy as np, torch
repo, ckpt, out = sys.argv[1:4]
sys.path.insert(0, repo)
from quantization.utils.quant_util import load_quantized_model
import json
lb = json.loads((Path(ckpt) / "littlebit_config.json").read_text())
args = argparse.Namespace(**lb, model_id=ckpt)
model = load_quantized_model(ckpt, args, torch_dtype=torch.float32, device="cpu", fold=False)
tokens = torch.tensor([[785, 3364, 315, 279, 13643, 20448, 374, 264, 1293, 323, 6351, 13]])
with torch.no_grad():
    logits = model(tokens).logits
np.save(out, logits.float().numpy())
print("torch logits", tuple(logits.shape))
