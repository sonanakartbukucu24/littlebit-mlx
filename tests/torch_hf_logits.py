"""Fixture step (PyTorch + transformers): logits of the tiny dense reference models.

argv: <work dir>. Writes <work>/<name>/torch_logits.safetensors from Hugging Face's own
model code, an independent reference for the LittleBit checkpoints in <work>/<name>/littlebit.
"""
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

TOKENS = [[1, 17, 300, 42, 5, 99, 250, 7, 8, 11, 400, 3]]
work = Path(sys.argv[1])
for name in ("llama", "qwen3", "phi3"):
    m = AutoModelForCausalLM.from_pretrained(work / name / "dense", dtype=torch.float32, pad_token_id=0)
    with torch.no_grad():
        logits = m(torch.tensor(TOKENS)).logits
    save_file({"tokens": torch.tensor(TOKENS), "logits": logits.contiguous()}, str(work / name / "torch_logits.safetensors"))
    print(name, tuple(logits.shape))
