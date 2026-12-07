# Reference fixtures

Tensors produced by the original PyTorch LittleBit implementation
(SamsungLabs/LittleBit, CC BY-NC 4.0) and by Hugging Face transformers. They
are used by `tests/test_reference.py` to check this package's layer algebra,
Metal kernels, model loading and QAT gradients without needing PyTorch.

| Directory | Contents |
|---|---|
| `layers/` | `LittleBitLinear` checkpoint (`case*.safetensors`) and its inputs/outputs (`*_io.safetensors`), including residual, bias, and fp16/bf16/fp32 cases |
| `models/` | Tiny Llama, Qwen3 and Phi-3 LittleBit checkpoints plus `torch_logits.safetensors` from the dense transformers models |
| `qat/` | Training parameters, PyTorch forward output and gradients for SmoothSign and STEBinary |

`torch_logits.safetensors` sits next to each checkpoint, so tests load the
model with `strict=False` (or rely on `model.safetensors.index.json` when a
checkpoint provides one).
