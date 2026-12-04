# LittleBit

[LittleBit](https://github.com/SamsungLabs/LittleBit) (NeurIPS 2025) and
LittleBit-2 (ICML 2026) compress the linear layers of a model to less than one
bit per weight. Each weight `W` becomes two sign matrices and four scale
vectors, with an optional residual pair of the same form:

```
W ~= diag(u1) sign(U) diag(u2 * v1) sign(V) diag(v2)
```

`U` and `V` have a small inner dimension (the rank), so a layer at 0.55 bits
per weight takes about 1/29 of the memory of a bf16 layer. The model learns
the factors by distillation from the original model.

> [!NOTE]
> The LittleBit files (`mlx_lm/kernels/littlebit.py`,
> `mlx_lm/layers/littlebit.py`, `mlx_lm/quant/littlebit.py`) derive from
> SamsungLabs/LittleBit, which has the CC BY-NC 4.0 license. They are for
> non-commercial use only and the MIT license of MLX LM does not apply to
> them.

## Generate

MLX LM loads LittleBit checkpoints in the format of the PyTorch code directly:

```bash
mlx_lm.generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
```

The loader finds the LittleBit layers from the weights (`<path>.U_packed`,
`<path>.V_packed` and the scales). Other commands, such as `mlx_lm.chat`,
`mlx_lm.server` and `mlx_lm.evaluate`, also work.

Set these options in the model configuration, for example with
`load(path, model_config={...})`:

- `littlebit_mode`: `"packed"` (default) keeps the factors at 1 bit and uses
  Metal kernels. `"folded"` stores dense factors: prefill is faster, but the
  weights use 16 times more memory.
- `littlebit_head_bits`: quantize the embeddings and `lm_head`, for example to
  4 bits. LittleBit keeps them in 16 bits, and with a large vocabulary they
  use most of the memory bandwidth in decoding.

## Train

Use `mlx_lm.littlebit` to make a LittleBit model from a dense model:

```bash
mlx_lm.littlebit --model Qwen/Qwen3-0.6B --eff-bit 0.55 --residual --use-itq
```

The command initializes the factors from an SVD of each weight, then trains
them with distillation from the original model. The output has the format of
the PyTorch code, so MLX LM and the original LittleBit evaluation can load it.

Some important options, along with their default values are:

- `--mlx-path mlx_model`: The location to save the model.
- `--eff-bit 1.0`: Target bits per weight. The rank of each layer comes from
  this value.
- `--residual`: Add a residual factor pair.
- `--use-itq`: Use the joint ITQ initialization of LittleBit-2.
- `--dataset wikitext2`: Training data: `wikitext2`, `c4` or `c4_wiki`. Use
  `--data-path` to train on a text file.
- `--seq-len 2048`, `--batch-size 1`, `--grad-accum 1`: Size of each step.
- `--learning-rate 4e-5`, `--epochs 1.0`, `--iters 0`: Length of the
  training. With `--iters`, training stops after that number of steps.
- `--quant-func SmoothSign`: Gradient of the sign function: `SmoothSign` or
  `STEBinary`.

The loss is the KL divergence between the logits of the student and the
teacher, plus `--l2l-scale` times the mean squared error of the hidden
states, as in the PyTorch code.

#### Memory Use

Training keeps the latent factors, their gradients and the optimizer state in
fp32. At 0.55 bits per weight, the latent factors have about half the size of
the dense weights. On a 16 GB machine, Qwen3-0.6B trains at a sequence length
of 1024 with a peak of about 10 GB. Training uses gradient checkpointing for
each transformer block; use `--no-grad-checkpoint` to turn it off.

Training to good quality needs hundreds of millions of tokens. For large
models, the PyTorch code on GPUs is faster.

## Performance

On an M4 with Qwen3-8B shapes (0.55 bits per weight, residual), packed decode
runs at about 33 tokens per second with 16-bit embeddings (3.0 GB of weights)
and about 45 tokens per second with `littlebit_head_bits=4` (1.2 GB).

For a validation against the PyTorch code (perplexity, ARC-Easy, gradients),
see the [littlebit-mlx](https://github.com/sonanakartbukucu24/littlebit-mlx)
port that this code comes from.
