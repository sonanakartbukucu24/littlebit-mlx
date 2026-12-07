# Derived from SamsungLabs/LittleBit (CC BY-NC 4.0) through the littlebit-mlx port.

"""Building blocks for quantizing, training and saving LittleBit models.

``mlx_lm.littlebit`` runs the whole PyTorch recipe (distillation from the
original model). These functions are the same steps, for your own loop::

    from mlx_lm import load
    from mlx_lm_littlebit import prepare_qat, quantize_model, save_model

    model, tokenizer = load("Qwen/Qwen3-0.6B")
    quant_params = quantize_model(model, eff_bit=0.55, residual=True, use_itq=True)
    prepare_qat(model)
    ...  # nn.value_and_grad(model, loss_fn), any mlx.optimizers optimizer
    save_model("out", model)

``unpack_model`` turns a loaded LittleBit model back into trainable layers to
continue training. ``save_model`` (and ``mlx_lm.utils.save_model`` once the
plugin is installed) writes the tensor layout of the PyTorch checkpoints.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import train as qat
from .layers import ConcatLinear, LittleBitLinear, unpack_signs
from .lora import LoRALittleBitLinear

_QKV = ("q_proj", "k_proj", "v_proj")
_FROZEN = ("embed_tokens", "lm_head")


def has_littlebit_layers(model: nn.Module) -> bool:
    return any(
        isinstance(m, (LittleBitLinear, qat.TrainableLittleBitLinear)) for _, m in model.named_modules()
    )


def _model_config(model, config):
    if config is not None:
        return config
    args = getattr(model, "args", None)
    if dataclasses.is_dataclass(args):
        return dataclasses.asdict(args)
    return vars(args) if args is not None else {}


def quantize_model(
    model: nn.Module,
    eff_bit: float = 1.0,
    residual: bool = False,
    use_itq: bool = False,
    itq_n_iter: int = 50,
    quant_func: str = "SmoothSign",
    kv_factor: float = 1.0,
    split_dim: int = 1024,
    min_split_dim: int = 8,
    seed: int = 42,
    svd: str = "full",
    config: dict = None,
    verbose: bool = False,
) -> dict:
    """Replace each ``nn.Linear`` except ``lm_head`` with a trainable LittleBit layer.

    The initialization is that of the PyTorch code: SVD, optional joint ITQ
    (LittleBit-2), and rank-one scales. ``split_dim`` follows from ``eff_bit``,
    counting the residual pair and the scales. ``svd="randomized"`` computes
    only the top singular vectors of each weight: a faster initialization,
    slightly less exact than the full SVD. Returns the quantization
    parameters that ``config.json`` of a LittleBit checkpoint carries.
    """
    args = argparse.Namespace(
        eff_bit=eff_bit, residual=residual, use_itq=use_itq, itq_n_iter=itq_n_iter,
        quant_func=quant_func, kv_factor=kv_factor, split_dim=split_dim,
        min_split_dim=min_split_dim, seed=seed, svd=svd,
    )
    qat.convert_to_trainable(model, _model_config(model, config), args, verbose=verbose)
    return qat.quant_params(args)


def prepare_qat(
    model: nn.Module, only_littlebit: bool = False, dtype=mx.float32, compute_dtype=None
) -> nn.Module:
    """Set which parameters train, cast them to ``dtype``, and put the model in training mode.

    By default everything trains except the embeddings and ``lm_head``, as in
    the PyTorch code. ``only_littlebit=True`` trains only the LittleBit
    factors, scales and biases. ``dtype=mx.bfloat16`` halves the memory of the
    trained parameters and their optimizer state, at some cost in precision.
    The LittleBit products run in ``compute_dtype``, by default the most common
    float dtype of the other layers (bfloat16 for mlx-lm models).
    """
    if compute_dtype is None:
        sizes = {}  # elements per float dtype, outside the LittleBit layers
        for _, m in model.named_modules():
            if isinstance(m, qat.TrainableLittleBitLinear) or m.children():
                continue
            for _, v in tree_flatten(m.parameters()):
                if mx.issubdtype(v.dtype, mx.floating):
                    sizes[v.dtype] = sizes.get(v.dtype, 0) + v.size
        compute_dtype = max(sizes, key=sizes.get) if sizes else mx.float32
    # The LittleBit products run in the model's dtype (bfloat16) even when a
    # float32 norm weight has promoted the activations: mixed precision.
    model.apply_to_modules(
        lambda _, m: setattr(m, "compute_dtype", compute_dtype) if isinstance(m, qat.TrainableLittleBitLinear) else None
    )
    if only_littlebit:
        model.freeze()
        model.apply_to_modules(
            lambda _, m: m.unfreeze(recurse=False) if isinstance(m, qat.TrainableLittleBitLinear) else None
        )
    else:
        model.unfreeze()
        model.apply_to_modules(lambda k, m: m.freeze() if k.endswith(_FROZEN) else None)
    model.update(
        tree_map(
            lambda p: p.astype(dtype) if mx.issubdtype(p.dtype, mx.floating) else p,
            model.trainable_parameters(),
        )
    )
    model.train()
    return model


def _trainable_from_packed(layer: LittleBitLinear, quant_func, latent):
    if layer.mode != "packed":
        raise ValueError("unpack_model needs a model loaded in packed mode")
    s, in_f, out_f = layer.split_dim, layer.in_features, layer.out_features
    t = qat.TrainableLittleBitLinear(in_f, out_f, s, layer.branches == 2, "bias" in layer, quant_func)
    for g, sfx in enumerate(t._suffixes()):
        t.update({
            "U" + sfx: unpack_signs(layer.U_packed[g], s) * latent,
            "V" + sfx: unpack_signs(layer.V_packed[g], in_f) * latent,
            "u1" + sfx: layer.u1[g][None],
            "u2" + sfx: mx.ones((1, s)),
            "v1" + sfx: layer.v1u2[g].reshape(1, s),
            "v2" + sfx: layer.v2[g].reshape(1, in_f).astype(mx.float32),
        })
    if "bias" in layer:
        t.bias = layer.bias.astype(mx.float32)
    return t


def unpack_model(model: nn.Module, quant_func: str = "SmoothSign", latent: float = None) -> nn.Module:
    """Turn packed LittleBit layers back into trainable ones, to continue training.

    The latent factors become ``latent * sign``: small, so that the sign can
    still flip (the SmoothSign gradient vanishes far from 0). The default is
    ``1 / 100``, the SmoothSign width.
    """
    latent = 1.0 / qat.SMOOTH_SIGN_ALPHA if latent is None else latent
    updates = []
    for path, m in model.named_modules():
        if isinstance(m, LoRALittleBitLinear):
            raise ValueError(f"{path} has a LoRA adapter: fuse it before unpack_model")
        if isinstance(m, ConcatLinear):
            parts = {n: _trainable_from_packed(p, quant_func, latent) for n, p in zip(_QKV, m.parts)}
            updates.append((path, qat.TrainableConcat(parts)))
        elif isinstance(m, LittleBitLinear) and ".parts." not in path:
            updates.append((path, _trainable_from_packed(m, quant_func, latent)))
    if updates:
        model.update_modules(tree_unflatten(updates))
    return model


def _packed_export(layer: LittleBitLinear, dtype):
    """Tensors of one inference layer, as PyTorch LittleBitLinear.state_dict() has them."""
    if layer.mode != "packed":
        raise ValueError("Saving needs a LittleBit model loaded in packed mode")
    s, in_f, out_f = layer.split_dim, layer.in_features, layer.out_features
    residual = layer.branches == 2
    out = {  # float32, as the PyTorch buffers
        "_eff_bit_target": mx.array(-1.0, dtype=mx.float32),
        "_split_dim_final": mx.array(s, dtype=mx.int64),
        "_eff_bit_actual": mx.array(qat.eff_bits(in_f, out_f, s, residual), dtype=mx.float32),
    }
    for g, sfx in enumerate(("", "_R") if residual else ("",)):
        # v1 * u2 is stored as v1 with u2 = 1: the same product.
        out["u1" + sfx] = layer.u1[g][None].astype(dtype)
        out["u2" + sfx] = mx.ones((1, s), dtype=dtype)
        out["v1" + sfx] = layer.v1u2[g].reshape(1, s).astype(dtype)
        out["v2" + sfx] = layer.v2[g].reshape(1, in_f).astype(dtype)
        out[f"U{sfx}_packed"] = layer.U_packed[g].view(mx.int32)
        out[f"U{sfx}_shape"] = mx.array([out_f, s], dtype=mx.int64)
        out[f"V{sfx}_packed"] = layer.V_packed[g].view(mx.int32)
        out[f"V{sfx}_shape"] = mx.array([s, in_f], dtype=mx.int64)
    if "bias" in layer:
        out["bias"] = layer.bias.astype(dtype)
    return out


def littlebit_state(model: nn.Module, dtype=mx.bfloat16) -> dict:
    """All tensors, with the names and layout of the PyTorch LittleBit checkpoints.

    Trainable and packed LittleBit layers are written as packed signs and
    scales; fused qkv projections (Phi-3) as separate q, k and v layers. A
    fused LoRA adapter is written as ``<layer>.lora_a`` and ``<layer>.lora_b``
    (the scale folded in), which this package loads back.
    """
    modules = dict(model.named_modules())
    state, covered = {}, []
    for path, m in modules.items():
        if isinstance(m, qat.TrainableLittleBitLinear):
            tensors = m.export(dtype)
        elif isinstance(m, LittleBitLinear):
            tensors = _packed_export(m, dtype)
        else:
            continue
        owner = path
        parent_path = path.rsplit(".", 1)[0] if path.endswith(".linear") else None
        lora = modules.get(parent_path) if parent_path else None
        if isinstance(lora, LoRALittleBitLinear):
            owner = parent_path
            tensors["lora_a"] = lora.lora_a.astype(dtype)
            tensors["lora_b"] = (lora.scale * lora.lora_b.astype(mx.float32)).astype(dtype)
        prefix = owner
        if ".parts." in owner:
            concat_path, idx = owner.rsplit(".parts.", 1)
            concat = modules[concat_path]
            names = concat.names if isinstance(concat, qat.TrainableConcat) else _QKV
            prefix = concat_path.rsplit(".", 1)[0] + "." + names[int(idx)]
        covered.append(owner)
        state.update({f"{prefix}.{k}": v for k, v in tensors.items()})
    for k, v in tree_flatten(model.parameters()):
        if not any(k.startswith(p + ".") for p in covered):
            state[k] = v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v
    return state


def save_model(save_path, model: nn.Module, *, donate_model: bool = False, dtype=None) -> None:
    """``mlx_lm.utils.save_model`` for LittleBit models: weights and index.

    ``dtype`` defaults to the most common float type of the model.
    """
    from mlx_lm.utils import make_shards

    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    if dtype is None:
        floats = [v.dtype for _, v in tree_flatten(model.parameters()) if mx.issubdtype(v.dtype, mx.floating)]
        dtype = max(set(floats), key=floats.count) if floats else mx.bfloat16
    weights = littlebit_state(model, dtype)
    mx.eval(weights)
    total_size = sum(v.nbytes for v in weights.values())
    total_parameters = sum(v.size for v in weights.values())
    if donate_model:
        model.update(tree_map(lambda _: mx.array([]), model.parameters()))
    shards = make_shards(weights)
    del weights
    fmt = "model-{:05d}-of-{:05d}.safetensors" if len(shards) > 1 else "model.safetensors"
    weight_map = {}
    for i, shard in enumerate(shards):
        name = fmt.format(i + 1, len(shards))
        mx.save_safetensors(str(save_path / name), shard, metadata={"format": "pt"})
        weight_map.update({k: name for k in shard})
    index = {
        "metadata": {"total_size": total_size, "total_parameters": total_parameters},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (save_path / "model.safetensors.index.json").write_text(json.dumps(index, indent=4))
