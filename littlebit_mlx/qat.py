"""Quantization-aware training (QAT) building blocks for LittleBit on MLX.

Port of the training side of SamsungLabs/LittleBit:

  quantization/functions/binary.py     -> smooth_sign, ste_binary
  quantization/modules/littlebit.py    -> TrainableLittleBitLinear
      _estimate_split_dim / _finalize_split_dim / _compute_eff_bits (verbatim)
      _decompose_matrix   (SVD, optional joint ITQ = LittleBit-2)
      _rank_one_decompose (scale vectors from |U|, |V|)
      residual initialisation from the error of the first pair
      state_dict() packing  -> TrainableLittleBitLinear.export()

Differences from the PyTorch code, all on purpose:

* SVD is exact (mx.linalg.svd) instead of torch.svd_lowrank, a randomized
  approximation. The factors are therefore at least as good.
* The rank-one scale vectors are returned with a positive sign. SVD may return
  (-u, -v) for a non-negative matrix; the product is the same either way.
"""

import math

import mlx.core as mx
import mlx.nn as nn

from .packing import pack_signs

# ----------------------------------------------------------------------------
# Binarizers with surrogate gradients (quantization/functions/binary.py)
# ----------------------------------------------------------------------------


def _binarize(x):
    """sign(x) with 0 -> +1, in x's dtype."""
    return mx.where(x < 0, -1.0, 1.0).astype(x.dtype)


SMOOTH_SIGN_ALPHA = 100.0


@mx.custom_function
def smooth_sign(x):
    """Forward: sign(x). Backward: alpha * (1 - tanh(alpha * x)^2), alpha = 100."""
    return _binarize(x)


@smooth_sign.vjp
def _smooth_sign_vjp(primals, cotangent, output):
    x = primals[0] if isinstance(primals, (tuple, list)) else primals
    t = mx.tanh(SMOOTH_SIGN_ALPHA * x)
    return (cotangent * SMOOTH_SIGN_ALPHA * (1 - t * t)).astype(x.dtype)


@mx.custom_function
def ste_binary(x):
    """Forward: sign(x). Backward: straight-through, clipped to |x| < 1."""
    return _binarize(x)


@ste_binary.vjp
def _ste_binary_vjp(primals, cotangent, output):
    x = primals[0] if isinstance(primals, (tuple, list)) else primals
    return (cotangent * ((x > -1) & (x < 1))).astype(x.dtype)


QUANT_FUNCS = {"smoothsign": smooth_sign, "stebinary": ste_binary}


def get_quant_func(name: str):
    try:
        return QUANT_FUNCS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown quant_func {name!r}; choose SmoothSign or STEBinary") from None


# ----------------------------------------------------------------------------
# Bit budget -> split_dim (verbatim from LittleBitLinear)
# ----------------------------------------------------------------------------


def estimate_split_dim(a, b, eff_bit_target, residual):
    if eff_bit_target is None or a * b == 0:
        return None
    base = a + b + 16
    if residual:
        numerator = a * b * eff_bit_target - 32 * (a + b)
        denominator = 2 * base
    else:
        numerator = a * b * eff_bit_target - 16 * (a + b)
        denominator = base
    return numerator / denominator if denominator else None


def finalize_split_dim(split_float, split_default, min_split_dim):
    cand = split_float if split_float is not None else split_default
    cand = int(cand) if cand is not None else 0
    cand = (cand // 8) * 8
    if cand == 0:
        cand = min_split_dim
    return max(cand, min_split_dim)


def compute_eff_bits(a, b, s, residual):
    if a * b == 0:
        return float("inf")
    if residual:
        num = s * 2 * (a + b + 16) + 32 * (a + b)
    else:
        num = s * (a + b + 16) + 16 * (a + b)
    return num / (a * b)


def choose_split_dim(in_features, out_features, eff_bit=None, residual=False, split_dim=1024,
                     ratio_factor=1.0, min_split_dim=8):
    """split_dim as LittleBitLinear.__quant_convert__ picks it."""
    s = estimate_split_dim(in_features, out_features, eff_bit, residual)
    if s:
        s *= ratio_factor
    return finalize_split_dim(s, split_dim, min_split_dim)


# ----------------------------------------------------------------------------
# Initialisation (_decompose_matrix, _compute_itq_rotation, _rank_one_decompose)
# ----------------------------------------------------------------------------

_CPU = mx.cpu  # mx.linalg.svd / qr run on the CPU


def _svd(X):
    """Thin SVD: U (m, k), S (k,), Vt (k, n) with k = min(m, n).

    The SVD of the small QR factor gives the same singular triplets as the
    full SVD, without the (m, m) or (n, n) factor that mx.linalg.svd returns.
    """
    m, n = X.shape
    if m > n:
        Q, R = mx.linalg.qr(X, stream=_CPU)
        Ur, S, Vt = mx.linalg.svd(R, stream=_CPU)
        return Q @ Ur, S, Vt
    if m < n:
        U, S, Vt = _svd(X.T)
        return Vt.T, S, U.T
    return mx.linalg.svd(X, stream=_CPU)


def itq_rotation(X: mx.array, n_iter: int = 50, key=None) -> mx.array:
    """Rotation R minimising ||sign(X R) - X R||_F (iterative quantization).

    X: (n, d). Starts from a random orthogonal matrix like torch.nn.init.orthogonal_.
    """
    d = X.shape[1]
    G = mx.random.normal((d, d), key=key)
    Q, Rq = mx.linalg.qr(G, stream=_CPU)
    R = Q * mx.sign(mx.diagonal(Rq))[None, :]  # uniform (Haar) orthogonal matrix
    for _ in range(n_iter):
        B = mx.sign(X @ R)
        Up, _, Vtp = _svd(B.T @ X)
        R = Vtp.T @ Up.T
        mx.eval(R)
    return R


def rank_one(X: mx.array):
    """Leading singular pair of X (non-negative here): returns (u (1, m), v (1, n)), u v ~ X."""
    U, S, Vt = _svd(X)
    r = mx.sqrt(S[0])
    u = (U[:, 0] * r)[None, :]
    v = (Vt[0] * r)[None, :]
    if u.sum().item() < 0:  # SVD sign is arbitrary; flip both, product unchanged
        u, v = -u, -v
    return u, v


def decompose(W: mx.array, split_dim: int, use_itq: bool = False, itq_n_iter: int = 50, key=None):
    """W (out, in) -> U (out, s), V (s, in), u1 (1, out), u2 (1, s), v1 (1, s), v2 (1, in)."""
    W = W.astype(mx.float32)
    r = min(W.shape)
    if split_dim > r:
        raise ValueError(f"split_dim {split_dim} exceeds the rank bound {r} of a {W.shape} weight")
    Ut, S, Vt = _svd(W)
    sq = mx.sqrt(S[:split_dim])
    U = Ut[:, :split_dim] * sq[None, :]
    V = sq[:, None] * Vt[:split_dim]
    if use_itq:
        R = itq_rotation(mx.concatenate([U, V.T], axis=0), n_iter=itq_n_iter, key=key)
        U = U @ R
        V = R.T @ V
    v1, v2 = rank_one(mx.abs(V))
    u1, u2 = rank_one(mx.abs(U))
    mx.eval(U, V, u1, u2, v1, v2)
    return U, V, u1, u2, v1, v2


def approximation(U, V, u1, u2, v1, v2):
    """The weight one quantized pair represents: (sign(U) * u1^T u2) @ (sign(V) * v1^T v2)."""
    return (_binarize(U) * (u1.T @ u2)) @ (_binarize(V) * (v1.T @ v2))


# ----------------------------------------------------------------------------
# Trainable layer
# ----------------------------------------------------------------------------

_NAMES = ("U", "V", "u1", "u2", "v1", "v2")


class TrainableLittleBitLinear(nn.Module):
    """LittleBitLinear in training form: float latent U, V binarized in the forward pass.

    y = ((((x * v2) @ q(V)^T) * (v1 * u2)) @ q(U)^T) * u1   [+ residual pair] [+ bias]
    """

    def __init__(self, in_features, out_features, split_dim, residual=False, bias=False,
                 quant_func="SmoothSign", eff_bit_target=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.split_dim = split_dim
        self.residual = residual
        self.quant_func = quant_func
        self.eff_bit_target = eff_bit_target
        self.eff_bit_actual = compute_eff_bits(in_features, out_features, split_dim, residual)
        s = split_dim
        shapes = {"U": (out_features, s), "V": (s, in_features), "u1": (1, out_features),
                  "u2": (1, s), "v1": (1, s), "v2": (1, in_features)}
        for sfx in self._suffixes():
            for n in _NAMES:
                setattr(self, n + sfx, mx.zeros(shapes[n]))
        if bias:
            self.bias = mx.zeros((out_features,))

    def _suffixes(self):
        return ("", "_R") if self.residual else ("",)

    # -------------------------------------------------------------- forward
    def _branch(self, x, sfx):
        q = get_quant_func(self.quant_func)
        Vq = q(self["V" + sfx]).astype(x.dtype)
        Uq = q(self["U" + sfx]).astype(x.dtype)
        h = (x * self["v2" + sfx]) @ Vq.T
        h = h * (self["v1" + sfx] * self["u2" + sfx])
        return (h @ Uq.T) * self["u1" + sfx]

    def __call__(self, x):
        y = self._branch(x, "")
        if self.residual:
            y = y + self._branch(x, "_R")
        if "bias" in self:
            y = y + self.bias
        return y

    # ----------------------------------------------------------------- init
    @classmethod
    def from_weight(cls, W, bias=None, eff_bit=None, residual=False, split_dim=1024, ratio_factor=1.0,
                    min_split_dim=8, use_itq=False, itq_n_iter=50, quant_func="SmoothSign", key=None):
        """Initialise from a dense weight W (out, in), as __quant_convert__(do_train=True)."""
        out_f, in_f = W.shape
        s = choose_split_dim(in_f, out_f, eff_bit, residual, split_dim, ratio_factor, min_split_dim)
        layer = cls(in_f, out_f, s, residual=residual, bias=bias is not None, quant_func=quant_func,
                    eff_bit_target=eff_bit)
        W = W.astype(mx.float32)
        keys = mx.random.split(key, 2) if key is not None else (None, None)
        U, V, u1, u2, v1, v2 = decompose(W, s, use_itq, itq_n_iter, key=keys[0])
        layer.update(dict(zip(_NAMES, (U, V, u1, u2, v1, v2))))
        if residual:
            W_res = W - approximation(U, V, u1, u2, v1, v2)
            parts = decompose(W_res, s, use_itq, itq_n_iter, key=keys[1])
            layer.update({n + "_R": t for n, t in zip(_NAMES, parts)})
        if bias is not None:
            layer.bias = bias.astype(mx.float32)
        return layer

    def dense_weight(self):
        """The effective dense weight (for checks)."""
        W = approximation(*(self[n] for n in _NAMES))
        if self.residual:
            W = W + approximation(*(self[n + "_R"] for n in _NAMES))
        return W

    # --------------------------------------------------------------- export
    def export(self, dtype=mx.bfloat16):
        """Tensors in the PyTorch LittleBitLinear.state_dict() format (as saved by main.py)."""
        out = {
            "_eff_bit_target": mx.array(-1.0 if self.eff_bit_target is None else float(self.eff_bit_target), dtype=dtype),
            "_split_dim_final": mx.array(self.split_dim, dtype=mx.int64),
            "_eff_bit_actual": mx.array(self.eff_bit_actual, dtype=dtype),
        }
        for sfx in self._suffixes():
            for n in ("u1", "u2", "v1", "v2"):
                out[n + sfx] = self[n + sfx].astype(dtype)
            for n in ("U", "V"):
                p = self[n + sfx]
                out[f"{n}{sfx}_packed"] = pack_signs(p).view(mx.int32)
                out[f"{n}{sfx}_shape"] = mx.array(list(p.shape), dtype=mx.int64)
        if "bias" in self:
            out["bias"] = self.bias.astype(dtype)
        return out


class TrainableConcat(nn.Module):
    """Fused projection (Phi-3 qkv_proj) as separate LittleBit layers, like PhiQKVSplitAttention."""

    def __init__(self, parts: dict):
        super().__init__()
        self.names = list(parts)
        self.parts = [parts[n] for n in self.names]

    def __call__(self, x):
        return mx.concatenate([p(x) for p in self.parts], axis=-1)


# ----------------------------------------------------------------------------
# Whole-model conversion
# ----------------------------------------------------------------------------

_KV = (".k_proj", ".v_proj")


def _resolve_parent(model, path):
    obj = model
    *head, last = path.split(".")
    for p in head:
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj, last


def convert_to_trainable(model: nn.Module, config: dict, eff_bit=1.0, residual=False, split_dim=1024,
                         kv_factor=1.0, min_split_dim=8, use_itq=False, itq_n_iter=50,
                         quant_func="SmoothSign", seed=0, exclude=("lm_head",), verbose=True):
    """Replace every nn.Linear except lm_head with an initialised TrainableLittleBitLinear.

    Mirrors apply_littlebit_patch(do_train=True): k_proj / v_proj get ratio_factor =
    kv_factor, Phi-3's fused qkv_proj is split into q/k/v first.
    """
    from mlx.utils import tree_flatten

    key = mx.random.key(seed)
    linears = [(p, m) for p, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
               if isinstance(m, nn.Linear) and not any(e in p for e in exclude)]
    common = dict(eff_bit=eff_bit, residual=residual, split_dim=split_dim, min_split_dim=min_split_dim,
                  use_itq=use_itq, itq_n_iter=itq_n_iter, quant_func=quant_func)
    for i, (path, lin) in enumerate(linears):
        key, sub = mx.random.split(key)
        W = lin.weight.astype(mx.float32)
        b = lin["bias"] if "bias" in lin else None
        parent, name = _resolve_parent(model, path)
        if name == "qkv_proj":  # Phi-3: split like PhiQKVSplitAttention
            n_h, n_kv = config["num_attention_heads"], config["num_key_value_heads"]
            hd = config.get("head_dim") or config["hidden_size"] // n_h
            q, kv = n_h * hd, n_kv * hd
            pieces = {"q_proj": (0, q, 1.0), "k_proj": (q, q + kv, kv_factor), "v_proj": (q + kv, q + 2 * kv, kv_factor)}
            subkeys = mx.random.split(sub, 3)
            parts = {
                n: TrainableLittleBitLinear.from_weight(
                    W[a:z], None if b is None else b[a:z], ratio_factor=rf, key=k, **common)
                for (n, (a, z, rf)), k in zip(pieces.items(), subkeys)
            }
            setattr(parent, name, TrainableConcat(parts))
        else:
            rf = kv_factor if path.endswith(_KV) else 1.0
            layer = TrainableLittleBitLinear.from_weight(W, b, ratio_factor=rf, key=sub, **common)
            if isinstance(parent, list):
                parent[int(name)] = layer
            else:
                setattr(parent, name, layer)
        if verbose:
            print(f"\r[littlebit-qat] initialised {i + 1}/{len(linears)} layers", end="", flush=True)
    if verbose:
        print()
    return model


def export_state(model: nn.Module, dtype=mx.bfloat16) -> dict:
    """Checkpoint tensors in the Hugging Face / PyTorch LittleBit layout."""
    from mlx.utils import tree_flatten

    state = {}
    lb_prefixes = []
    for path, m in model.named_modules():
        if isinstance(m, TrainableLittleBitLinear):
            prefix = path
            if ".parts." in path:  # TrainableConcat -> parent.<q|k|v>_proj
                parent_path, idx = path.rsplit(".parts.", 1)
                owner = dict(model.named_modules())[parent_path]
                prefix = parent_path.rsplit(".", 1)[0] + "." + owner.names[int(idx)]
            lb_prefixes.append(path)
            for k, v in m.export(dtype).items():
                state[f"{prefix}.{k}"] = v
    for k, v in tree_flatten(model.parameters()):
        if any(k.startswith(p + ".") for p in lb_prefixes):
            continue
        state[k] = v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v
    return state
