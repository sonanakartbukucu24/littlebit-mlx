# mlx-littlebit

Drop-in `mlx` distribution with LittleBit sub-1-bit quantization support.

Installing this wheel **replaces the upstream `mlx` frontend distribution**
(the Python package plus the `mlx.core` binding), while the compiled runtime
(`libmlx.dylib`, `mlx.metallib`) continues to come from the `mlx-metal`
distribution.

Imports are unchanged:

```python
import mlx.core as mx
import mlx.nn as nn
nn.LittleBitLinear, nn.LittleBitPackedLinear, nn.FusedLittleBitPackedLinear
```

The bundled `mlx.core` extension is the one from the environment where the
wheel was built (here CPython 3.14 / macOS arm64). For other Python/ABI
combinations, build MLX from the LittleBit-integrated source tree instead (see the
repository's `integration/` directory).

License: upstream MLX is MIT (Apple Inc.). The LittleBit layers/kernels are
derived from `littlebit_mlx` (CC BY-NC 4.0); see `NOTICE-littlebit.md`.
