# mlx-littlebit-lm

`mlx-lm` distribution with first-class LittleBit checkpoint support.

It provides the `mlx_lm` import package and all standard console scripts
(`mlx_lm.generate`, `mlx_lm.chat`, `mlx_lm.server`, `mlx_lm.convert`, ...).
LittleBit checkpoints are detected by `mlx_lm.utils.load_model` and loaded
natively (packed by default; folded via `MLX_LITTLEBIT_PACKED=0` or
`"fold": true` in `littlebit_config.json`).

It depends on `mlx-littlebit` (which provides the `mlx` import package) instead
of upstream `mlx`, so uninstall upstream `mlx` and `mlx-lm` first, keep
`mlx-metal`, then install both wheels.

License: upstream mlx-lm is MIT (Apple Inc.); LittleBit additions are derived
from `littlebit_mlx` (CC BY-NC 4.0); see `NOTICE-littlebit.md`.
