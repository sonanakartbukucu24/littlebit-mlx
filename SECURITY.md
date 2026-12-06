# Security

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting (the **Security** tab of
this repository, "Report a vulnerability"). Do not open a public issue for
security problems.

We aim to acknowledge reports within a few days. Please include a minimal
reproducer, the affected version/commit, and the platform (macOS version,
Python, MLX version).

## Supported versions

Only the current `main` branch / latest tagged release is supported.

## Scope notes

A few APIs intentionally do things that deserve extra care:

- `mlx_littlebit.load_model` / `mlx_lm.load` execute a checkpoint's
  `model_file` only when `trust_remote_code=True` is passed explicitly.
- `mlx_littlebit.patch()` monkey-patches the running `mlx_lm` module in
  memory. `install_auto_patch()` writes a `.pth` file into `site-packages`
  that runs `patch()` when `MLX_LITTLEBIT_AUTO_PATCH=1`; both are opt-in.
- The package downloads models/datasets only when the user asks it to
  (`load("org/repo")`, `scripts/qat_wikitext.py`).

No credentials or tokens are used or stored by the package.
