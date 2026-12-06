# Contributing

Thanks for helping with `mlx-littlebit`.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

Requires Apple Silicon (MLX), Python 3.11+.

## Tests

```bash
pytest -q
python tests/run_tests.py
```

The suite is CPU/GPU agnostic where possible; tests that need Metal are
skipped automatically (`mx.metal.is_available()`). The real-checkpoint test
is skipped unless `models/qwen3-8b-littlebit` exists.

## Changes

- Keep the public API aligned with MLX / mlx-lm names: new behavior should
  dispatch on the model/checkpoint contents instead of adding
  `*_littlebit_*` variants of existing functions.
- Add a regression test for bug fixes.
- Update `PROGRESS.md` and the relevant README when behavior changes.
- Integration patches under `integration/patches/` are generated from the
  pinned source trees; regenerate them if you change the embedded files.

## License

Contributions are accepted under the project's licensing: MIT for the MLX /
mlx-lm integration code, and CC BY-NC 4.0 for the LittleBit layer/kernel code
and derivative work (see `LICENSE`, `LICENSE-CC-BY-NC-4.0` and `NOTICE`).
By opening a pull request you confirm you have the right to submit the code
under those terms.
