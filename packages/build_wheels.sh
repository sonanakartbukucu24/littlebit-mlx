#!/usr/bin/env bash
# Build the optional drop-in distributions:
#   mlx-littlebit-mlx  -> provides the `mlx` import (Python + local core.so)
#   mlx-littlebit-lm   -> provides the `mlx_lm` import (pure Python)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
MLX_SRC="${MLX_SRC:-$ROOT/../mlx-src}"
MLX_LM_SRC="${MLX_LM_SRC:-$ROOT/../mlx-lm-src}"
BUILD="$HERE/.build"
OUT="${OUT:-$HERE/dist}"

[ -d "$MLX_SRC/python/mlx" ] || { echo "missing MLX source at $MLX_SRC (set MLX_SRC)" >&2; exit 1; }
[ -d "$MLX_LM_SRC/mlx_lm" ] || { echo "missing mlx-lm source at $MLX_LM_SRC (set MLX_LM_SRC)" >&2; exit 1; }

rm -rf "$BUILD"
mkdir -p "$OUT" "$BUILD/mlx-littlebit" "$BUILD/mlx-littlebit-lm"

# --- mlx-littlebit ---------------------------------------------------------
rsync -a --exclude '__pycache__' "$MLX_SRC/python/mlx/" "$BUILD/mlx-littlebit/mlx/"
cp "$HERE/mlx-littlebit/pyproject.toml" "$HERE/mlx-littlebit/setup.py" \
   "$HERE/mlx-littlebit/README.md" "$BUILD/mlx-littlebit/"
cp "$MLX_SRC/LICENSE" "$MLX_SRC/NOTICE-littlebit.md" \
   "$ROOT/LICENSE-CC-BY-NC-4.0" "$BUILD/mlx-littlebit/"

# Reuse the compiled binding from the *currently installed* mlx (same ABI).
CORE_DIR="$(python - <<'PY'
import pathlib, mlx.core
print(pathlib.Path(mlx.core.__file__).parent)
PY
)"
cp "$CORE_DIR"/core*.so "$BUILD/mlx-littlebit/mlx/"
if [ -d "$CORE_DIR/core" ]; then
  cp -R "$CORE_DIR/core" "$BUILD/mlx-littlebit/mlx/core"
fi
echo "bundled core.so from: $CORE_DIR"

python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$OUT" "$BUILD/mlx-littlebit"

# --- mlx-littlebit-lm ------------------------------------------------------
rsync -a --exclude '__pycache__' "$MLX_LM_SRC/mlx_lm/" "$BUILD/mlx-littlebit-lm/mlx_lm/"
cp "$HERE/mlx-littlebit-lm/pyproject.toml" "$HERE/mlx-littlebit-lm/README.md" "$BUILD/mlx-littlebit-lm/"
cp "$MLX_LM_SRC/LICENSE" "$MLX_LM_SRC/NOTICE-littlebit.md" \
   "$ROOT/LICENSE-CC-BY-NC-4.0" "$BUILD/mlx-littlebit-lm/"
if [ ! -f "$BUILD/mlx-littlebit-lm/mlx_lm/_version.py" ]; then
  printf '__version__ = "0.32.0"\n' > "$BUILD/mlx-littlebit-lm/mlx_lm/_version.py"
fi

python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$OUT" "$BUILD/mlx-littlebit-lm"

echo
ls -lh "$OUT"
echo
echo "Install the mlx_lm drop-in (keeps upstream mlx):"
echo "  pip uninstall -y mlx-lm && pip install $OUT/mlx_littlebit_lm-*.whl"
echo "Install the optional mlx frontend (replaces upstream mlx):"
echo "  pip install $OUT/mlx_littlebit_mlx-*.whl"
