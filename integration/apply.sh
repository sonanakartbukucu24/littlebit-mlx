#!/usr/bin/env bash
# Clone the pinned MLX / mlx-lm sources and apply the LittleBit integration.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$HERE/work}"
mkdir -p "$WORK"

apply_patch() {
  local repo="$1" tag="$2" patch="$3" dir="$4"
  if [ ! -d "$dir/.git" ]; then
    git clone --depth 1 --branch "$tag" "$repo" "$dir"
  fi
  if git -C "$dir" apply --check "$patch" 2>/dev/null; then
    git -C "$dir" apply "$patch"
    echo "applied $(basename "$patch") to $dir"
  elif git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
    echo "already applied: $dir"
  else
    echo "ERROR: $(basename "$patch") does not apply to $dir" >&2
    exit 1
  fi
}

apply_patch https://github.com/ml-explore/mlx.git v0.32.4 \
  "$HERE/patches/mlx-v0.32.4-littlebit.patch" "$WORK/mlx-src"
apply_patch https://github.com/ml-explore/mlx-lm.git v0.32.0 \
  "$HERE/patches/mlx-lm-v0.32.0-littlebit.patch" "$WORK/mlx-lm-src"

if [ ! -f "$WORK/mlx-lm-src/mlx_lm/_version.py" ]; then
  printf '__version__ = "0.32.0"\n' > "$WORK/mlx-lm-src/mlx_lm/_version.py"
fi

echo
echo "Ready. Try:"
echo "  PYTHONPATH=$WORK/mlx-src/python:$WORK/mlx-lm-src python -c \"import mlx.nn as nn; print(nn.LittleBitPackedLinear)\""
echo "  PYTHONPATH=$WORK/mlx-src/python:$WORK/mlx-lm-src MLX_LITTLEBIT_HEAD_BITS=8 mlx_lm.generate --model <checkpoint> --prompt Hello --max-tokens 32"
