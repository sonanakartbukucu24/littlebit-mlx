#!/bin/sh
# Regenerate tests/fixtures from the original PyTorch LittleBit code.
#   sh tests/make_fixtures.sh /path/to/LittleBit /path/to/python-with-torch-and-transformers
# The MLX steps use `python3`; the reference steps use the given Python (torch, transformers, safetensors).
set -e
REPO=$1; TORCH_PY=$2
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
python3 "$HERE/make_tiny_models.py" "$WORK"
"$TORCH_PY" "$HERE/torch_reference.py" "$REPO" "$WORK"
"$TORCH_PY" "$HERE/torch_hf_logits.py" "$WORK"
python3 "$HERE/qat_make_cases.py" "$WORK/qat_cases"
"$TORCH_PY" "$HERE/torch_qat_check.py" "$REPO" "$WORK/qat_cases" "$WORK/qat_fixture"
F="$HERE/fixtures"; rm -rf "$F"; mkdir -p "$F/layers" "$F/qat"
cp "$WORK"/layers/case*.safetensors "$F/layers/"
cp "$WORK"/qat_fixture/case*.safetensors "$F/qat/"
for m in llama qwen3 phi3; do
  mkdir -p "$F/models/$m"
  cp "$WORK/$m/littlebit/"* "$F/models/$m/"
  cp "$WORK/$m/torch_logits.safetensors" "$F/models/$m/torch_logits.safetensors"
done
rm -rf "$WORK"
du -sh "$F"
