"""Run an mlx-lm command with LittleBit support.

    python -m littlebit_mlx.lm generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
    python -m littlebit_mlx.lm chat     --model ./my-littlebit-model
    python -m littlebit_mlx.lm server   --model ./my-littlebit-model --port 8080

Everything after the command name goes to mlx-lm unchanged. LittleBit options
come from the environment:

    LITTLEBIT_MLX_MODE=packed|folded     (default packed)
    LITTLEBIT_MLX_HEAD_BITS=4|6|8        quantize embeddings / lm_head
    LITTLEBIT_MLX_DTYPE=bfloat16|float16|float32
"""

import importlib
import sys

from .patch import patch_mlx_lm

COMMANDS = ("generate", "chat", "server")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip())
        raise SystemExit(2)
    command, rest = argv[0], argv[1:]
    patch_mlx_lm()
    module = importlib.import_module(f"mlx_lm.{command}")
    sys.argv = [f"mlx_lm.{command}", *rest]
    module.main()


if __name__ == "__main__":
    main()
