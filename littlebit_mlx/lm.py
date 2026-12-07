"""Run an mlx-lm command with LittleBit support.

    python -m littlebit_mlx.lm generate --model LittleBitLLM/littlebit-qwen3-8b-0.55bpw --prompt "Hello"
    python -m littlebit_mlx.lm chat     --model ./my-littlebit-model
    python -m littlebit_mlx.lm server   --model ./my-littlebit-model --port 8080
    python -m littlebit_mlx.lm evaluate --model ./my-littlebit-model --tasks arc_easy piqa

Everything after the command name goes to mlx-lm unchanged, with two defaults:

* evaluate: no chat template unless --apply-chat-template is given, as the
  original LittleBit eval.py (lm-eval "hf" model) scores zero-shot tasks.
  Needs `pip install lm-eval`.
* A single process (not started by mlx.launch / mpirun) uses MLX's "ring"
  distributed backend, which is a no-op for one process. mlx-lm's server and
  evaluate call mx.distributed.init(), which aborts when an MPI other than
  Open MPI is installed (e.g. conda's mpich).

LittleBit options come from the environment:

    LITTLEBIT_MLX_MODE=packed|folded     (default packed)
    LITTLEBIT_MLX_HEAD_BITS=4|6|8        quantize embeddings / lm_head
    LITTLEBIT_MLX_DTYPE=bfloat16|float16|float32
"""

import importlib
import os
import sys

from .patch import patch_mlx_lm

COMMANDS = ("generate", "chat", "server", "evaluate")

# Set by mlx.launch, mpirun / mpiexec (Open MPI, MPICH) or the JACCL backend.
_DISTRIBUTED_ENV = ("MLX_RANK", "MLX_HOSTFILE", "MLX_JACCL_COORDINATOR", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")


_COLLECTIVES = ("all_sum", "all_gather", "all_max", "all_min", "sum_scatter", "send", "recv", "recv_like")


def _single_process_distributed():
    """Give mx.distributed a one-process "ring" group so that nothing probes MPI.

    Both init() and collectives called without a group (which initialise the
    default backend inside MLX) are redirected to that group.
    """
    if any(k in os.environ for k in _DISTRIBUTED_ENV):
        return
    import mlx.core as mx

    dist = mx.distributed
    original_init = dist.init
    group = original_init(backend="ring")

    def init(strict=False, backend="any"):
        return group if backend == "any" else original_init(strict=strict, backend=backend)

    dist.init = init
    for name in _COLLECTIVES:
        fn = getattr(dist, name, None)
        if fn is None:
            continue

        def wrapped(*args, _fn=fn, group=None, **kwargs):
            return _fn(*args, group=group if group is not None else init(), **kwargs)

        setattr(dist, name, wrapped)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip())
        raise SystemExit(2)
    command, rest = argv[0], argv[1:]
    if command == "evaluate" and not any(a in rest for a in ("--apply-chat-template", "--no-apply-chat-template")):
        print("[littlebit-mlx] evaluate: scoring without a chat template, like the original eval.py "
              "(pass --apply-chat-template to change)")
        rest.append("--no-apply-chat-template")
    _single_process_distributed()
    patch_mlx_lm()
    module = importlib.import_module(f"mlx_lm.{command}")
    sys.argv = [f"mlx_lm.{command}", *rest]
    module.main()


if __name__ == "__main__":
    main()
