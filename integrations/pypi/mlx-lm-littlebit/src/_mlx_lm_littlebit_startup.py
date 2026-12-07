"""Run from mlx_lm_littlebit.pth when Python starts.

A top-level module, so that the .pth file does not import the package (and
mlx) in every Python process. It imports nothing heavy. It waits for ``mlx_lm.utils`` to be imported and
then calls ``install``, so mlx-lm commands load LittleBit checkpoints with no
change. Set ``MLX_LM_LITTLEBIT_DISABLE=1`` to turn this off.
"""

import os
import sys


class _Finder:
    def find_spec(self, name, path, target=None):
        if name != "mlx_lm.utils":
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is None or not hasattr(loader, "exec_module"):
            return spec
        exec_module = loader.exec_module

        def exec_and_install(module):
            exec_module(module)
            try:
                from mlx_lm_littlebit.loader import install

                install(module)
            except Exception as e:  # never break mlx-lm itself
                print(f"[mlx-lm-littlebit] not active: {e}", file=sys.stderr)

        loader.exec_module = exec_and_install
        return spec


if os.environ.get("MLX_LM_LITTLEBIT_DISABLE", "").lower() not in ("1", "true", "yes"):
    if "mlx_lm.utils" in sys.modules:
        from mlx_lm_littlebit.loader import install

        install(sys.modules["mlx_lm.utils"])
    else:
        sys.meta_path.insert(0, _Finder())
