"""Force a platform/ABI-specific wheel tag.

The distribution bundles ``mlx/core*.so`` (copied from the currently installed
mlx), so it is not a pure-Python ``py3-none-any`` wheel. Declaring an extension
module makes setuptools emit the interpreter/platform tag that matches the
bundled binding.
"""

from setuptools import Distribution, setup


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution)
