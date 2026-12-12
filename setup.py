"""Build configuration for the C++ extension. All other project metadata lives in
pyproject.toml.
"""

from glob import glob

from pybind11.setup_helpers import (
    ParallelCompile,
    Pybind11Extension,
    build_ext,
    naive_recompile,
)
from setuptools import setup


class BuildExt(build_ext):
    """Adds compiler-specific optimization flags."""

    def build_extensions(self):
        if self.compiler.compiler_type != "msvc":
            for ext in self.extensions:
                ext.extra_compile_args.append("-O3")
        super().build_extensions()


ext_modules = [
    Pybind11Extension(
        "dscribe.ext",
        sorted(glob("dscribe/ext/*.cpp") + glob("dscribe/ext/cg/src/*.cpp")),
        include_dirs=[
            # Path to Eigen headers
            "dependencies/eigen",
            # Path to own headers
            "dscribe/ext",
        ],
        cxx_std=17,
    ),
]

with ParallelCompile("NPY_NUM_BUILD_JOBS", needs_recompile=naive_recompile):
    setup(
        ext_modules=ext_modules,
        cmdclass={"build_ext": BuildExt},
    )
