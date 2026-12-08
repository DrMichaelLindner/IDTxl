from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

# Metadata (name, version, dependencies, ...) is declared in pyproject.toml.
# This file only provides the Cython extension, which cannot be declared
# statically in pyproject.toml.
extensions = [
    Extension(
        "idtxl.hde_fast_embedding",
        ["idtxl/hde_fast_embedding.pyx"],
        include_dirs=[numpy.get_include()],
    ),
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": 3, "profile": False},
    )
)
