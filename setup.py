from Cython.Build import cythonize
from setuptools import Extension, setup

extensions = [
    Extension(
        "more_pandas.iter_rows",
        ["src/more_pandas/iter_rows.pyx"],
    ),
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={"language_level": "3"},
    ),
)
