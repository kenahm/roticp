import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

tree = Extension(
    "_roticp_tree",
    sources=["_ball_tree_custom/ball_tree.pyx"],
    depends=["_ball_tree_custom/BallTree.hpp"],
    language="c++",
    extra_compile_args=["/std:c++14" if sys.platform == "win32" else "-std=c++14"],
)

setup(ext_modules=cythonize([tree]))
