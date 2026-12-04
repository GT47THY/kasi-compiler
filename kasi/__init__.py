"""KASI Compiler: Python AST -> inferred types -> C -> native executable."""

from .driver import compile_file
from .version import __version__

__all__ = ["compile_file", "__version__"]
