"""
QSVT Matrix Inversion
=====================
Quantum Singular Value Transformation for solving linear systems Ax = b.
"""

__version__ = "0.1.0"
__author__ = "QSVT Portfolio Project"

from . import utils
from . import block_encoding
from . import polynomial
from . import qsvt_inverse
from . import classical_baseline
from . import benchmark

from .qsvt_inverse import solve_qsvt, compare_high_low_level
from .classical_baseline import (
    solve_numpy,
    classical_metrics,
    compare_qsvt_vs_classical,
    print_comparison,
)
from .benchmark import run_all_benchmarks

__all__ = [
    "utils",
    "block_encoding",
    "polynomial",
    "qsvt_inverse",
    "classical_baseline",
    "benchmark",
    "solve_qsvt",
    "compare_high_low_level",
    "solve_numpy",
    "classical_metrics",
    "compare_qsvt_vs_classical",
    "print_comparison",
    "run_all_benchmarks",
]
