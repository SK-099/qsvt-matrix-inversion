"""Unit tests for the classical baseline module (Stage 4)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from qsvt_inversion.classical_baseline import (
    solve_numpy,
    residual_norm,
    relative_residual,
    classical_metrics,
    compare_qsvt_vs_classical,
    time_solver,
)
from qsvt_inversion.qsvt_inverse import solve_qsvt


@pytest.fixture
def system():
    A = np.array([[0.8, 0.2], [0.2, 0.6]], dtype=float)
    b = np.array([1.0, 0.5], dtype=float)
    return A, b


def test_solve_numpy(system):
    A, b = system
    x = solve_numpy(A, b)
    assert x.shape == (2,)
    assert residual_norm(A, x, b) < 1e-12


def test_solve_numpy_inv_method(system):
    A, b = system
    x = solve_numpy(A, b, method="inv")
    assert residual_norm(A, x, b) < 1e-10


def test_classical_metrics(system):
    A, b = system
    m = classical_metrics(A, b)
    assert m["relative_error_vs_ref"] < 1e-12
    assert m["relative_residual"] < 1e-12
    assert m["condition_number"] > 1.0
    assert m["timing"] is not None
    assert m["timing"]["mean_s"] > 0


def test_time_solver(system):
    A, b = system
    t = time_solver(solve_numpy, A, b, n_repeat=3)
    assert t["n_repeat"] == 3
    assert t["mean_s"] >= t["min_s"]


def test_compare_qsvt_vs_classical(system):
    A, b = system
    x_qsvt, info = solve_qsvt(A, b, degree=7, return_info=True)
    report = compare_qsvt_vs_classical(A, b, x_qsvt, qsvt_info=info, n_repeat_classical=3)
    assert report["matrix_size"] == 2
    assert report["relative_error_qsvt_vs_numpy"] < 1.0
    assert report["residual_numpy"] < 1e-12
    assert report["qsvt_degree"] == 7
    assert report["classical_timing"]["mean_s"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
