"""Unit tests for the QSVT inversion solver (Stage 3)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from qsvt_inversion.qsvt_inverse import solve_qsvt, compare_high_low_level


@pytest.fixture
def simple_system():
    A = np.array([[0.8, 0.2], [0.2, 0.6]], dtype=float)
    b = np.array([1.0, 0.5], dtype=float)
    return A, b


def test_solve_qsvt_returns_vector(simple_system):
    A, b = simple_system
    x = solve_qsvt(A, b, degree=7)
    assert x.shape == (2,)
    assert np.all(np.isfinite(x))


def test_solve_qsvt_with_info(simple_system):
    A, b = simple_system
    x, info = solve_qsvt(A, b, degree=7, return_info=True)
    assert "kappa" in info
    assert "success_probability" in info
    assert "relative_error" in info
    assert info["success_probability"] > 0.5
    # Relative error should be reasonable for a modest degree
    assert info["relative_error"] is not None
    assert info["relative_error"] < 0.5


def test_high_level_matches_low_level(simple_system):
    A, b = simple_system
    result = compare_high_low_level(A, b, degree=7)
    assert result["agree"], f"High/low differ by {result['rel_diff']}"


def test_solution_close_to_numpy(simple_system):
    A, b = simple_system
    x_qsvt, info = solve_qsvt(A, b, degree=9, return_info=True)
    x_np = np.linalg.solve(A, b)
    # With degree 9 on a well-conditioned 2x2 the error should be modest
    assert info["relative_error"] < 0.8
    assert np.allclose(x_qsvt, x_np, rtol=0.8)


def test_positive_definite_system():
    # Slightly larger well-conditioned system
    np.random.seed(0)
    M = np.random.randn(2, 2)
    A = M @ M.T + 0.5 * np.eye(2)   # SPD
    b = np.array([1.0, -0.5])
    x, info = solve_qsvt(A, b, degree=7, return_info=True)
    assert info["success_probability"] > 0.1
    assert info["relative_error"] < 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
