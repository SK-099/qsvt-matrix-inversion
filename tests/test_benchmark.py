"""Smoke tests for the benchmark module (Stage 6)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from qsvt_inversion.benchmark import (
    make_spd_matrix,
    benchmark_error_vs_degree,
    benchmark_classical_timing,
)


def test_make_spd_matrix():
    A = make_spd_matrix(3, kappa=4.0, seed=1)
    assert A.shape == (3, 3)
    assert np.allclose(A, A.T)
    eigs = np.linalg.eigvalsh(A)
    assert np.all(eigs > 0)
    # condition number roughly near target
    assert np.linalg.cond(A) < 20


def test_benchmark_error_vs_degree_runs():
    A = np.array([[0.8, 0.2], [0.2, 0.6]])
    b = np.array([1.0, 0.5])
    res = benchmark_error_vs_degree(A, b, degrees=(5, 7))
    assert len(res["degrees"]) == 2
    assert all(np.isfinite(res["relative_error"]))


def test_benchmark_classical_timing_runs():
    res = benchmark_classical_timing(sizes=(2, 4), n_repeat=3)
    assert len(res["sizes"]) == 2
    assert all(t > 0 for t in res["mean_s"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
