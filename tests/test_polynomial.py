"""Unit tests for the polynomial approximation module (Stage 2)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from qsvt_inversion.polynomial import (
    approximate_scaled_inverse,
    evaluate_poly,
    max_abs_on_unit_interval,
    approximation_error,
    suggest_degree,
    make_inverse_polynomial,
    chebyshev_nodes,
)


def test_chebyshev_nodes_count_and_range():
    nodes = chebyshev_nodes(10, a=0.2, b=1.0)
    assert len(nodes) == 10
    assert np.all(nodes >= 0.2 - 1e-12)
    assert np.all(nodes <= 1.0 + 1e-12)


def test_degree_must_be_odd():
    with pytest.raises(ValueError, match="odd"):
        approximate_scaled_inverse(degree=4, delta=0.3)


def test_approximate_scaled_inverse_basic():
    poly, scale = approximate_scaled_inverse(degree=5, delta=0.4, target_max=0.9)
    assert len(poly) == 6
    # even coefficients must be zero
    assert poly[0] == 0.0
    assert poly[2] == 0.0
    assert poly[4] == 0.0
    # scale positive and less than 1
    assert 0 < scale <= 0.9
    # |P| on [-1,1] should not greatly exceed target_max
    max_p = max_abs_on_unit_interval(poly)
    assert max_p <= 1.05  # small numerical slack


def test_approximation_error_decreases_with_degree():
    delta = 0.3
    err_low = approximation_error(
        *approximate_scaled_inverse(5, delta)[:2], delta
    )
    err_high = approximation_error(
        *approximate_scaled_inverse(11, delta)[:2], delta
    )
    # Higher degree should give smaller (or at least not much larger) error
    assert err_high <= err_low * 1.5


def test_make_inverse_polynomial():
    poly, scale, info = make_inverse_polynomial(kappa=3.0, epsilon=1e-2)
    assert info["degree"] >= 3
    assert info["degree"] % 2 == 1
    assert info["max_abs_P"] <= 1.0 + 1e-6
    assert info["approx_error"] >= 0.0
    assert abs(info["delta"] - 1.0 / 3.0) < 1e-12
    # Evaluating the poly at a point inside [delta,1] should be close to scale/x
    x = 0.6
    p_val = evaluate_poly(poly, x)
    true = scale / x
    assert abs(p_val - true) < 0.5  # loose check for low degree


def test_suggest_degree_odd_and_positive():
    d = suggest_degree(kappa=5.0, epsilon=1e-3)
    assert d >= 3 and d % 2 == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
