"""Smoke tests for Stage 1 (utils + block_encoding)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from qsvt_inversion.utils import (
    prepare_linear_system,
    is_hermitian,
    is_positive_definite,
    relative_error,
)
from qsvt_inversion.block_encoding import (
    make_block_encode,
    verify_block_encoding,
    required_wires,
)


def test_prepare_linear_system():
    A = np.array([[0.8, 0.2], [0.2, 0.6]])
    b = np.array([1.0, 0.5])
    sys = prepare_linear_system(A, b)
    assert sys["n"] == 2
    assert sys["is_hermitian"]
    assert sys["is_pos_def"]
    assert abs(sys["kappa"] - np.linalg.cond(sys["A_scaled"])) < 1e-10
    assert sys["A_scaled"].shape == (2, 2)
    assert abs(np.linalg.norm(sys["A_scaled"], 2) - 1.0) < 1e-10


def test_block_encoding_verification():
    A = np.array([[0.5, 0.1], [0.1, 0.4]])
    # already has norm < 1
    assert verify_block_encoding(A, method="embedding")


def test_required_wires():
    assert required_wires(2) == 2   # 1 system + 1 ancilla
    assert required_wires(3) == 3   # 2 system + 1 ancilla
    assert required_wires(4) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
