"""
Block encoding of matrices for QSVT.

This module provides thin, well-documented wrappers around the official
PennyLane primitives:

- qml.BlockEncode  (block_encoding="embedding") – efficient on simulators
- qml.FABLE        (block_encoding="fable")     – hardware-compatible

References
----------
- PennyLane docs: qml.BlockEncode, qml.FABLE
- Official demos: "Intro to QSVT", "QSVT in Practice",
  "Block encoding with matrix access oracles"
"""

from __future__ import annotations

from typing import Sequence, Union, Optional
import numpy as np
import pennylane as qml
from numpy.typing import NDArray

from .utils import spectral_norm, is_hermitian


def make_block_encode(
    A: NDArray,
    wires: Sequence[int],
    method: str = "embedding",
) -> qml.operation.Operator:
    """
    Construct a block-encoding unitary for the matrix A.

    Parameters
    ----------
    A : ndarray
        Square matrix with spectral norm <= 1 (caller is responsible
        for normalisation – see utils.normalize_matrix).
    wires : sequence of int
        Wires that will hold the block encoding.
        For an n x n matrix one typically needs n_qubits + 1 wires
        (one ancilla + system register), where n_qubits = ceil(log2(n)).
    method : {"embedding", "fable"}
        - "embedding"  → qml.BlockEncode  (fast on simulators, no decomposition)
        - "fable"      → qml.FABLE        (hardware-compatible)

    Returns
    -------
    Operator
        A PennyLane operator that block-encodes A in its top-left block.

    Notes
    -----
    A block encoding of A is a unitary U such that

        U = |0><0| ⊗ A  +  ...   (on the subspace where the ancilla is |0>)

    or, more precisely, the top-left block of U (in the computational basis
    ordered by the ancilla) equals A / alpha for some sub-normalisation
    factor alpha >= ||A||.  PennyLane's BlockEncode / FABLE implement the
    standard construction with alpha = 1 when ||A||_2 <= 1.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")

    norm = spectral_norm(A)
    if norm > 1.0 + 1e-8:
        raise ValueError(
            f"Spectral norm of A is {norm:.4f} > 1. "
            "Normalise the matrix first with utils.normalize_matrix."
        )

    method = method.lower()
    if method == "embedding":
        return qml.BlockEncode(A, wires=wires)
    elif method == "fable":
        # FABLE expects the matrix to be given and handles its own ancillae
        return qml.FABLE(A, wires=wires)
    else:
        raise ValueError(
            f"Unknown block-encoding method '{method}'. "
            "Choose 'embedding' or 'fable'."
        )


def required_wires(n: int, method: str = "embedding") -> int:
    """
    Return the number of qubits needed to block-encode an n x n matrix.

    For both BlockEncode and FABLE the standard construction uses
    ceil(log2(n)) system qubits plus one ancilla, i.e. ceil(log2(n)) + 1.
    """
    n_sys = int(np.ceil(np.log2(max(n, 2))))
    return n_sys + 1


def block_encoding_matrix(
    A: NDArray,
    method: str = "embedding",
) -> NDArray:
    """
    Return the full unitary matrix realised by the block encoding
    (useful for unit tests and debugging).

    The top-left n x n block should equal A (when ||A||_2 <= 1).
    """
    n = A.shape[0]
    n_wires = required_wires(n, method)
    wires = list(range(n_wires))

    U = make_block_encode(A, wires=wires, method=method)

    # Extract the matrix of the operator
    mat = qml.matrix(U, wire_order=wires)
    return np.asarray(mat)


def verify_block_encoding(
    A: NDArray,
    method: str = "embedding",
    atol: float = 1e-5,
) -> bool:
    """
    Numerically verify the block encoding of A.

    PennyLane's BlockEncode may embed A/alpha (sub-normalisation) so that
    the full operator is unitary.  We therefore accept either:
      - top-left block == A, or
      - top-left block proportional to A (same direction, positive scale).

    Returns True if the check passes.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    U = block_encoding_matrix(A, method=method)
    top_left = np.real(U[:n, :n])

    # Exact match
    if np.allclose(top_left, A, atol=atol):
        return True

    # Proportional match (BlockEncode sub-normalisation)
    # Find scale s such that top_left ≈ A / s
    flat_A = A.ravel()
    flat_T = top_left.ravel()
    denom = np.dot(flat_T, flat_T)
    if denom < 1e-16:
        return False
    s = np.dot(flat_A, flat_T) / denom  # least-squares scale: A ≈ s * top_left
    if s <= 0:
        return False
    return np.allclose(top_left * s, A, atol=atol, rtol=1e-4)