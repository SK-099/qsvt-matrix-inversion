"""
Utility functions for the QSVT matrix inversion project.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Union
from numpy.typing import NDArray


ArrayLike = Union[np.ndarray, list, tuple]


def is_hermitian(A: NDArray, atol: float = 1e-10) -> bool:
    """Return True if A is Hermitian within absolute tolerance atol."""
    A = np.asarray(A, dtype=complex)
    return A.shape[0] == A.shape[1] and np.allclose(A, A.conj().T, atol=atol)


def is_positive_definite(A: NDArray, atol: float = 1e-10) -> bool:
    """Return True if A is Hermitian positive definite."""
    if not is_hermitian(A, atol=atol):
        return False
    eigvals = np.linalg.eigvalsh(A)
    return np.all(eigvals > atol)


def spectral_norm(A: NDArray) -> float:
    """Return the 2-norm (largest singular value) of A."""
    return float(np.linalg.norm(A, ord=2))


def condition_number(A: NDArray) -> float:
    """Return the 2-norm condition number of A."""
    return float(np.linalg.cond(A, p=2))


def normalize_matrix(
    A: NDArray,
    target_norm: float = 1.0,
) -> Tuple[NDArray, float]:
    """
    Scale A so that its spectral norm equals target_norm (default 1.0).

    Returns
    -------
    A_scaled : ndarray
        A / ||A||_2 * target_norm
    scale : float
        The factor that was divided out (||A||_2 / target_norm).
        To recover the original inverse:  A^{-1} = (1/scale) * A_scaled^{-1}
    """
    A = np.asarray(A, dtype=float)
    norm = spectral_norm(A)
    if norm < 1e-14:
        raise ValueError("Matrix has (near) zero spectral norm.")
    scale = norm / target_norm
    return A / scale, scale


def prepare_linear_system(
    A: ArrayLike,
    b: ArrayLike,
    normalize: bool = True,
) -> dict:
    """
    Validate and prepare a linear system Ax = b for QSVT.

    Parameters
    ----------
    A : array-like
        Coefficient matrix (preferably Hermitian positive definite).
    b : array-like
        Right-hand side vector.
    normalize : bool
        If True, scale A so that ||A||_2 = 1.

    Returns
    -------
    dict with keys
        A_orig, b_orig, A_scaled, scale, b_normalized, kappa, delta, n_qubits
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")
    if b.shape[0] != A.shape[0]:
        raise ValueError("b must have length equal to the dimension of A.")

    n = A.shape[0]
    if n & (n - 1) != 0:
        # not a power of two – still OK for BlockEncode, but warn
        import warnings
        warnings.warn(
            f"Matrix dimension {n} is not a power of two. "
            "BlockEncode will still work; some encodings are more efficient "
            "when the dimension is padded to the next power of two.",
            UserWarning,
        )

    b_norm = np.linalg.norm(b)
    if b_norm < 1e-14:
        raise ValueError("Right-hand side b is (near) zero.")
    b_normalized = b / b_norm

    if normalize:
        A_scaled, scale = normalize_matrix(A, target_norm=1.0)
    else:
        A_scaled, scale = A.copy(), 1.0

    kappa = condition_number(A_scaled)
    delta = 1.0 / kappa
    n_qubits = int(np.ceil(np.log2(max(n, 2))))

    return {
        "A_orig": A,
        "b_orig": b,
        "A_scaled": A_scaled,
        "scale": scale,               # ||A||_2
        "b_normalized": b_normalized,
        "b_norm": b_norm,
        "kappa": kappa,
        "delta": delta,
        "n": n,
        "n_qubits": n_qubits,
        "is_hermitian": is_hermitian(A),
        "is_pos_def": is_positive_definite(A),
    }


def relative_error(x_approx: NDArray, x_true: NDArray) -> float:
    """Return ||x_approx - x_true||_2 / ||x_true||_2."""
    x_approx = np.asarray(x_approx).ravel()
    x_true = np.asarray(x_true).ravel()
    denom = np.linalg.norm(x_true)
    if denom < 1e-14:
        return float(np.linalg.norm(x_approx - x_true))
    return float(np.linalg.norm(x_approx - x_true) / denom)


def success_probability(state: NDArray, dim: int) -> float:
    """
    Compute the probability of measuring the block-encoding ancilla in |0>.

    Assumes the state vector is ordered with the ancilla as the most
    significant qubit (PennyLane default for wires=[ancilla, *system]).
    """
    state = np.asarray(state)
    return float(np.real(np.sum(np.abs(state[:dim]) ** 2)))
