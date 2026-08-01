"""
QSVT-based matrix inversion solver.

High-level and low-level interfaces that combine:
  - block encoding of A  (block_encoding.py)
  - polynomial approximation of c/x  (polynomial.py)
  - PennyLane QSVT primitives (qml.qsvt / qml.QSVT + PCPhase)

Public entry points
-------------------
solve_qsvt(A, b, ...)          – end-to-end solver, returns classical vector
qsvt_circuit(...)              – builds the PennyLane QNode
build_qsvt_ops(...)            – low-level operators for inspection / custom circuits
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union, Dict, Any
import numpy as np
from numpy.typing import NDArray
import pennylane as qml

from .utils import (
    prepare_linear_system,
    relative_error,
    success_probability,
    ArrayLike,
)
from .block_encoding import make_block_encode, required_wires
from .polynomial import make_inverse_polynomial, approximate_scaled_inverse


# ---------------------------------------------------------------------------
# Low-level operator construction
# ---------------------------------------------------------------------------

def build_qsvt_ops(
    A_scaled: NDArray,
    poly: NDArray,
    wires: Sequence[int],
    method: str = "embedding",
    angle_solver: str = "iterative",
) -> Tuple[qml.operation.Operator, list]:
    """
    Construct the block-encoding operator and the list of PCPhase projectors
    needed by the low-level qml.QSVT template.

    Parameters
    ----------
    A_scaled : ndarray
        Matrix with spectral norm <= 1.
    poly : ndarray
        Polynomial coefficients (lowest degree first), |P| <= 1 on [-1,1].
    wires : sequence of int
        Full wire set (ancilla + system).
    method : {"embedding", "fable"}
        Block-encoding method.
    angle_solver : str
        Passed to qml.poly_to_angles.

    Returns
    -------
    block_encode : Operator
    projectors : list of PCPhase
    """
    angles = qml.poly_to_angles(poly, "QSVT", angle_solver=angle_solver)
    dim = A_scaled.shape[0]
    block_encode = make_block_encode(A_scaled, wires=wires, method=method)
    projectors = [
        qml.PCPhase(ang, dim=dim, wires=wires) for ang in angles
    ]
    return block_encode, projectors


# ---------------------------------------------------------------------------
# Circuit builders
# ---------------------------------------------------------------------------

def qsvt_circuit(
    A_scaled: NDArray,
    poly: NDArray,
    b_normalized: NDArray,
    wires: Optional[Sequence[int]] = None,
    method: str = "embedding",
    angle_solver: str = "iterative",
    use_low_level: bool = False,
):
    """
    Build and return a PennyLane QNode that prepares |b>, applies QSVT
    realising P(A), and returns the full state vector.

    Parameters
    ----------
    A_scaled : ndarray
        Normalised matrix (||A||_2 <= 1).
    poly : ndarray
        Polynomial coefficients (lowest degree first).
    b_normalized : ndarray
        Unit-norm right-hand side.
    wires : sequence of int, optional
        If None, wires = range(required_wires(n)).
    method : {"embedding", "fable"}
    angle_solver : str
    use_low_level : bool
        If True, use qml.QSVT + PCPhase; otherwise use the high-level qml.qsvt.

    Returns
    -------
    qnode : qml.QNode
        Calling the QNode returns the state vector.
    """
    n = A_scaled.shape[0]
    if wires is None:
        n_wires = required_wires(n, method)
        wires = list(range(n_wires))
    else:
        wires = list(wires)

    dev = qml.device("default.qubit", wires=wires)

    if use_low_level:
        block_encode, projectors = build_qsvt_ops(
            A_scaled, poly, wires, method=method, angle_solver=angle_solver
        )

        @qml.qnode(dev)
        def circuit():
            qml.StatePrep(b_normalized, wires=wires[1:])
            qml.QSVT(block_encode, projectors)
            return qml.state()
    else:
        @qml.qnode(dev)
        def circuit():
            qml.StatePrep(b_normalized, wires=wires[1:])
            qml.qsvt(
                A_scaled,
                poly,
                encoding_wires=wires,
                block_encoding=method if method != "embedding" else "embedding",
                angle_solver=angle_solver,
            )
            return qml.state()

    return circuit


# ---------------------------------------------------------------------------
# High-level solver
# ---------------------------------------------------------------------------

def solve_qsvt(
    A: ArrayLike,
    b: ArrayLike,
    *,
    degree: Optional[int] = None,
    epsilon: float = 1e-2,
    target_max: float = 0.95,
    method: str = "embedding",
    angle_solver: str = "iterative",
    use_low_level: bool = False,
    return_info: bool = False,
) -> Union[NDArray, Tuple[NDArray, Dict[str, Any]]]:
    """
    Solve Ax = b with QSVT and return a classical approximation of x.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix (preferably Hermitian positive-definite).
    b : array-like
        Right-hand side vector.
    degree : int, optional
        Polynomial degree (odd). If None, chosen from kappa and epsilon.
    epsilon : float
        Target approximation accuracy used by the degree heuristic.
    target_max : float
        Maximum allowed |P| on [-1,1].
    method : {"embedding", "fable"}
        Block-encoding backend.
    angle_solver : str
        Angle computation method for poly_to_angles.
    use_low_level : bool
        Use explicit qml.QSVT + PCPhase instead of qml.qsvt.
    return_info : bool
        If True, also return a dictionary of diagnostics.

    Returns
    -------
    x : ndarray
        Approximate solution of the original (unscaled) system.
    info : dict (only when return_info=True)
        kappa, degree, success_probability, relative_error vs NumPy, etc.
    """
    # 1. Prepare and normalise the system
    sys = prepare_linear_system(A, b, normalize=True)
    A_scaled = sys["A_scaled"]
    b_normalized = sys["b_normalized"]
    scale_A = sys["scale"]          # ||A||_2
    b_norm = sys["b_norm"]
    kappa = sys["kappa"]
    n = sys["n"]

    # 2. Build the polynomial approximation of c/x
    if degree is None:
        poly, c, poly_info = make_inverse_polynomial(
            kappa=kappa, epsilon=epsilon, target_max=target_max
        )
    else:
        poly, c = approximate_scaled_inverse(
            degree=degree, delta=sys["delta"], target_max=target_max
        )
        poly_info = {
            "degree": degree,
            "delta": sys["delta"],
            "scale": c,
            "kappa": kappa,
        }

    # 3. Run the QSVT circuit
    circuit = qsvt_circuit(
        A_scaled,
        poly,
        b_normalized,
        method=method,
        angle_solver=angle_solver,
        use_low_level=use_low_level,
    )
    state = circuit()

    # 4. Post-select on ancilla = |0> and renormalise
    dim = n
    post = np.asarray(state[:dim])
    succ = float(np.real(np.sum(np.abs(post) ** 2)))
    if succ < 1e-12:
        raise RuntimeError(
            "QSVT success probability is essentially zero. "
            "The polynomial or the matrix may be ill-conditioned."
        )
    x_scaled = np.real(post / np.sqrt(succ))

    # 5. Undo the polynomial scaling (we applied c * A^{-1})
    x_scaled = x_scaled / c

    # 6. Undo the matrix normalisation and the b-normalisation
    #    Original system: A x = b
    #    Scaled system:   (A/||A||) y = b/||b||   =>  y = ||A||/||b|| * x
    #    Therefore x = (||b|| / ||A||) * y
    x = x_scaled * (b_norm / scale_A)

    if not return_info:
        return x

    # Classical reference for the relative-error diagnostic
    try:
        x_np = np.linalg.solve(np.asarray(A, dtype=float), np.asarray(b, dtype=float).ravel())
        rel_err = relative_error(x, x_np)
    except np.linalg.LinAlgError:
        x_np = None
        rel_err = None

    info = {
        "kappa": kappa,
        "degree": poly_info.get("degree", degree),
        "poly_scale": c,
        "success_probability": succ,
        "relative_error": rel_err,
        "x_numpy": x_np,
        "A_scaled_norm": float(np.linalg.norm(A_scaled, 2)),
        "method": method,
        "angle_solver": angle_solver,
        "use_low_level": use_low_level,
        "poly_info": poly_info,
    }
    return x, info


# ---------------------------------------------------------------------------
# Convenience: compare high-level vs low-level
# ---------------------------------------------------------------------------

def compare_high_low_level(
    A: ArrayLike,
    b: ArrayLike,
    degree: int = 7,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run both the high-level qml.qsvt path and the low-level qml.QSVT path
    and report whether they agree.
    """
    x_high, info_high = solve_qsvt(
        A, b, degree=degree, use_low_level=False, return_info=True, **kwargs
    )
    x_low, info_low = solve_qsvt(
        A, b, degree=degree, use_low_level=True, return_info=True, **kwargs
    )
    return {
        "x_high": x_high,
        "x_low": x_low,
        "agree": np.allclose(x_high, x_low, atol=1e-5),
        "rel_diff": relative_error(x_high, x_low),
        "success_high": info_high["success_probability"],
        "success_low": info_low["success_probability"],
        "rel_error_vs_numpy_high": info_high["relative_error"],
        "rel_error_vs_numpy_low": info_low["relative_error"],
    }
