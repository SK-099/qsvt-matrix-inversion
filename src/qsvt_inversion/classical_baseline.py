"""
Classical baseline for the linear systems problem Ax = b.

Provides:
  - NumPy direct solver (linalg.solve / inv)
  - Runtime measurement
  - Structured error and residual metrics
  - Side-by-side comparison with a QSVT solution
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union
import time
import numpy as np
from numpy.typing import NDArray

from .utils import relative_error, ArrayLike


def solve_numpy(
    A: ArrayLike,
    b: ArrayLike,
    method: str = "solve",
) -> NDArray:
    """
    Solve Ax = b with NumPy.

    Parameters
    ----------
    A, b : array-like
    method : {"solve", "inv"}
        "solve" uses np.linalg.solve (preferred, more stable).
        "inv"   uses np.linalg.inv(A) @ b (explicit inverse).

    Returns
    -------
    x : ndarray
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    if method == "solve":
        return np.linalg.solve(A, b)
    elif method == "inv":
        return np.linalg.inv(A) @ b
    else:
        raise ValueError("method must be 'solve' or 'inv'")


def residual_norm(A: ArrayLike, x: ArrayLike, b: ArrayLike) -> float:
    """Return ||Ax - b||_2."""
    A = np.asarray(A, dtype=float)
    x = np.asarray(x, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    return float(np.linalg.norm(A @ x - b))


def relative_residual(A: ArrayLike, x: ArrayLike, b: ArrayLike) -> float:
    """Return ||Ax - b||_2 / ||b||_2."""
    b = np.asarray(b, dtype=float).ravel()
    b_norm = np.linalg.norm(b)
    if b_norm < 1e-14:
        return residual_norm(A, x, b)
    return residual_norm(A, x, b) / b_norm


def time_solver(fn, *args, n_repeat: int = 5, **kwargs) -> Dict[str, float]:
    """
    Time a solver function.

    Returns dict with 'mean_s', 'std_s', 'min_s' (wall-clock seconds).
    """
    times = []
    # Warm-up
    fn(*args, **kwargs)
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    arr = np.asarray(times)
    return {
        "mean_s": float(arr.mean()),
        "std_s": float(arr.std()),
        "min_s": float(arr.min()),
        "n_repeat": n_repeat,
    }


def classical_metrics(
    A: ArrayLike,
    b: ArrayLike,
    x: Optional[NDArray] = None,
    method: str = "solve",
) -> Dict[str, Any]:
    """
    Compute a full set of classical baseline metrics.

    If x is None, the solution is computed with the chosen method.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()

    if x is None:
        timing = time_solver(solve_numpy, A, b, method=method)
        x = solve_numpy(A, b, method=method)
    else:
        x = np.asarray(x, dtype=float).ravel()
        timing = None

    # Reference solution (always use solve for the reference)
    x_ref = np.linalg.solve(A, b)

    return {
        "x": x,
        "x_ref": x_ref,
        "relative_error_vs_ref": relative_error(x, x_ref),
        "residual_norm": residual_norm(A, x, b),
        "relative_residual": relative_residual(A, x, b),
        "condition_number": float(np.linalg.cond(A)),
        "matrix_size": A.shape[0],
        "method": method,
        "timing": timing,
    }


def compare_qsvt_vs_classical(
    A: ArrayLike,
    b: ArrayLike,
    x_qsvt: NDArray,
    qsvt_info: Optional[Dict[str, Any]] = None,
    n_repeat_classical: int = 10,
) -> Dict[str, Any]:
    """
    Side-by-side comparison of a QSVT solution against the NumPy baseline.

    Parameters
    ----------
    A, b : array-like
        Original linear system.
    x_qsvt : ndarray
        Solution returned by solve_qsvt.
    qsvt_info : dict, optional
        Info dict returned by solve_qsvt(..., return_info=True).
    n_repeat_classical : int
        Number of timing repeats for the classical solver.

    Returns
    -------
    dict with classical metrics, QSVT metrics, and direct comparisons.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    x_qsvt = np.asarray(x_qsvt, dtype=float).ravel()

    # Classical solution + timing
    classical = classical_metrics(A, b, method="solve")
    timing_cl = time_solver(solve_numpy, A, b, method="solve", n_repeat=n_repeat_classical)

    x_np = classical["x_ref"]

    report = {
        # Solutions
        "x_qsvt": x_qsvt,
        "x_numpy": x_np,
        # Accuracy
        "relative_error_qsvt_vs_numpy": relative_error(x_qsvt, x_np),
        "residual_qsvt": residual_norm(A, x_qsvt, b),
        "residual_numpy": residual_norm(A, x_np, b),
        "relative_residual_qsvt": relative_residual(A, x_qsvt, b),
        "relative_residual_numpy": relative_residual(A, x_np, b),
        # System properties
        "condition_number": classical["condition_number"],
        "matrix_size": classical["matrix_size"],
        # Timing (classical only – QSVT timing is dominated by simulation overhead)
        "classical_timing": timing_cl,
        # Optional QSVT diagnostics
        "qsvt_success_probability": None if qsvt_info is None else qsvt_info.get("success_probability"),
        "qsvt_degree": None if qsvt_info is None else qsvt_info.get("degree"),
        "qsvt_kappa": None if qsvt_info is None else qsvt_info.get("kappa"),
    }
    return report


def print_comparison(report: Dict[str, Any]) -> None:
    """Pretty-print a comparison report to stdout."""
    print("=" * 60)
    print("QSVT vs Classical (NumPy) Comparison")
    print("=" * 60)
    print(f"Matrix size n          : {report['matrix_size']}")
    print(f"Condition number kappa : {report['condition_number']:.4f}")
    print()
    print("Solutions")
    print(f"  QSVT  x = {np.array2string(report['x_qsvt'], precision=6)}")
    print(f"  NumPy x = {np.array2string(report['x_numpy'], precision=6)}")
    print()
    print("Accuracy")
    print(f"  Relative error (QSVT vs NumPy) : {report['relative_error_qsvt_vs_numpy']:.4e}")
    print(f"  Residual ||Ax-b|| (QSVT)       : {report['residual_qsvt']:.4e}")
    print(f"  Residual ||Ax-b|| (NumPy)      : {report['residual_numpy']:.4e}")
    print(f"  Relative residual (QSVT)       : {report['relative_residual_qsvt']:.4e}")
    print()
    if report.get("qsvt_degree") is not None:
        print("QSVT diagnostics")
        print(f"  Polynomial degree              : {report['qsvt_degree']}")
        print(f"  Success probability            : {report['qsvt_success_probability']:.4f}")
        print(f"  kappa (scaled)                 : {report['qsvt_kappa']:.4f}")
        print()
    t = report["classical_timing"]
    print("Classical runtime (NumPy solve)")
    print(f"  mean = {t['mean_s']*1e6:.1f} us   "
          f"std = {t['std_s']*1e6:.1f} us   "
          f"min = {t['min_s']*1e6:.1f} us")
    print("=" * 60)
