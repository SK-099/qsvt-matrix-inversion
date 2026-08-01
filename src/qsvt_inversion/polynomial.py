"""
Polynomial approximation of 1/x for QSVT matrix inversion.

QSVT requires a polynomial P such that:
  - P is odd (or even) according to the parity needed,
  - |P(x)| <= 1 for all x in [-1, 1],
  - P(x) ~ c / x  on the interval [delta, 1], where delta = 1/kappa
    and c is a scaling constant chosen so the bound |P| <= 1 holds.

This module provides:
  - Chebyshev-node least-squares approximation of a scaled 1/x,
  - helpers to evaluate and plot the approximation,
  - conversion of the coefficient vector into the form expected
    by qml.poly_to_angles / qml.qsvt (lowest degree first).

References
----------
- Approximation theory: best uniform approximation of 1/x on [delta,1]
  requires degree Theta(kappa log(kappa/eps)).
- PennyLane: qml.poly_to_angles, qml.qsvt
- Official demos: "QSVT in Practice", "Function Fitting using QSP"
"""

from __future__ import annotations

from typing import Tuple, Optional
import numpy as np
from numpy.typing import NDArray
import warnings


def chebyshev_nodes(n: int, a: float = -1.0, b: float = 1.0) -> NDArray:
    """Return n Chebyshev nodes of the first kind mapped to [a, b]."""
    if n < 1:
        raise ValueError("n must be positive")
    k = np.arange(n)
    nodes = np.cos((2 * k + 1) * np.pi / (2 * n))
    return 0.5 * (b - a) * nodes + 0.5 * (a + b)


def approximate_scaled_inverse(
    degree: int,
    delta: float,
    target_max: float = 0.95,
    n_sample: Optional[int] = None,
) -> Tuple[NDArray, float]:
    """
    Construct an odd polynomial P of the given degree that approximates
    c / x on [delta, 1], with |P(x)| <= target_max on [-1, 1].

    Parameters
    ----------
    degree : int
        Desired polynomial degree. Must be odd and >= 1.
    delta : float
        Lower end of the approximation interval (normally 1/kappa).
    target_max : float
        Desired upper bound on |P| on [-1, 1] (< 1 for safety margin).
    n_sample : int, optional
        Number of Chebyshev nodes for the least-squares fit.

    Returns
    -------
    poly : ndarray
        Coefficient vector of P, lowest degree first
        (compatible with qml.poly_to_angles / qml.qsvt).
    scale : float
        The constant c such that P(x) ~ c / x on [delta, 1].
        Divide the QSVT output by c to recover the true inverse.
    """
    if degree < 1 or degree % 2 == 0:
        raise ValueError("degree must be a positive odd integer")
    if not (0.0 < delta <= 1.0):
        raise ValueError("delta must lie in (0, 1]")
    if not (0.0 < target_max <= 1.0):
        raise ValueError("target_max must lie in (0, 1]")

    if n_sample is None:
        n_sample = degree + 8

    xs = chebyshev_nodes(n_sample, a=delta, b=1.0)
    ys_raw = 1.0 / xs

    # Choose c so max(c/x) on [delta,1] equals target_max
    c = target_max / np.max(ys_raw)
    ys = c * ys_raw

    # Fit only odd powers
    powers = np.arange(1, degree + 1, 2)
    V = np.vstack([xs ** p for p in powers]).T
    coeffs_odd, residuals, rank, _ = np.linalg.lstsq(V, ys, rcond=None)

    if rank < len(powers):
        warnings.warn(
            "Least-squares matrix was rank-deficient; "
            "consider a lower degree or a larger sample.",
            RuntimeWarning,
        )

    poly = np.zeros(degree + 1, dtype=float)
    poly[powers] = coeffs_odd

    # Rescale so that max |P| on [-1,1] does not exceed target_max.
    # High-degree least-squares fits can overshoot outside the sample interval.
    xs_check = np.linspace(-1.0, 1.0, 2000)
    max_abs = float(np.max(np.abs(np.polyval(poly[::-1], xs_check))))
    if max_abs > target_max and max_abs > 0:
        factor = target_max / max_abs
        poly *= factor
        c *= factor

    return poly, float(c)


def evaluate_poly(poly: NDArray, x: NDArray) -> NDArray:
    """Evaluate polynomial given by lowest-degree-first coefficients."""
    return np.polyval(poly[::-1], x)


def max_abs_on_unit_interval(poly: NDArray, n_grid: int = 2000) -> float:
    """Return max |P(x)| on a uniform grid over [-1, 1]."""
    xs = np.linspace(-1.0, 1.0, n_grid)
    return float(np.max(np.abs(evaluate_poly(poly, xs))))


def approximation_error(
    poly: NDArray,
    scale: float,
    delta: float,
    n_grid: int = 500,
) -> float:
    """Maximum absolute error of P(x) - scale/x on [delta, 1]."""
    xs = np.linspace(delta, 1.0, n_grid)
    true = scale / xs
    approx = evaluate_poly(poly, xs)
    return float(np.max(np.abs(true - approx)))


def suggest_degree(kappa: float, epsilon: float = 1e-2) -> int:
    """
    Heuristic degree for approximating 1/x to accuracy epsilon on [1/kappa, 1].
    Theory: Theta(kappa log(kappa/epsilon)). Returns next odd integer.
    """
    if kappa < 1.0:
        kappa = 1.0
    d = int(np.ceil(1.5 * kappa * np.log(kappa / epsilon)))
    if d % 2 == 0:
        d += 1
    return max(d, 3)


def make_inverse_polynomial(
    kappa: float,
    epsilon: float = 1e-2,
    target_max: float = 0.95,
    degree: Optional[int] = None,
) -> Tuple[NDArray, float, dict]:
    """
    High-level helper: given condition number, produce a ready-to-use
    polynomial for QSVT inversion.

    Returns
    -------
    poly, scale, info
        poly   – coefficient vector (lowest degree first)
        scale  – constant c (divide QSVT output by c)
        info   – diagnostics (degree, delta, max|P|, approx error, ...)
    """
    delta = 1.0 / kappa
    if degree is None:
        degree = suggest_degree(kappa, epsilon)

    poly, scale = approximate_scaled_inverse(
        degree=degree,
        delta=delta,
        target_max=target_max,
    )

    max_p = max_abs_on_unit_interval(poly)
    err = approximation_error(poly, scale, delta)

    info = {
        "degree": degree,
        "delta": delta,
        "kappa": kappa,
        "scale": scale,
        "target_max": target_max,
        "max_abs_P": max_p,
        "approx_error": err,
        "epsilon_requested": epsilon,
    }
    return poly, scale, info


def plot_approximation(
    poly: NDArray,
    scale: float,
    delta: float,
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """
    Plot 1/x vs the polynomial on [delta, 1] and |P| on [-1, 1].
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("matplotlib is required for plot_approximation") from e

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    xs = np.linspace(delta, 1.0, 400)
    axes[0].plot(xs, 1.0 / xs, label=r"$1/x$", lw=2)
    axes[0].plot(xs, evaluate_poly(poly, xs) / scale, "--",
                 label=f"degree-{len(poly)-1} poly (rescaled)")
    axes[0].axvline(delta, color="gray", ls=":", label=r"$\delta=1/\kappa$")
    axes[0].set_xlabel(r"singular value $\sigma$")
    axes[0].set_ylabel(r"$f(\sigma)$")
    axes[0].set_title(r"Approximation of $1/x$ on $[\delta,1]$")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    xs_full = np.linspace(-1.0, 1.0, 800)
    axes[1].plot(xs_full, evaluate_poly(poly, xs_full), label=r"$P(x)$")
    axes[1].axhline(1.0, color="red", ls="--", alpha=0.7, label="±1 bound")
    axes[1].axhline(-1.0, color="red", ls="--", alpha=0.7)
    axes[1].axvline(delta, color="gray", ls=":", alpha=0.7)
    axes[1].axvline(-delta, color="gray", ls=":", alpha=0.7)
    axes[1].set_xlabel(r"$x$")
    axes[1].set_ylabel(r"$P(x)$")
    axes[1].set_title(r"$|P(x)|$ must stay $\leq 1$ on $[-1,1]$")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
