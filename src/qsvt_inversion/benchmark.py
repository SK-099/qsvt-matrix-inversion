"""
Benchmark suite for QSVT matrix inversion.

Produces:
  - error vs polynomial degree
  - residual vs condition number
  - success probability vs degree
  - classical vs QSVT accuracy tables
  - publication-ready figures saved to figures/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray
import time

from .utils import relative_error, prepare_linear_system
from .qsvt_inverse import solve_qsvt
from .classical_baseline import solve_numpy, residual_norm, relative_residual
from .polynomial import make_inverse_polynomial, approximation_error


# Default output directory (relative to package root / project root)
FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"


def _ensure_figures_dir(path: Optional[Path] = None) -> Path:
    d = path or FIGURES_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Synthetic test matrices
# ---------------------------------------------------------------------------

def make_spd_matrix(n: int, kappa: float, seed: int = 0) -> NDArray:
    """
    Construct an n x n symmetric positive-definite matrix with
    approximate 2-norm condition number kappa.
    """
    rng = np.random.default_rng(seed)
    # Random orthogonal-ish matrix via QR
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    # Eigenvalues linearly spaced in log scale from 1/kappa to 1
    eigs = np.logspace(np.log10(1.0 / kappa), 0.0, n)
    A = Q @ np.diag(eigs) @ Q.T
    # Force exact symmetry
    return 0.5 * (A + A.T)


def default_rhs(n: int) -> NDArray:
    """Simple deterministic right-hand side."""
    return np.linspace(1.0, 0.5, n)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def benchmark_error_vs_degree(
    A: NDArray,
    b: NDArray,
    degrees: Sequence[int] = (3, 5, 7, 9, 11, 13),
    angle_solver: str = "iterative",
) -> Dict[str, Any]:
    """
    Measure relative error and residual of QSVT as a function of
    polynomial degree.
    """
    x_np = solve_numpy(A, b)
    results = {
        "degrees": [],
        "relative_error": [],
        "residual": [],
        "success_probability": [],
        "approx_error_poly": [],
    }

    sys = prepare_linear_system(A, b)
    kappa = sys["kappa"]

    for d in degrees:
        if d % 2 == 0:
            continue
        try:
            x_q, info = solve_qsvt(
                A, b, degree=d, angle_solver=angle_solver, return_info=True
            )
            results["degrees"].append(d)
            results["relative_error"].append(relative_error(x_q, x_np))
            results["residual"].append(residual_norm(A, x_q, b))
            results["success_probability"].append(info["success_probability"])
            # polynomial approximation error
            poly_info = info.get("poly_info", {})
            results["approx_error_poly"].append(
                poly_info.get("approx_error", float("nan"))
            )
        except Exception as exc:
            results["degrees"].append(d)
            results["relative_error"].append(float("nan"))
            results["residual"].append(float("nan"))
            results["success_probability"].append(float("nan"))
            results["approx_error_poly"].append(float("nan"))

    results["kappa"] = kappa
    results["x_numpy"] = x_np
    return results


def benchmark_error_vs_kappa(
    n: int = 2,
    kappas: Sequence[float] = (1.5, 2.0, 3.0, 5.0, 8.0),
    degree: int = 9,
    seed: int = 0,
    angle_solver: str = "iterative",
) -> Dict[str, Any]:
    """
    Measure QSVT relative error for matrices of increasing condition number.
    """
    results = {
        "kappas": [],
        "relative_error": [],
        "residual": [],
        "success_probability": [],
        "realized_kappa": [],
    }
    b = default_rhs(n)

    for kappa_target in kappas:
        A = make_spd_matrix(n, kappa_target, seed=seed)
        x_np = solve_numpy(A, b)
        try:
            x_q, info = solve_qsvt(
                A, b, degree=degree, angle_solver=angle_solver, return_info=True
            )
            results["kappas"].append(kappa_target)
            results["realized_kappa"].append(info["kappa"])
            results["relative_error"].append(relative_error(x_q, x_np))
            results["residual"].append(residual_norm(A, x_q, b))
            results["success_probability"].append(info["success_probability"])
        except Exception:
            results["kappas"].append(kappa_target)
            results["realized_kappa"].append(float("nan"))
            results["relative_error"].append(float("nan"))
            results["residual"].append(float("nan"))
            results["success_probability"].append(float("nan"))

    results["degree"] = degree
    results["n"] = n
    return results


def benchmark_classical_timing(
    sizes: Sequence[int] = (2, 4, 8, 16, 32, 64),
    n_repeat: int = 20,
) -> Dict[str, Any]:
    """Time NumPy solve for increasing matrix size (classical baseline only)."""
    from .classical_baseline import time_solver

    results = {"sizes": [], "mean_s": [], "std_s": []}
    for n in sizes:
        A = make_spd_matrix(n, kappa=5.0, seed=n)
        b = default_rhs(n)
        t = time_solver(solve_numpy, A, b, n_repeat=n_repeat)
        results["sizes"].append(n)
        results["mean_s"].append(t["mean_s"])
        results["std_s"].append(t["std_s"])
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_error_vs_degree(
    results: Dict[str, Any],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> Path:
    """Plot relative error and success probability vs polynomial degree."""
    import matplotlib.pyplot as plt

    degrees = results["degrees"]
    rel_err = results["relative_error"]
    succ = results["success_probability"]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    color = "tab:blue"
    ax1.set_xlabel("Polynomial degree")
    ax1.set_ylabel("Relative error vs NumPy", color=color)
    ax1.semilogy(degrees, rel_err, "o-", color=color, label="Rel. error")
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, which="both", alpha=0.3)

    ax2 = ax1.twinx()
    color = "tab:orange"
    ax2.set_ylabel("Success probability", color=color)
    ax2.plot(degrees, succ, "s--", color=color, label="Success prob.")
    ax2.tick_params(axis="y", labelcolor=color)
    ax2.set_ylim(0, 1.05)

    fig.suptitle(
        f"QSVT accuracy vs degree  (κ ≈ {results.get('kappa', '?'):.2f})"
        if isinstance(results.get("kappa"), float)
        else "QSVT accuracy vs degree"
    )
    fig.tight_layout()

    out = save_path or (_ensure_figures_dir() / "error_vs_degree.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return Path(out)


def plot_error_vs_kappa(
    results: Dict[str, Any],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> Path:
    """Plot relative error vs condition number."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(
        results["kappas"],
        results["relative_error"],
        "o-",
        label=f"degree = {results.get('degree', '?')}",
    )
    ax.set_xlabel(r"Target condition number $\kappa$")
    ax.set_ylabel("Relative error vs NumPy")
    ax.set_title("QSVT error vs condition number")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = save_path or (_ensure_figures_dir() / "error_vs_kappa.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return Path(out)


def plot_classical_timing(
    results: Dict[str, Any],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> Path:
    """Plot classical NumPy solve time vs matrix size."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        results["sizes"],
        np.array(results["mean_s"]) * 1e6,
        yerr=np.array(results["std_s"]) * 1e6,
        fmt="o-",
        capsize=3,
    )
    ax.set_xlabel("Matrix size n")
    ax.set_ylabel("Wall time (µs)")
    ax.set_title("Classical NumPy solve runtime")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out = save_path or (_ensure_figures_dir() / "classical_timing.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return Path(out)


# ---------------------------------------------------------------------------
# One-shot runner
# ---------------------------------------------------------------------------

def run_all_benchmarks(
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute the standard benchmark suite and save figures.

    Returns a dictionary containing all raw results and figure paths.
    """
    out_dir = _ensure_figures_dir(output_dir)
    summary: Dict[str, Any] = {"figures": {}}

    # 1. Error vs degree on the canonical 2x2 system
    A = np.array([[0.8, 0.2], [0.2, 0.6]])
    b = np.array([1.0, 0.5])
    if verbose:
        print("Benchmark: error vs degree ...")
    res_deg = benchmark_error_vs_degree(A, b, degrees=(3, 5, 7, 9, 11))
    fig1 = plot_error_vs_degree(res_deg, save_path=out_dir / "error_vs_degree.png")
    summary["error_vs_degree"] = res_deg
    summary["figures"]["error_vs_degree"] = str(fig1)

    # 2. Error vs kappa
    if verbose:
        print("Benchmark: error vs kappa ...")
    res_kappa = benchmark_error_vs_kappa(
        n=2, kappas=(1.5, 2.0, 3.0, 4.0, 6.0), degree=9
    )
    fig2 = plot_error_vs_kappa(res_kappa, save_path=out_dir / "error_vs_kappa.png")
    summary["error_vs_kappa"] = res_kappa
    summary["figures"]["error_vs_kappa"] = str(fig2)

    # 3. Classical timing
    if verbose:
        print("Benchmark: classical timing ...")
    res_time = benchmark_classical_timing(sizes=(2, 4, 8, 16, 32), n_repeat=15)
    fig3 = plot_classical_timing(res_time, save_path=out_dir / "classical_timing.png")
    summary["classical_timing"] = res_time
    summary["figures"]["classical_timing"] = str(fig3)

    if verbose:
        print("Benchmarks complete. Figures saved to:", out_dir)
        print("  Relative errors vs degree:", 
              list(zip(res_deg["degrees"], 
                       [f"{e:.3f}" for e in res_deg["relative_error"]])))

    return summary
