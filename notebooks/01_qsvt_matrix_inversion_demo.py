"""
QSVT Matrix Inversion – Interactive Demo
========================================

This script is the companion notebook for the portfolio project.
Run it cell-by-cell in a Jupyter environment, or execute it as a
plain Python script.

    jupyter notebook notebooks/01_qsvt_matrix_inversion_demo.py
    # or
    python notebooks/01_qsvt_matrix_inversion_demo.py
"""

# %% [markdown]
# # QSVT for Matrix Inversion
#
# **Quantum Singular Value Transformation applied to \(Ax = b\).**
#
# This notebook walks through the complete pipeline:
# 1. Problem setup and classical baseline
# 2. Block encoding
# 3. Polynomial approximation of \(1/x\)
# 4. QSVT inversion (high-level and low-level)
# 5. Error analysis and benchmarks
# 6. Comparison with HHL

# %%
import sys
from pathlib import Path

# Make the package importable when running from the notebooks/ folder
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from qsvt_inversion import (
    solve_qsvt,
    compare_high_low_level,
    solve_numpy,
    compare_qsvt_vs_classical,
    print_comparison,
    run_all_benchmarks,
)
from qsvt_inversion.utils import prepare_linear_system
from qsvt_inversion.polynomial import make_inverse_polynomial, plot_approximation
from qsvt_inversion.block_encoding import verify_block_encoding

print("Package imported successfully.")

# %% [markdown]
# ## 1. Problem setup
#
# We solve a small, well-conditioned Hermitian positive-definite system
# so that a modest polynomial degree already gives a useful approximation.

# %%
A = np.array([
    [0.8, 0.2],
    [0.2, 0.6],
], dtype=float)
b = np.array([1.0, 0.5], dtype=float)

sys_info = prepare_linear_system(A, b)
print("Matrix A:\n", A)
print("Vector b:", b)
print(f"Condition number κ = {sys_info['kappa']:.4f}")
print(f"δ = 1/κ         = {sys_info['delta']:.4f}")
print(f"||A||_2         = {sys_info['scale']:.4f}")
print(f"Hermitian? {sys_info['is_hermitian']}   SPD? {sys_info['is_pos_def']}")

# %% [markdown]
# ## 2. Classical baseline (NumPy)

# %%
x_np = solve_numpy(A, b)
print("NumPy solution x =", x_np)
print("Residual ||Ax - b|| =", np.linalg.norm(A @ x_np - b))

# %% [markdown]
# ## 3. Block encoding check
#
# Verify that the top-left block of the PennyLane `BlockEncode` unitary
# recovers the normalised matrix.

# %%
ok = verify_block_encoding(sys_info["A_scaled"], method="embedding")
print("Block encoding verification passed:", ok)

# %% [markdown]
# ## 4. Polynomial approximation of \(1/x\)

# %%
poly, scale, poly_info = make_inverse_polynomial(
    kappa=sys_info["kappa"], degree=7, target_max=0.95
)
print("Polynomial degree :", poly_info["degree"])
print("Scale factor c    :", f"{scale:.6f}")
print("max |P| on [-1,1] :", f"{poly_info['max_abs_P']:.4f}")
print("Approx error      :", f"{poly_info['approx_error']:.4e}")

plot_approximation(
    poly, scale, poly_info["delta"],
    save_path=str(ROOT / "figures" / "notebook_poly_approx.png"),
)
print("Saved figures/notebook_poly_approx.png")

# %% [markdown]
# ## 5. QSVT inversion

# %%
x_qsvt, info = solve_qsvt(A, b, degree=7, return_info=True)
print("QSVT solution  x =", x_qsvt)
print("NumPy solution x =", info["x_numpy"])
print(f"Relative error  = {info['relative_error']:.4e}")
print(f"Success prob.   = {info['success_probability']:.4f}")
print(f"Degree used     = {info['degree']}")

# %% [markdown]
# ### High-level vs low-level API
#
# PennyLane offers both `qml.qsvt` (high-level) and `qml.QSVT` + `PCPhase`
# (low-level). They must agree.

# %%
cmp = compare_high_low_level(A, b, degree=7)
print("High-level and low-level agree:", cmp["agree"])
print(f"Relative difference: {cmp['rel_diff']:.2e}")

# %% [markdown]
# ## 6. Side-by-side comparison report

# %%
report = compare_qsvt_vs_classical(A, b, x_qsvt, qsvt_info=info, n_repeat_classical=10)
print_comparison(report)

# %% [markdown]
# ## 7. Benchmarks
#
# Error versus polynomial degree, error versus condition number, and
# classical runtime scaling.  Figures are written to `figures/`.

# %%
summary = run_all_benchmarks(output_dir=ROOT / "figures", verbose=True)
print("\nGenerated figures:")
for name, path in summary["figures"].items():
    print(f"  {name}: {path}")

# %% [markdown]
# ## 8. Take-aways for a CV / GitHub README
#
# - Implemented **block encoding**, **polynomial approximation of \(1/x\)**,
#   and **QSVT** end-to-end in PennyLane (v0.45 API).
# - Compared against a classical NumPy baseline with quantitative error
#   metrics and success probability.
# - Documented the relationship to the original **HHL** algorithm and the
#   complexity improvement \(\tilde O(\kappa\log(\kappa/\varepsilon))\).
# - Full test suite (22 tests) and reproducible benchmark figures.
#
# See `docs/math_background.md` and `docs/hhl_comparison.md` for the
# mathematical derivations.

# %%
print("Demo complete.")
