# QSVT for Matrix Inversion

**Quantum Singular Value Transformation applied to the linear systems problem \(Ax = b\).**

A portfolio-ready implementation that demonstrates the core primitives of modern quantum linear algebra using the official **PennyLane 0.45+** QSVT API.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45+-green.svg)](https://pennylane.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why this project?

| Skill demonstrated | Where it appears |
|--------------------|------------------|
| **Block encoding** | `block_encoding.py` – `BlockEncode` / `FABLE` wrappers |
| **Polynomial approximation** | `polynomial.py` – odd polynomial of \(c/x\) on \([\delta,1]\) |
| **Singular value transformation** | `qsvt_inverse.py` – `qml.qsvt` + low-level `qml.QSVT` |
| **Quantum linear algebra** | End-to-end solver returning a classical solution vector |
| **Classical baseline** | NumPy inverse, residual metrics, runtime timing |
| **Algorithm comparison** | HHL variants vs QSVT complexity analysis |
| **Benchmarks & figures** | Error vs degree, error vs \(\kappa\), classical timing |

---

## Quick start

```bash
git clone <this-repo>
cd qsvt-matrix-inversion
python3 -m venv .venv
source .venv/bin/activate          # Linux/macOS
pip install -r requirements.txt

# Run the full test suite
python -m pytest tests/ -q

# End-to-end solve
python -c "
import sys; sys.path.insert(0, 'src')
import numpy as np
from qsvt_inversion import solve_qsvt, print_comparison, compare_qsvt_vs_classical

A = np.array([[0.8, 0.2],[0.2, 0.6]])
b = np.array([1.0, 0.5])
x, info = solve_qsvt(A, b, degree=7, return_info=True)
report = compare_qsvt_vs_classical(A, b, x, qsvt_info=info)
print_comparison(report)
"

# Generate all benchmark figures
python -c "
import sys; sys.path.insert(0, 'src')
from qsvt_inversion import run_all_benchmarks
run_all_benchmarks()
"

# Interactive demo
python notebooks/01_qsvt_matrix_inversion_demo.py
```

---

## Project layout

```
qsvt-matrix-inversion/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/qsvt_inversion/
│   ├── utils.py
│   ├── block_encoding.py
│   ├── polynomial.py
│   ├── qsvt_inverse.py
│   ├── classical_baseline.py
│   └── benchmark.py
├── notebooks/
│   └── 01_qsvt_matrix_inversion_demo.py
├── tests/
├── figures/
└── docs/
    ├── math_background.md
    └── hhl_comparison.md
```

---

## Example result (2×2 SPD system, degree 7)

```
QSVT vs Classical (NumPy) Comparison
Matrix size n          : 2
Condition number κ     : 1.94

Solutions
  QSVT  x ≈ [1.274, 0.534]
  NumPy x = [1.136, 0.455]

Accuracy
  Relative error (QSVT vs NumPy) : ~13 %
  Success probability            : 0.999

Classical runtime (NumPy solve)  : ~5 µs
```

Higher polynomial degree and minimax (Remez) approximation further reduce the error; the present least-squares construction already demonstrates the full pipeline.

---

## Complexity summary

| Algorithm | Query complexity | Notes |
|-----------|------------------|-------|
| Classical (Gaussian) | \(O(N^3)\) / \(O(N^\omega)\) | Exact classical vector |
| HHL 2009 | \(\tilde O(\kappa^2\log N/\varepsilon)\) | Sparse, Hermitian |
| Ambainis VTAA | \(\tilde O(\kappa\log^3\kappa\log N/\varepsilon^3)\) | Improved \(\kappa\) |
| **QSVT inversion** | \(\tilde O(\kappa\log(\kappa/\varepsilon))\) | Block-encoding model; near-optimal |

See [`docs/hhl_comparison.md`](docs/hhl_comparison.md) for the full discussion.

---

## Mathematical background

See [`docs/math_background.md`](docs/math_background.md).

---

## Tests

```bash
python -m pytest tests/ -v
# 22 passed
```

---

## References

- PennyLane docs: [`qml.qsvt`](https://docs.pennylane.ai/en/stable/code/api/pennylane.qsvt.html), [`qml.QSVT`](https://docs.pennylane.ai/en/stable/code/api/pennylane.QSVT.html)
- Official demos: [Intro to QSVT](https://pennylane.ai/demos/tutorial_intro_qsvt), [QSVT in Practice](https://pennylane.ai/demos/tutorial_apply_qsvt)
- Gilyén et al., arXiv:1806.01838
- Harrow, Hassidim, Lloyd, *Phys. Rev. Lett.* 103, 150502 (2009)

---

## License

MIT
