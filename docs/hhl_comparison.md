# HHL Algorithm and Its Relation to QSVT

This document summarises the original Harrow–Hassidim–Lloyd (HHL) algorithm,
its main variants, and how modern QSVT-based linear-systems solvers improve
upon it.  It is intended as Stage-5 documentation for the QSVT matrix-inversion
portfolio project.

---

## 1. Original HHL (2009)

**Problem.**  
Given a sparse Hermitian matrix \(A\in\mathbb{C}^{N\times N}\) with condition
number \(\kappa\) and a quantum state \(|b\rangle\), prepare a state
proportional to \(A^{-1}|b\rangle\) (or estimate quadratic forms
\(\langle x|M|x\rangle\)).

**High-level steps**

1. Prepare \(|b\rangle\).
2. Hamiltonian simulation of \(e^{iAt}\) together with **Quantum Phase
   Estimation (QPE)** → eigenvalues \(\lambda_j\) and the eigenbasis of \(A\).
3. Controlled rotation that realises the map
   \(|\lambda_j\rangle\;\mapsto\;(C/\lambda_j)\,|\lambda_j\rangle\)
   (the inversion step).
4. Uncompute QPE.
5. Post-select / amplitude-amplify on the ancilla that flags a successful
   inversion.

**Original complexity**  
\[
\tilde O\bigl(\kappa^2\log N/\varepsilon\bigr).
\]

**Key assumptions**
- \(A\) is Hermitian (otherwise embed into a larger Hermitian matrix).
- Efficient Hamiltonian simulation → typically \(s\)-sparsity.
- Efficient preparation of \(|b\rangle\).
- The user only needs a *quantum state* (or a summary statistic), not the
  classical vector \(x\).

---

## 2. Major variants and improvements

| Year | Authors / Work | Main improvement | Complexity | Technique |
|------|----------------|------------------|------------|-----------|
| 2010/12 | Ambainis | Nearly-linear \(\kappa\) dependence | \(\tilde O(\kappa\log^3\kappa\log N/\varepsilon^3)\) | Variable-Time Amplitude Amplification (VTAA) |
| 2015/17 | Childs, Kothari, Somma | Exponentially better precision | \(\mathrm{poly}(\log(1/\varepsilon))\) instead of \(1/\varepsilon\) | Linear combination of unitaries + better polynomial approximations |
| 2017+ | Wossnig et al. | Dense matrices | \(\tilde O(\sqrt N\,\kappa^2\log N)\) | Quantum singular-value estimation |
| 2020/21 | Tong, An, Wiebe, Lin | Preconditioning | Depends on the *preconditioned* \(\kappa\) | “Fast inversion” primitive |
| 2018–present | Gilyén et al., Lin et al., … | Optimal query complexity in the block-encoding model | \(\tilde O(\kappa\log(\kappa/\varepsilon))\) | **QSVT** (polynomial transformation of singular values) |

---

## 3. Why QSVT supersedes classical HHL for matrix inversion

| Aspect | Original HHL | QSVT-based solver |
|--------|--------------|-------------------|
| Eigenvalue extraction | Full QPE | Not required – polynomials act directly on singular values |
| Inversion step | Controlled rotation of estimated \(\lambda_j\) | Single polynomial \(P(x)\approx c/x\) applied by QSVT |
| Query complexity | \(\tilde O(\kappa^2/\varepsilon)\) → later \(\tilde O(\kappa/\varepsilon)\) | \(\tilde O(\kappa\log(\kappa/\varepsilon))\) (near-optimal) |
| Non-Hermitian matrices | Requires Hermitian dilation | Native support via singular values |
| Error analysis | Mixture of QPE and rotation error | Clean approximation-theory bound on \(\|P(x)-c/x\|\) |
| Block-encoding model | Implicit (Hamiltonian simulation) | Explicit first-class primitive |

In short, QSVT replaces the expensive QPE + controlled-rotation pair by a
single, optimally short sequence of block-encoding calls interleaved with
projector-controlled phase gates.

---

## 4. Complexity comparison (summary table)

| Algorithm | Query / gate complexity | Notes |
|-----------|-------------------------|-------|
| Classical Gaussian elimination | \(O(N^3)\) / \(O(N^\omega)\), \(\omega\approx 2.37\) | Exact classical vector |
| Classical CG (SPD, sparse) | \(O(Ns\sqrt\kappa\log(1/\varepsilon))\) | Iterative |
| HHL 2009 | \(\tilde O(\kappa^2\log N/\varepsilon)\) | Sparse, Hermitian |
| Ambainis VTAA | \(\tilde O(\kappa\log^3\kappa\log N/\varepsilon^3)\) | Improved \(\kappa\) |
| Childs–Kothari–Somma | \(\tilde O(\kappa\log N\cdot\mathrm{poly}\log(1/\varepsilon))\) | Improved \(\varepsilon\) |
| **QSVT inversion** | \(\tilde O(\kappa\log(\kappa/\varepsilon))\) | Block-encoding model; optimal up to logs |

A quantum algorithm that is *poly-logarithmic* in \(\kappa\) would imply
BQP = PSPACE and is therefore considered impossible.

---

## 5. Practical caveats (all variants)

1. **Condition number** remains the dominant cost parameter.
2. **Input model** – sparse-access oracles or efficient block-encodings are
   required for an exponential speed-up in \(N\).
3. **Output** – the algorithm produces a *quantum state* \(|x\rangle\).
   Extracting all \(N\) amplitudes classically destroys the exponential
   advantage.
4. **State preparation of \(|b\rangle\)** is often the hidden bottleneck in
   applications.

---

## 6. Relation to this repository

The solver implemented in `qsvt_inverse.py` follows the modern QSVT route:

- Block-encode the normalised matrix (`block_encoding.py`).
- Approximate \(c/x\) by an odd polynomial (`polynomial.py`).
- Apply `qml.qsvt` / `qml.QSVT` + `PCPhase`.
- Post-select and un-normalise.

The classical baseline (`classical_baseline.py`) supplies the NumPy reference
against which the QSVT solution is measured.  The present document supplies
the algorithmic context that explains *why* the QSVT approach is preferred
over a direct re-implementation of the original HHL circuit.

---

## 7. Key references

- Harrow, Hassidim, Lloyd, *Phys. Rev. Lett.* **103**, 150502 (2009).
- Ambainis, arXiv:1010.4458 (Variable-Time Amplitude Amplification).
- Childs, Kothari, Somma, arXiv:1511.02306 (exponentially improved precision).
- Tong, An, Wiebe, Lin, *Phys. Rev. A* **104**, 032422 (2021) (fast inversion).
- Gilyén et al., arXiv:1806.01838 (QSVT).
- PennyLane demos: “Intro to QSVT”, “QSVT in Practice”,
  “Solving systems of linear equations via HHL using Qrisp and Catalyst”.
