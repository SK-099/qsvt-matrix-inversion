# Mathematical Background – QSVT Matrix Inversion

## 1. The linear systems problem

Given an invertible matrix \(A\in\mathbb{C}^{N\times N}\) and a vector \(b\in\mathbb{C}^{N}\), find \(x\) such that
\[
Ax = b \qquad\Leftrightarrow\qquad x = A^{-1}b.
\]

We write \(\kappa = \|A\|_2\|A^{-1}\|_2\) for the condition number and assume without loss of generality that \(\|A\|_2\le 1\) (otherwise we work with the scaled matrix \(A/\|A\|_2\)).

## 2. Block encoding

A unitary \(U\) is an \((\alpha,m,\varepsilon)\)-block-encoding of \(A\) if
\[
\bigl\| A - \alpha\bigl(\langle 0^m|\otimes I\bigr)U\bigl(|0^m\rangle\otimes I\bigr)\bigr\| \le\varepsilon.
\]
In the simplest case (\(\alpha=1\), \(m=1\), \(\varepsilon=0\)) the top-left block of \(U\) is exactly \(A\):
\[
U = \begin{pmatrix} A & * \\ * & * \end{pmatrix}.
\]
PennyLane realises this construction with `qml.BlockEncode` (simulator) and `qml.FABLE` (hardware-compatible).

## 3. Quantum Singular Value Transformation (QSVT)

Given a block-encoding of \(A\) and a polynomial \(P\) of degree \(d\) that satisfies \(|P(x)|\le 1\) on \([-1,1]\), QSVT produces a block-encoding of \(P(A)\) (more precisely, of the matrix obtained by applying \(P\) to the singular values of \(A\)) using only \(d\) calls to the block-encoding unitary and its inverse, interleaved with projector-controlled phase gates.

The phase angles that implement a given polynomial are computed by `qml.poly_to_angles`.

## 4. Approximating the inverse

The function \(f(x)=1/x\) is unbounded at the origin. We therefore approximate it only on the interval \([\delta,1]\) where \(\delta=1/\kappa\) is a lower bound on the singular values of the normalised matrix.  

A standard result of approximation theory states that there exists an odd polynomial \(P\) of degree
\[
d = O\bigl(\kappa\log(\kappa/\varepsilon)\bigr)
\]
such that
\[
\sup_{x\in[\delta,1]}\bigl|P(x)-1/x\bigr|\le\varepsilon.
\]
Because \(|P|\) must also be bounded by 1 on the whole interval \([-1,1]\), one usually constructs a scaled version \(P(x)\approx c/x\) with \(c\le 1/\kappa\) (or a slightly larger constant that still respects the bound) and rescales the final solution by \(1/c\).

## 5. End-to-end algorithm

1. Normalise \(A\leftarrow A/\|A\|_2\) and \(b\leftarrow b/\|b\|_2\).
2. Build a block-encoding \(U_A\) of the normalised matrix.
3. Compute a polynomial \(P\) of degree \(d\) that approximates \(c/x\) on \([\delta,1]\).
4. Obtain the QSVT phase angles from \(P\).
5. Prepare the state \(|0\rangle|b\rangle\) and apply the QSVT circuit.
6. Post-select on the ancilla being \(|0\rangle\); the system register then holds a state \(\propto P(A)|b\rangle\approx c\,A^{-1}|b\rangle\).
7. Rescale by the known constants to recover the solution of the original system.

## 6. Complexity comparison

| Algorithm              | Query complexity                  | Notes                              |
|------------------------|-----------------------------------|------------------------------------|
| Classical (Gaussian)   | \(O(N^3)\) / \(O(N^\omega)\)      | \(\omega\approx 2.37\)             |
| HHL (2009)             | \(\tilde O(\kappa^2/\varepsilon)\)| Uses QPE + controlled rotation     |
| QSVT inversion         | \(\tilde O(\kappa\log(\kappa/\varepsilon))\) | Optimal up to log factors |

The exponential improvement in the dependence on dimension \(N\) (the matrix is accessed only through the block-encoding oracle) is the main quantum advantage; the polynomial dependence on \(\kappa\) remains the practical bottleneck for ill-conditioned systems.
