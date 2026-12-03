# PRISM: Projective Root Isolation and Submanifold Mapping

**Complete Real Root Isolation and Global Implicit Function Reduction for All Real Z-Eigenpairs of Symmetric Tensors**

English | [简体中文](README_zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Lean 4.36](https://img.shields.io/badge/Lean%204-v4.36.0%20Verified-0d9488.svg)](lean/)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Validated%20Numerics-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Problem Statement

Computing all real Z-eigenpairs of a symmetric tensor $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ faces a fundamental tension between **exhaustiveness** and **dimensional scalability**: local spherical solvers (such as shifted power iterations and Riemannian Newton methods) scale well per trial but provide no mathematical guarantee against missing saddle points or narrow basins, whereas global algebraic methods—sequential Jacobian semidefinite relaxations and complex homotopy continuation—guarantee completeness at the cost of forming $\binom{n+2N}{2N}$-moment matrices or tracking $N_{m,n} = ((m-1)^n - 1)/(m-2)$ complex eigenpair classes, even when the tensor admits only a handful of real eigendirections.

**PRISM** (*Projective Root Isolation and Submanifold Mapping*) resolves this tension through **validated numerics** on real projective space $\mathbb{R}\mathrm{P}^{n-1}$: it decouples candidate root finding from rigorous global interval isolation and reduces the effective search dimension via exact implicit fiber elimination when high-dimensional coordinates collapse onto a contractive submanifold.

![PRISM Overview](assets/prism_overview.png)

> **Figure 1.** **(a)** Spherical objective landscape, zero-residual curves $R_{0,1}(z)=0$, $R_{0,2}(z)=0$, adaptive exclusion quadtree, and Krawczyk isolation boxes capturing all 5 critical directions (2 local maxima, 2 saddle points, 1 anchor mode) for $c = 4/5$. **(b)** Zoomed view of the saddle-point Krawczyk box showing true roots of dense full-rank perturbed tensors ($\Vert \mathcal{E} \Vert_F \le 10^{-3}$, $n \in \{16, 64, 128\}$) remaining strictly enclosed within the single pre-verified 2D box. **(c)** Cross-paradigm single-thread scaling ($n = 3 \to 256$) comparing PRISM's implicit fiber solver against full-space $\mathbb{R}\mathrm{P}^{n-1}$ isolation, sequential Jacobian SDP, and complex homotopy continuation ($2^n - 1$ paths).

---

## Main Results and Contributions

1. **Complete Real Root Isolation in $\mathbb{R}\mathrm{P}^{n-1}$ (`prism.atlas`)**
   Eliminates the eigenvalue $\lambda$ and the unit-sphere constraint via local projective polynomial residuals without dividing by $\lambda$. Combined with orthogonal tensor-block remainder bounds, interval Krawczyk existence-uniqueness tests, and rank-one projector separation, Algorithm 1 isolates local maxima, local minima, saddle points, equal-eigenvalue multi-direction levels, and nondegenerate zero-eigenvalue directions alike, terminating in finitely many steps whenever all real eigendirections are nondegenerate.

2. **Exact Frobenius Distance to Real Eigendegeneracy (`lean/PrismFormal/DegeneracyDistance.lean`)**
   Establishes the closed-form Frobenius distance $\Delta(\mathcal{A})$ from $\mathcal{A}$ to the ill-posed locus of symmetric tensors admitting a degenerate real eigendirection:

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   The scale-invariant real-spectral condition number $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$ yields an explicit uniform verification radius $r_0$ and characterizes the $(n-1)$-dimensional complexity barrier of full-space subdivision.

3. **Dimension-Free Global Implicit Fiber Reduction (`prism.reduction`, `lean/PrismFormal/ImplicitFiber.lean`)**
   For anchored radial–active cubic tensors $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$ under arbitrary dense, full-multilinear-rank symmetric perturbations ($\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$), proves that all $n - k - 1$ inactive coordinates collapse globally onto a unique smooth implicit submanifold $w = \phi(z)$ over the $k$ active coordinates, with contraction constants independent of the ambient dimension $n$ (and extending to all odd orders $m \ge 3$ under $\varepsilon \le \frac{1}{4m(m-1)}$).

4. **Cross-Paradigm Benchmarks, Uniform Perturbation-Ball Proofs, and $n = 256$ Scaling (`prism.baselines`, `results/`)**
   Benchmarks PRISM directly against **Sequential Jacobian Semidefinite Relaxations** (Cui–Dai–Nie 2014) and **Complex Tensor Homotopy Continuation + Post-Hoc Krawczyk Certification** (Chen–Han–Zhou 2016; Breiding–Rose–Timme 2023) across 13 general and classic literature tensors, proves via reusable `< 0.36 s` 2D rational covering certificates that every full-rank perturbed tensor with $\Vert \mathcal{E} \Vert_F \le 10^{-3}$ in **every dimension $n \ge 3$** possesses *precisely* $K_{\mathbb{R}} = 5$ ($c = 4/5$) or $K_{\mathbb{R}} = 7$ ($c = 11/10$) nondegenerate real eigendirections, and recovers all real Z-eigenpairs up to $n = 256$ in `0.44 s` (residual $\le 4.34 \times 10^{-16}$).

---

## Summary of Experimental Results (`results/`)

All raw benchmark outputs and exact rational interval enclosures are archived in [`results/`](results/):

### 1. Classic Literature & Multi-Modal Benchmarks ([`table1_general_benchmarks.json`](results/table1_general_benchmarks.json))

| Benchmark $P(x)$ | $(m, n)$ | Exact $K_{\mathbb{R}} / L_{\mathbb{R}}$ | PRISM Atlas (Global) | Homotopy + Post-Hoc | Jacobian SDP (Cui–Dai–Nie) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $P_{4/5}(x)$ | `(3, 3)` | `5 / 6` | **5** (`0.186 s`, 307 boxes) | 5 (`0.019 s`, 7 paths) | 6 eig / 5 dir (`0.575 s`) |
| $\sum_{i=1}^4 x_i^3$ | `(3, 4)` | `15 / 8` | **15** (`0.933 s`, 1,556 boxes) | 15 (`0.056 s`, 15 paths) | 2 eig / 4 dir (`6.735 s`)* |
| $Q_{\mathrm{diag}}$ (Cui–Dai–Nie Ex. 4.1) | `(4, 3)` | `13 / 7` | **13** (`0.172 s`, 317 boxes) | 13 (`0.029 s`, 13 paths) | 7 eig / 13 dir (`8.630 s`) |
| $Q_{1/2}$ (Cui–Dai–Nie Ex. 4.3) | `(4, 3)` | `13 / 8` | **13** (`0.349 s`, 393 boxes) | 13 (`0.056 s`, 13 paths) | 8 eig / 13 dir (`11.989 s`) |
| $\mathcal{A}_{\mathrm{KR}}$ (Kolda–Mayo Ex. 3.5) | `(4, 3)` | `11 / 11` | **11** (`2.314 s`, 1,103 boxes) | 11 (`0.106 s`, 13 paths) | 11 eig / 11 dir (`12.515 s`) |
| $3x_1 x_2^2$ ($\lambda = 0$ mode) | `(3, 2)` | `3 / 3` | **3** (`0.006 s`, 18 boxes) | 3 (`0.007 s`, 3 paths) | 3 eig / 3 dir (`0.047 s`) |

*\*High-symmetry intermediate levels carry 12 unit eigenvectors, exceeding GNS moment-submatrix rank capacity at moderate relaxation orders.*

### 2. Uniform Perturbation-Ball Enclosures Valid for All $n \ge 3$ ([`table2_family_certificates.json`](results/table2_family_certificates.json))

| Core Parameter $c$ | Perturbation Bound $\varepsilon$ | Sharpened Bounds | Isolated Real Directions $K_{\mathbb{R}}$ | Checked Boxes | Verification Time (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4/5` | `1e-4` | No | 5 | 1,397 | 0.5417 | `COMPLETE` |
| `4/5` | `1e-3` | Yes | 5 | 1,391 | 0.2352 | `COMPLETE` |
| `11/10` | `1e-4` | No | 7 | 1,979 | 0.7951 | `COMPLETE` |
| `11/10` | `1e-3` | Yes | 7 | 2,175 | 0.3513 | `COMPLETE` |

### 3. Cross-Paradigm Dimensional Scaling ([`table3_highdim_dense.json`](results/table3_highdim_dense.json), [`table4_ablation.json`](results/table4_ablation.json))

| Dimension $n$ | Complex Paths $2^n - 1$ | PRISM Full-Space (s) | Jacobian SDP (s) | Complex Homotopy Track (s) | PRISM Implicit Fiber (s) | Isolated $K_{\mathbb{R}}$ / Max Residual |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 7 | 0.309 | 0.455 (`3/5` dir) | 0.009 (`7/7`) | **0.0020** | **5 / 5** ($\le 3.4 \times 10^{-16}$) |
| 5 | 31 | 17.191 | 17.419 (`3/5` dir) | 0.034 (`31/31`) | **0.0031** | **5 / 5** ($\le 3.4 \times 10^{-16}$) |
| 6 | 63 | `> 35 s` | `> 35 s` (`2/5` dir) | 0.092 (`63/63`) | **0.0030** | **5 / 5** ($\le 5.2 \times 10^{-16}$) |
| 12 | 4,095 | — | scale limit | 11.424 (`4078/4095`) | **0.0029** | **5 / 5** ($\le 4.2 \times 10^{-16}$) |
| 14 | 16,383 | — | scale limit | `> 35 s` (timeout) | **0.0030** | **5 / 5** ($\le 5.2 \times 10^{-16}$) |
| 64 | $\approx 1.8 \times 10^{19}$ | — | — | — | **0.0050** | **5 / 5** ($3.51 \times 10^{-16}$) |
| 128 | $\approx 3.4 \times 10^{38}$ | — | — | — | **0.0313** | **5 / 5** ($2.78 \times 10^{-16}$) |
| **256** | **$\approx 1.16 \times 10^{77}$** | — | — | — | **0.4410** | **5 / 5** (**$4.34 \times 10^{-16}$**) |

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`prism/`](prism/) | Core Python library: exact rational interval arithmetic & Krawczyk verification (`intervals.py`), general $\mathbb{R}\mathrm{P}^{n-1}$ root isolation & replay (`atlas.py`), global implicit fiber reduction (`reduction.py`), and reference Homotopy + Jacobian-SDP baselines (`baselines.py`) |
| [`lean/`](lean/) | Machine-checked **Lean 4 + Mathlib (`v4.36.0`)** formalization of Proposition 3.1, Lemma 3.2, Theorem 6.1, Theorem 6.2, Theorem 7.2 (`ContractingWith`), and Appendix A (`zero sorry`) |
| [`results/`](results/) | Complete JSON benchmark records for general & classic literature benchmarks, uniform perturbation balls, $n=16\dots 256$ dense instances, and cross-paradigm scaling experiments |
| [`scripts/`](scripts/) | [`reproduce_all.py`](scripts/reproduce_all.py) (reproduces all tables in `results/` and Figure 1) and [`verify_math.py`](scripts/verify_math.py) (10-suite symbolic & numerical verification) |

---

## Reproducing the Results and Formal Proofs

### 1. Python Validated Numerics & Benchmarks

```bash
pip install -e .

# Run 10 independent symbolic (SymPy), numerical (SLSQP), and rational interval checks
python scripts/verify_math.py

# Reproduce all benchmark JSON files in results/ and regenerate assets/prism_overview.png
python scripts/reproduce_all.py
```

### 2. Lean 4 Formalization (`leanprover/lean4:v4.36.0`)

```bash
cd lean
lake exe cache get
lake build
```

Details of all formalized theorems and declarations are documented in [`lean/README.md`](lean/README.md).

## License

Released under the [MIT License](LICENSE).
