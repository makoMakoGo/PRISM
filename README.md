# PRISM: Projective Root Isolation and Submanifold Mapping

**Complete Real Root Isolation and Global Implicit Function Reduction for All Real Z-Eigenpairs of Symmetric Tensors**

English | [简体中文](README_zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Lean 4.36](https://img.shields.io/badge/Lean%204-v4.36.0%20Verified-0d9488.svg)](lean/)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Validated%20Numerics-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Problem Statement

Computing all real Z-eigenpairs of a symmetric tensor $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ faces a fundamental tension between **exhaustiveness** and **dimensional scalability**: local spherical solvers (such as shifted power iterations and Riemannian Newton methods) scale well per trial but provide no mathematical guarantee against missing saddle points or small basins, whereas global algebraic methods (Jacobian semidefinite relaxations and complex homotopy continuation) guarantee finding all solutions at the cost of tracking $(m-1)^n$ complex eigenpair classes or assembling high-dimensional moment matrices—even when the tensor admits only a few real eigendirections.

**PRISM** (*Projective Root Isolation and Submanifold Mapping*) resolves this tension through **validated numerics** on real projective space $\mathbb{R}\mathrm{P}^{n-1}$: it separates candidate root finding from rigorous interval isolation and reduces the global search dimension via exact implicit function elimination when high-dimensional coordinates lie on a contractive submanifold.

![PRISM Overview](assets/prism_overview.png)

> **Figure 1.** **(a)** Spherical objective landscape, zero-residual curves $R_{0,1}(z)=0$, $R_{0,2}(z)=0$, adaptive exclusion quadtree, and Krawczyk isolation boxes capturing all 5 critical directions (2 local maxima, 2 saddle points, 1 anchor mode) for $c = 4/5$. **(b)** Zoomed view of the saddle-point Krawczyk box showing true roots of dense full-rank perturbed tensors ($\Vert \mathcal{E} \Vert_F \le 10^{-3}$, $n \in \{16, 64, 128\}$) remaining strictly enclosed within the single pre-verified 2D box. **(c)** Runtime comparison between full-space $\mathbb{R}\mathrm{P}^{n-1}$ isolation and PRISM's implicit reduction up to $n = 256$.

---

## Main Results and Contributions

1. **Complete Real Root Isolation in $\mathbb{R}\mathrm{P}^{n-1}$ (`prism.atlas`)**
   Eliminates the eigenvalue $\lambda$ and the unit-sphere constraint via local projective polynomial residuals without dividing by $\lambda$. Combined with orthogonal tensor-block remainder bounds, interval Krawczyk existence-uniqueness tests, and rank-one projector separation, Algorithm 1 isolates local maxima, local minima, saddle points, and nondegenerate zero-eigenvalue directions alike, terminating in finitely many steps whenever all real eigendirections are nondegenerate.

2. **Exact Frobenius Distance to Real Eigendegeneracy (`lean/PrismFormal/DegeneracyDistance.lean`)**
   Establishes the closed-form Frobenius distance $\Delta(\mathcal{A})$ from $\mathcal{A}$ to the ill-posed locus of symmetric tensors admitting a degenerate real eigendirection:

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   The scale-invariant real-spectral condition number $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$ yields an explicit uniform verification radius $r_0$ and characterizes the $(n-1)$-dimensional complexity barrier of full-space subdivision.

3. **Dimension-Free Global Implicit Function Reduction (`prism.reduction`, `lean/PrismFormal/ImplicitFiber.lean`)**
   For symmetric cubic tensors $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$ under arbitrary dense, full-multilinear-rank symmetric perturbations ($\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$), proves that all $n - k - 1$ inactive coordinates are given globally by a unique smooth implicit mapping $w = \phi(z)$ over the $k$ active coordinates, with contraction constants independent of the ambient dimension $n$ (and extending to all odd orders $m \ge 3$ under $\varepsilon \le \frac{1}{4m(m-1)}$).

4. **Uniform Perturbation-Ball Proofs and High-Dimensional Benchmarks (`results/`)**
   Using exact rational interval arithmetic, a single two-dimensional covering enclosure (`< 0.4 s`) rigorously proves that every full-rank perturbed tensor with $\Vert \mathcal{E} \Vert_F \le 10^{-3}$ in **every dimension $n \ge 3$** possesses *precisely* $K_{\mathbb{R}} = 5$ ($c = 4/5$) or $K_{\mathbb{R}} = 7$ ($c = 11/10$) nondegenerate real eigendirections, enabling numerical recovery of all real Z-eigenpairs up to $n = 256$ in `0.26 s` (residual $\le 4.34 \times 10^{-16}$).

---

## Summary of Experimental Results (`results/`)

All raw benchmark outputs and exact rational interval enclosures are archived in [`results/`](results/):

### 1. Uniform Perturbation-Ball Enclosures Valid for All $n \ge 3$ ([`table2_family_certificates.json`](results/table2_family_certificates.json))

| Core Parameter $c$ | Perturbation Bound $\varepsilon$ | Sharpened Bounds | Isolated Real Directions $K_{\mathbb{R}}$ | Checked Boxes | Verification Time (s) | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4/5` | `1e-4` | No | 5 | 1,397 | 0.5815 | `COMPLETE` |
| `4/5` | `1e-3` | Yes | 5 | 1,391 | 0.2408 | `COMPLETE` |
| `11/10` | `1e-4` | No | 7 | 1,979 | 0.8473 | `COMPLETE` |
| `11/10` | `1e-3` | Yes | 7 | 2,175 | 0.3901 | `COMPLETE` |

### 2. High-Dimensional Dense Perturbed Instances ([`table3_highdim_dense.json`](results/table3_highdim_dense.json)) & Same-Input Ablation ([`table4_ablation.json`](results/table4_ablation.json))

| Dimension $n$ | Tensor Entries $n^3$ | Full-Space $\mathbb{R}\mathrm{P}^{n-1}$ Time (s) | PRISM Implicit Solve Time (s) | Isolated Directions $K_{\mathbb{R}}$ | Max Z-Eigenpair Residual |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 27 | 0.3527 (235 boxes) | 0.0020 | 5 | $\le 4.4 \times 10^{-16}$ |
| 4 | 64 | 2.4383 (674 boxes) | 0.0025 | 5 | $\le 4.4 \times 10^{-16}$ |
| 5 | 125 | 17.5171 (2,283 boxes) | 0.0029 | 5 | $\le 4.4 \times 10^{-16}$ |
| 64 | 262,144 | — | 0.0049 | 5 | $3.51 \times 10^{-16}$ |
| 128 | 2,097,152 | — | 0.0240 | 5 | $2.78 \times 10^{-16}$ |
| **256** | **16,777,216** | — | **0.2615** | **5** | **$4.34 \times 10^{-16}$** |

---

## Repository Contents

| Path | Contents |
| :--- | :--- |
| [`prism/`](prism/) | Core Python library: exact rational interval arithmetic & Krawczyk verification (`intervals.py`), general $\mathbb{R}\mathrm{P}^{n-1}$ root isolation & replay (`atlas.py`), and implicit function reduction (`reduction.py`) |
| [`lean/`](lean/) | Machine-checked **Lean 4 + Mathlib (`v4.36.0`)** formalization of Proposition 3.1, Lemma 3.2, Theorem 6.1, Theorem 6.2, Theorem 7.2 (`ContractingWith`), and Appendix A (`zero sorry`) |
| [`results/`](results/) | Complete JSON benchmark records for general benchmarks, uniform perturbation balls, $n=16\dots 256$ dense instances, and ablation experiments |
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
