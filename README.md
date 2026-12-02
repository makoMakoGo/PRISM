# PRISM: Projective Root Isolation with Submerged Modes

**Certified Computation of All Real Z-Eigenpairs of Symmetric Tensors via Projective Isolation and Implicit Fiber Reduction**

English | [简体中文](README_zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Certificates-Exact%20Rational-crimson.svg)](prism/intervals.py)

---

## Motivation

Computing all real Z-eigenpairs of a symmetric tensor $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ faces a basic trade-off between **completeness** and **dimensional scalability**: local iterative methods (such as shifted power iterations and spherical Newton methods) scale to high dimensions per step but cannot certify that no real eigendirection has been missed, whereas global algebraic methods (semidefinite moment relaxations and complex homotopy continuation) guarantee completeness at the cost of tracking $(m-1)^n$ complex paths or building high-dimensional moment matrices—even when the tensor has only a few real eigendirections.

**PRISM** addresses this problem by formulating complete real Z-spectral computation directly as a certified root-isolation problem in real projective space $\mathbb{R}\mathrm{P}^{n-1}$, separating candidate root finding from completeness verification and reducing the search dimension when inactive coordinates admit an implicit representation.

![PRISM Overview](assets/prism_overview.png)

> **Figure 1.** (a) Reusable 2D rational covering certificate on $[-B_*, B_*]^2$ isolating all 5 real eigendirections for the perturbed cubic family ($c = 4/5$, $\varepsilon = 10^{-3}$) across every ambient dimension $n \ge 3$. (b) Runtime scaling comparing full-space $\mathbb{R}\mathrm{P}^{n-1}$ subdivision against PRISM's implicit fiber solver up to $n = 256$.

---

## Main Contributions

1. **Real-Projective Root Isolation and Completeness Certification (`prism.atlas`)**
   Projects the spherical Riemannian gradient equation onto local affine charts without dividing by the eigenvalue $\lambda$. Paired with orthogonal tensor-block remainder bounds and exact rational interval Krawczyk verification, the method uniformly isolates local maxima, local minima, saddle points, and nondegenerate zero-eigenvalue directions, and terminates in finitely many steps whenever all real eigendirections are nondegenerate.

2. **Closed-Form Frobenius Distance to Real Eigendegeneracy**
   Derives the exact Frobenius distance $\Delta(\mathcal{A})$ from $\mathcal{A}$ to the set of symmetric tensors admitting a degenerate real eigendirection:

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   The resulting real-spectral condition number $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$ determines a uniform certification radius $r_0$ and characterizes the $(n-1)$-dimensional scaling of full-space subdivision.

3. **Dimension-Free Implicit Fiber Reduction Beyond Low Tucker Rank (`prism.reduction`)**
   For radial–active symmetric tensors $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$ under arbitrary dense, full-rank symmetric perturbations ($\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$), proves that all $n - k - 1$ high-dimensional inactive variables form a unique global smooth implicit function $w = \phi(z)$ of the $k$ active variables, with contraction constants independent of the ambient dimension $n$.

4. **Reusable Perturbation-Family Certificates and High-Dimensional Verification**
   Constructs two-dimensional rational interval certificates (`< 0.4 s`) that verify exact real eigendirection counts ($K_{\mathbb{R}} = 5$ and $K_{\mathbb{R}} = 7$) across dense perturbation balls in every ambient dimension $n \ge 3$, and computes all real Z-eigenpairs for dense perturbed instances up to $n = 256$ in `0.26 s` (maximum residual $\le 4.34 \times 10^{-16}$).

| Method | Completeness Certificate | Saddles & $\lambda = 0$ | Avoids $(m-1)^n$ Complex Paths | High-$n$ Scaling (Structured Dense) |
| --- | :---: | :---: | :---: | :---: |
| Multi-start Power / Newton | No | Partial | Yes | Fast per trial (no miss guarantee) |
| Jacobian SDP Relaxation | Yes | Yes | Yes | Moment matrix grows with $n$ |
| Complex Tensor Homotopy | Yes | Yes | No | Tracks all complex classes |
| **PRISM** | **Yes** | **Yes** | **Yes** | **Certified $k$-D search + $O(n^3)$ fiber recovery** |

---

## Repository Structure

```text
PRISM/
├── assets/
│   └── prism_overview.png        # Overview plot for README
├── prism/                        # Core Python package
│   ├── __init__.py               # Public API exports
│   ├── intervals.py              # Exact rational interval arithmetic & Krawczyk operator
│   ├── atlas.py                  # Algorithm 1: General RP^{n-1} atlas subdivision & replay verifier
│   └── reduction.py              # Algorithm 2: Implicit fiber family certifier & high-dim solver
├── scripts/
│   ├── reproduce_all.py          # Reproduces Tables 1–4, JSON certificates, and figures
│   ├── verify_math.py            # 10-suite symbolic (SymPy), numerical (SLSQP) & rational checks
│   └── build_paper.ps1           # Compiles latex/main.tex and packages arXiv submission zip
├── latex/
│   ├── main.tex                  # Self-contained English preprint LaTeX source
│   └── figures/
│       └── prism_overview.pdf    # Vector figure for LaTeX compilation
├── pyproject.toml                # Package configuration & dependencies
└── LICENSE                       # MIT License
```

---

## Quickstart

### 1. Installation

Requires Python $\ge 3.10$ with `numpy`, `scipy`, `sympy`, and `matplotlib`:

```bash
pip install -e .
```

### 2. Verify Mathematical Claims and Reproduce All Tables

```bash
# Run 10 symbolic, constrained-optimization, and rational interval test suites
python scripts/verify_math.py

# Reproduce Tables 1–4 (saved to results/) and regenerate figures
python scripts/reproduce_all.py
```

### 3. Minimal Python Example

```python
from fractions import Fraction
from prism import certify_general_tensor, certify_reduced_family

# 1. Certify all real Z-eigendirections of P(x1, x2) = 3 * x1 * x2^2 (includes lambda = 0)
res = certify_general_tensor(poly=[(Fraction(3), (1, 2))], n=2)
print(res["status"], res["distinct_directions"], res["replay_verified"])
# -> COMPLETE 3 True

# 2. Certify the 5-direction dense perturbation family (eps = 10^-3, valid for all n >= 3)
cert = certify_reduced_family(c=Fraction(4, 5), eps=Fraction(1, 1000), seed_boxes=True, tightened=True)
print(cert["status"], cert["distinct_directions"], cert["checked_regions"])
# -> COMPLETE 5 1391
```

---

## Building the Preprint PDF

On Windows PowerShell (with TeX Live `pdflatex`):

```powershell
.\scripts\build_paper.ps1
```

This compiles `output/pdf/PRISM_Certified_Z_Eigenpairs.pdf` and creates `output/arxiv_submission.zip` for arXiv / Overleaf. On Linux or macOS:

```bash
cd latex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

---

## Citation

```bibtex
@misc{prism2026,
  title   = {{PRISM}: Certified Computation of All Real {Z}-Eigenpairs of Symmetric Tensors via Projective Isolation and Implicit Fiber Reduction},
  author  = {Author Name},
  year    = {2026},
  note    = {Preprint}
}
```

## License

Released under the [MIT License](LICENSE).
