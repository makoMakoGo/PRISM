# PRISM: Projective Root Isolation with Submerged Modes

**Certified Computation of All Real Z-Eigenpairs of Symmetric Tensors via Projective Isolation and Implicit Fiber Reduction**

English | [简体中文](README_zh.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Certificates-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)

---

## Overview

Computing *all* real Z-eigenpairs of a higher-order symmetric tensor $\mathcal{A} \in \operatorname{Sym}^m(\mathbb{R}^n)$ requires more than repeated local optimization on the unit sphere: a complete solver must isolate local maxima, local minima, saddle points, and zero-eigenvalue directions alike while **certifying that no real eigendirection has been missed**.

**PRISM** (*Projective Root Isolation with Submerged Modes*) decouples heuristic candidate discovery from rigorous completeness certification directly in real projective space $\mathbb{RP}^{n-1}$, avoiding the $(m-1)^n$ complex path explosion of algebraic homotopy continuation and full-dimensional moment hierarchies when real eigendirections are sparse.

### Key Highlights

1. **Eigenvalue-Free Projective Isolation & Replayable Completeness (`prism.atlas`)**
   Eliminates both the eigenvalue $\lambda$ and the spherical normalization constraint without dividing by $\lambda$, capturing extremals, saddles, and nondegenerate zero-eigenvalue directions uniformly via exact rational Krawczyk verification, cross-chart inclusion, and scale/sign-invariant rank-one projector separation.
2. **Exact Closed-Form Distance to Real Eigendegeneracy**
   Establishes the exact Frobenius distance from $\mathcal{A}$ to the real ill-posed locus $\Sigma_{\mathbb{R}}$ of tensors possessing a degenerate real eigendirection:
   $$\Delta(\mathcal{A})^2 = \min_{\|u\|_2=1}\left[m\|g_{\mathcal{A}}(u)\|_2^2 + \frac{m}{3m-2}\,\sigma_{\min}\bigl(H_{\mathcal{A}}(u)\bigr)^2\right],$$
   governing both the uniform certification scale $r_0 \asymp \kappa(\mathcal{A})^{-1}$ and the exponential ambient-dimension barrier of full-space subdivision.
3. **Dimension-Free Implicit Fiber Reduction Beyond Low Tucker Rank (`prism.reduction`)**
   For radial–active symmetric tensors $P(X) = x_0\|X\|_2^2 + C(y) + \mathcal{E}X^3$ under **arbitrary dense, full-rank symmetric perturbations** $\|\mathcal{E}\|_F \le \varepsilon \le 3/40$, all $n - k - 1$ high-dimensional inactive modes collapse globally onto a unique smooth fiber $w = \phi(z)$ over $k$ active variables with contraction constants independent of $n$.
   - A **single reusable 2D rational certificate** (`< 0.4 s`) rigorously certifies *exact* real eigendirection counts ($K_{\mathbb{R}} = 5$ and $K_{\mathbb{R}} = 7$) across infinite families of full-rank dense cubic tensors in **every ambient dimension $n \ge 3$**.
   - Scales numerical eigenpair recovery to dense perturbed tensors of dimension **$n = 256$** ($> 1.67 \times 10^7$ entries) in **$0.26\text{ s}$** with machine-precision residuals ($\le 4.34 \times 10^{-16}$).

---

## Repository Structure

```text
PRISM/
├── prism/                        # Core Python package
│   ├── __init__.py               # Public API exports
│   ├── intervals.py              # Exact rational interval arithmetic & Krawczyk operator
│   ├── atlas.py                  # Algorithm 1: General RP^{n-1} atlas subdivision & replay verifier
│   └── reduction.py              # Algorithm 2: Dimension-free implicit fiber certifier & high-dim solver
├── scripts/
│   ├── reproduce_all.py          # Reproduces Tables 1–4, JSON certificates, and Figure 1
│   ├── verify_math.py            # 10-suite symbolic (SymPy), numerical (SLSQP) & rational checks
│   └── build_paper.ps1           # Compiles latex/main.tex and packages arXiv submission zip
├── latex/
│   ├── main.tex                  # Self-contained English preprint LaTeX source
│   └── figures/
│       └── prism_overview.pdf    # Vector overview figure (2D covering certificate & scaling)
├── pyproject.toml                # Package configuration & dependencies
└── LICENSE                       # MIT License
```

---

## Quickstart

### 1. Environment Setup

Requires Python $\ge 3.10$ with `numpy`, `scipy`, `sympy`, and `matplotlib`:

```bash
pip install -e .
```

### 2. Run Mathematical Verification & Full Experimental Reproduction

```bash
# Run all 10 symbolic, constrained-optimization, and clean-room rational test suites
python scripts/verify_math.py

# Reproduce Tables 1–4 (saved to results/) and regenerate latex/figures/prism_overview.pdf
python scripts/reproduce_all.py
```

### 3. Minimal Python API Example

```python
from fractions import Fraction
from prism import certify_general_tensor, certify_reduced_family

# Example 1: Certify all real Z-eigendirections of P(x1, x2) = 3 * x1 * x2^2 (includes lambda = 0)
res = certify_general_tensor(poly=[(Fraction(3), (1, 2))], n=2)
print(res["status"], res["distinct_directions"], res["replay_verified"])
# -> COMPLETE 3 True

# Example 2: Certify the infinite-dimensional 5-direction dense perturbation family (||E||_F <= 10^-3, all n >= 3)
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

This compiles `output/pdf/PRISM_Certified_Z_Eigenpairs.pdf` (3 passes) and creates a clean `output/arxiv_submission.zip` ready for direct upload to **arXiv** or **Overleaf**. On Linux/macOS:

```bash
cd latex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

---

## Citation

If you find PRISM useful in your research, please cite:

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
