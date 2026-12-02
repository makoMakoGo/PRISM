# PRISM：基于实射影隔离与隐式纤维降维的对称张量全实 Z-特征对认证计算

**PRISM (Projective Root Isolation with Submerged Modes)**

[English](README.md) | 简体中文

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Certificates-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)

---

## 项目简介

计算高阶实对称张量 $\mathcal{A} \in \operatorname{Sym}^m(\mathbb{R}^n)$ 的**全部**实 Z-特征对，不仅需要定位球面非凸优化景观中的局部极大值、局部极小值、鞍点与零特征值方向，还必须给出**不遗漏任何实特征方向的严格完备性证明**。

**PRISM** 直接在实射影空间 $\mathbb{RP}^{n-1}$ 中将“候选点搜索”与“全域完备性认证”解耦，在实特征方向稀疏时避免复同伦方法的 $(m-1)^n$ 条复路径追踪与高维矩松弛矩阵膨胀。

### 核心贡献与特性

1. **无特征值变量的实射影隔离与可重放完备性证书（`prism.atlas`）**
   通过不除以特征值 $\lambda$ 的局部射影多项式残差、正交张量分块能量余项界与精确有理区间 Krawczyk 算子，统一认证极值、鞍点及非退化零特征值方向，并通过秩一正交投影包络严格完成跨图去重与独立证书重放。
2. **到实特征退化集合的精确闭式 Frobenius 距离公式**
   证明任意实对称张量到实特征退化轨迹 $\Sigma_{\mathbb{R}}$ 的精确距离平方为：
   $$\Delta(\mathcal{A})^2 = \min_{\|u\|_2=1}\left[m\|g_{\mathcal{A}}(u)\|_2^2 + \frac{m}{3m-2}\,\sigma_{\min}\bigl(H_{\mathcal{A}}(u)\bigr)^2\right],$$
   据此定义纯实谱几何条件数 $\kappa(\mathcal{A}) = \|\mathcal{A}\|_F / \Delta(\mathcal{A})$，同时给出统一认证尺度 $r_0 \asymp \kappa(\mathcal{A})^{-1}$ 并量化全空间细分的环境维数指数瓶颈。
3. **超越低 Tucker 秩的维数无关全局隐式纤维降维（`prism.reduction`）**
   针对承受**任意稠密满秩对称扰动** $\|\mathcal{E}\|_F \le \varepsilon \le 3/40$ 的径向—活跃张量类 $P(X) = x_0\|X\|_2^2 + C(y) + \mathcal{E}X^3$，证明全部 $n - k - 1$ 个高维非活跃模态以不依赖环境维数 $n$ 的全局压缩常数唯一坍缩到光滑隐函数纤维 $w = \phi(z)$ 上：
   - **单份可复用二维有理证书**（构造耗时 `< 0.4 s`）一次性严格证明**所有环境维数 $n \ge 3$** 下无穷维满秩稠密三阶张量族精确具有 $K_{\mathbb{R}} = 5$ 或 $K_{\mathbb{R}} = 7$ 个非退化实特征方向；
   - 在最高 **$n = 256$** 维（逾 $1.67 \times 10^7$ 个张量元素）稠密扰动实例上，仅需 **$0.26\text{ s}$** 即可恢复全部实特征对代表（最大残差 $\le 4.34 \times 10^{-16}$）。

---

## 目录结构

```text
PRISM/
├── prism/                        # 核心 Python 算法包
│   ├── __init__.py               # 公共接口导出
│   ├── intervals.py              # 精确有理区间算术、外向舍入与区间 Krawczyk 算子
│   ├── atlas.py                  # 算法 1：通用实射影图册细分、跨图去重与独立证书重放验证器
│   └── reduction.py              # 算法 2：维数无关隐式纤维族认证器与高维稠密求解器
├── scripts/
│   ├── reproduce_all.py          # 一键复现论文表 1–4、JSON 证书与图 1 矢量图
│   ├── verify_math.py            # 10 组符号推导（SymPy）、约束寻优（SLSQP）与洁净室有理验证套件
│   └── build_paper.ps1           # 编译 latex/main.tex 并自动打包 arXiv 上传压缩包
├── latex/
│   ├── main.tex                  # 自包含英文预印本 LaTeX 源码（支持直传 arXiv / Overleaf）
│   └── figures/
│       └── prism_overview.pdf    # 论文矢量总览图（二维有理覆盖证书与维数扩展曲线）
├── pyproject.toml                # Python 包配置与依赖声明
└── LICENSE                       # MIT 开源协议
```

---

## 快速开始

### 1. 安装依赖

需要 Python $\ge 3.10$ 及 `numpy`、`scipy`、`sympy`、`matplotlib`：

```bash
pip install -e .
```

### 2. 运行数学定理核验与论文全量实验复现

```bash
# 运行 10 组独立符号、数值约束优化与有理区间核验套件
python scripts/verify_math.py

# 复现论文表 1–4（输出至 results/）并重新生成矢量图 latex/figures/prism_overview.pdf
python scripts/reproduce_all.py
```

### 3. Python 调用示例

```python
from fractions import Fraction
from prism import certify_general_tensor, certify_reduced_family

# 示例 1：认证含零特征值方向的二元三次齐次型 P(x1, x2) = 3 * x1 * x2^2 的全部实特征方向
res = certify_general_tensor(poly=[(Fraction(3), (1, 2))], n=2)
print(res["status"], res["distinct_directions"], res["replay_verified"])
# -> COMPLETE 3 True

# 示例 2：构造对所有维度 n >= 3 成立的五根稠密扰动族（||E||_F <= 10^-3）二维有理证书
cert = certify_reduced_family(c=Fraction(4, 5), eps=Fraction(1, 1000), seed_boxes=True, tightened=True)
print(cert["status"], cert["distinct_directions"], cert["checked_regions"])
# -> COMPLETE 5 1391
```

---

## 编译英文预印本与打包 arXiv

在 Windows PowerShell 中（需安装 TeX Live `pdflatex`）：

```powershell
.\scripts\build_paper.ps1
```

脚本会自动完成三轮 `pdflatex` 编译输出 `output/pdf/PRISM_Certified_Z_Eigenpairs.pdf`，并生成可直接上传 **arXiv** 或 **Overleaf** 的纯净源码包 `output/arxiv_submission.zip`。在 Linux / macOS 下可直接运行：

```bash
cd latex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

---

## 引用格式

```bibtex
@misc{prism2026,
  title   = {{PRISM}: Certified Computation of All Real {Z}-Eigenpairs of Symmetric Tensors via Projective Isolation and Implicit Fiber Reduction},
  author  = {Author Name},
  year    = {2026},
  note    = {Preprint}
}
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源发布。
