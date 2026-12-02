# PRISM：基于实射影隔离与隐式纤维降维的对称张量全实 Z-特征对认证计算

**PRISM (Projective Root Isolation with Submerged Modes)**

[English](README.md) | 简体中文

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Certificates-Exact%20Rational-crimson.svg)](prism/intervals.py)

---

## 研究背景与问题痛点

求高阶实对称张量 $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ 的**全部**实 Z-特征对时，现有方法往往难以同时兼顾**解集完备性**与**高维可扩展性**：局部迭代法（如偏移高阶幂法、球面牛顿法）单步计算快，但多次随机初始化仍无法证明没有遗漏实特征方向（尤其是鞍点和零特征值方向）；而全局代数方法（如半正定矩松弛 SDP、复同伦延拓法）虽能保证完备性，但在高维下需要追踪 $(m-1)^n$ 条复数路径或构造大规模矩矩阵，即便真实存在的实特征方向很少，维度升高后也难以计算。

**PRISM** 将该问题表述为实射影空间 $\mathbb{R}\mathrm{P}^{n-1}$ 上的认证求根问题：把“寻找候选解”与“证明全域无遗漏”分离，并在满足隐式结构条件时将高维非活跃坐标精确消去，从而降低全局认证所需的搜索维数。

![PRISM 总览图](assets/prism_overview.png)

> **图 1：** (a) 在 $[-B_*, B_*]^2$ 上构造的可复用二维有理覆盖证书，对所有环境维数 $n \ge 3$ 统一隔离出三阶扰动族（$c = 4/5$，$\varepsilon = 10^{-3}$）的全部 5 个实特征方向；(b) 全空间 $\mathbb{R}\mathrm{P}^{n-1}$ 细分与 PRISM 隐式纤维求解器在 $n \le 256$ 下的运行时间对比。

---

## 主要工作与贡献

1. **实射影求根隔离与全域完备性认证（`prism.atlas`）**
   建立不含特征值变量 $\lambda$ 和球面归一化约束的局部射影多项式残差方程，结合正交张量分块余项界与精确有理区间 Krawczyk 算子，统一处理局部极值、鞍点与非退化零特征值方向；当全部实特征方向非退化时，算法对任意阶、任意维输入有限步终止并输出可独立重放验证的覆盖证书。

2. **到实特征退化集合的闭式 Frobenius 距离与实谱条件数**
   推导出对称张量 $\mathcal{A}$ 到存在退化实特征方向张量集合的精确 Frobenius 距离公式：

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   据此定义实谱条件数 $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$，给出统一认证半径 $r_0$，并刻画了全空间细分在环境维数 $n$ 上的指数增长特性。

3. **不依赖低 Tucker 秩的维数无关全局隐式纤维降维（`prism.reduction`）**
   针对具有径向—活跃变量结构且包含任意稠密满秩对称扰动（$\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$）的张量类 $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$，证明全部 $n - k - 1$ 个高维非活跃坐标可唯一表示为 $k$ 个活跃变量的全局光滑隐函数 $w = \phi(z)$，且压缩常数不依赖环境维数 $n$，保持全部实特征方向及其非退化性一一对应。

4. **可复用的扰动族证书与高维稠密算例验证**
   通过单份二维有理区间证书（生成耗时 `< 0.4 s`），认证了在所有环境维数 $n \ge 3$ 下精确具有 5 个或 7 个实特征方向的三阶稠密扰动张量族；复用该二维证书后，在最高 $n = 256$ 维稠密扰动实例上以 `0.26 s` 完成了全部实特征对的数值恢复（最大残差 $\le 4.34 \times 10^{-16}$）。

| 方法路线 | 无遗漏完备性证书 | 覆盖鞍点与零特征值 | 避免 $(m-1)^n$ 复路径追踪 | 高维扩展性（结构化稠密输入） |
| --- | :---: | :---: | :---: | :---: |
| 多起点幂法 / 牛顿法 | 否 | 部分 | 是 | 单次快，但无完备性保证 |
| Jacobian SDP 矩松弛 | 是 | 是 | 是 | 矩矩阵规模随 $n$ 迅速增长 |
| 复张量同伦延拓 | 是 | 是 | 否 | 需追踪全部复特征类 |
| **PRISM** | **是** | **是** | **是** | **低维认证搜索 + $O(n^3)$ 纤维恢复** |

---

## 目录结构

```text
PRISM/
├── assets/
│   └── prism_overview.png        # README 概览配图
├── prism/                        # 核心 Python 包
│   ├── __init__.py               # 公共接口导出
│   ├── intervals.py              # 精确有理区间算术与 Krawczyk 算子
│   ├── atlas.py                  # 算法 1：通用实射影图册细分与独立证书重放验证
│   └── reduction.py              # 算法 2：隐式纤维族认证器与高维稠密求解器
├── scripts/
│   ├── reproduce_all.py          # 复现论文表 1–4、JSON 证书及配图
│   ├── verify_math.py            # 10 组符号（SymPy）、数值寻优（SLSQP）与有理区间核验脚本
│   └── build_paper.ps1           # 编译 latex/main.tex 并生成 arXiv 提交压缩包
├── latex/
│   ├── main.tex                  # 英文预印本 LaTeX 源码
│   └── figures/
│       └── prism_overview.pdf    # LaTeX 编译使用的矢量图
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

### 2. 运行定理核验与论文实验复现

```bash
# 运行 10 组独立符号、数值约束优化与有理区间测试
python scripts/verify_math.py

# 复现论文表 1–4（保存至 results/）并重新生成论文图
python scripts/reproduce_all.py
```

### 3. Python 调用示例

```python
from fractions import Fraction
from prism import certify_general_tensor, certify_reduced_family

# 1. 认证二元三次齐次型 P(x1, x2) = 3 * x1 * x2^2 的全部实特征方向（含零特征值方向）
res = certify_general_tensor(poly=[(Fraction(3), (1, 2))], n=2)
print(res["status"], res["distinct_directions"], res["replay_verified"])
# -> COMPLETE 3 True

# 2. 构造对所有 n >= 3 成立的五根稠密扰动族（eps = 10^-3）二维有理证书
cert = certify_reduced_family(c=Fraction(4, 5), eps=Fraction(1, 1000), seed_boxes=True, tightened=True)
print(cert["status"], cert["distinct_directions"], cert["checked_regions"])
# -> COMPLETE 5 1391
```

---

## 编译英文预印本

在 Windows PowerShell 中（需安装 TeX Live `pdflatex`）：

```powershell
.\scripts\build_paper.ps1
```

脚本会编译生成 `output/pdf/PRISM_Certified_Z_Eigenpairs.pdf`，并打包可直接用于 **arXiv** 或 **Overleaf** 的 `output/arxiv_submission.zip`。Linux 或 macOS 下可直接运行：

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
