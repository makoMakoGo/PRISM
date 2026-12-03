# PRISM：基于实射影实根隔离与隐式子流形映射的对称张量全实 Z-特征对求解

**PRISM (Projective Root Isolation and Submanifold Mapping)**

[English](README.md) | 简体中文

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Lean 4.36](https://img.shields.io/badge/Lean%204-v4.36.0%20Verified-0d9488.svg)](lean/)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Validated%20Numerics-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 问题背景

计算高阶实对称张量 $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ 的**全部**实 Z-特征对时，现有数值方法面临**解集完备性**与**高维计算规模**之间的固有矛盾：局部球面迭代法（如偏移高阶幂法、黎曼牛顿法）单次求解快，但多次随机初值重启仍无法从数学上保证没有遗漏鞍点或窄吸引域极值；而全局代数求解方法——序列 Jacobian 半正定矩松弛与复同伦延拓法——虽然具备完备性基础，但在高维下需要构造 $\binom{n+2N}{2N}$ 维矩矩阵或追踪 $N_{m,n} = ((m-1)^n - 1)/(m-2)$ 条复特征路径，即便真实存在的实特征方向很少，随维数增大也会迅速超出计算上限。

**PRISM** 采用实射影空间 $\mathbb{R}\mathrm{P}^{n-1}$ 上的**精度保证计算（Validated Numerics）与实根完全隔离（Complete Real Root Isolation）**路线：将候选近似解生成与严格全局区间存在唯一性验证解耦，并在满足隐函数压缩条件时将高维非活跃变量全局映射为低维活跃变量的光滑隐式子流形，从而消去高维空间的网格细分。

![PRISM 结果总览](assets/prism_overview.png)

> **图 1.** **(a)** 球面目标等值线景观、零残差曲线 $R_{0,1}(z)=0$ 与 $R_{0,2}(z)=0$、自适应无根排除网格以及 Krawczyk 区间验证框，完整隔离出 $c = 4/5$ 时的全部 5 个实驻点方向（2 个严格局部极大值、2 个鞍点、1 个基准模态）。 **(b)** 鞍点处 Krawczyk 验证框局部放大图：不同高维（$n \in \{16, 64, 128\}$）满秩稠密随机对称扰动（$\Vert \mathcal{E} \Vert_F \le 10^{-3}$）下的真实鞍点全部严格落在同一个预验证二维区间框内。 **(c)** 单线程下 PRISM 隐式纤维求解器与全空间 $\mathbb{R}\mathrm{P}^{n-1}$ 实根隔离、序列 Jacobian SDP 松弛、复同伦延拓（$2^n - 1$ 条路径）在 $n = 3 \to 256$ 上的运行耗时扩展对比。

---

## 主要理论与实验结果

1. **实射影空间中的实根完全隔离（`prism.atlas`）**
   在不除以特征值 $\lambda$ 的前提下建立消去特征值与单位球面约束的局部射影多项式残差系统，结合正交张量分块能量余项界、区间 Krawczyk 存在唯一性验证与秩一正交投影矩阵包络分离，统一隔离局部极大值、局部极小值、鞍点、等特征值多特征方向及非退化零特征值方向；当全部实特征方向非退化时，算法对任意阶、任意维张量有限步终止。

2. **到实特征退化轨迹的闭式 Frobenius 距离公式（`lean/PrismFormal/DegeneracyDistance.lean`）**
   推导出任意实对称张量 $\mathcal{A}$ 到存在退化实特征方向的病态张量轨迹的精确 Frobenius 距离：

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   据此给出尺度不变的实谱条件数 $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$ 与统一验证半径 $r_0$，并定量刻画了全维实空间细分的 $(n-1)$ 维指数复杂度下界。

3. **超越低 Tucker 秩的维数无关全局隐函数纤维约化（`prism.reduction`, `lean/PrismFormal/ImplicitFiber.lean`）**
   针对带主导径向载波并承受任意满多线性秩稠密对称扰动（$\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$）的三阶张量族 $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$，证明全部 $n - k - 1$ 个非活跃坐标在全空间上唯一表示为 $k$ 个活跃变量的光滑隐函数 $w = \phi(z)$，其压缩常数与环境维数 $n$ 完全无关（并推广至任意奇数高阶 $m \ge 3$，$\varepsilon \le \frac{1}{4m(m-1)}$）。

4. **跨范式基线对比、一致扰动球计算机辅助证明与 256 维稠密算例（`prism.baselines`, `results/`）**
   在 13 个经典文献与多模态基准算例以及高维扰动族上与**序列 Jacobian 半正定矩松弛**（Cui–Dai–Nie 2014）和**复同伦延拓 + Krawczyk 后验认证**（Chen–Han–Zhou 2016；Breiding–Rose–Timme 2023）进行了系统同输入实测对比；单份二维精确有理区间包络（`< 0.36 s`）严格证明了**对所有环境维数 $n \ge 3$**，满足 $\Vert \mathcal{E} \Vert_F \le 10^{-3}$ 的整族满秩稠密三阶张量恒精确具有 $K_{\mathbb{R}} = 5$（$c = 4/5$）或 $K_{\mathbb{R}} = 7$（$c = 11/10$）个非退化实特征方向，并在最高 $n = 256$ 维稠密扰动实例上以 `0.44 s` 恢复全部实特征对（最大残差 $\le 4.34 \times 10^{-16}$）。

---

## 核心实验数据汇总（完整文件见 `results/`）

仓库 [`results/`](results/) 目录完整保存了所有算例的有理区间包络、基线对比耗时与复核结果：

### 1. 经典文献算例与多模态三方横向对比（[`table1_general_benchmarks.json`](results/table1_general_benchmarks.json)）

| 基准多项式 $P(x)$ | `(m, n)` | 理论 $K_{\mathbb{R}} / L_{\mathbb{R}}$ | PRISM 全空间完全隔离 | 复同伦 + 后验认证 | 序列 Jacobian SDP (Cui–Dai–Nie) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $P_{4/5}(x)$ | `(3, 3)` | `5 / 6` | **5** (`0.186 s`, 307 盒) | 5 (`0.019 s`, 7 路径) | 6 特征值 / 5 方向 (`0.575 s`) |
| $\sum_{i=1}^4 x_i^3$ | `(3, 4)` | `15 / 8` | **15** (`0.933 s`, 1,556 盒) | 15 (`0.056 s`, 15 路径) | 2 特征值 / 4 方向 (`6.735 s`)* |
| $Q_{\mathrm{diag}}$ (Cui–Dai–Nie Ex. 4.1) | `(4, 3)` | `13 / 7` | **13** (`0.172 s`, 317 盒) | 13 (`0.029 s`, 13 路径) | 7 特征值 / 13 方向 (`8.630 s`) |
| $Q_{1/2}$ (Cui–Dai–Nie Ex. 4.3) | `(4, 3)` | `13 / 8` | **13** (`0.349 s`, 393 盒) | 13 (`0.056 s`, 13 路径) | 8 特征值 / 13 方向 (`11.989 s`) |
| $\mathcal{A}_{\mathrm{KR}}$ (Kolda–Mayo Ex. 3.5) | `(4, 3)` | `11 / 11` | **11** (`2.314 s`, 1,103 盒) | 11 (`0.106 s`, 13 路径) | 11 特征值 / 11 方向 (`12.515 s`) |
| $3x_1 x_2^2$（含 $\lambda=0$ 方向） | `(3, 2)` | `3 / 3` | **3** (`0.006 s`, 18 盒) | 3 (`0.007 s`, 3 路径) | 3 特征值 / 3 方向 (`0.047 s`) |

*\*高对称中间特征值对应 12 个单位特征向量，在中等松弛阶数下超出 GNS 矩子矩阵秩容量上限。*

### 2. 对所有维度 $n \ge 3$ 成立的一致扰动球验证结果（[`table2_family_certificates.json`](results/table2_family_certificates.json)）

| 核参数 $c$ | 扰动范数上界 $\varepsilon$ | 紧化误差界 | 隔离实方向数 $K_{\mathbb{R}}$ | 检查区间盒数 | 验证耗时 (s) | 状态 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4/5` | `1e-4` | 否 | 5 | 1,397 | 0.5417 | `COMPLETE` |
| `4/5` | `1e-3` | 是 | 5 | 1,391 | 0.2352 | `COMPLETE` |
| `11/10` | `1e-4` | 否 | 7 | 1,979 | 0.7951 | `COMPLETE` |
| `11/10` | `1e-3` | 是 | 7 | 2,175 | 0.3513 | `COMPLETE` |

### 3. 四种全局求解范式随维数扩展对比（[`table3_highdim_dense.json`](results/table3_highdim_dense.json), [`table4_ablation.json`](results/table4_ablation.json)）

| 环境维数 $n$ | 复特征路径数 $2^n - 1$ | PRISM 全空间 (s) | Jacobian SDP (s) | 复同伦追踪耗时 (s) | PRISM 隐式纤维求解 (s) | 完全隔离 $K_{\mathbb{R}}$ / 最大残差 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 7 | 0.309 | 0.455 (`3/5` 方向) | 0.009 (`7/7`) | **0.0020** | **5 / 5** ($\le 3.4 \times 10^{-16}$) |
| 5 | 31 | 17.191 | 17.419 (`3/5` 方向) | 0.034 (`31/31`) | **0.0031** | **5 / 5** ($\le 3.4 \times 10^{-16}$) |
| 6 | 63 | `> 35 s` | `> 35 s` (`2/5` 方向) | 0.092 (`63/63`) | **0.0030** | **5 / 5** ($\le 5.2 \times 10^{-16}$) |
| 12 | 4,095 | — | 规模受限 | 11.424 (`4078/4095`) | **0.0029** | **5 / 5** ($\le 4.2 \times 10^{-16}$) |
| 14 | 16,383 | — | 规模受限 | `> 35 s`（超时） | **0.0030** | **5 / 5** ($\le 5.2 \times 10^{-16}$) |
| 64 | $\approx 1.8 \times 10^{19}$ | — | — | — | **0.0050** | **5 / 5** ($3.51 \times 10^{-16}$) |
| 128 | $\approx 3.4 \times 10^{38}$ | — | — | — | **0.0313** | **5 / 5** ($2.78 \times 10^{-16}$) |
| **256** | **$\approx 1.16 \times 10^{77}$** | — | — | — | **0.4410** | **5 / 5** (**$4.34 \times 10^{-16}$**) |

---

## 仓库目录说明

| 路径 | 内容说明 |
| :--- | :--- |
| [`prism/`](prism/) | 核心 Python 库：精确有理区间算术与 Krawczyk 验证（`intervals.py`）、通用 $\mathbb{R}\mathrm{P}^{n-1}$ 实根隔离与复核（`atlas.py`）、全局隐函数纤维约化与高维求解器（`reduction.py`）、复同伦与序列 Jacobian SDP 对比基线（`baselines.py`） |
| [`lean/`](lean/) | **Lean 4 + Mathlib (`v4.36.0`)** 机器检验形式化证明：涵盖命题 3.1、引理 3.2、定理 6.1、定理 6.2、定理 7.2（基于 `ContractingWith` 的全局不动点唯一性与后验误差界）及附录 A（零 `sorry`） |
| [`results/`](results/) | 论文全部基准算例、外部基线对比、一致扰动球验证框、$n=16\dots 256$ 高维稠密实例及四方维数扩展对比的完整 JSON 结果 |
| [`scripts/`](scripts/) | [`reproduce_all.py`](scripts/reproduce_all.py)（复现 `results/` 全部数据表及图 1）与 [`verify_math.py`](scripts/verify_math.py)（10 组符号与数值寻优交叉测试） |

---

## 复现实验结果与形式化证明

### 1. 运行 Python 精度保证计算与基线对比

```bash
pip install -e .

# 运行 10 组符号推导（SymPy）、全对称张量约束寻优（SLSQP）与有理区间校验
python scripts/verify_math.py

# 重新生成 results/ 下的全部 JSON 实验结果与 assets/prism_overview.png
python scripts/reproduce_all.py
```

### 2. 编译检验 Lean 4 形式化证明（`leanprover/lean4:v4.36.0`）

```bash
cd lean
lake exe cache get
lake build
```

各模块形式化定理与论文命题的逐一对应表见 [`lean/README.md`](lean/README.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源发布。
