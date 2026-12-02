# PRISM：基于实射影实根隔离与隐式子流形映射的对称张量全实 Z-特征对求解

**PRISM (Projective Root Isolation and Submanifold Mapping)**

[English](README.md) | 简体中文

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Lean 4.36](https://img.shields.io/badge/Lean%204-v4.36.0%20Verified-0d9488.svg)](lean/)
[![Arithmetic: Exact Rational](https://img.shields.io/badge/Validated%20Numerics-Exact%20Rational%20%E2%84%9A-crimson.svg)](prism/intervals.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 问题背景

计算高阶实对称张量 $\mathcal{A} \in \mathrm{Sym}^m(\mathbb{R}^n)$ 的**全部**实 Z-特征对时，现有数值方法面临**解集完备性**与**高维计算规模**之间的固有矛盾：局部球面迭代法（如偏移高阶幂法、黎曼牛顿法）单次求解快，但多次随机初值重启仍无法从数学上保证没有遗漏鞍点或窄吸引域极值；而全局代数求解方法（如 Jacobian 半正定矩松弛、复同伦延拓法）虽然具备完备性，但在高维下需要追踪 $(m-1)^n$ 个复特征类或构造高维矩矩阵，即便真实存在的实特征方向很少，随维数增大也会迅速超出计算上限。

**PRISM** 采用实射影空间 $\mathbb{R}\mathrm{P}^{n-1}$ 上的**精度保证计算（Validated Numerics）与实根完全隔离（Complete Real Root Isolation）**路线：将候选近似解生成与严格区间存在唯一性验证解耦，并在满足隐函数压缩条件时将高维非活跃变量全局映射为低维活跃变量的光滑隐式子流形，从而消去高维空间的网格细分。

![PRISM 结果总览](assets/prism_overview.png)

> **图 1.** **(a)** 球面目标等值线景观、零残差曲线 $R_{0,1}(z)=0$ 与 $R_{0,2}(z)=0$、自适应无根排除网格以及 Krawczyk 区间验证框，完整隔离出 $c = 4/5$ 时的全部 5 个实驻点方向（2 个严格局部极大值、2 个鞍点、1 个基准模态）。 **(b)** 鞍点处 Krawczyk 验证框局部放大图：不同高维（$n \in \{16, 64, 128\}$）满秩稠密随机对称扰动（$\Vert \mathcal{E} \Vert_F \le 10^{-3}$）下的真实鞍点全部严格落在同一个预验证二维区间框内。 **(c)** 全空间 $\mathbb{R}\mathrm{P}^{n-1}$ 实根隔离与 PRISM 隐式约化求解在 $n = 3 \to 256$ 下的运行耗时对比。

---

## 主要理论与实验结果

1. **实射影空间中的实根完全隔离（`prism.atlas`）**
   在不除以特征值 $\lambda$ 的前提下建立消去特征值与单位球面约束的局部射影多项式残差系统，结合正交张量分块能量余项界、区间 Krawczyk 存在唯一性验证与秩一正交投影矩阵包络分离，统一隔离局部极大值、局部极小值、鞍点及非退化零特征值方向；当全部实特征方向非退化时，算法对任意阶、任意维张量有限步终止。

2. **到实特征退化轨迹的闭式 Frobenius 距离公式（`lean/PrismFormal/DegeneracyDistance.lean`）**
   推导出任意实对称张量 $\mathcal{A}$ 到存在退化实特征方向的病态张量轨迹的精确 Frobenius 距离：

$$
\Delta(\mathcal{A})^2 = \min_{\Vert u \Vert_2 = 1} \left[ m \Vert g_{\mathcal{A}}(u) \Vert_2^2 + \frac{m}{3m - 2} \sigma_{\min}(H_{\mathcal{A}}(u))^2 \right]
$$

   据此给出尺度不变的实谱条件数 $\kappa(\mathcal{A}) = \Vert \mathcal{A} \Vert_F / \Delta(\mathcal{A})$ 与统一验证半径 $r_0$，并定量刻画了全维实空间细分的 $(n-1)$ 维指数复杂度下界。

3. **超越低 Tucker 秩的维数无关全局隐函数约化（`prism.reduction`, `lean/PrismFormal/ImplicitFiber.lean`）**
   针对含任意满多线性秩稠密对称扰动（$\Vert \mathcal{E} \Vert_F \le \varepsilon \le 3/40$）的三阶张量族 $P(X) = x_0 \Vert X \Vert_2^2 + C(y) + \mathcal{E} X^3$，证明全部 $n - k - 1$ 个非活跃坐标在全空间上唯一表示为 $k$ 个活跃变量的光滑隐函数 $w = \phi(z)$，其压缩常数与环境维数 $n$ 完全无关（并推广至任意奇数高阶 $m \ge 3$，$\varepsilon \le \frac{1}{4m(m-1)}$）。

4. **一致扰动球计算机辅助证明与最高 256 维稠密算例（`results/`）**
   利用精确有理区间算术，单份二维区间覆盖包络（耗时 `< 0.4 s`）严格证明了**对所有环境维数 $n \ge 3$**，满足 $\Vert \mathcal{E} \Vert_F \le 10^{-3}$ 的整族满秩稠密三阶张量恒精确具有 $K_{\mathbb{R}} = 5$（$c = 4/5$）或 $K_{\mathbb{R}} = 7$（$c = 11/10$）个非退化实特征方向，并在最高 $n = 256$ 维稠密扰动实例上以 `0.26 s` 恢复全部实特征对（最大残差 $\le 4.34 \times 10^{-16}$）。

---

## 核心实验数据汇总（完整文件见 `results/`）

仓库 [`results/`](results/) 目录完整保存了所有算例的有理区间包络、运行时间与复核结果：

### 1. 对所有维度 $n \ge 3$ 成立的一致扰动球验证结果（[`table2_family_certificates.json`](results/table2_family_certificates.json)）

| 核参数 $c$ | 扰动范数上界 $\varepsilon$ | 紧化误差界 | 隔离实方向数 $K_{\mathbb{R}}$ | 检查区间盒数 | 验证耗时 (s) | 状态 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4/5` | `1e-4` | 否 | 5 | 1,397 | 0.5815 | `COMPLETE` |
| `4/5` | `1e-3` | 是 | 5 | 1,391 | 0.2408 | `COMPLETE` |
| `11/10` | `1e-4` | 否 | 7 | 1,979 | 0.8473 | `COMPLETE` |
| `11/10` | `1e-3` | 是 | 7 | 2,175 | 0.3901 | `COMPLETE` |

### 2. 高维满秩稠密实例（[`table3_highdim_dense.json`](results/table3_highdim_dense.json)）与同输入全空间消融（[`table4_ablation.json`](results/table4_ablation.json)）

| 环境维数 $n$ | 张量元素数 $n^3$ | 全空间 $\mathbb{R}\mathrm{P}^{n-1}$ 隔离耗时 (s) | PRISM 隐式约化求解耗时 (s) | 隔离实方向数 $K_{\mathbb{R}}$ | 最大 Z-特征残差 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | 27 | 0.3527（235 盒） | 0.0020 | 5 | $\le 4.4 \times 10^{-16}$ |
| 4 | 64 | 2.4383（674 盒） | 0.0025 | 5 | $\le 4.4 \times 10^{-16}$ |
| 5 | 125 | 17.5171（2,283 盒） | 0.0029 | 5 | $\le 4.4 \times 10^{-16}$ |
| 64 | 262,144 | — | 0.0049 | 5 | $3.51 \times 10^{-16}$ |
| 128 | 2,097,152 | — | 0.0240 | 5 | $2.78 \times 10^{-16}$ |
| **256** | **16,777,216** | — | **0.2615** | **5** | **$4.34 \times 10^{-16}$** |

---

## 仓库目录说明

| 路径 | 内容说明 |
| :--- | :--- |
| [`prism/`](prism/) | 核心 Python 库：精确有理区间算术与 Krawczyk 验证（`intervals.py`）、通用 $\mathbb{R}\mathrm{P}^{n-1}$ 实根隔离与复核（`atlas.py`）、全局隐函数约化与高维求解器（`reduction.py`） |
| [`lean/`](lean/) | **Lean 4 + Mathlib (`v4.36.0`)** 机器检验形式化证明：涵盖命题 3.1、引理 3.2、定理 6.1、定理 6.2、定理 7.2（基于 `ContractingWith` 的全局不动点唯一性与后验误差界）及附录 A（零 `sorry`） |
| [`results/`](results/) | 论文全部基准算例、一致扰动球验证框、$n=16\dots 256$ 高维稠密实例及同输入消融的完整 JSON 结果 |
| [`scripts/`](scripts/) | [`reproduce_all.py`](scripts/reproduce_all.py)（复现 `results/` 全部数据表及图 1）与 [`verify_math.py`](scripts/verify_math.py)（10 组符号与数值寻优交叉测试） |

---

## 复现实验结果与形式化证明

### 1. 运行 Python 数值与有理区间验证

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
