# 高斯混合模型与EM算法知识文档

## 基于《Mathematics for Machine Learning》第11章

---

## 目录

1. [引言](#1-引言)
2. [高斯混合模型 (GMM)](#2-高斯混合模型-gmm)
3. [最大似然估计的困难](#3-最大似然估计的困难)
4. [潜变量视角](#4-潜变量视角)
5. [EM算法框架](#5-em算法框架)
6. [EM算法的收敛性证明](#6-em算法的收敛性证明)
7. [GMM vs K-means](#7-gmm-vs-k-means)
8. [应用场景](#8-应用场景)
9. [Python实现](#9-python实现)
10. [总结](#10-总结)

---

## 1. 引言

**高斯混合模型 (Gaussian Mixture Model, GMM)** 和 **期望最大化算法 (Expectation-Maximization, EM)** 是统计学和机器学习中最重要也最广泛使用的工具之一。

- **GMM** 是一种 **生成式模型**，通过加权求和多个高斯分布来近似复杂的数据分布
- **EM算法** 是用于 **含潜变量概率模型** 参数估计的通用框架

> 📚 **参考来源**: 《Mathematics for Machine Learning》第11章 - Density Estimation

---

## 2. 高斯混合模型 (GMM)

### 2.1 模型定义

**高斯混合模型**将数据 $x$ 的概率密度定义为 $K$ 个高斯分布的 **线性组合**：

$$
\boxed{p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)}
$$

其中：

| 参数 | 含义 | 约束 |
|------|------|------|
| $\pi_k$ | 第 $k$ 个成分的**混合系数**（mixing coefficient） | $\pi_k \geq 0, \quad \sum_{k=1}^{K} \pi_k = 1$ |
| $\mu_k$ | 第 $k$ 个成分的**均值向量** | $\mu_k \in \mathbb{R}^D$ |
| $\Sigma_k$ | 第 $k$ 个成分的**协方差矩阵** | $\Sigma_k \in \mathbb{R}^{D \times D}$, 正定 |

单高斯分布的概率密度函数为：

$$
\mathcal{N}(x \mid \mu, \Sigma) = \frac{1}{(2\pi)^{D/2} |\Sigma|^{1/2}} \exp\left(-\frac{1}{2}(x - \mu)^\top \Sigma^{-1}(x - \mu)\right)
$$

### 2.2 几何解释

```
         GMM分布示意图
              ↑
    密度      │    ● 成分1 (μ₁, Σ₁)
              │   ╱ ╲
              │  ╱   ╲
              │ ╱  ●   ╲  成分2 (μ₂, Σ₂)
              │╱   ╲   ╲╱
    ─────────┼──────────→ x
            ●μ₃    成分3 (μ₃, Σ₃)
```

GMM通过调整：
- **位置** ($\mu_k$)：控制每个成分的中心
- **形状** ($\Sigma_k$)：控制每个成分的协方差（方向和尺度）
- **权重** ($\pi_k$)：控制每个成分的贡献度

来拟合任意复杂的概率分布。

### 2.3 协方差矩阵的类型

在实际应用中，根据数据特点和计算需求，可以约束协方差矩阵的形式：

| 类型 | 自由度 | 特点 |
|------|--------|------|
| **完整协方差** (Full) | $D(D+1)/2$ | 最灵活，适用于所有方向相关性 |
| **对角协方差** (Diagonal) | $D$ | 限制为轴对齐，参数少 |
| **球形协方差** (Spherical) | $1$ | 所有方向相同，即 $\Sigma_k = \sigma_k^2 I$ |

---

## 3. 最大似然估计的困难

### 3.1 似然函数

对于 i.i.d. 数据集 $\mathcal{D} = \{x_1, x_2, \ldots, x_N\}$，GMM 的对数似然函数为：

$$
\log p(\mathcal{D} \mid \theta) = \sum_{n=1}^{N} \log \left( \sum_{k=1}^{K} \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k) \right)
$$

### 3.2 困难一：非凸优化问题

**问题**：对数似然函数关于参数 $\theta = \{\pi_k, \mu_k, \Sigma_k\}$ **非凸**。

- 存在**多个局部最优解**（spurious local maxima）
- 初始化对结果影响很大
- 不同的随机种子可能得到完全不同的结果

### 3.3 困难二：求和内部的对数（log-sum）

**关键困难**：对数函数作用于**求和项**上：

$$
\frac{\partial}{\partial \mu_j} \log \left( \sum_{k} \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k) \right) \neq \frac{\partial}{\partial \mu_j} \log \left( \pi_j \mathcal{N}(x_n \mid \mu_j, \Sigma_j) \right)
$$

**直接求导无法得到闭式解**。

具体来说，对于均值的梯度：

$$
\frac{\partial}{\partial \mu_j} \log p(x_n \mid \theta) = \frac{\sum_{k=1}^{K} \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k) \Sigma_k^{-1}(x_n - \mu_k)}{\sum_{k=1}^{K} \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}
$$

这仍然涉及所有 $K$ 个成分的贡献，**无法简化为独立优化每个成分**。

### 3.4 困难三：奇异性 (Singularity)

当某个高斯成分的均值恰好落在某个数据点上，且协方差趋于零时：

$$
\lim_{\Sigma_k \to 0} \mathcal{N}(x_n \mid \mu_k, \Sigma_k) \to \infty
$$

这会导致对数似然**发散到无穷大**。这是 MLE 的**退化解**。

> 💡 **解决方案**：使用正则化（如在协方差矩阵上加一个小常数 $\epsilon I$）或引入贝叶斯方法。

---

## 4. 潜变量视角

### 4.1 引入潜变量

为了解决上述困难，我们引入一个**离散的潜变量** (latent variable) $z \in \{1, 2, \ldots, K\}$。

**假设**：
- $z$ 服从**多项分布** (Multinomial)：$p(z_k = 1) = \pi_k$
- 给定 $z_k = 1$，$x$ 服从高斯分布：$p(x \mid z_k = 1) = \mathcal{N}(x \mid \mu_k, \Sigma_k)$

### 4.2 图模型表示

```
        GMM 的概率图模型
        
           z_k (离散潜变量)
              │
              ▼
    ┌─────────────────┐
    │   π_k (混合系数)  │
    └─────────────────┘
              │
              ▼
    ┌─────────────────┐
    │  p(z) = Mult(π)  │
    └─────────────────┘
              │
              ▼  (观测)
           x (D维)
```

等价于：

$$
p(x) = \sum_{k=1}^{K} p(z_k = 1) \cdot p(x \mid z_k = 1) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)
$$

### 4.3 后验概率（责任）

给定观测 $x$，潜变量 $z$ 的后验概率为：

$$
\boxed{\gamma(z_k) \equiv p(z_k = 1 \mid x) = \frac{\pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \mathcal{N}(x \mid \mu_j, \Sigma_j)}}
$$

这称为**后验混合权重**或**责任度** (responsibility)，表示第 $k$ 个成分对观测 $x$ 的"负责程度"。

### 4.4 Jensen 不等式

**Jensen 不等式**：对于凸函数 $\phi$：

$$
\phi\left(\sum_{k} \lambda_k x_k\right) \leq \sum_{k} \lambda_k \phi(x_k)
$$

其中 $\lambda_k \geq 0, \sum_k \lambda_k = 1$。

**在对数似然中的应用**：

$$
\log \sum_{k} \pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k) = \log \sum_{k} q(z_k) \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{q(z_k)}
$$

令 $q(z_k)$ 为任意分布，**应用 Jensen 不等式**（对数为凹函数，反向使用）：

$$
\log \sum_{k} q(z_k) \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{q(z_k)} \geq \sum_{k} q(z_k) \log \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{q(z_k)}
$$

取 $q(z_k) = \frac{\pi_k \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \mathcal{N}(x_n \mid \mu_j, \Sigma_j)} = \gamma(z_k)$，即得到**变分下界 (ELBO)**。

---

## 5. EM算法框架

### 5.1 算法概述

**EM算法**是一种迭代优化算法，通过在**潜变量空间**中操作来解决对数似然中 log-sum 的问题。

**核心思想**：
1. **E步** (Expectation)：固定当前参数 $\theta^{(t)}$，计算潜变量的后验分布
2. **M步** (Maximization)：固定后验分布，更新参数 $\theta^{(t+1)}$ 使期望似然最大化

### 5.2 目标函数：完整数据对数似然

**完整数据** $(x, z)$ 的对数似然：

$$
\log p(x, z \mid \theta) = \sum_{n=1}^{N} \sum_{k=1}^{K} z_{nk} \left[ \log \pi_k + \log \mathcal{N}(x_n \mid \mu_k, \Sigma_k) \right]
$$

其中 $z_{nk} \in \{0, 1\}$ 表示数据点 $n$ 属于第 $k$ 个成分。

### 5.3 E步（期望步）

**目标**：计算在当前参数 $\theta^{(t)}$ 下，完整数据对数似然关于潜变量后验的期望。

$$
Q(\theta, \theta^{(t)}) = \mathbb{E}_{z \sim p(z \mid x, \theta^{(t)})} [\log p(x, z \mid \theta)]
$$

**具体计算**：

由于 $z$ 是 one-hot 编码的离散变量：

$$
\boxed{r_{nk}^{(t)} = \mathbb{E}[z_{nk}] = p(z_k = 1 \mid x_n, \theta^{(t)}) = \frac{\pi_k^{(t)} \mathcal{N}(x_n \mid \mu_k^{(t)}, \Sigma_k^{(t)})}{\sum_{j=1}^{K} \pi_j^{(t)} \mathcal{N}(x_n \mid \mu_j^{(t)}, \Sigma_j^{(t)})}}
$$

这正是后验概率 $\gamma(z_{nk})$！

### 5.4 M步（最大化步）

**目标**：最大化 $Q(\theta, \theta^{(t)})$ 关于 $\theta$，即：

$$
\theta^{(t+1)} = \arg\max_{\theta} Q(\theta, \theta^{(t)})
$$

**对各参数求偏导并设为零**：

#### 5.4.1 更新混合系数 $\pi_k$

**约束**：$\sum_k \pi_k = 1$

使用拉格朗日乘子法：

$$
\mathcal{L} = \sum_{k} N_k \log \pi_k + \lambda \left( \sum_{k} \pi_k - 1 \right)
$$

其中 $N_k = \sum_{n} r_{nk}$ 是第 $k$ 个成分的"有效"数据点数量。

对 $\pi_k$ 求导并设为零：

$$
\frac{\partial \mathcal{L}}{\partial \pi_k} = \frac{N_k}{\pi_k} + \lambda = 0 \quad \Rightarrow \quad \pi_k = -\frac{N_k}{\lambda}
$$

利用约束 $\sum_k \pi_k = 1$：

$$
\sum_k \left(-\frac{N_k}{\lambda}\right) = 1 \quad \Rightarrow \quad \lambda = -N
$$

其中 $N = \sum_k N_k = \sum_{n,k} r_{nk} = N$（总数据量）。

因此：

$$
\boxed{\pi_k^{(t+1)} = \frac{N_k}{N} = \frac{\sum_{n=1}^{N} r_{nk}^{(t)}}{N}}
$$

#### 5.4.2 更新均值 $\mu_k$

对 $\mu_k$ 求偏导：

$$
\frac{\partial Q}{\partial \mu_k} = \sum_{n=1}^{N} r_{nk} \cdot \Sigma_k^{-1} (x_n - \mu_k) = 0
$$

整理得：

$$
\sum_{n=1}^{N} r_{nk} x_n = \mu_k \sum_{n=1}^{N} r_{nk}
$$

因此：

$$
\boxed{\mu_k^{(t+1)} = \frac{\sum_{n=1}^{N} r_{nk}^{(t)} x_n}{\sum_{n=1}^{N} r_{nk}^{(t)}} = \frac{\sum_{n=1}^{N} r_{nk}^{(t)} x_n}{N_k}}
$$

#### 5.4.3 更新协方差 $\Sigma_k$

使用高斯分布的对数似然：

$$
\log \mathcal{N}(x_n \mid \mu_k, \Sigma_k) = -\frac{D}{2}\log(2\pi) - \frac{1}{2}\log|\Sigma_k| - \frac{1}{2}(x_n - \mu_k)^\top \Sigma_k^{-1}(x_n - \mu_k)
$$

对 $\Sigma_k^{-1}$ 求导（或使用矩阵微积分）：

$$
\frac{\partial Q}{\partial \Sigma_k} = -\frac{1}{2} \sum_{n=1}^{N} r_{nk} \left[ \Sigma_k - (x_n - \mu_k)(x_n - \mu_k)^\top \right] = 0
$$

因此：

$$
\boxed{\Sigma_k^{(t+1)} = \frac{\sum_{n=1}^{N} r_{nk}^{(t)} (x_n - \mu_k^{(t+1)})(x_n - \mu_k^{(t+1)})^\top}{\sum_{n=1}^{N} r_{nk}^{(t)}} = \frac{1}{N_k} \sum_{n=1}^{N} r_{nk}^{(t)} (x_n - \mu_k^{(t+1)})(x_n - \mu_k^{(t+1)})^\top}
$$

> ⚠️ **注意**：协方差矩阵的更新**依赖于新的均值**，所以通常先更新均值，再更新协方差。

### 5.5 EM算法完整步骤

```
╔════════════════════════════════════════════════════════════════╗
║                    EM算法 for GMM                              ║
╠════════════════════════════════════════════════════════════════╣
║ 输入: 数据集 X, 成分数 K, 最大迭代数 T                          ║
║ 输出: 参数 θ = {π_k, μ_k, Σ_k}                                ║
╠════════════════════════════════════════════════════════════════╣
║ 1. 初始化:                                                     ║
║    - 随机初始化 π_k^{(0)}, μ_k^{(0)}, Σ_k^{(0)}               ║
║    - 或使用 K-means 结果初始化                                 ║
║                                                                ║
║ 2. 迭代 (t = 0, 1, 2, ..., T):                                ║
║                                                                ║
║    【E步】计算后验概率（责任度）:                               ║
║    ┌─────────────────────────────────────────────────────┐    ║
║    │ r_{nk}^{(t)} = p(z_k=1 | x_n, θ^{(t)})              │    ║
║    │         = π_k^{(t)} N(x_n | μ_k^{(t)}, Σ_k^{(t)})   │    ║
║    │         / Σ_j π_j^{(t)} N(x_n | μ_j^{(t)}, Σ_j^{(t)})│    ║
║    └─────────────────────────────────────────────────────┘    ║
║                                                                ║
║    【M步】更新参数:                                            ║
║    ┌─────────────────────────────────────────────────────┐    ║
║    │ N_k^{(t)} = Σ_n r_{nk}^{(t)}                         │    ║
║    │                                                           │    ║
║    │ π_k^{(t+1)} = N_k^{(t)} / N                            │    ║
║    │                                                           │    ║
║    │ μ_k^{(t+1)} = (Σ_n r_{nk}^{(t)} x_n) / N_k^{(t)}       │    ║
║    │                                                           │    ║
║    │ Σ_k^{(t+1)} = (Σ_n r_{nk}^{(t)} (x_n-μ_k)(x_n-μ_k)ᵀ)   │    ║
║    │             / N_k^{(t)}                                  │    ║
║    └─────────────────────────────────────────────────────┘    ║
║                                                                ║
║    【收敛检查】                                                 ║
║    - 计算对数似然 log p(X | θ) 或参数变化量                    ║
║    - 如果变化小于阈值 ε，停止迭代                              ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
```

---

## 6. EM算法的收敛性证明

### 6.1 证据下界 (Evidence Lower Bound, ELBO)

定义**完整数据对数似然**和**潜变量后验**之间的关系：

$$
\log p(x \mid \theta) = \log \frac{p(x, z \mid \theta)}{p(z \mid x, \theta)}
$$

对两边关于 $q(z)$ 求期望（$q(z)$ 为任意分布）：

$$
\log p(x \mid \theta) = \mathbb{E}_q[\log p(x, z \mid \theta)] - \mathbb{E}_q[\log q(z)] + \mathbb{E}_q\left[\log \frac{q(z)}{p(z \mid x, \theta)}\right]
$$

利用 KL 散度的定义 $KL(q \| p) = \mathbb{E}_q[\log \frac{q}{p}] \geq 0$，得到：

$$
\boxed{\log p(x \mid \theta) \geq \mathcal{L}(q, \theta) = \mathbb{E}_q[\log p(x, z \mid \theta)] - \mathbb{E}_q[\log q(z)]}
$$

其中 $\mathcal{L}(q, \theta)$ 就是 **ELBO**（证据下界）。

### 6.2 EM与ELBO的关系

在 EM 算法中：

- **E步**：固定 $\theta$，选择 $q(z) = p(z \mid x, \theta^{(t)})$ 使 $\mathcal{L}$ 最大
  - 此时 $KL(q \| p) = 0$，所以 $\log p(x \mid \theta) = \mathcal{L}(q, \theta)$
  - 这意味着我们**最大化下界**

- **M步**：固定 $q$，选择 $\theta$ 使 $\mathcal{L}$ 最大
  - $\theta^{(t+1)} = \arg\max_\theta \mathcal{L}(q^{(t)}, \theta)$

### 6.3 收敛性证明

**定理**：EM算法每一步迭代都会使对数似然**单调不减**，即：

$$
\log p(x \mid \theta^{(t+1)}) \geq \log p(x \mid \theta^{(t)})
$$

**证明**：

**第一步：E步**

设 $\theta^{(t)}$ 为当前参数，E步选择 $q^{(t)}(z) = p(z \mid x, \theta^{(t)})$。

由 ELBO 的定义：

$$
\mathcal{L}(q^{(t)}, \theta) = \log p(x \mid \theta) - KL(q^{(t)} \| p(\cdot \mid x, \theta))
$$

当 $q^{(t)} = p(\cdot \mid x, \theta^{(t)})$ 时，$KL = 0$，所以：

$$
\log p(x \mid \theta^{(t)}) = \mathcal{L}(q^{(t)}, \theta^{(t)})
$$

**第二步：M步**

M步选择 $\theta^{(t+1)}$ 最大化 $\mathcal{L}$：

$$
\theta^{(t+1)} = \arg\max_\theta \mathcal{L}(q^{(t)}, \theta)
$$

因此：

$$
\mathcal{L}(q^{(t)}, \theta^{(t+1)}) \geq \mathcal{L}(q^{(t)}, \theta^{(t)}) = \log p(x \mid \theta^{(t)})
$$

**第三步：连接ELBO与真实似然**

由 ELBO 的定义：

$$
\mathcal{L}(q^{(t)}, \theta) = \log p(x \mid \theta) - KL(q^{(t)} \| p(\cdot \mid x, \theta))
$$

因此：

$$
\log p(x \mid \theta^{(t+1)}) = \mathcal{L}(q^{(t)}, \theta^{(t+1)}) + KL(q^{(t)} \| p(\cdot \mid x, \theta^{(t+1)}))
$$

由于 $KL \geq 0$：

$$
\log p(x \mid \theta^{(t+1)}) \geq \mathcal{L}(q^{(t)}, \theta^{(t+1)}))
$$

**第四步：综合**

$$
\log p(x \mid \theta^{(t+1)}) \geq \mathcal{L}(q^{(t)}, \theta^{(t+1)})) \geq \mathcal{L}(q^{(t)}, \theta^{(t)})) = \log p(x \mid \theta^{(t)})
$$

$\blacksquare$

### 6.4 收敛性图示

```
        对数似然收敛图示
        
        log p(X|θ)
            │      ╭──────────────╮
            │     ╱                ╲
            │    ╱                  ╲
            │   ╱    ELBO_2          ╲
            │  ╱  ╭─────────────────╮ ╲
            │ ╱  ╱                    ╲ ╲
            │╱  ╱      ELBO_1           ╲ ╲
           ╱╱  ╱                           ╲ ╲
         ╱ │ ╱                               ╲
       ╱   │╱                                   ╲
     ╱     │    E步        M步      E步        │
    ───────┼─────────────────────────────────────────→ 迭代
          θ⁽ᵗ⁾    ↑       ↑      ↑         θ⁽ᵗ⁺¹⁾
                  E步    M步   E步
                  
    真实对数似然 ≥ ELBO
    每次EM迭代使真实对数似然单调不减
```

---

## 7. GMM vs K-means

### 7.1 对比总览

| 特性 | GMM | K-means |
|------|-----|---------|
| **分配方式** | 软分配 (Soft) | 硬分配 (Hard) |
| **距离度量** | 马氏距离 (Mahalanobis) | 欧氏距离 (Euclidean) |
| **簇形状** | 椭圆形（可旋转） | 球形（圆形） |
| **参数** | $\pi_k, \mu_k, \Sigma_k$ | 仅 $\mu_k$ |
| **收敛速度** | 通常较慢 | 较快 |
| **输出** | 后验概率 + 参数 | 仅簇标签 |
| **初始化敏感度** | 高 | 高 |
| **概率解释** | ✅ 有 | ❌ 无 |

### 7.2 K-means 作为 GMM 的特例

K-means 可以看作 GMM 的**极限情况**：

$$
\text{GMM} \xrightarrow{\Sigma_k \to \sigma^2 I, \; \pi_k = 1/K} \text{K-means}
$$

当所有协方差矩阵相同且趋于无穷小时：

$$
\lim_{\sigma^2 \to 0} \mathcal{N}(x \mid \mu_k, \sigma^2 I) = \delta(x - \mu_k)
$$

后验概率变为：

$$
r_{nk} = \begin{cases}
1 & \text{if } k = \arg\min_j \|x_n - \mu_j\|^2 \\
0 & \text{otherwise}
\end{cases}
$$

这就是 **硬分配**！

### 7.3 几何解释

```
           K-means                          GMM
        
      (球形簇，仅均值)               (椭圆形簇，全参数)
    
         ╭─╮                               ╭─╮
        ╱   ╲         ·                   ╱   ╲     ·
       │  ●  │       ·                   │  ●  │     ·
        ╲   ╱       ·                    ╲ ●●●●╱   · ·
         ╰─╯       ·                      ╰─╯   · ·
       圆形边界                        椭圆形边界
       硬分配                         软分配 (概率)
```

### 7.4 软分配 vs 硬分配

**软分配 (Soft Assignment)**：
```python
# GMM: 每个点属于每个簇的概率
r_nk = π_k * N(x_n | μ_k, Σ_k) / Σ_j π_j * N(x_n | μ_j, Σ_j)
# 结果: [0.1, 0.7, 0.2] 表示点n属于各簇的概率
```

**硬分配 (Hard Assignment)**：
```python
# K-means: 每个点只属于一个簇
k = argmax_k ||x_n - μ_k||²
# 结果: k = 2 (整数索引)
```

---

## 8. 应用场景

### 8.1 聚类 (Clustering)

**应用**：对无标签数据进行聚类分析

**优势**：
- 提供**软聚类**，给出每个点属于各簇的概率
- 簇可以是**椭圆形**，适应任意形状的数据分布
- 可以估计每个簇的**大小和形状**

**示例代码**：
```python
from sklearn.mixture import GaussianMixture
import numpy as np

# 生成数据
np.random.seed(42)
X1 = np.random.multivariate_normal([0, 0], [[1, 0.5],