# 主成分分析(PCA)数学原理详解

## 基于《Mathematics for Machine Learning》第10章

---

## 目录

1. [问题设置：在低维子空间中最大化方差](#1-问题设置在低维子空间中最大化方差)
2. [最大方差视角](#2-最大方差视角)
3. [最小重构误差视角](#3-最小重构误差视角)
4. [算法步骤与完整推导](#4-算法步骤与完整推导)
5. [高维PCA技巧](#5-高维pca技巧)
6. [潜变量视角：概率PCA](#6-潜变量视角概率pca)
7. [与SVD的关系](#7-与svd的关系)
8. [Python实现](#8-python实现)

---

## 1. 问题设置：在低维子空间中最大化方差

### 1.1 问题背景

在许多机器学习应用中，我们面临**维度灾难**问题。当数据的特征维度 $d$ 很大时：
- 计算成本呈指数增长
- 存储需求急剧增加
- 许多学习算法容易过拟合

**主成分分析(PCA)** 是一种经典的**无监督降维**技术，旨在找到一个低维子空间，使得数据在该子空间上的投影能够保留尽可能多的信息。

### 1.2 数学形式化

给定数据中心化后的数据矩阵：
$$\tilde{X} \in \mathbb{R}^{n \times d}, \quad \tilde{X} = \begin{bmatrix} \tilde{x}_1^\top \\ \tilde{x}_2^\top \\ \vdots \\ \tilde{x}_n^\top \end{bmatrix}$$

其中 $n$ 是样本数量，$d$ 是原始特征维度。

**目标**：寻找一个 $d \times k$ 的投影矩阵 $U_k$，将数据投影到 $k$ 维子空间 $(k \ll d)$，使得投影后的数据具有最大的方差。

投影后的数据为：
$$\tilde{X}_{\text{proj}} = \tilde{X} U_k \in \mathbb{R}^{n \times k}$$

### 1.3 核心思想

```
原始数据空间 R^d
        │
        ▼
   ┌─────────┐
   │ 投影到   │ ────▶ 低维子空间 R^k (k << d)
   │ k 维子空间│
   └─────────┘
        │
        ▼
   最大化投影方差 / 最小化重构误差
```

---

## 2. 最大方差视角

### 2.1 数据中心化

数据中心化是PCA的第一步，目的是移除均值的影响：

$$\tilde{x}_i = x_i - \bar{x}, \quad \bar{x} = \frac{1}{n}\sum_{i=1}^{n}x_i$$

矩阵形式：
$$\tilde{X} = X - \mathbf{1}_n \bar{x}^\top$$

其中 $\mathbf{1}_n = (1, 1, \ldots, 1)^\top \in \mathbb{R}^n$。

### 2.2 协方差矩阵

数据的**协方差矩阵**定义为：

$$S = \frac{1}{n}\tilde{X}^\top \tilde{X} \in \mathbb{R}^{d \times d}$$

展开形式：
$$S_{ij} = \frac{1}{n}\sum_{m=1}^{n}\tilde{x}_{mi}\tilde{x}_{mj} = \text{Cov}(X_i, X_j)$$

**关键性质**：
- $S$ 是**对称半正定矩阵**
- $S$ 的特征值 $\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_d \geq 0$
- $S$ 可以特征分解：$S = V \Lambda V^\top$，其中 $V$ 是正交特征向量矩阵

### 2.3 投影方差的计算

考虑投影到单位向量 $u \in \mathbb{R}^d$ 方向上（假设 $\|u\|_2 = 1$）：

投影后的数据：$z_i = \tilde{x}_i^\top u$

投影方差：
$$\text{Var}(z) = \frac{1}{n}\sum_{i=1}^{n}(z_i - \bar{z})^2$$

由于数据中心化，$\bar{z} = \frac{1}{n}\sum_{i=1}^{n}\tilde{x}_i^\top u = \left(\frac{1}{n}\sum_{i=1}^{n}\tilde{x}_i\right)^\top u = 0$

因此：
$$\text{Var}(z) = \frac{1}{n}\sum_{i=1}^{n}(\tilde{x}_i^\top u)^2 = \frac{1}{n}u^\top \tilde{X}^\top \tilde{X} u = u^\top S u$$

### 2.4 最大化投影方差

我们希望找到单位向量 $u$ 最大化 $u^\top S u$，约束条件为 $\|u\|_2 = 1$。

使用**拉格朗日乘数法**：

$$\mathcal{L}(u, \lambda) = u^\top S u - \lambda(u^\top u - 1)$$

对 $u$ 求偏导并设为零：
$$\frac{\partial \mathcal{L}}{\partial u} = 2Su - 2\lambda u = 0$$

得到**特征方程**：
$$Su = \lambda u$$

这意味着 $u$ 是协方差矩阵 $S$ 的**特征向量**，而 $u^\top S u = \lambda$。

由于我们最大化 $u^\top S u$，我们应选择**最大特征值**对应的特征向量。

### 2.5 主成分的几何解释

```
                    S 的特征向量
                         │
            λ₁ (最大) ──▶ v₁
            λ₂        ──▶ v₂  
            λ₃        ──▶ v₃
             ⋮         ⋮
            λ_d       ──▶ v_d

第一主成分：v₁ (最大方差方向)
第二主成分：v₂ (次大方差方向，与 v₁ 正交)
...
```

### 2.6 多维投影

对于投影到 $k$ 维子空间，我们寻找 $k$ 个正交的单位向量 $u_1, u_2, \ldots, u_k$。

目标函数：
$$\max_{U_k^\top U_k = I_k} \text{tr}(U_k^\top S U_k)$$

使用拉格朗日乘数法可得：
$$S U_k = U_k \Lambda_k$$

其中 $\Lambda_k = \text{diag}(\lambda_1, \ldots, \lambda_k)$ 是前 $k$ 个最大特征值。

**结论**：$U_k$ 的列就是 $S$ 的前 $k$ 个特征向量。

---

## 3. 最小重构误差视角

### 3.1 重构误差的定义

给定投影矩阵 $U_k \in \mathbb{R}^{d \times k}$，数据点 $\tilde{x}_i$ 在该子空间上的投影为：
$$c_i = U_k^\top \tilde{x}_i \in \mathbb{R}^k$$

重构的数据点为：
$$\hat{x}_i = U_k c_i = U_k U_k^\top \tilde{x}_i$$

**重构误差**（平方和）：
$$\mathcal{E}(U_k) = \sum_{i=1}^{n}\|\tilde{x}_i - \hat{x}_i\|_2^2 = \sum_{i=1}^{n}\|\tilde{x}_i - U_k U_k^\top \tilde{x}_i\|_2^2$$

### 3.2 误差的矩阵形式

定义投影矩阵 $P_k = U_k U_k^\top \in \mathbb{R}^{d \times d}$，这是一个**幂等矩阵**：$P_k^2 = P_k$。

重构误差：
$$\mathcal{E} = \|\tilde{X} - \tilde{X} P_k\|_F^2 = \|(I - P_k)\tilde{X}\|_F^2$$

其中 $\|\cdot\|_F$ 是 Frobenius 范数。

展开：
$$\mathcal{E} = \text{tr}((I - P_k)\tilde{X}^\top \tilde{X}(I - P_k)) = \text{tr}((I - P_k) S (I - P_k))$$

利用 $P_k$ 的对称性和幂等性：
$$\mathcal{E} = \text{tr}(S) - \text{tr}(P_k S P_k) = \text{tr}(S) - \text{tr}(U_k^\top S U_k)$$

### 3.3 最小化重构误差

最小化重构误差等价于最大化 $\text{tr}(U_k^\top S U_k)$，这与最大方差视角完全一致！

$$\min_{U_k^\top U_k = I} \mathcal{E} \iff \max_{U_k^\top U_k = I} \text{tr}(U_k^\top S U_k)$$

### 3.4 投影误差与特征值的关系

假设 $U_k$ 由 $S$ 的前 $k$ 个特征向量组成：
$$S = V \Lambda V^\top = \sum_{i=1}^{d} \lambda_i v_i v_i^\top$$

投影误差：
$$\mathcal{E}^* = \sum_{i=k+1}^{d} \lambda_i$$

**证明**：
$$\text{tr}(U_k^\top S U_k) = \sum_{j=1}^{k} \lambda_j$$

由于 $\text{tr}(S) = \sum_{i=1}^{d} \lambda_i$：
$$\mathcal{E}^* = \sum_{i=1}^{d} \lambda_i - \sum_{j=1}^{k} \lambda_j = \sum_{i=k+1}^{d} \lambda_i$$

### 3.5 两种视角的等价性证明

**定理**：最大化投影方差与最小化重构误差在PCA中是完全等价的。

**证明**：

对于任意满足 $U_k^\top U_k = I_k$ 的 $U_k$：

1. **重构误差表达式**：
$$\mathcal{E}(U_k) = \|\tilde{X}\|_F^2 - \text{tr}(U_k^\top S U_k)$$

其中 $\|\tilde{X}\|_F^2 = \text{tr}(\tilde{X}^\top \tilde{X}) = n \cdot \text{tr}(S)$ 是常数。

2. **优化目标等价**：
$$\min_{U_k} \mathcal{E}(U_k) \iff \max_{U_k} \text{tr}(U_k^\top S U_k)$$

3. **特征分解求解**：
设 $S = V \Lambda V^\top$，则对于任何正交矩阵 $U_k$：
$$\text{tr}(U_k^\top S U_k) = \text{tr}(U_k^\top V \Lambda V^\top U_k) = \text{tr}((V^\top U_k)^\top \Lambda (V^\top U_k))$$

由于 $V^\top U_k$ 仍为正交矩阵，令 $Q = V^\top U_k$，则：
$$\text{tr}(Q^\top \Lambda Q) = \sum_{i=1}^{d} \lambda_i q_{ii}^2 \leq \sum_{i=1}^{k} \lambda_i$$

等号当且仅当 $Q$ 的列是标准基向量 $e_1, \ldots, e_k$ 时成立，即 $U_k = V_k$（前 $k$ 个特征向量）。

**结论**：两种优化目标得到相同的最优解，即协方差矩阵的前 $k$ 个特征向量。

### 3.6 能量保留比例

投影后的数据保留的能量比例：
$$\text{Energy retained} = \frac{\sum_{i=1}^{k} \lambda_i}{\sum_{i=1}^{d} \lambda_i}$$

这为选择合适的 $k$ 提供了依据。

---

## 4. 算法步骤与完整推导

### 4.1 标准PCA算法

**输入**：数据中心矩阵 $\tilde{X} \in \mathbb{R}^{n \times d}$，目标维度 $k$

**输出**：投影矩阵 $U_k \in \mathbb{R}^{d \times k}$

**算法步骤**：

```
算法 1: 标准PCA
────────────────────────────
1. 数据中心化
   X̃ = X - μ, 其中 μ = (1/n)∑x_i

2. 计算协方差矩阵
   S = (1/n)X̃ᵀX̃

3. 特征分解
   S = VΛVᵀ, 其中 λ₁ ≥ λ₂ ≥ ... ≥ λ_d

4. 选择前k个特征向量
   U_k = [v₁, v₂, ..., v_k]

5. 投影数据
   Z = X̃U_k
```

### 4.2 特征分解的详细推导

**步骤3的数学推导**：

协方差矩阵 $S$ 是对称矩阵，必可正交对角化：
$$S = Q \Lambda Q^{-1} = Q \Lambda Q^\top$$

其中 $Q = [q_1, q_2, \ldots, q_d]$ 是正交特征向量矩阵，$\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_d)$ 是特征值对角矩阵。

对于每个特征向量 $q_i$：
$$S q_i = \lambda_i q_i$$

特征值满足 $\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_d \geq 0$。

### 4.3 投影过程的矩阵推导

给定投影矩阵 $U_k = [u_1, u_2, \ldots, u_k]$，其中 $u_i$ 是 $S$ 的特征向量。

**投影变换**：
$$Z = \tilde{X} U_k \in \mathbb{R}^{n \times k}$$

**协方差矩阵的性质**：
$$S_Z = \frac{1}{n}Z^\top Z = \frac{1}{n}U_k^\top \tilde{X}^\top \tilde{X} U_k = U_k^\top S U_k = \Lambda_k$$

即投影后的协方差矩阵是对角的，对角元素为前 $k$ 个特征值。

### 4.4 新样本的投影

对于新数据点 $x_{\text{new}}$：

1. 中心化：$\tilde{x}_{\text{new}} = x_{\text{new}} - \mu$
2. 投影：$z_{\text{new}} = U_k^\top \tilde{x}_{\text{new}}$

---

## 5. 高维PCA技巧

### 5.1 问题：当 $n \ll d$ 时

当样本数量 $n$ 远小于特征维度 $d$ 时，直接计算 $d \times d$ 的协方差矩阵是低效的：
- 计算复杂度：$O(d^3)$
- 存储复杂度：$O(d^2)$
- 当 $d$ 很大时不可行

**观察**：
$$\tilde{X}^\top \tilde{X} \in \mathbb{R}^{d \times d}, \quad \tilde{X}\tilde{X}^\top \in \mathbb{R}^{n \times n}$$

它们的非零特征值相同！

### 5.2 奇异值分解(SVD)方法

**SVD分解**：
$$\tilde{X} = U \Sigma V^\top$$

其中：
- $U \in \mathbb{R}^{n \times n}$：左奇异向量
- $\Sigma \in \mathbb{R}^{n \times d}$：奇异值矩阵
- $V \in \mathbb{R}^{d \times d}$：右奇异向量

**关键性质**：
$$\tilde{X}^\top \tilde{X} = V \Sigma^\top \Sigma V^\top$$
$$\tilde{X}\tilde{X}^\top = U \Sigma \Sigma^\top U^\top$$

协方差矩阵 $S = \frac{1}{n}\tilde{X}^\top \tilde{X}$ 的特征值与 $\frac{1}{n}\Sigma^\top\Sigma$（或 $\frac{1}{n}\Sigma\Sigma^\top$）的非零元素相关。

### 5.3 随机化PCA

对于超大规模数据，使用**随机化SVD**：

```
算法 2: 随机化PCA
────────────────────────────
输入: X̃, 目标维度 k, 过采样参数 p, 迭代次数 q

1. 生成随机矩阵 Ω ∈ R^(d×(k+p))

2. Y = X̃Ω                          (O(ndk+p))
   Y = (X̃ᵀY)                        (O(nd(k+p)))

3. 对 Y 进行 QR 分解: Y = QR

4. 迭代 power method:
   for i = 1 to q:
       Z = X̃ᵀQ                      (O(ndk+p))
       Z = X̃Z                       (O(nd(k+p)))
       Z = (Zᵀ)                     (O(nd(k+p)))
       QR = Z                       (保持正交)

5. B = X̃Q                          (O(nd(k+p)))

6. 对 B 进行 SVD: B = ÛΣṼᵀ

7. 主成分: U = QṼ
```

**复杂度**：$O(nd \cdot k)$ 而非 $O(d^3)$

### 5.4 稀疏PCA

通过添加稀疏正则化项：
$$\max_{U^\top U = I} \text{tr}(U^\top S U) - \lambda \|U\|_1$$

这产生了稀疏的主成分，有助于解释性。

---

## 6. 潜变量视角：概率PCA

### 6.1 生成模型

**概率PCA** (PPCA, Tipping & Bishop, 1999) 提供了一个概率解释：

**潜变量模型**：
$$z_i \sim \mathcal{N}(0, I_k) \quad \text{(潜变量，先验)}$$
$$x_i \mid z_i \sim \mathcal{N}(W z_i + \mu, \sigma^2 I_d) \quad \text{(观测变量，似然)}$$

其中：
- $z_i \in \mathbb{R}^k$：潜变量
- $W \in \mathbb{R}^{d \times k}$：因子加载矩阵
- $\mu \in \mathbb{R}^d$：均值
- $\sigma^2$：噪声方差

**生成过程**：
```
z ~ N(0, I)
x | z ~ N(Wz + μ, σ²I)
```

### 6.2 边缘分布

通过对潜变量积分，得到 $x$ 的边缘分布：
$$x_i \sim \mathcal{N}(\mu, C), \quad C = WW^\top + \sigma^2 I_d$$

其中 $C$ 是协方差矩阵。

### 6.3 参数估计

使用EM算法最大化似然：

**E步**：计算潜变量的后验
$$q(z_i) = p(z_i \mid x_i, \theta)$$

后验均值和方差：
$$\mu_{z_i} = \frac{1}{\sigma^2}(M^{-1})W^\top(x_i - \mu)$$
$$\Sigma_{z_i} = M^{-1}$$

其中 $M = W^\top W + \sigma^2 I_k$。

**M步**：更新参数
$$W^{\text{new}} = \left[\sum_i (x_i - \mu)(x_i - \mu)^\top\right] W M^{-1} \left(\sigma^2 I + \frac{1}{n}\sum_i \mu_{z_i}\mu_{z_i}^\top + \Sigma_{z_i}\right)^{-1}$$

当 $\sigma^2 \to 0$ 时，PPCA退化为标准PCA，此时 $W = V_k \Lambda_k^{1/2}$。

### 6.4 与标准PCA的关系

**定理**：当噪声方差 $\sigma^2 \to 0$ 时，PPCA的参数 $W$ 的列空间与标准PCA的主成分方向一致。

**证明**：边缘分布的协方差 $C = WW^\top + \sigma^2 I$ 的特征向量满足：
$$Cw_i = (WW^\top + \sigma^2 I)w_i = \lambda_i w_i$$

当 $\sigma^2 = 0$ 时，$Cw_i = WW^\top w_i$，$w_i$ 是 $WW^\top$ 的特征向量。

### 6.5 PPCA的优势

| 方面 | 标准PCA | 概率PCA |
|------|---------|---------|
| 解释性 | 几何解释 | 概率/生成模型解释 |
| 处理缺失数据 | 困难 | 通过EM自然处理 |
| 噪声建模 | 无 | 有 |
| 新样本投影 | 直接 | 可计算后验分布 |
| 模型选择 | 通过特征值 | 通过似然 |

---

## 7. 与SVD的关系

### 7.1 SVD分解回顾

对于数据中心化后的矩阵 $\tilde{X} \in \mathbb{R}^{n \times d}$：

$$\tilde{X} = U \Sigma V^\top$$

其中：
- $U \in \mathbb{R}^{n \times n}$：$U^\top U = I_n$，左奇异向量
- $\Sigma \in \mathbb{R}^{n \times d}$：奇异值矩阵，$\Sigma = \begin{pmatrix} \text{diag}(\sigma_1, \ldots, \sigma_n) \\ 0_{(d-n) \times n} \end{pmatrix}$（假设 $n \leq d$）
- $V \in \mathbb{R}^{d \times d}$：$V^\top V = I_d$，右奇异向量

### 7.2 奇异值与特征值的关系

**定理**：
$$\tilde{X}^\top \tilde{X} = V \Sigma^\top \Sigma V^\top = V \text{diag}(\sigma_1^2, \ldots, \sigma_n^2, 0, \ldots, 0) V^\top$$

因此：
- **特征值**：$\lambda_i = \sigma_i^2$（对于 $i = 1, \ldots, n$）
- **特征向量**：$V$ 的列 $v_i$ 是 $\tilde{X}^\top \tilde{X}$ 的特征向量，即 $S$ 的特征向量

### 7.3 主成分与SVD的关系

**核心结论**：
$$\boxed{\text{PCA的主成分} = V \text{ 的前 } k \text{ 列}}$$

具体地：
- $V = [v_1, v_2, \ldots, v_d]$：特征向量（主成分方向）
- $\Sigma$ 的对角元素 $\sigma_i = \sqrt{\lambda_i}$：奇异值
- 投影后的数据：$Z = \tilde{X} V_k = U_k \Sigma_k$

### 7.4 几何解释

```
原始空间 R^d                    降维空间 R^k
    │                               ▲
    │                               │
    ▼                               │
┌─────────┐                    ┌─────────┐
│    x    │ ────▶ [V_k]ᵀx ──▶ │    z    │
└─────────┘                    └─────────┘
    │                               │
    ▼                               │
V 的列向量                      坐标表示
(主成分方向)
```

### 7.5 SVD计算PCA的优势

1. **数值稳定性**：SVD比特征分解更稳定
2. **效率**：对于 $n \ll d$ 的情况，可以计算 $\tilde{X}\tilde{X}^\top$（$n \times n$）而非 $\tilde{X}^\top \tilde{X}$（$d \times d$）
3. **实现简单**：成熟的SVD库（如LAPACK）

### 7.6 截断SVD

保留前 $k$ 个奇异值/向量：
$$\tilde{X} \approx U_k \Sigma_k V_k^\top$$

此时：
- 重构误差：$\|\tilde{X} - U_k\Sigma_k V_k^\top\|_F^2 = \sum_{i=k+1}^{\min(n,d)} \sigma_i^2$
- 能量保留：$\frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{\min(n,d)} \sigma_i^2}$

---

## 8. Python实现

### 8.1 导入必要的库

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import make_swiss_roll, fetch_olivetti_faces
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
```

### 8.2 从零实现PCA

```python
class PCA_from_scratch:
    """
    从零实现主成分分析
    
    Parameters
    ----------
    n_components : int, default=None
        保留的主成分数量
    """
    
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
    
    def fit(self, X):
        """
        拟合PCA模型
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            训练数据
        """
        n_samples, n_features = X.shape
        
        # 1. 数据中心化
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 2. 计算协方差矩阵 S = (1/n) * X^T * X
        # 对于 n << d 的情况，可以使用 X * X^T / n
        cov_matrix = np.cov(X_centered, rowvar=False)
        
        # 3. 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 按特征值降序排序
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # 4. 确定主成分数量
        if self.n_components is None:
            self.n_components = n_features
        else:
            self.n_components = min(self.n_components, n_features)
        
        # 5. 选择前n_components个特征向量
        self.components_ = eigenvectors[:, :self.n_components]
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X):
        """将数据投影到主成分上"""
        X_centered = X - self.mean_
        return X_centered @ self.components_
    
    def fit_transform(self, X):
        """拟合并转换数据"""
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X_transformed):
        """将降维后的数据重构回原始空间"""
        return X_transformed @ self.components_.T + self.mean_
    
    def reconstruction_error(self, X):
        """计算重构误差"""
        X_transformed = self.transform(X)
        X_reconstructed = self.inverse_transform(X_transformed)
        return np.mean((X - X_reconstructed) ** 2)
    
    def cumulative_variance_ratio(self):
        """累计解释方差比例"""
        return np.cumsum(self.explained_variance_ratio_)


def pca_svd(X, n_components):
    """
    使用SVD实现PCA（数值更稳定）
    
    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        数据矩阵（已中心化）
    n_components : int
        保留的主成分数量
    
    Returns
    -------
    components : array of shape (n_components, n_features)
        主成分方向
    explained_variance : array of shape (n_components,)
        解释的方差
    """
    # SVD分解
    U, S, Vt = np.linalg.svd(X, full_matrices=False