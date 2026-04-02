# 核方法与再生核希尔伯特空间（RKHS）机器学习数学知识文档

---

## 目录

1. [核函数的定义](#1-核函数的定义)
2. [再生核希尔伯特空间（RKHS）](#2-再生核希尔伯特空间rkhs)
3. [常见核函数](#3-常见核函数)
4. [核技巧（Kernel Trick）](#4-核技巧kernel-trick)
5. [在机器学习中的应用](#5-在机器学习中的应用)
6. [Python 实现](#6-python-实现)

---

## 1. 核函数的定义

### 1.1 基本定义

**核函数**（Kernel Function）是机器学习中用于处理非线性问题的核心技术之一。核函数本质上是两个样本点在某个高维（甚至无穷维）特征空间中的**内积**表示。

设 $\mathcal{X}$ 为输入空间，核函数 $k: \mathcal{X} \times \mathcal{X} \rightarrow \mathbb{R}$ 定义为：

$$
k(\mathbf{x}, \mathbf{x}') = \langle \phi(\mathbf{x}), \phi(\mathbf{x}') \rangle_{\mathcal{H}}
$$

其中：
- $\phi: \mathcal{X} \rightarrow \mathcal{H}$ 是**特征映射**（Feature Map）
- $\mathcal{H}$ 是某个**希尔伯特空间**
- $\langle \cdot, \cdot \rangle_{\mathcal{H}}$ 是 $\mathcal{H}$ 上的内积

### 1.2 正定核函数

**定义（正定核函数）：** 一个对称函数 $k: \mathcal{X} \times \mathcal{X} \rightarrow \mathbb{R}$ 称为**正定核函数**（Positive Definite Kernel），如果对于任意 $n \in \mathbb{N}$，任意数据集 $\{\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_n\} \subset \mathcal{X}$，核矩阵

$$
\mathbf{K} = \begin{bmatrix}
k(\mathbf{x}_1, \mathbf{x}_1) & k(\mathbf{x}_1, \mathbf{x}_2) & \cdots & k(\mathbf{x}_1, \mathbf{x}_n) \\
k(\mathbf{x}_2, \mathbf{x}_1) & k(\mathbf{x}_2, \mathbf{x}_2) & \cdots & k(\mathbf{x}_2, \mathbf{x}_n) \\
\vdots & \vdots & \ddots & \vdots \\
k(\mathbf{x}_n, \mathbf{x}_1) & k(\mathbf{x}_n, \mathbf{x}_2) & \cdots & k(\mathbf{x}_n, \mathbf{x}_n)
\end{bmatrix}
$$

是**半正定矩阵**（Positive Semi-Definite Matrix）。

### 1.3 核函数的性质

**定理（核函数的性质）：** 设 $k_1, k_2$ 是正定核函数，$\alpha \geq 0$，则以下函数也是正定核函数：

1. **非负线性组合：** $k(\mathbf{x}, \mathbf{x}') = \alpha k_1(\mathbf{x}, \mathbf{x}')$
2. **加法：** $k(\mathbf{x}, \mathbf{x}') = k_1(\mathbf{x}, \mathbf{x}') + k_2(\mathbf{x}, \mathbf{x}')$
3. **乘法：** $k(\mathbf{x}, \mathbf{x}') = k_1(\mathbf{x}, \mathbf{x}') \cdot k_2(\mathbf{x}, \mathbf{x}')$
4. **张量积：** $k(\mathbf{x}, \mathbf{x}') = k_1(\mathbf{x}, \mathbf{x}') \otimes k_2(\mathbf{x}, \mathbf{x}')$
5. **多项式组合：** $k(\mathbf{x}, \mathbf{x}') = f(k_1(\mathbf{x}, \mathbf{x}'))$，其中 $f$ 是非负系数多项式

---

## 2. 再生核希尔伯特空间（RKHS）

### 2.1 希尔伯特空间回顾

**希尔伯特空间** $\mathcal{H}$ 是完备的内积空间，满足：

1. **内积定义：** $\langle \cdot, \cdot \rangle: \mathcal{H} \times \mathcal{H} \rightarrow \mathbb{R}$
2. **对称性：** $\langle f, g \rangle = \langle g, f \rangle$
3. **线性性：** $\langle \alpha f + \beta g, h \rangle = \alpha \langle f, h \rangle + \beta \langle g, h \rangle$
4. **正定性：** $\langle f, f \rangle \geq 0$，且 $\langle f, f \rangle = 0 \Leftrightarrow f = 0$

### 2.2 再生核的定义

**定义（再生核）：** 设 $\mathcal{H}$ 是定义在输入空间 $\mathcal{X}$ 上的希尔伯特函数空间，即 $\mathcal{H} \subset \{\ f: \mathcal{X} \rightarrow \mathbb{R} \ \}$。函数 $k: \mathcal{X} \times \mathcal{X} \rightarrow \mathbb{R}$ 称为 $\mathcal{H}$ 的**再生核**（Reproducing Kernel），如果：

1. **$k$ 属于函数空间：** $\forall \mathbf{x} \in \mathcal{X},\ k(\cdot, \mathbf{x}) \in \mathcal{H}$
2. **再生性质：** $\forall f \in \mathcal{H},\ \forall \mathbf{x} \in \mathcal{X},\ \langle f, k(\cdot, \mathbf{x}) \rangle_{\mathcal{H}} = f(\mathbf{x})$

### 2.3 再生核希尔伯特空间

**定义（RKHS）：** 具有再生核的希尔伯特空间称为**再生核希尔伯特空间**（Reproducing Kernel Hilbert Space, RKHS）。

**定理（Moore-Aronszajn 定理）：** 每一个正定核函数唯一确定一个 RKHS，反之，RKHS 中的核函数唯一确定该空间。

### 2.4 特征映射与 RKHS

**构造性定理：** 给定正定核函数 $k$，存在唯一的 RKHS $\mathcal{H}_k$ 和特征映射 $\phi: \mathcal{X} \rightarrow \mathcal{H}_k$，使得：

$$
k(\mathbf{x}, \mathbf{x}') = \langle \phi(\mathbf{x}), \phi(\mathbf{x}') \rangle_{\mathcal{H}_k}
$$

其中，特征映射可以取为：

$$
\phi(\mathbf{x}) = k(\cdot, \mathbf{x}) \in \mathcal{H}_k
$$

### 2.5 RKHS 的函数逼近性质

**定理（RKHS 逼近理论）：** 设 $\mathcal{H}_k$ 是由正定核 $k$ 诱导的 RKHS，则 $\mathcal{H}_k$ 中的函数可以表示为：

$$
f(\mathbf{x}) = \sum_{i=1}^{\infty} \alpha_i k(\mathbf{x}, \mathbf{x}_i)
$$

其中 $\{\mathbf{x}_i\}$ 是训练样本，$\{\alpha_i\}$ 是系数。

---

## 3. 常见核函数

### 3.1 线性核函数

**定义：** 线性核是最简单的核函数，对应于原始特征空间中的内积。

$$
k_{\text{linear}}(\mathbf{x}, \mathbf{x}') = \langle \mathbf{x}, \mathbf{x}' \rangle = \mathbf{x}^T \mathbf{x}'
$$

**特征映射：** $\phi(\mathbf{x}) = \mathbf{x}$（恒等映射）

**特点：**
- 适用于线性可分数据
- 计算效率高
- 无需调参

### 3.2 多项式核函数

**定义：** 多项式核将数据映射到多项式特征空间。

$$
k_{\text{poly}}(\mathbf{x}, \mathbf{x}') = (\alpha \langle \mathbf{x}, \mathbf{x}' \rangle + c)^d
$$

其中：
- $\alpha > 0$：尺度参数
- $c \geq 0$：常数项（截距）
- $d \in \mathbb{N}$：多项式阶数

**特征维度：** 对于原始维度 $p$，$d$ 阶多项式核的特征空间维度为：

$$
\binom{p+d}{d}
$$

**特点：**
- 可以捕捉特征之间的交互
- 对超参数 $d$ 和 $c$ 敏感
- 当 $d$ 较大时可能过拟合

### 3.3 径向基函数核（RBF核）/ 高斯核

**定义：** RBF核（Radial Basis Function Kernel）是最常用的核函数之一。

$$
k_{\text{RBF}}(\mathbf{x}, \mathbf{x}') = \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\sigma^2}\right)
$$

其中 $\sigma > 0$ 是带宽参数。

**等价形式：** 令 $\gamma = \frac{1}{2\sigma^2}$：

$$
k_{\text{RBF}}(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)
$$

**特征映射：** RBF核对应于**无穷维**特征空间。特征映射可以展开为：

$$
k_{\text{RBF}}(\mathbf{x}, \mathbf{x}') = \exp\left(-\frac{\|\mathbf{x}\|^2}{2\sigma^2}\right) \cdot \exp\left(\frac{\langle \mathbf{x}, \mathbf{x}' \rangle}{\sigma^2}\right) \cdot \exp\left(-\frac{\|\mathbf{x}'\|^2}{2\sigma^2}\right)
$$

使用泰勒展开：

$$
k_{\text{RBF}}(\mathbf{x}, \mathbf{x}') = \lim_{d \rightarrow \infty} \sum_{j=0}^{d} \frac{1}{j!}\left(\frac{\langle \mathbf{x}, \mathbf{x}' \rangle}{\sigma^2}\right)^j
$$

**特点：**
- 局部特性：对局部结构建模能力强
- 无限维特征空间：理论上可以逼近任意连续函数
- 只有一个超参数 $\gamma$ 需要调节
- 计算复杂度较高

### 3.4 核函数比较表

| 核函数 | 公式 | 特征空间维度 | 超参数 | 适用场景 |
|--------|------|--------------|--------|----------|
| 线性核 | $\mathbf{x}^T\mathbf{x}'$ | $p$ | 无 | 线性可分数据 |
| 多项式核 | $(\alpha\mathbf{x}^T\mathbf{x}' + c)^d$ | $\binom{p+d}{d}$ | $\alpha, c, d$ | 特征交互明显 |
| RBF核 | $\exp(-\gamma\|\mathbf{x}-\mathbf{x}'\|^2)$ | $\infty$ | $\gamma$ | 通用非线性问题 |

### 3.5 核函数的谱分解

**定理（Mercer 定理）：** 如果核函数 $k$ 是连续的且满足正定性，则存在正交基 $\{\psi_j\}$ 和非负特征值 $\{\lambda_j\}$，使得：

$$
k(\mathbf{x}, \mathbf{x}') = \sum_{j=1}^{\infty} \lambda_j \psi_j(\mathbf{x}) \psi_j(\mathbf{x}')
$$

其中 $\{\sqrt{\lambda_j}\psi_j\}$ 构成 RKHS 的一组正交基。

---

## 4. 核技巧（Kernel Trick）

### 4.1 核技巧的核心思想

**核技巧**（Kernel Trick）是核方法的核心思想：**将数据隐式地映射到高维特征空间，而无需显式计算特征映射 $\phi(\mathbf{x})$，只需计算核函数 $k(\mathbf{x}, \mathbf{x}')$。**

### 4.2 为什么核技巧有效？

考虑一个二分类问题。在原始空间中，数据可能是线性不可分的：

$$
\text{原始空间：} \quad y(\mathbf{x}) = \mathbf{w}^T \mathbf{x} + b
$$

通过特征映射 $\phi$，将数据映射到高维空间：

$$
\text{特征空间：} \quad y(\mathbf{x}) = \mathbf{w}^T \phi(\mathbf{x}) + b
$$

直接计算需要：
1. 定义特征映射 $\phi$
2. 计算 $\phi(\mathbf{x}_i)$ 
3. 在高维空间求内积

**核技巧避免了这些步骤**，直接用核函数替换内积：

$$
\langle \phi(\mathbf{x}), \phi(\mathbf{x}') \rangle = k(\mathbf{x}, \mathbf{x}')
$$

### 4.3 表示定理

**定理（表示定理 / Representer Theorem）：** 设 $\mathcal{H}_k$ 是由正定核 $k$ 诱导的 RKHS，$\Omega: \mathbb{R} \rightarrow \mathbb{R}$ 是单调递增函数。考虑如下优化问题：

$$
\min_{f \in \mathcal{H}_k} \quad \sum_{i=1}^{n} L(y_i, f(\mathbf{x}_i)) + \Omega(\|f\|_{\mathcal{H}_k})
$$

其中 $L$ 是损失函数。则最优解 $f^*$ 具有如下形式：

$$
f^*(\mathbf{x}) = \sum_{j=1}^{n} \alpha_j k(\mathbf{x}, \mathbf{x}_j)
$$

**意义：** 优化问题中无限维的函数空间 $\mathcal{H}_k$ 被简化为 $n$ 维参数空间 $\{\alpha_1, \ldots, \alpha_n\}$。

### 4.4 核技巧的算法框架

基于核技巧，许多线性算法可以推广到非线性形式：

```
原始算法（线性）          →     核化算法（非线性）
─────────────────────────────────────────────────────
输入 x                     →     输入 x
计算内积 ⟨x, x'⟩           →     计算核函数 k(x, x')
求解线性方程组             →     求解核矩阵
```

---

## 5. 在机器学习中的应用

### 5.1 核支持向量机（Kernel SVM）

#### 5.1.1 线性 SVM 回顾

线性 SVM 的原始优化问题：

$$
\min_{\mathbf{w}, b, \xi} \quad \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{n} \xi_i
$$

约束条件：

$$
y_i(\mathbf{w}^T \mathbf{x}_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0, \quad i = 1, \ldots, n
$$

对偶问题：

$$
\max_{\alpha} \quad \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j \langle \mathbf{x}_i, \mathbf{x}_j \rangle
$$

约束：

$$
\sum_{i=1}^{n} \alpha_i y_i = 0, \quad 0 \leq \alpha_i \leq C
$$

#### 5.1.2 核化 SVM

将内积 $\langle \mathbf{x}_i, \mathbf{x}_j \rangle$ 替换为核函数 $k(\mathbf{x}_i, \mathbf{x}_j)$：

$$
\max_{\alpha} \quad \sum_{i=1}^{n} \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j k(\mathbf{x}_i, \mathbf{x}_j)
$$

决策函数：

$$
f(\mathbf{x}) = \text{sign}\left(\sum_{i=1}^{n} \alpha_i y_i k(\mathbf{x}_i, \mathbf{x}) + b\right)
$$

#### 5.1.3 SVM 核函数选择指南

| 数据特点 | 推荐核函数 |
|----------|------------|
| 特征维度高，数据量大 | 线性核 |
| 特征维度低，样本适中 | RBF核 |
| 需要多项式特征 | 多项式核 |
| 特征尺度差异大 | 归一化核 |

### 5.2 核主成分分析（Kernel PCA）

#### 5.2.1 线性 PCA 回顾

线性 PCA 寻找使得方差最大化的投影方向：

$$
\max_{\|\mathbf{v}\|=1} \quad \mathbf{v}^T \mathbf{C} \mathbf{v}
$$

其中 $\mathbf{C} = \frac{1}{n}\sum_{i=1}^{n}(\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^T$ 是协方差矩阵。

#### 5.2.2 核化 PCA

**步骤 1：特征空间映射**

将数据映射到 RKHS 特征空间 $\mathcal{F}$：

$$
\phi: \mathbb{R}^p \rightarrow \mathcal{F}
$$

**步骤 2：中心化**

在特征空间中中心化数据：

$$
\tilde{\phi}(\mathbf{x}_i) = \phi(\mathbf{x}_i) - \frac{1}{n}\sum_{j=1}^{n}\phi(\mathbf{x}_j)
$$

**步骤 3：核矩阵**

定义核矩阵 $\mathbf{K}$：

$$
\mathbf{K}_{ij} = k(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle
$$

中心化的核矩阵：

$$
\tilde{\mathbf{K}} = \mathbf{K} - \mathbf{1}_n \mathbf{K} - \mathbf{K}\mathbf{1}_n + \mathbf{1}_n \mathbf{K} \mathbf{1}_n
$$

其中 $\mathbf{1}_n = \frac{1}{n}\mathbf{1}\mathbf{1}^T$。

**步骤 4：特征分解**

对中心化核矩阵进行特征分解：

$$
\tilde{\mathbf{K}} = \mathbf{V} \mathbf{\Lambda} \mathbf{V}^T
$$

主成分投影：

$$
z_i = \sqrt{\lambda_j} \cdot v_j^{(i)}
$$

其中 $v_j^{(i)}$ 是第 $j$ 个特征向量的第 $i$ 个分量。

**步骤 5：新样本投影**

对于新样本 $\mathbf{x}_{\text{new}}$，其在第 $j$ 个主成分上的投影：

$$
z_j^{\text{new}} = \sum_{i=1}^{n} v_j^{(i)} k(\mathbf{x}_{\text{new}}, \mathbf{x}_i)
$$

#### 5.2.3 核 PCA 的应用

| 应用场景 | 说明 |
|----------|------|
| 非线性降维 | 提取数据的非线性流形结构 |
| 特征提取 | 为下游分类器生成非线性特征 |
| 去噪 | 通过保留主成分去除噪声 |
| 可视化 | 二维/三维投影可视化 |

### 5.3 其他核方法应用

#### 5.3.1 核岭回归（Kernel Ridge Regression）

**目标函数：**

$$
\min_{f \in \mathcal{H}_k} \quad \sum_{i=1}^{n}(y_i - f(\mathbf{x}_i))^2 + \lambda \|f\|_{\mathcal{H}_k}^2
$$

**闭式解：**

$$
f^*(\mathbf{x}) = \sum_{i=1}^{n} \alpha_i k(\mathbf{x}, \mathbf{x}_i)
$$

其中 $\boldsymbol{\alpha} = (\mathbf{K} + \lambda \mathbf{I})^{-1}\mathbf{y}$

#### 5.3.2 高斯过程回归（Gaussian Process）

核函数作为协方差函数：

$$
f(\mathbf{x}) \sim \mathcal{GP}(m(\mathbf{x}), k(\mathbf{x}, \mathbf{x}'))
$$

预测分布：

$$
f_* | \mathbf{y}, \mathbf{x}_* \sim \mathcal{N}(\mu(\mathbf{x}_*), \sigma^2(\mathbf{x}_*))
$$

其中：

$$
\mu(\mathbf{x}_*) = \mathbf{k}_*^T(\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{y}
$$
$$
\sigma^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^T(\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{k}_*
$$

---

## 6. Python 实现

### 6.1 环境准备与基础实现

```python
"""
核方法与 RKHS 机器学习实现
=========================
包含核函数定义、Kernel SVM、Kernel PCA 等实现
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel, polynomial_kernel, linear_kernel
from sklearn.svm import SVC
from sklearn.decomposition import KernelPCA as SklearnKPCA
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 忽略警告
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("核方法与 RKHS 机器学习数学知识文档")
print("=" * 60)
```

### 6.2 核函数定义与验证

```python
# ========================================
# 核函数定义与正定性验证
# ========================================

class KernelFunctions:
    """核函数集合"""
    
    @staticmethod
    def linear(x1, x2):
        """线性核"""
        return np.dot(x1, x2)
    
    @staticmethod
    def polynomial(x1, x2, degree=3, gamma=1.0, coef0=1):
        """多项式核"""
        return (gamma * np.dot(x1, x2) + coef0) ** degree
    
    @staticmethod
    def rbf(x1, x2, gamma=1.0):
        """RBF / 高斯核"""
        diff = x1 - x2
        return np.exp(-gamma * np.dot(diff, diff))
    
    @staticmethod
    def laplacian(x1, x2, sigma=1.0):
        """拉普拉斯核"""
        return np.exp(-np.sum(np.abs(x1 - x2)) / sigma)
    
    @staticmethod
    def sigmoid(x1, x2, gamma=0.01, coef0=1):
        """Sigmoid核"""
        return np.tanh(gamma * np.dot(x1, x2) + coef0)


def compute_kernel_matrix(X, kernel='rbf', **kwargs):
    """
    计算核矩阵
    
    Parameters:
    -----------
    X : ndarray of shape (n_samples, n_features)
        输入数据
    kernel : str or callable
        核函数类型
    **kwargs : dict
        核函数参数
    
    Returns:
    --------
    K : ndarray of shape (n_samples, n_samples)
        核矩阵
    """
    n = X.shape[0]
    K = np.zeros((n, n))
    
    if kernel == 'linear':
        K = linear_kernel(X)
    elif kernel == 'rbf':
        gamma = kwargs.get('gamma', 1.0)
        K = rbf_kernel(X, gamma=gamma)
    elif kernel == 'poly':
        degree = kwargs.get('degree', 3)
        gamma = kwargs.get('gamma', 1.0)
        coef0 = kwargs.get('coef0', 1)
        K = polynomial_kernel(X, degree=degree, gamma=gamma, coef0=coef0)
    elif callable(kernel):
        for i in range(n):
            for j in range(n):
                K[i, j] = kernel(X[i], X[j])
    
    return K


def verify_positive_definiteness(K, tol=1e-10):
    """
    验证核矩阵的正定性
    
    Parameters:
    -----------
    K : ndarray
        核矩阵
    tol : float
        数值容差
    
    Returns:
    --------
    is_pd : bool
        是否正定
    eigenvalues : ndarray
        特征值
    """
    eigenvalues = np.linalg.eigvalsh(K)
    is_pd = np.all(eigenvalues >= -tol)
    
    print("核矩阵正定性验证:")
    print(f"  - 矩阵形状: {K.shape}")
    print(f"  - 最小特征值: {eigenvalues.min():.6e}")
    print(f"  - 最大特征值: {eigenvalues.max():.6e}")
    print(f"  - 是否半正定: {is_pd}")
    print(f"  - 负特征值数量: {np.sum(eigenvalues < -tol)}")
    
    return is_pd, eigenvalues


# 演示核函数和正定性验证
print("\n" + "=" * 60)
print("1. 核函数定义与正定性验证")
print("=" * 60)

# 生成测试数据
np.random.seed(42)
X_test = np.random.randn(5, 3)

# 测试不同核函数
print("\n线性核矩阵:")
K_linear = compute_kernel_matrix(X_test, kernel='linear')
print(np.round(K_linear, 3))

print("\nRBF核矩阵 (gamma=0.5):")
K_rbf = compute_kernel_matrix(X_test, kernel='rbf', gamma=0.5)
print(np.round(K_rbf, 3))

print("\n多项式核矩阵 (degree=2):")
K_poly = compute_kernel_matrix(X_test, kernel='poly', degree=2)
print(np.round(K_poly, 3))

# 验证正定性
verify_positive_definiteness(K_linear)
verify_positive_definiteness(K_rbf)
verify_positive_definiteness(K_poly)
```

### 6.3 核支持向量机实现

```python
# ========================================
# 核支持向量机 (Kernel SVM) 实现
# ========================================

class KernelSVM(BaseEstimator, ClassifierMixin):
    """
    核支持向量机分类器
    
    使用核技巧将线性 SVM 推广到非线性情况
    """
    
    def __init__(self, kernel='rbf', C=1.0, gamma=0.1, degree=3, coef0=1, max_iter=1000):
        """
        Parameters:
        -----------
        kernel : str
            核函数类型: 'linear', 'poly', 'rbf'
        C : float
            正则化参数
        gamma : float
            RBF核带宽参数
        degree : int
            多项式核阶数
        coef0 : float
            核函数常数项
        max_iter : int
            最大迭代次数
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.max_iter = max_iter
        
    def _compute_kernel(self, X1, X2=None):
        """计算核矩阵"""
        if X2 is None:
            X2 = X1
            
        if self.kernel == 'linear':
            return linear_kernel(X1, X2)
        elif self.kernel == 'poly':
            return polynomial_kernel(X1, X2, degree=self.degree, 
                                    gamma=self.gamma, coef0=self.coef0)
        elif self.kernel == 'rbf':
            return rbf_kernel(X1, X2, gamma=self.gamma)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def _compute_kernel_vectorized(self, x1, X2):
        """计算单个样本与数据集的核函数向量"""
        if self.kernel == 'linear':
            return np.dot(X2, x1)
        elif self.kernel == 'poly':
            return (self.gamma * np.dot(X2, x1) + self.coef0) ** self.degree
        elif self.kernel == 'rbf':
            diff = X2 - x1
            return np.exp(-self.gamma * np.sum(diff **