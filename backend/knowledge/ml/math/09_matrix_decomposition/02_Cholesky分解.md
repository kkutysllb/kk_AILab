# Cholesky 分解：机器学习中的核心数学工具

## 目录
1. 正定矩阵的定义与性质
2. Cholesky 分解定理
3. 算法推导
4. 与 LU 分解的对比
5. 数值稳定性优势
6. 机器学习应用
7. Python 实现

---

## 1. 正定矩阵的定义与性质

### 1.1 基本定义

**定义（正定矩阵）**：对于任意非零向量 $\mathbf{x} \in \mathbb{R}^n$，若对称矩阵 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 满足：

$$
\mathbf{x}^\top \mathbf{A} \mathbf{x} > 0
$$

则称 $\mathbf{A}$ 为**正定矩阵**（Positive Definite Matrix）。

### 1.2 正定矩阵的等价性质

对于对称矩阵 $\mathbf{A}$，以下命题等价：

1. **定义性质**：$\mathbf{x}^\top \mathbf{A} \mathbf{x} > 0, \quad \forall \mathbf{x} \neq \mathbf{0}$

2. **特征值性质**：所有特征值均为正
   $$
   \lambda_i(\mathbf{A}) > 0, \quad i = 1, 2, \ldots, n
   $$

3. **主子式性质**：所有顺序主子式大于零
   $$
   \det(\mathbf{A}[1:k, 1:k]) > 0, \quad k = 1, 2, \ldots, n
   $$

4. **可逆性**：$\mathbf{A}$ 非奇异，$\mathbf{A}^{-1}$ 也是正定的

5. **Cholesky 分解存在性**：存在唯一的下三角矩阵 $\mathbf{L}$（对角元为正）使得 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$

### 1.3 半正定矩阵

**定义（半正定矩阵）**：若 $\mathbf{x}^\top \mathbf{A} \mathbf{x} \geq 0$（允许等于零），则称 $\mathbf{A}$ 为**半正定矩阵**（Positive Semidefinite Matrix）。

### 1.4 重要性质

| 性质 | 描述 |
|------|------|
| **线性组合** | 若 $\mathbf{A}, \mathbf{B}$ 正定，$\alpha, \beta > 0$，则 $\alpha\mathbf{A} + \beta\mathbf{B}$ 正定 |
| **Schur 补** | 若 $\mathbf{A}$ 正定，分块矩阵的主对角块也正定 |
| **条件数** | $\kappa(\mathbf{A}) = \frac{\lambda_{\max}}{\lambda_{\min}}$，正定矩阵的条件数有限 |

---

## 2. Cholesky 分解定理

### 2.1 定理陈述

**定理（Cholesky 分解）**：设 $\mathbf{A} \in \mathbb{R}^{n \times n}$ 为对称正定矩阵，则存在唯一的**下三角矩阵** $\mathbf{L} \in \mathbb{R}^{n \times n}$（对角元素均为正），使得：

$$
\boxed{\mathbf{A} = \mathbf{L}\mathbf{L}^\top}
$$

其中 $\mathbf{L}$ 称为 **Cholesky 因子**。

### 2.2 矩阵形式

$$
\mathbf{A} = \begin{bmatrix}
a_{11} & a_{12} & \cdots & a_{1n} \\
a_{21} & a_{22} & \cdots & a_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
a_{n1} & a_{n2} & \cdots & a_{nn}
\end{bmatrix}
= 
\begin{bmatrix}
\ell_{11} & 0 & \cdots & 0 \\
\ell_{21} & \ell_{22} & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
\ell_{n1} & \ell_{n2} & \cdots & \ell_{nn}
\end{bmatrix}
\begin{bmatrix}
\ell_{11} & \ell_{21} & \cdots & \ell_{n1} \\
0 & \ell_{22} & \cdots & \ell_{n2} \\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & \ell_{nn}
\end{bmatrix}
$$

### 2.3 分解的唯一性

**唯一性证明概述**：
- 假设 $\mathbf{A} = \mathbf{L}_1\mathbf{L}_1^\top = \mathbf{L}_2\mathbf{L}_2^\top$
- 由于 $\mathbf{L}_1, \mathbf{L}_2$ 均为下三角且对角元为正
- 由下三角矩阵的逆的唯一性可得 $\mathbf{L}_1 = \mathbf{L}_2$

---

## 3. 算法推导

### 3.1 元素级推导

通过比较 $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ 的元素，我们可以逐行推导 $\ell_{ij}$。

**矩阵乘法展开**：

对于 $i, j = 1, 2, \ldots, n$：

$$
a_{ij} = \sum_{k=1}^{\min(i,j)} \ell_{ik} \ell_{jk}
$$

#### 第一步：计算第一行

$$
\ell_{11} = \sqrt{a_{11}}
$$

$$
\ell_{21} = \frac{a_{21}}{\ell_{11}}, \quad \ell_{31} = \frac{a_{31}}{\ell_{11}}, \quad \ldots, \quad \ell_{n1} = \frac{a_{n1}}{\ell_{11}}
$$

#### 第二步：计算第二行

$$
\ell_{22} = \sqrt{a_{22} - \ell_{21}^2}
$$

$$
\ell_{32} = \frac{a_{32} - \ell_{31}\ell_{21}}{\ell_{22}}, \quad \ell_{42} = \frac{a_{42} - \ell_{41}\ell_{21}}{\ell_{22}}, \quad \ldots
$$

#### 第三步：一般公式

对于第 $i$ 行（$i = 1, 2, \ldots, n$）：

$$
\boxed{\ell_{ii} = \sqrt{a_{ii} - \sum_{k=1}^{i-1} \ell_{ik}^2}}
$$

$$
\boxed{\ell_{ij} = \frac{a_{ij} - \sum_{k=1}^{j-1} \ell_{ik}\ell_{jk}}{\ell_{jj}}, \quad j < i}
$$

### 3.2 完整算法流程

```
Algorithm: Cholesky Decomposition
Input: Symmetric positive definite matrix A ∈ ℝ^(n×n)
Output: Lower triangular matrix L ∈ ℝ^(n×n)

for i = 1 to n do
    for j = 1 to i-1 do
        L[i,j] = (A[i,j] - Σ(k=1 to j-1) L[i,k] * L[j,k]) / L[j,j]
    end for
    L[i,i] = sqrt(A[i,i] - Σ(k=1 to i-1) L[i,k]^2)
end for
return L
```

### 3.3 算法复杂度分析

| 分解方法 | 时间复杂度 | 空间复杂度 |
|----------|-----------|-----------|
| **LU 分解** | $O(n^3)$ | $O(n^2)$ |
| **Cholesky 分解** | $O(\frac{n^3}{6})$ | $O(n^2)$ |

Cholesky 分解的计算量约为 LU 分解的一半，因为利用了对称性。

### 3.4 修正 Cholesky 分解（数值稳定性）

对于接近奇异的矩阵，直接 Cholesky 可能因负的平方根而失败。**修正 Cholesky 分解**通过引入扰动矩阵 $\mathbf{D}$：

$$
\mathbf{A} + \mathbf{E} = \mathbf{L}\mathbf{D}\mathbf{L}^\top
$$

其中 $\mathbf{D}$ 为对角矩阵，用于确保数值稳定性。

---

## 4. 与 LU 分解的对比

### 4.1 LU 分解回顾

对于一般方阵 $\mathbf{A}$：

$$
\mathbf{A} = \mathbf{L}\mathbf{U}
$$

其中：
- $\mathbf{L}$：单位下三角矩阵（对角线为 1）
- $\mathbf{U}$：上三角矩阵

### 4.2 详细对比

| 特性 | LU 分解 | Cholesky 分解 |
|------|---------|---------------|
| **适用条件** | 任意非奇异矩阵 | 对称正定矩阵 |
| **分解形式** | $\mathbf{A} = \mathbf{L}\mathbf{U}$ | $\mathbf{A} = \mathbf{L}\mathbf{L}^\top$ |
| **矩阵数量** | 两个：$\mathbf{L}$, $\mathbf{U}$ | 一个：$\mathbf{L}$ |
| **时间复杂度** | $O(n^3)$ | $O(\frac{n^3}{6})$ |
| **存储需求** | $n^2$ | $\frac{n(n+1)}{2}$ |
| **唯一性** | 需要 pivoting | 唯一（对角元为正） |
| **数值稳定性** | 需要部分 pivoting | 本身稳定 |

### 4.3 关系图

```
┌─────────────────────────────────────────────────────────┐
│                    矩阵分解家族                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│    一般矩阵 A ──────┬──────> LU分解                      │
│                     │        (L, U)                      │
│                     │                                    │
│    对称矩阵 A ──────┼──────> LDL^T 分解                   │
│                     │        (L, D)                      │
│                     │                                    │
│    正定矩阵 A ──────┴──────> Cholesky分解                │
│                               (L)                        │
│                                                         │
│    对角矩阵 D ──────────────────> √D                     │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 4.4 何时选择 Cholesky

**选择 Cholesky 的场景**：
- ✅ 矩阵对称正定（如协方差矩阵、Hessian 矩阵）
- ✅ 需要内存优化（只存储一个三角阵）
- ✅ 需要求解多个右端项（可复用分解）

**选择 LU 的场景**：
- ⚠️ 矩阵非对称
- ⚠️ 需要行列置换（pivoting）提高稳定性
- ⚠️ 不确定正定性

---

## 5. 数值稳定性优势

### 5.1 稳定性理论

Cholesky 分解具有**内在数值稳定性**，原因如下：

1. **无需显式 pivoting**：正定性保证了分解的存在性
2. **条件数改善**：对于正定矩阵，Cholesky 的条件数为 $\sqrt{\kappa(\mathbf{A})}$
3. **误差界**：

$$
\|\mathbf{A} - \mathbf{L}\mathbf{L}^\top\|_2 \leq O(\epsilon)\|\mathbf{A}\|_2
$$

### 5.2 与 LU + Pivoting 对比

对于病态矩阵 $\mathbf{A}$：

| 指标 | LU + Pivoting | Cholesky |
|------|--------------|----------|
| **前向误差** | $O(\epsilon \cdot \kappa(\mathbf{A}))$ | $O(\epsilon \cdot \sqrt{\kappa(\mathbf{A})})$ |
| **残差** | $\|\mathbf{r}\|_2$ | $\|\mathbf{r}\|_2 / \sqrt{\kappa(\mathbf{A})}$ |
| **计算量** | $\frac{2}{3}n^3$ | $\frac{1}{3}n^3$ |

### 5.3 实践中的稳定性

**示例**：Hilbert 矩阵 $\mathbf{H}_{ij} = \frac{1}{i+j-1}$

```python
import numpy as np

# Hilbert 矩阵 (病态矩阵)
n = 10
H = np.array([[1/(i+j+1) for j in range(n)] for i in range(n)])
cond_H = np.linalg.cond(H)

print(f"Hilbert(10) 条件数: {cond_H:.2e}")
# 条件数约 1.6e13

# 检验正定性
eigenvalues = np.linalg.eigvalsh(H)
print(f"最小特征值: {min(eigenvalues):.2e}")
# 所有特征值 > 0，Hilbert 是正定的
```

### 5.4 数值稳定实现技巧

```python
def cholesky_stable(A):
    """
    带数值稳定性检查的 Cholesky 分解
    """
    n = A.shape[0]
    L = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i):
            # 累积和的数值稳定计算
            s = sum(L[i, k] * L[j, k] for k in range(j))
            L[i, j] = (A[i, j] - s) / L[j, j]
        
        s = sum(L[i, k]**2 for k in range(i))
        diag = A[i, i] - s
        
        # 数值容差检查
        if diag <= 0:
            raise ValueError(f"矩阵在位置 ({i},{i}) 不是正定的. diag = {diag}")
        
        L[i, i] = np.sqrt(diag)
    
    return L
```

---

## 6. 机器学习应用

### 6.1 高斯过程（协方差矩阵分解）

#### 理论背景

高斯过程的协方差矩阵 $\mathbf{K} \in \mathbb{R}^{n \times n}$ 必须是正定的（由 Mercer 定理保证）。Cholesky 分解使得：

$$
\mathbf{K} = \mathbf{L}\mathbf{L}^\top
$$

#### 边缘似然计算

对于高斯过程回归，对数边缘似然为：

$$
\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = -\frac{1}{2}\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y} - \frac{1}{2}\log|\mathbf{K}_y| - \frac{n}{2}\log 2\pi
$$

其中 $|\mathbf{K}_y| = \prod_{i=1}^{n} \ell_{ii}^2$，可通过 Cholesky 对角元高效计算：

$$
\log|\mathbf{K}_y| = 2\sum_{i=1}^{n}\log \ell_{ii}
$$

#### 代码实现

```python
import numpy as np

class GaussianProcess:
    """
    使用 Cholesky 分解的高斯过程实现
    """
    def __init__(self, kernel, noise=1e-10):
        self.kernel = kernel
        self.noise = noise
        self.L = None
        self.alpha = None
        
    def fit(self, X, y):
        """训练 GP - 计算 Cholesky 分解"""
        n = len(y)
        
        # 构建协方差矩阵
        K = self.kernel(X, X) + self.noise * np.eye(n)
        
        # Cholesky 分解: K = L @ L.T
        self.L = np.linalg.cholesky(K)
        
        # 预计算 alpha = L.T^{-1} @ L^{-1} @ y
        self.alpha = np.linalg.solve_triangular(
            self.L, y, lower=True
        )
        self.alpha = np.linalg.solve_triangular(
            self.L.T, self.alpha, lower=False
        )
        
        # 计算对数边缘似然
        log_likelihood = -0.5 * np.dot(y, self.alpha)
        log_likelihood -= np.sum(np.log(np.diag(self.L)))
        log_likelihood -= 0.5 * n * np.log(2 * np.pi)
        
        return log_likelihood
    
    def predict(self, X_new):
        """预测 - 利用 Cholesky 分解"""
        # 互协方差
        K_star = self.kernel(self.X_train, X_new)
        
        # 后验均值
        v = np.linalg.solve_triangular(self.L, K_star, lower=True)
        mu = np.dot(K_star.T, self.alpha)
        
        # 后验方差 (对角元素)
        diag_K_ss = self.kernel(X_new, X_new)
        var = diag_K_ss - np.sum(v**2, axis=0)
        
        return mu, np.maximum(var, 0)
```

### 6.2 多元正态分布采样

#### 理论背景

从多元正态分布 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 采样时：

1. 对协方差矩阵做 Cholesky：$\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$
2. 生成标准正态样本：$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
3. 变换得到目标分布：$\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$

#### 代码实现

```python
import numpy as np
import matplotlib.pyplot as plt

def multivariate_normal_cholesky(mean, cov, n_samples=1000, seed=42):
    """
    使用 Cholesky 分解从多元正态分布采样
    
    参数:
        mean: 均值向量 μ
        cov: 协方差矩阵 Σ (正定)
        n_samples: 样本数量
        seed: 随机种子
    
    返回:
        samples: (n_samples, n_dims) 的样本矩阵
    """
    np.random.seed(seed)
    n_dims = len(mean)
    
    # 步骤1: Cholesky 分解
    L = np.linalg.cholesky(cov)
    
    # 步骤2: 生成标准正态样本
    z = np.random.standard_normal((n_samples, n_dims))
    
    # 步骤3: 线性变换
    samples = mean + z @ L.T
    
    return samples

# 示例：二维正态分布
mean = np.array([0, 0])
cov = np.array([
    [1.0, 0.5],
    [0.5, 1.0]
])

samples = multivariate_normal_cholesky(mean, cov, n_samples=2000)

# 可视化
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.scatter(samples[:, 0], samples[:, 1], alpha=0.3, s=10)
ax.scatter(mean[0], mean[1], c='red', s=200, marker='+', label='Mean')
ax.set_xlabel('x₁')
ax.set_ylabel('x₂')
ax.set_title('从多元正态分布采样 (Cholesky 方法)')
ax.legend()
ax.axis('equal')
plt.savefig('multivariate_normal_sampling.png', dpi=150, bbox_inches='tight')
```

#### 与特征值分解对比

| 方法 | 复杂度 | 条件数影响 | 适用范围 |
|------|--------|-----------|---------|
| **Cholesky** | $O(n^3)$ | 无 | 通用 |
| **特征值分解** | $O(n^3)$ | 病态时不稳定 | 独立成分分析 |

### 6.3 线性方程组求解

#### 理论背景

求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 时，对于正定 $\mathbf{A}$：

1. Cholesky 分解：$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$
2. 前向替换：$\mathbf{L}\mathbf{y} = \mathbf{b}$
3. 后向替换：$\mathbf{L}^\top\mathbf{x} = \mathbf{y}$

**速度优势**：比 LU 分解快约 **2 倍**（计算量减半）

#### 代码实现

```python
import numpy as np
import time

def solve_linear_system_cholesky(A, b):
    """
    使用 Cholesky 分解求解线性系统 Ax = b
    
    步骤:
    1. A = L @ L.T (Cholesky)
    2. L @ y = b   (前向替换)
    3. L.T @ x = y (后向替换)
    
    参数:
        A: 正定矩阵 (n, n)
        b: 右端向量 (n,)
    
    返回:
        x: 解向量 (n,)
    """
    n = len(b)
    
    # 步骤1: Cholesky 分解
    L = np.linalg.cholesky(A)
    
    # 步骤2: 前向替换 Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    
    # 步骤3: 后向替换 L.T x = y
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(L[i+1:, i], x[i+1:])) / L[i, i]
    
    return x

def benchmark_comparison():
    """对比 Cholesky 与标准求解器性能"""
    np.random.seed(42)
    sizes = [100, 500, 1000, 2000]
    
    results = {'cholesky': [], 'solve': [], 'lu': []}
    
    for n in sizes:
        # 生成正定矩阵
        A = np.random.randn(n, n)
        A = A @ A.T + np.eye(n)  # 确保正定
        b = np.random.randn(n)
        
        # Cholesky
        start = time.time()
        for _ in range(5):
            x1 = solve_linear_system_cholesky(A, b)
        results['cholesky'].append((time.time() - start) / 5)
        
        # np.linalg.solve
        start = time.time()
        for _ in range(5):
            x2 = np.linalg.solve(A, b)
        results['solve'].append((time.time() - start) / 5)
        
        # LU 分解
        start = time.time()
        for _ in range(5):
            lu, piv = scipy.linalg.lu_factor(A)
            x3 = scipy.linalg.lu_solve((lu, piv), b)
        results['lu'].append((time.time() - start) / 5)
        
        print(f"n={n}: Cholesky={results['cholesky'][-1]:.4f}s, "
              f"Solve={results['solve'][-1]:.4f}s, "
              f"LU={results['lu'][-1]:.4f}s")
    
    return results

# 运行基准测试
benchmark_comparison()
```

### 6.4 其他机器学习应用

#### 6.4.1 Kalman 滤波

在 Kalman 滤波中，协方差更新涉及 Cholesky：

```python
# 协方差预测
P_pred = F @ P @ F.T + Q

# 使用 Cholesky 进行"平方根"滤波（数值更稳定）
L = np.linalg.cholesky(P_pred)
# 存储 L 而不是 P，减少数值误差累积
```

#### 6.4.2 主成分分析 (PCA)

对于大矩阵的 PCA，使用随机 Cholesky 加速：

```python
def randomized_pca(X, n_components, n_oversamples=10):
    """随机 PCA 使用随机 Cholesky"""
    n, d = X.shape
    m = n_components + n_oversamples
    
    # 生成随机矩阵
    R = np.random.randn(d, m)
    
    # 随机采样
    Y = X @ R
    
    # QR 分解 (与 Cholesky 相关)
    Q, _ = np.linalg.qr(Y)
    
    # 投影
    B = Q.T @ X
    
    # SVD
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    
    return U[:, :n_components] * S[:n_components]
```

#### 6.4.3 岭回归 (Ridge Regression)

```python
def ridge_regression_cholesky(X, y, alpha):
    """
    使用 Cholesky 求解岭回归
    
    min ||Xw - y||² + α||w||²
    
    解: w = (X.T @ X + αI)^{-1} @ X.T @ y
    """
    n, d = X.shape
    
    # X.T @ X + αI 是正定的
    A = X.T @ X + alpha * np.eye(d)
    b = X.T @ y
    
    # Cholesky 分解并求解
    L = np.linalg.cholesky(A)
    w = np.linalg.solve_triangular(L, b, lower=True)
    w = np.linalg.solve_triangular(L.T, w, lower=False)
    
    return w
```

---

## 7. Python 实现

### 7.1 纯 NumPy 实现

```python
import numpy as np

def cholesky_decomposition(A):
    """
    Cholesky 分解纯 NumPy 实现
    
    参数:
        A: 对称正定矩阵 (n, n)
    
    返回:
        L: 下三角 Cholesky 因子 (n, n)
    
    异常:
        ValueError: 如果矩阵非正定
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    
    if A.shape[0] != A.shape[1]:
        raise ValueError("矩阵必须是方阵")
    
    L = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i):
            # 计算非对角元素
            s = sum(L[i, k] * L[j, k] for k in range(j))
            L[i, j] = (A[i, j] - s) / L[j, j]
        
        # 计算对角元素
        s = sum(L[i, k] ** 2 for k in range(i))
        diag = A[i, i] - s
        
        if diag <= 0:
            raise ValueError(
                f"矩阵在位置 ({i},{i}) 不是正定的. "
                f"diag = {diag:.6e}"
            )
        
        L[i, i] = np.sqrt(diag)
    
    return L

def cholesky_inverse(A):
    """使用 Cholesky 分解求逆"""
    L = cholesky_decomposition(A)
    
    # (L @ L.T)^{-1} = L.T^{-1} @ L^{-1}
    n = L.shape[0]
    
    # 求 L 的逆
    L_inv = np.zeros_like(L)
    for i in range(n):
        L_inv[i, i] = 1.0 / L[i, i]
        for j in range(i):
            L_inv[i, j] = -np.dot(L_inv[j, :j+1], L[i, :j+1]) / L[i, i]
    
    # A^{-1} = L.T^{-1} @ L^{-1}
    return L_inv.T @ L_inv
```

### 7.2 SciPy 实现

```python
import numpy as np
import scipy.linalg
from scipy.linalg import cholesky, cho_solve, cho_factor

# ============================================================
# 方法 1: 直接使用 cholesky
# ============================================================
def solve_with_cholesky(A, b):
    """使用 SciPy cholesky 求解"""
    L = cholesky(A, lower=True)  # 返回下三角 L
    y = scipy.linalg.solve_triangular(L, b, lower=True)
    x = scipy.linalg.solve_triangular(L.T, y, lower=False)
    return x

# ============================================================
# 方法 2: 使用 cho_factor (缓存分解结果)
# ============================================================
def solve_multiple_b(Am, b_vectors):
    """
    求解多个右端项，复用 Cholesky 分解
    
    适用于:
    - 多元正态分布的多个采样
    - 多任务学习