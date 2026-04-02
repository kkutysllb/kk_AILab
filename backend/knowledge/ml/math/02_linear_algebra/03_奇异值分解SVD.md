# 奇异值分解（Singular Value Decomposition）机器学习数学知识文档

## 目录

1. [SVD 的数学定义与定理](#1-svd-的数学定义与定理)
2. [SVD 的几何意义](#2-svd-的几何意义)
3. [与特征值分解的关系](#3-与特征值分解的关系)
4. [在机器学习中的应用](#4-在机器学习中的应用)
5. [Python 实现](#5-python-实现)
6. [截断 SVD 与低秩近似](#6-截断-svd-与低秩近似)

---

## 1. SVD 的数学定义与定理

### 1.1 基本定义

**奇异值分解（Singular Value Decomposition，SVD）** 是线性代数中一种重要的矩阵分解方法。对于任意一个 $m \times n$ 的矩阵 $\mathbf{A}$，其奇异值分解定义为：

$$
\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T
$$

其中：

- $\mathbf{U}$ 是 $m \times m$ 的**酉矩阵**（对于实矩阵为正交矩阵），其列向量称为**左奇异向量**
- $\boldsymbol{\Sigma}$ 是 $m \times n$ 的**对角矩阵**，对角线上的元素称为**奇异值**
- $\mathbf{V}^T$ 是 $n \times n$ 的**酉矩阵**（对于实矩阵为正交矩阵），其行向量（或 $\mathbf{V}$ 的列向量）称为**右奇异向量**

### 1.2 正式定理

**定理（奇异值分解定理）**：设 $\mathbf{A} \in \mathbb{C}^{m \times n}$（或 $\mathbb{R}^{m \times n}$），则存在酉矩阵 $\mathbf{U} \in \mathbb{C}^{m \times m}$ 和 $\mathbf{V} \in \mathbb{C}^{n \times n}$，使得：

$$
\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^H
$$

其中 $\boldsymbol{\Sigma} = \begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{0} \\ \mathbf{0} & \mathbf{0} \end{bmatrix}$，$\boldsymbol{\Sigma}_r = \text{diag}(\sigma_1, \sigma_2, \ldots, \sigma_r)$，且奇异值满足：

$$
\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r > 0, \quad r = \text{rank}(\mathbf{A})
$$

### 1.3 奇异值的定义

奇异值 $\sigma_i$ 可以通过以下方式定义：

设 $\mathbf{A}$ 的秩为 $r$，定义 $\lambda_i$ 为 $\mathbf{A}^T \mathbf{A}$ 的特征值，则：

$$
\sigma_i = \sqrt{\lambda_i}, \quad i = 1, 2, \ldots, r
$$

**推导过程**：

1. 由 $\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$，两边右乘 $\mathbf{V}$：
   $$
   \mathbf{A}\mathbf{V} = \mathbf{U}\boldsymbol{\Sigma}
   $$

2. 两边右乘 $\mathbf{A}^T$：
   $$
   \mathbf{A}\mathbf{V}\mathbf{A}^T = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T\mathbf{A}^T = \mathbf{U}\boldsymbol{\Sigma}^2 \mathbf{U}^T
   $$

3. 因此 $\mathbf{U}$ 的列向量是 $\mathbf{A}\mathbf{A}^T$ 的特征向量

4. 同理，$\mathbf{V}$ 的列向量是 $\mathbf{A}^T\mathbf{A}$ 的特征向量

5. 奇异值满足：
   $$
   \mathbf{A}^T \mathbf{A} \mathbf{v}_i = \sigma_i^2 \mathbf{v}_i
   $$
   $$
   \mathbf{A}\mathbf{A}^T \mathbf{u}_i = \sigma_i^2 \mathbf{u}_i
   $$

### 1.4 紧凑SVD与截断SVD

**紧凑SVD（Compact SVD）**：
设 $\text{rank}(\mathbf{A}) = r$，则：

$$
\mathbf{A} = \mathbf{U}_r \boldsymbol{\Sigma}_r \mathbf{V}_r^T
$$

其中：
- $\mathbf{U}_r$ 是 $m \times r$ 矩阵（保留前 $r$ 个左奇异向量）
- $\boldsymbol{\Sigma}_r$ 是 $r \times r$ 对角矩阵
- $\mathbf{V}_r^T$ 是 $r \times n$ 矩阵（保留前 $r$ 个右奇异向量）

**截断SVD（Truncated SVD）**：保留前 $k$ 个最大的奇异值（$k < r$）：

$$
\mathbf{A} \approx \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^T
$$

---

## 2. SVD 的几何意义

### 2.1 线性变换的几何分解

SVD 将任意线性变换分解为三个几何操作：

$$
\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T
$$

| 操作 | 矩阵 | 几何意义 |
|------|------|----------|
| 旋转/反射 | $\mathbf{V}^T$ | 在输入空间中对坐标系进行旋转 |
| 缩放 | $\boldsymbol{\Sigma}$ | 沿正交轴方向进行缩放（奇异值即为缩放因子） |
| 旋转/反射 | $\mathbf{U}$ | 在输出空间中对坐标系进行旋转 |

### 2.2 几何可视化

```
输入向量 x
    ↓
[右奇异向量 V^T] → 旋转到主轴方向
    ↓
[奇异值 Σ] → 沿主轴缩放
    ↓
[左奇异向量 U] → 旋转到输出空间
    ↓
输出向量 Ax
```

### 2.3 奇异值的几何意义

- **奇异值 $\sigma_i$** 表示沿第 $i$ 个右奇异向量方向的最大拉伸因子
- **$\sigma_{\max} = \sigma_1$** 是矩阵的**谱范数**
- **$\sigma_{\min} = \sigma_r$**（对于满秩矩阵）与矩阵的条件数相关

### 2.4 奇异向量与特征向量

- **右奇异向量 $\mathbf{v}_i$**：$\mathbf{A}^T\mathbf{A}$ 的特征向量，表示输入空间中的主方向
- **左奇异向量 $\mathbf{u}_i$**：$\mathbf{A}\mathbf{A}^T$ 的特征向量，表示输出空间中的主方向
- 两者关系：$\mathbf{u}_i = \frac{\mathbf{A}\mathbf{v}_i}{\sigma_i}$

### 2.5 低维近似

对于矩阵 $\mathbf{A}$，其秩为 $r$，取前 $k$ 个奇异值分解：

$$
\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^T
$$

几何意义：在 $k$ 维子空间中，用最少的维数"最好地"近似原始矩阵。

---

## 3. 与特征值分解的关系

### 3.1 特征值分解回顾

对于**方阵** $\mathbf{A} \in \mathbb{R}^{n \times n}$，若 $\mathbf{A}$ 可对角化，则：

$$
\mathbf{A} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^{-1}
$$

其中 $\mathbf{Q}$ 的列是特征向量，$\boldsymbol{\Lambda}$ 是对角矩阵，对角线元素是特征值。

### 3.2 关键区别

| 特性 | 特征值分解 | 奇异值分解 |
|------|-----------|-----------|
| 适用矩阵 | 必须为方阵 | 任意 $m \times n$ 矩阵 |
| 分解形式 | $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^{-1}$ | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ |
| 存在性 | 需满足可对角化条件 | 任何矩阵都存在SVD |
| 正交性 | 特征向量不一定正交 | 奇异向量均正交 |

### 3.3 联系推导

**定理**：若 $\mathbf{A}$ 是**对称正定矩阵**，则其特征值分解和奇异值分解等价。

**推导**：

设 $\mathbf{A}$ 对称正定，则 $\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T$（因为 $\mathbf{Q}^{-1} = \mathbf{Q}^T$）。

由于 $\mathbf{A}$ 正定，特征值 $\lambda_i > 0$。令 $\sigma_i = \lambda_i$，则：

$$
\mathbf{A} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T = \mathbf{Q}\boldsymbol{\Sigma}\mathbf{Q}^T
$$

此时 $\mathbf{U} = \mathbf{V} = \mathbf{Q}$，$\boldsymbol{\Sigma} = \boldsymbol{\Lambda}$。

### 3.4 一般矩阵的关联

对于一般矩阵 $\mathbf{A}$：

1. **奇异值**是 $\mathbf{A}^T\mathbf{A}$ 或 $\mathbf{A}\mathbf{A}^T$ 特征值的平方根：
   $$
   \sigma_i(\mathbf{A}) = \sqrt{\lambda_i(\mathbf{A}^T\mathbf{A})} = \sqrt{\lambda_i(\mathbf{A}\mathbf{A}^T)}
   $$

2. **左奇异向量**是 $\mathbf{A}\mathbf{A}^T$ 的特征向量：
   $$
   (\mathbf{A}\mathbf{A}^T)\mathbf{u}_i = \sigma_i^2 \mathbf{u}_i
   $$

3. **右奇异向量**是 $\mathbf{A}^T\mathbf{A}$ 的特征向量：
   $$
   (\mathbf{A}^T\mathbf{A})\mathbf{v}_i = \sigma_i^2 \mathbf{v}_i
   $$

### 3.5 关系图

```
        ┌─────────────────────────────────────────┐
        │                                         │
        │   特征值分解 ←── 特殊情况 ──→ 奇异值分解  │
        │      (方阵)                             │  
        │                                         │
        │        ↓                                │
        │   λ_i(ATA) = σ_i²                       │
        │        ↓                                │
        │   对称正定矩阵：EVD = SVD                │
        │                                         │
        └─────────────────────────────────────────┘
```

### 3.6 优势对比

**SVD的优势**：
- 适用于所有矩阵（不仅限于方阵）
- 数值稳定性更好
- 在机器学习中应用更广泛

**EVD的优势**：
- 计算效率更高（当矩阵已是方阵时）
- 在系统动力学中更直观

---

## 4. 在机器学习中的应用

### 4.1 降维（主成分分析 PCA）

#### 4.1.1 理论背景

PCA 与 SVD 密切相关。对于数据矩阵 $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样本，$d$ 维特征）：

**推导**：

数据中心化：$\tilde{\mathbf{X}} = \mathbf{X} - \bar{\mathbf{X}}$

协方差矩阵：$\mathbf{C} = \frac{1}{n-1}\tilde{\mathbf{X}}^T\tilde{\mathbf{X}}$

PCA 通过对 $\mathbf{C}$ 进行特征值分解得到主成分。

SVD 方法：对 $\tilde{\mathbf{X}}$ 进行 SVD：
$$
\tilde{\mathbf{X}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T
$$

则主成分为 $\mathbf{V}$ 的列向量，第 $i$ 个主成分的方差贡献率为：
$$
\frac{\sigma_i^2}{\sum_{j=1}^{r}\sigma_j^2}
$$

#### 4.1.2 低维表示

原始数据点 $\mathbf{x}$ 在 $k$ 维子空间中的投影：
$$
\mathbf{z} = \mathbf{U}_k^T \mathbf{x} \in \mathbb{R}^k
$$

重构数据：
$$
\hat{\mathbf{x}} = \mathbf{U}_k \mathbf{z}
$$

#### 4.1.3 应用场景

| 场景 | 作用 |
|------|------|
| 特征提取 | 去除冗余特征，提取主要信息 |
| 可视化 | 将高维数据降至2-3维 |
| 噪声过滤 | 丢弃小奇异值对应的成分 |
| 计算加速 | 减少后续算法的输入维度 |

### 4.2 推荐系统

#### 4.2.1 协同过滤背景

在推荐系统中，用户-物品评分矩阵 $\mathbf{R} \in \mathbb{R}^{m \times n}$ 通常是稀疏的（大部分元素未知）。

#### 4.2.2 基于SVD的矩阵分解

假设存在低秩结构：
$$
\mathbf{R} \approx \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T
$$

其中：
- $\mathbf{U} \in \mathbb{R}^{m \times k}$：用户特征矩阵
- $\mathbf{V} \in \mathbb{R}^{n \times k}$：物品特征矩阵
- $k$：隐因子维度

预测评分：
$$
\hat{r}_{ui} = \mathbf{u}_u^T \mathbf{v}_i = \sum_{j=1}^{k} \sigma_j u_{uj} v_{ij}
$$

#### 4.2.3 缺失值处理

对于稀疏矩阵的SVD，常用方法：

1. **函数性SVD（FunkSVD）**：通过梯度下降优化
2. **带偏置的SVD**：
   $$
   \hat{r}_{ui} = \mu + b_u + b_i + \mathbf{u}_u^T \mathbf{v}_i
   $$
   其中 $\mu$ 是全局平均，$b_u, b_i$ 是用户和物品偏置

#### 4.2.4 应用实例

```
用户-电影评分矩阵 (部分)
        电影1  电影2  电影3  电影4
用户1    5     ?      3     ?
用户2    ?     4      ?     2
用户3    2     ?      5     ?
        ↓
    SVD分解
        ↓
预测缺失评分，推荐高分电影
```

### 4.3 图像压缩

#### 4.3.1 灰度图像

灰度图像可表示为矩阵 $\mathbf{A} \in \mathbb{R}^{m \times n}$。

压缩原理：保留前 $k$ 个奇异值

$$
\hat{\mathbf{A}}_k = \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^T
$$

存储量分析：

| 方法 | 存储量 | 压缩比 |
|------|--------|--------|
| 原始 | $m \times n$ | 1:1 |
| SVD压缩($k$) | $k(m + n + 1)$ | $\frac{k(m+n+1)}{mn}$ |

当 $k \ll \min(m,n)$ 时，压缩比约为 $\frac{k(m+n)}{mn}$。

#### 4.3.2 RGB彩色图像

将彩色图像分为三个通道 $\mathbf{R}, \mathbf{G}, \mathbf{B}$，分别进行 SVD：

$$
\hat{\mathbf{R}}_k = \mathbf{U}\boldsymbol{\Sigma}_R\mathbf{V}^T, \quad \text{类似处理 G 和 B}
$$

#### 4.3.3 质量评估

峰值信噪比（PSNR）：
$$
\text{PSNR} = 10 \cdot \log_{10}\left(\frac{\text{MAX}_I^2}{\text{MSE}}\right)
$$
$$
\text{MSE} = \frac{1}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n}(A_{ij} - \hat{A}_{ij})^2
$$

能量保留比：
$$
E_k = \frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_{i=1}^{r}\sigma_i^2}
$$

### 4.4 其他应用

#### 4.4.1 伪逆计算

Moore-Penrose 伪逆：
$$
\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^T
$$
其中 $\boldsymbol{\Sigma}^+$ 是将非零奇异值取倒并转置。

#### 4.4.2 最小二乘法

解决超定方程组 $\mathbf{A}\mathbf{x} \approx \mathbf{b}$：
$$
\mathbf{x} = \mathbf{A}^+ \mathbf{b} = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^T \mathbf{b}
$$

#### 4.4.3 文本处理（潜在语义分析 LSA）

词-文档矩阵 $\mathbf{X}$ 进行 SVD：
$$
\mathbf{X} \approx \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^T
$$
实现同义词发现和语义降维。

---

## 5. Python 实现

### 5.1 基础 NumPy 实现

```python
import numpy as np
import numpy.linalg as la

def my_svd(A, full_matrices=False):
    """
    手动实现SVD分解（基于特征值分解）
    
    参数:
        A: 输入矩阵 (m x n)
        full_matrices: 是否返回完整矩阵
    
    返回:
        U, sigma, Vt: 奇异值分解的三个矩阵
    """
    m, n = A.shape
    
    # 计算 A^T @ A 和 A @ A^T 的特征值
    AtA = A.T @ A
    AAt = A @ A.T
    
    # 求解特征值和特征向量
    eigvals_AtA, V = la.eigh(AtA)
    eigvals_AAt, U = la.eigh(AAt)
    
    # 取正值特征值作为奇异值
    singular_values = np.sqrt(np.maximum(eigvals_AtA, 0))
    
    # 按奇异值降序排序
    idx = np.argsort(singular_values)[::-1]
    singular_values = singular_values[idx]
    V = V[:, idx]
    
    # 处理奇异值精度问题
    rank = np.sum(singular_values > 1e-10)
    singular_values = singular_values[:rank]
    V = V[:, :rank]
    
    # 计算U（通过 A @ V = U @ Sigma 关系）
    U = A @ V / singular_values[np.newaxis, :]
    
    # 构建Sigma矩阵
    Sigma = np.diag(singular_values)
    
    return U, Sigma, V.T

# 示例
A = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
], dtype=float)

# 使用numpy的SVD
U, Sigma, Vt = np.linalg.svd(A, full_matrices=False)
print("U:\n", U)
print("Sigma:", Sigma)
print("Vt:\n", Vt)

# 验证分解
A_reconstructed = U @ np.diag(Sigma) @ Vt
print("\n重构矩阵:\n", A_reconstructed)
print("重构误差:", la.norm(A - A_reconstructed))
```

### 5.2 降维应用示例

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

class SVDRecommender:
    """基于SVD的简单推荐系统"""
    
    def __init__(self, n_factors=10):
        self.n_factors = n_factors
        self.U = None
        self.Sigma = None
        self.Vt = None
        self.global_mean = None
        
    def fit(self, ratings_matrix):
        """
        训练模型
        
        参数:
            ratings_matrix: 用户-物品评分矩阵 (m x n)
        """
        self.global_mean = np.nanmean(ratings_matrix)
        
        # 处理缺失值：用全局均值填充
        R_filled = np.where(np.isnan(ratings_matrix), 
                           self.global_mean, 
                           ratings_matrix)
        
        # SVD分解
        self.U, self.Sigma, self.Vt = np.linalg.svd(R_filled, 
                                                      full_matrices=False)
        
        # 截断到指定因子数
        self.U = self.U[:, :self.n_factors]
        self.Sigma = self.Sigma[:self.n_factors]
        self.Vt = self.Vt[:self.n_factors, :]
        
    def predict(self, user_idx, item_idx):
        """预测单个评分"""
        return np.dot(self.U[user_idx] * self.Sigma, self.Vt[:, item_idx])
    
    def predict_all(self):
        """预测所有评分"""
        return self.U @ np.diag(self.Sigma) @ self.Vt

def pca_example():
    """PCA降维示例"""
    np.random.seed(42)
    
    # 生成3D数据（分布在2D平面上）
    n_samples = 500
    theta = np.linspace(0, 2*np.pi, n_samples)
    
    # 原始2D参数
    x1 = 2 * np.cos(theta) + np.random.randn(n_samples) * 0.1
    x2 = np.sin(theta) + np.random.randn(n_samples) * 0.1
    
    # 添加第三个噪声维度
    x3 = np.random.randn(n_samples) * 0.5
    
    # 构建数据矩阵
    X = np.column_stack([x1, x2, x3])
    
    # 手动SVD实现PCA
    X_centered = X - X.mean(axis=0)
    
    # SVD分解
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    
    # 前两个主成分
    X_pca_2d = U[:, :2] * S[:2]
    
    # sklearn PCA对比
    pca = PCA(n_components=2)
    X_pca_sklearn = pca.fit_transform(X)
    
    print("方差解释比例:", pca.explained_variance_ratio_)
    print("累计方差解释:", np.cumsum(pca.explained_variance_ratio_))
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    ax1 = axes[0]
    ax1.scatter(X[:, 0], X[:, 1], alpha=0.5)
    ax1.set_xlabel('X1')
    ax1.set_ylabel('X2')
    ax1.set_title('原始数据 (3D投影)')
    
    ax2 = axes[1]
    ax2.scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], alpha=0.5, c='orange')
    ax2.set_xlabel('PC1')
    ax2.set_ylabel('PC2')
    ax2.set_title('SVD/PCA 降维结果')
    
    ax3 = axes[2]
    singular_values = S ** 2 / (n_samples - 1)
    variance_ratio = singular_values / singular_values.sum()
    ax3.bar(['PC1', 'PC2', 'PC3'], variance_ratio)
    ax3.set_ylabel('方差解释比例')
    ax3.set_title('各主成分方差贡献')
    
    plt.tight_layout()
    plt.savefig('pca_example.png', dpi=150)
    plt.show()
    
    return X_pca_2d

if __name__ == "__main__":
    # PCA示例
    X_pca = pca_example()
```

### 5.3 图像压缩示例

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread

def compress_image_svd(image_path,保留比例=0.99):
    """
    使用SVD进行图像压缩
    
    参数:
        image_path: 图像路径
        保留比例: 保留的能量比例（0到1之间）
    """
    # 读取图像
    img = imread(image_path)
    
    # 转为灰度图（如果是彩色）
    if len(img.shape) == 3:
        img_gray = np.mean(img, axis=2)
    else:
        img_gray = img
    
    img_gray = img_gray.astype(np.float64)
    
    # SVD分解
    U, S, Vt = np.linalg.svd(img_gray, full_matrices=False)
    
    # 计算保留能量
    total_energy = np.sum(S**2)
    cumulative_energy = np.cumsum(S**2) / total_energy
    
    # 找到满足保留比例的k值
    k = np.searchsorted(cumulative_energy, 保留比例) + 1
    
    print(f"原始奇异值数量: {len(S)}")
    print(f"保留 {k} 个奇异值达到 {保留比例*100:.1f}% 能量")
    
    # 重构图像
    img_compressed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    
    # 计算压缩比
    original_size = img_gray.shape[0] * img_gray.shape[1]
    compressed_size = k * (img_gray.shape[0] + img_gray.shape[1] + 1)
    compression_ratio = original_size / compressed_size
    
    print(f"压缩比: {compression_ratio:.2f}:1")
    
    # 计算PSNR
    mse = np.mean((img_gray - img_compressed)**2)
    if mse > 0:
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    else:
        psnr = float('inf')
    print(f"PSNR: {psnr:.2f} dB")
    
    return img_compressed, k, S, U, Vt

def plot_svd_analysis(S):
    """绘制奇异值分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 奇异值分布
    axes[0].semilogy(S, 'b-', linewidth=2)
    axes[0].set_xlabel('Index')
    axes[0].set_ylabel('Singular Value (log scale)')
    axes[0].set_title('奇异值分布')
    axes[0].grid(True, alpha=0.3)
    
    # 累积能量
    total = np.sum(S**2)
    cumsum = np.cumsum(S**2) / total * 100
    axes[1].plot(cumsum, 'r-', linewidth=2)
    axes[1].axhline(y=90, color='g', linestyle='--', label='90%')
    axes[1].axhline(y=95, color='orange', linestyle='--', label='95%')
    axes[1].axhline(y=99, color='purple', linestyle='--', label='99%')
    axes[1].set_xlabel('Number of Singular Values')
    axes[1].set_ylabel('Cumulative Energy (%)')
    axes[1].set_title('累积能量分布')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('svd_analysis.png', dpi=150)
    plt.show()

def visualize_compression_levels(U, S, Vt, original_shape, levels=[5, 20, 50, 100]):
    """可视化不同压缩级别的效果"""
    m, n = original_shape
    
    fig, axes = plt.subplots(2, len(levels)//2 + 1, figsize=(15, 8))
    axes = axes.flatten()
    
    # 原始图像
    reconstructed_full = U @ np.diag(S) @ Vt
    axes[0].imshow(reconstructed_full, cmap='gray')
    axes[0].set_title(f'原始 ({m}×{n})')
    axes[0].axis('off')
    
    for idx, k in enumerate(levels):
        # 截断SVD
        reconstructed = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
        
        # 计算压缩比
        compression_ratio = (m * n) / (k * (m + n + 1))
        
        axes[idx+1].im