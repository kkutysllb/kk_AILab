# 支持向量机（SVM）原理深入解析

---

## 目录

1. [直觉理解：最大间隔分类器](#1-直觉理解最大间隔分类器)
2. [硬间隔 SVM](#2-硬间隔-svm)
3. [拉格朗日对偶推导](#3-拉格朗日对偶推导)
4. [软间隔 SVM](#4-软间隔-svm)
5. [核技巧](#5-核技巧)
6. [多分类 SVM](#6-多分类-svm)
7. [SVR（支持向量回归）](#7-svr支持向量回归)
8. [Python 实现](#8-python-实现)

---

## 1. 直觉理解：最大间隔分类器

### 1.1 什么是支持向量机

支持向量机（Support Vector Machine，SVM）是一种经典的监督学习算法，主要用于**分类**和**回归**任务。其核心思想可以用一句话概括：

> **找到一条最优的决策边界，使得两类样本之间的间隔（margin）最大化。**

### 1.2 几何直觉

想象我们在平面上有两类点（红点和蓝点），需要用一条直线将它们分开：

```
        ● ● ●                    ■ ■ ■
      ● ● ● ●                  ■ ■ ■ ■
        ● ● ●                    ■ ■ ■
              ════════════════════════  ← 决策边界（最大间隔分类器）
              ↑                          
            间隔最大                     
```

**为什么最大化间隔很重要？**

1. **泛化能力**：较大的间隔意味着分类器对噪声和扰动更鲁棒
2. **统计理论支持**：基于结构风险最小化原则，间隔越大，泛化误差上界越小
3. **防止过拟合**：间隔最大化本质上是一种正则化形式

### 1.3 关键概念：支持向量

```
    ● ● ●                    ■ ■ ■
  ● ● ● ● ← 支持向量 → ■ ■ ■ ■ ← 支持向量
    ● ● ●                    ■ ■ ■
         ←─────────d─────────→
                  间隔
              ═══════════════  ← 决策边界
```

**支持向量（Support Vectors）**是距离决策边界最近的样本点，它们"支撑"起整个分类器。只有这些点会影响最终的决策边界，其他远离边界的点对模型没有影响。

---

## 2. 硬间隔 SVM

硬间隔 SVM（Hard-Margin SVM）假设数据是**线性可分**的，即存在一条超平面能够完美分开两类样本。

### 2.1 决策超平面

在 $n$ 维特征空间中，决策超平面定义为：

$$\boxed{w^\top x + b = 0}$$

其中：
- $w \in \mathbb{R}^n$：法向量，决定超平面的方向
- $b \in \mathbb{R}$：偏置项，决定超平面的位置

对于任意样本 $x_i$，分类决策规则为：

$$\hat{y}_i = \text{sign}(w^\top x_i + b)$$

即：
- 若 $w^\top x_i + b > 0$，则预测为正类（+1）
- 若 $w^\top x_i + b < 0$，则预测为负类（-1）

### 2.2 函数间隔与几何间隔

**函数间隔（Functional Margin）**

对于单个样本 $(x_i, y_i)$，函数间隔定义为：

$$\hat{\gamma}_i = y_i(w^\top x_i + b)$$

对于整个数据集，函数间隔为：

$$\hat{\gamma} = \min_{i} \hat{\gamma}_i$$

**几何间隔（Geometric Margin）**

函数间隔的问题在于：当 $(w, b)$ 同时缩放时，超平面不变，但函数间隔会改变。因此引入几何间隔：

$$\gamma_i = \frac{y_i(w^\top x_i + b)}{\|w\|}$$

几何间隔具有**几何意义**——表示样本点到超平面的垂直距离，且对 $(w, b)$ 的缩放不变。

整个数据集的几何间隔为：

$$\gamma = \min_{i} \gamma_i = \frac{\hat{\gamma}}{\|w\|}$$

### 2.3 优化问题

硬间隔 SVM 的目标是**最大化几何间隔**，同时确保所有样本被正确分类：

$$\max_{w,b} \quad \gamma = \frac{\hat{\gamma}}{\|w\|}$$

$$\text{s.t.} \quad y_i(w^\top x_i + b) \geq \hat{\gamma}, \quad \forall i$$

由于函数间隔 $\hat{\gamma}$ 可以任意缩放（不影响超平面），我们将其固定为 1，得到标准形式：

$$\boxed{\min_{w,b} \frac{1}{2}\|w\|^2 \quad \text{s.t.} \quad y_i(w^\top x_i + b) \geq 1, \quad \forall i}$$

这是一个**凸二次规划（QP）问题**，具有全局最优解。

### 2.4 几何解释

```
                        法向量 w
                           ↓
                           ‖
                           ‖
    ● ● ● ● ● ● ● ● ● ● ■ ■ ■ ■ ■ ■ ■ ■ ■ ■
    |                 |   |                   |
    |                 |<->|                   |
    |           间隔 = 1/‖w‖                  |
    |                 |                       |
    |<───── 2/‖w‖ ────>|  ← 总间隔（两类之间）
    |                 |                       |
```

**为什么最小化 $\|w\|^2$ 等价于最大化间隔？**

间隔 = $2/\|w\|$，因此：
- 最小化 $\|w\|$ ⟺ 最大化 $1/\|w\|$ ⟺ 最大化间隔

---

## 3. 拉格朗日对偶推导

### 3.1 原始问题

硬间隔 SVM 的原始优化问题：

$$\min_{w,b} \quad \frac{1}{2}\|w\|^2$$

$$\text{s.t.} \quad y_i(w^\top x_i + b) \geq 1, \quad i = 1, 2, \ldots, m$$

### 3.2 拉格朗日函数

引入拉格朗日乘子 $\alpha_i \geq 0$，构造拉格朗日函数：

$$\mathcal{L}(w, b, \alpha) = \frac{1}{2}\|w\|^2 - \sum_{i=1}^{m} \alpha_i [y_i(w^\top x_i + b) - 1]$$

### 3.3 对偶问题推导

**步骤 1：求解关于 $w$ 和 $b$ 的极小值**

对 $w$ 求偏导并令为零：

$$\frac{\partial \mathcal{L}}{\partial w} = w - \sum_{i=1}^{m} \alpha_i y_i x_i = 0 \implies \boxed{w^* = \sum_{i=1}^{m} \alpha_i y_i x_i}$$

对 $b$ 求偏导并令为零：

$$\frac{\partial \mathcal{L}}{\partial b} = -\sum_{i=1}^{m} \alpha_i y_i = 0 \implies \boxed{\sum_{i=1}^{m} \alpha_i y_i = 0}$$

**步骤 2：代入原函数**

将 $w^*$ 代入 $\mathcal{L}$：

$$\mathcal{L} = \frac{1}{2}\left\|\sum_{i=1}^{m} \alpha_i y_i x_i\right\|^2 - \sum_{i=1}^{m} \alpha_i [y_i(x_i^\top \sum_{j=1}^{m} \alpha_j y_j x_j + b) - 1]$$

$$= \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j - \sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j - b\sum_{i} \alpha_i y_i + \sum_{i} \alpha_i$$

$$= \sum_{i=1}^{m} \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$

### 3.4 对偶问题

因此，对偶问题为：

$$\max_{\alpha} \quad W(\alpha) = \sum_{i=1}^{m} \alpha_i - \frac{1}{2}\sum_{i=1}^{m}\sum_{j=1}^{m} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$

$$\text{s.t.} \quad \alpha_i \geq 0, \quad i = 1, \ldots, m$$

$$\sum_{i=1}^{m} \alpha_i y_i = 0$$

这是一个关于 $\alpha$ 的二次凸优化问题，比原问题更容易求解（特别是当特征维度高而样本量不太大时）。

### 3.5 KKT 条件与支持向量

原始问题和对偶问题的最优解必须满足 **KKT（Karush-Kuhn-Tucker）条件**：

$$\alpha_i \geq 0 \quad \text{（对偶可行性）}$$

$$y_i(w^\top x_i + b) - 1 \geq 0 \quad \text{（原始可行性）}$$

$$\alpha_i [y_i(w^\top x_i + b) - 1] = 0 \quad \text{（互补松弛性）}$$

$$\sum_{i} \alpha_i y_i = 0 \quad \text{（对 $b$ 求导的可行性）}$$

$$w - \sum_{i} \alpha_i y_i x_i = 0 \quad \text{（对 $w$ 求导的可行性）}$$

**互补松弛性的重要含义：**

- 若 $\alpha_i > 0$，则 $y_i(w^\top x_i + b) = 1$，该样本是**支持向量**（位于间隔边界上）
- 若 $\alpha_i = 0$，则 $y_i(w^\top x_i + b) > 1$，该样本远离间隔边界，不影响模型

### 3.6 决策函数

求解对偶问题得到 $\alpha^*$ 后，决策函数为：

$$f(x) = w^\top x + b = \sum_{i=1}^{m} \alpha_i^* y_i x_i^\top x + b^*$$

预测时只需计算待预测样本与支持向量的内积。

---

## 4. 软间隔 SVM

### 4.1 线性不可分情况

在实际应用中，数据往往不是线性可分的。硬间隔 SVM 会因为少数噪声点或异常值而导致：

1. 无法找到可行解
2. 即使找到解，间隔也会非常小，泛化性能差

```
        ● ● ●                      
      ● ● ● ● ●                   
        ● ● ●                      
              ═══════════════  ← 决策边界
    ■ ■ ■ ■ ■ ■ ■ ■                ← 存在噪声/异常点
       ■ ■ ■                       
```

### 4.2 松弛变量

软间隔 SVM 引入**松弛变量** $\xi_i \geq 0$，允许部分样本违反间隔约束：

$$y_i(w^\top x_i + b) \geq 1 - \xi_i$$

- $\xi_i = 0$：样本满足原始约束
- $0 < \xi_i \leq 1$：样本落在间隔边界和决策边界之间（正确分类）
- $\xi_i > 1$：样本被误分类

### 4.3 优化问题

$$\min_{w,b,\xi} \quad \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{m} \xi_i$$

$$\text{s.t.} \quad y_i(w^\top x_i + b) \geq 1 - \xi_i, \quad \forall i$$

$$\xi_i \geq 0, \quad \forall i$$

### 4.4 惩罚参数 C 的作用

- **C 较大**（如 C = 100）：更严格地惩罚误分类，倾向更小的间隔，可能过拟合
- **C 较小**（如 C = 0.01）：容忍更多误分类，倾向更大的间隔，更强调正则化
- **C → ∞**：退化为硬间隔 SVM
- **C = 0**：只最小化 $\|w\|^2$，忽略分类错误

```
    C 较小：容忍噪声               C 较大：严格分类
    ━━━━━━━━━━━━━━━━━━━           ━━━━━━━━━━━━━━━━━━━
         ● ● ● ● ● ●                  ● ● ●
       ● ● ● ● ● ● ●                ● ● ● ● ●
         ● ● ● ● ● ●                  ● ● ● ●
    ═══════════════════════     ═══════════════════════
    ■ ■ ■ ■ ■ ■ ■ ■ ■ ■ ■        ■ ■ ■ ■ ■ ■ ■
    ■ ■ ■ ■ ■ ■ ■                ■ ■ ■ ■ ■
    间隔大，更平滑                 间隔小，可能过拟合
```

### 4.5 软间隔 SVM 的对偶问题

引入拉格朗日乘子后，软间隔 SVM 的对偶问题为：

$$\max_{\alpha} \quad W(\alpha) = \sum_{i=1}^{m} \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j x_i^\top x_j$$

$$\text{s.t.} \quad 0 \leq \alpha_i \leq C, \quad i = 1, \ldots, m$$

$$\sum_{i=1}^{m} \alpha_i y_i = 0$$

与硬间隔 SVM 相比，唯一的区别是 $\alpha_i$ 有了上下界：$0 \leq \alpha_i \leq C$。

### 4.6 软间隔 SVM 的支持向量

在软间隔 SVM 中，支持向量分为两类：

1. **边界支持向量**（$0 < \alpha_i < C$，$\xi_i = 0$）：恰好位于间隔边界上
2. **松弛支持向量**（$\alpha_i = C$，$\xi_i > 0$）：位于决策边界上或被误分类

---

## 5. 核技巧

### 5.1 从线性到非线性

当数据在原始空间中线性不可分时，我们可以将其映射到**更高维的特征空间**，使其在高维空间中线性可分：

```
原始空间 R²                    特征空间 R³（映射后）
     ● ●                               ●
   ● ● ● ●                          ●   ●
     ● ●                          ●   ●   ●
                                 ●   ●   ●
         ═══  不可分              ╱     ╱
                               ╱     ╱
         × × ×              ×─────────×  ← 线性可分
       × × × × ×
         × × ×
```

**核技巧（Kernel Trick）**的核心思想是：不需要显式计算映射 $\phi(x)$，而是通过核函数直接计算高维空间的内积。

### 5.2 核函数定义

核函数 $k(x, z)$ 定义为映射 $\phi$ 后特征空间的内积：

$$\boxed{k(x, z) = \phi(x)^\top \phi(z)}$$

### 5.3 常用核函数

| 核函数 | 公式 | 参数 | 特点 |
|--------|------|------|------|
| **线性核** | $k(x, z) = x^\top z$ | 无 | 原始空间的内积，最简单 |
| **多项式核** | $k(x, z) = (x^\top z + c)^d$ | $c \geq 0$, $d \in \mathbb{N}$ | 特征维度为 $\binom{n+d}{d}$ |
| **RBF（高斯）核** | $k(x, z) = \exp(-\gamma\|x-z\|^2)$ | $\gamma > 0$ | 无穷维特征空间，最常用 |
| **Sigmoid 核** | $k(x, z) = \tanh(\beta x^\top z + c)$ | $\beta, c$ | 近似神经网络 |

### 5.4 核函数的有效性（Mercer 定理）

一个函数 $k(x, z)$ 是有效核函数的**充要条件**是：对于任意有限数据集，核矩阵 $K$（$K_{ij} = k(x_i, x_j)$）是**半正定矩阵**。

### 5.5 RBF 核详解

RBF（Radial Basis Function）核是最常用的核函数：

$$k(x, z) = \exp\left(-\frac{\|x-z\|^2}{2\sigma^2}\right) = \exp(-\gamma \|x-z\|^2)$$

**几何直觉：**
- 当 $x = z$ 时，$k(x, x) = 1$（自身内积最大）
- 当 $\|x - z\| \to \infty$ 时，$k(x, z) \to 0$（距离越远，相似度越低）
- $\gamma$ 控制相似度的影响范围

```
    γ 较小（宽）                    γ 较大（窄）
    ════════════════               ════════════════
                                     ～
                                  ～
                               ～
                            ～
    ●───────●────────●         ●────●────●  ← 只有近邻有影响
    影响范围大                   影响范围小，更复杂
```

**RBF 核参数选择建议：**

| 参数 | 太小 | 太大 |
|------|------|------|
| C | 模型欠拟合 | 模型过拟合 |
| γ | 模型欠拟合（影响范围太大） | 模型过拟合（影响范围太小） |

### 5.6 核技巧的数学优势

引入核函数后，对偶问题变为：

$$\max_{\alpha} \sum_{i} \alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j y_i y_j k(x_i, x_j)$$

决策函数变为：

$$f(x) = \sum_{i} \alpha_i y_i k(x_i, x) + b$$

**优势：**
1. 不需要显式知道映射 $\phi$
2. 即使 $\phi$ 的维度无限（如 RBF 核），依然可以计算
3. 避免维度灾难（不需要在高维空间存储向量）

---

## 6. 多分类 SVM

SVM 本质上是二分类器，需要通过策略扩展到多分类问题。

### 6.1 One-vs-One（OvO）

**策略：** 对 $K$ 个类别，构建 $\frac{K(K-1)}{2}$ 个二分类器，每对类别训练一个分类器。

```
    类别 1 vs 类别 2    类别 1 vs 类别 3    类别 2 vs 类别 3
        ○○○                  ○○○               ○○○
        ○○○      ○○○         ○○○      ○○○    ■■■      ■■■
        ○○○    ╱  ○○○         ○○○    ╱  ○○○    ■■■    ╱  ■■
        ○○○   ╱    ○○○         ○○○  ╱   ○○○    ■■■  ╱    ■■
        ○○○  ╱      ○○○         ○○○╱    ○○○    ■■■╱      ■■
```

**投票机制：** 预测时，每个分类器进行投票，得票最多的类别获胜。

**优点：** 每个分类器只用到对应两类样本，训练速度快
**缺点：** 需要训练 $\frac{K(K-1)}{2}$ 个分类器，预测时计算量大

### 6.2 One-vs-Rest（OvR）

**策略：** 对 $K$ 个类别，构建 $K$ 个二分类器，每个分类器将某一类与其余所有类区分开。

```
    类别 1 vs 其他    类别 2 vs 其他    类别 3 vs 其他
        ○○○              ○○○              ○○○
        ○○○    ○○○        ○○○    ○○○       ■■■    ■■
        ○○○   ╱  ○○○       ○○○   ╱  ○○○     ■■■   ╱  ■■
        ○○○  ╱    ○○○      ○○○  ╱   ○○○     ■■■  ╱   ■■
    ■■■■■■■■■■■     ■■■■■■■■■■     ■■■■■■■■■■
    类别 1              类别 2            类别 3
```

**优点：** 只需训练 $K$ 个分类器
**缺点：** 存在类别不平衡问题（正负样本数量差异大）

### 6.3 sklearn 中的实现

```python
from sklearn.svm import SVC

# One-vs-Rest（默认）
svc_ovr = SVC(kernel='rbf', decision_function_shape='ovr')

# One-vs-One
svc_ovo = SVC(kernel='rbf', decision_function_shape='ovo')
```

---

## 7. SVR（支持向量回归）

### 7.1 基本思想

支持向量回归（Support Vector Regression，SVR）将 SVM 的间隔思想应用到回归问题。

**核心思想：** 引入一个 $\epsilon$-insensitive 损失函数，忽略落在 $\epsilon$ 管道内的预测误差。

```
        ↑
        │    ╲                    ╱
  目标值 │     ╲                ╱
        │      ╲              ╱
        │       ╲            ╱
        │        ╲    ╱    ╱
        │         ╲╱      ╱
        │          ↑      ↑
        │          │ ε    │ ε
        │          └──────┘
        │          间隔管道
        │
        └──────────────────────→ 输入
```

### 7.2 ε-insensitive 损失函数

$$L_\epsilon(y, f(x)) = 0 \quad \text{if } |y - f(x)| \leq \epsilon$$

$$L_\epsilon(y, f(x)) = |y - f(x)| - \epsilon \quad \text{otherwise}$$

### 7.3 SVR 优化问题

$$\min_{w,b,\xi,\hat{\xi}} \quad \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{m} (\xi_i + \hat{\xi}_i)$$

$$\text{s.t.} \quad y_i - (w^\top x_i + b) \leq \epsilon + \xi_i$$

$$(w^\top x_i + b) - y_i \leq \epsilon + \hat{\xi}_i$$

$$\xi_i, \hat{\xi}_i \geq 0$$

其中：
- $\xi_i$：上方松弛变量（预测值低于真实值）
- $\hat{\xi}_i$：下方松弛变量（预测值高于真实值）
- $\epsilon$：不敏感管道宽度
- $C$：惩罚参数

### 7.4 参数 $\epsilon$ 的作用

| $\epsilon$ | 效果 |
|------------|------|
| 太小 | 模型更复杂，可能过拟合 |
| 太大 | 模型更简单，可能欠拟合 |

---

## 8. Python 实现

### 8.1 基础依赖与数据准备

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC, SVR
from sklearn.datasets import make_moons, make_circles, make_regression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("✅ 依赖库加载完成")
```

### 8.2 决策边界可视化函数

```python
def plot_decision_boundary(X, y, model, title, ax=None):
    """绘制决策边界"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    # 创建网格
    h = 0.02  # 网格步长
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # 预测网格点
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 绘制决策边界和数据点
    ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdBu')
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, s=50, 
                        edgecolors='k', cmap='RdBu')
    
    # 标注支持向量
    if hasattr(model, 'support_vectors_'):
        ax.scatter(model.support_vectors_[:, 0], 
                  model.support_vectors_[:, 1],
                  s=200, facecolors='none', edgecolors='g', 
                  linewidth=2, label='支持向量')
        ax.legend()
    
    ax.set_xlabel('特征 1')
    ax.set_ylabel('特征 2')
    ax.set_title(title)
    
    return ax
```

### 8.3 线性可分数据集上的 SVM

```python
# 生成线性可分数据
np.random.seed(42)
X_linear = np.vstack([
    np.random.randn(50, 2) + [2, 2],   # 类别 1
    np.random.randn(50, 2) + [-2, -2]  # 类别 -1
])
y_linear = np.array([1]*50 + [-1]*50)

# 训练线性 SVM
svm_linear = SVC(kernel='linear', C=1.0)
svm_linear.fit(X_linear, y_linear)

# 可视化
fig, ax = plt.subplots(figsize=(10, 8))
plot_decision_boundary(X_linear, y_linear, svm_linear, 
                       '硬间隔 SVM（线性可分数据）', ax)

# 打印模型信息
print(f"支持向量数量: {len(svm_linear.support_vectors_)}")
print(f"训练准确率: {accuracy_score(y_linear, svm_linear.predict(X_linear)):.2%}")
```

### 8.4 核函数对比实验

```python
# 生成非线性数据（moon 形状）
X_moon, y_moon = make_moons(n_samples=200, noise=0.2, random_state=42)
y_moon = y_moon * 2 - 1  # 转换为 ±1

# 数据标准化
scaler = StandardScaler()
X_moon_scaled = scaler.fit_transform(X_moon)

# 定义不同的核函数
kernels = {
    '线性核': 'linear',
    '多项式核 (d=3)': 'poly',
    'RBF 核': 'rbf',
    'Sigmoid 核': 'sigmoid'
}

# 训练和可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.ravel()

results = {}
for idx, (name, kernel) in enumerate(kernels.items()):
    if kernel == 'poly':
        model = SVC(kernel=kernel, degree=3, C=1.0)
    elif kernel == 'sigmoid':
        model = SVC(kernel=kernel, coef0=1, C=1.0)
    else:
        model = SVC(kernel=kernel, C=1.0)
    
    model.fit(X_moon_scaled, y_moon)
    plot_decision_boundary(X_moon_scaled, y_moon, model,
                          f'{name} ({kernel})', ax=axes[idx])
    
    # 记录结果
    y_pred = model.predict(X_moon_scaled)
    results[name] = {
        'accuracy': accuracy_score(y_moon, y_pred),
        'n_support': len(model.support_vectors_)
    }

# 显示准确率对比
print("\n各核函数在 moon 数据集上的表现：")
for name, result in results.items():
    print(f"  {name}: 准确率={result['accuracy']:.2%}, 支持向量数={result['n_support']}")

# 保存图像
plt.tight_layout()
plt.savefig('svm_kernel_comparison.png', dpi=150, bbox_inches='tight')
print("\n核函数对比图已保存到 svm_kernel_comparison.png")
```

### 8.5 超参数调参实践

```python
# 使用网格搜索调优 RBF 核参数
param_grid = {
    'C': [0.1, 1, 10],
    'gamma': [0.1, 1, 10, 'scale', 'auto']
}

svm_rbf = SVC(kernel='rbf')
grid_search = GridSearchCV(svm_rbf, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_moon_scaled, y_moon)

print(f"最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证准确率: {grid_search.best_score_:.2%}")

# 使用最佳参数的模型进行预测
best_model = grid_search.best_estimator_
fig, ax = plt.subplots(figsize=(10, 8))
plot_decision_boundary(X_moon_scaled, y_moon, best_model,
                      f'RBF SVM (C={best_model.C}, gamma={best_model.gamma})', ax)

# 可视化支持向量
print(f"最佳模型的支持向量数: {len(best_model.support_vectors_)}")
```

### 8.6 多分类策略对比

```python
# 生成多分类数据
from sklearn.datasets import make_classification
X_multi, y_multi = make_classification(
    n_samples=300, n_features=2, n_informative=2,
    n_redundant=0, n_classes=3, n_clusters_per_class=1,
    random_state=42
)

# 数据标准化
X_multi_scaled = StandardScaler().fit_transform(X_multi)

# One-vs-Rest 策略
clf_ovr = OneVsRestClassifier(SVC(kernel='rbf'))
clf_ovr.fit(X_multi_scaled, y_multi)

# One-vs-One 策略
clf_ovo = OneVsOneClassifier(SVC(kernel='rbf'))
clf_ovo.fit(X_multi_scaled, y_multi)

# 对比准确率
y_pred_ovr = clf_ovr.predict(X_multi_scaled)
y_pred_ovo = clf_ovo.predict(X_multi_scaled)

print(f"One-vs-Rest 准确率: {accuracy_score(y_multi, y_pred_ovr):.2%}")
print(f"One-vs-One 准确率: {accuracy_score(y_multi, y_pred_ovo):.2%}")
```