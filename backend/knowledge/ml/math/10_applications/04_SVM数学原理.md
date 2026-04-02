我将基于已有的知识库为您撰写这篇完整的SVM数学原理文档。

---

# 支持向量机（Support Vector Machine）数学原理

## 一、引言

支持向量机（Support Vector Machine，SVM）是一种经典的监督学习算法，主要用于分类和回归任务。SVM 的核心思想是在特征空间中寻找一个最优分离超平面，使得两个类别之间的间隔（margin）最大化。SVM 由 Vladimir Vapnik 和同事们在 1990 年代提出，基于统计学习理论和结构风险最小化原则，在小样本、非线性、高维分类问题中表现出色。

《Mathematics for Machine Learning》第 12 章系统介绍了 SVM 的数学基础，包括几何间隔、优化理论、拉格朗日对偶、核技巧等内容。本文档将详细推导 SVM 的完整数学框架。

---

## 二、分离超平面与间隔

### 2.1 超平面的定义

在 $n$ 维欧几里得空间 $\mathbb{R}^n$ 中，**分离超平面**（Separating Hyperplane）定义为：

$$\boxed{w^\top x + b = 0}$$

其中：
- $w \in \mathbb{R}^n$ 是超平面的**法向量**（normal vector），决定了超平面的方向
- $b \in \mathbb{R}$ 是**偏置项**（bias term），决定了超平面到原点的距离
- $x \in \mathbb{R}^n$ 是特征向量

超平面将特征空间划分为两个半空间：
- 正类：$w^\top x + b > 0$
- 负类：$w^\top x + b < 0$

对于二分类问题，我们用 $y_i \in \{-1, +1\}$ 表示类别标签。

### 2.2 函数间隔（Functional Margin）

给定训练样本 $(x_i, y_i)$，定义其**函数间隔**为：

$$\hat{\gamma}_i = y_i(w^\top x_i + b)$$

函数间隔的性质：
1. 当样本正确分类时，$\hat{\gamma}_i > 0$；错误分类时，$\hat{\gamma}_i < 0$
2. 函数间隔可以任意放大或缩小：如果我们将 $(w, b)$ 替换为 $(2w, 2b)$，分类结果不变，但函数间隔翻倍

定义训练集上所有样本的函数间隔为：

$$\hat{\gamma} = \min_{i=1,\ldots,n} \hat{\gamma}_i$$

函数间隔的局限性在于它随参数尺度变化，不能作为几何间隔的直接度量。

### 2.3 几何间隔（Geometric Margin）

**几何间隔**定义为样本点到超平面的垂直距离，考虑方向：

$$\gamma_i = \frac{y_i(w^\top x_i + b)}{\|w\|}$$

几何间隔的特点：
- **尺度不变性**：对 $(w, b)$ 进行同等尺度的缩放，几何间隔保持不变
- 具有明确的几何意义

定义训练集上所有样本的几何间隔为：

$$\gamma = \min_{i=1,\ldots,n} \gamma_i = \frac{\hat{\gamma}}{\|w\|}$$

### 2.4 间隔最大化的几何直观

SVM 的目标是找到一个超平面，使得几何间隔最大化：

$$\max_{w,b} \quad \gamma \quad \text{s.t.} \quad \frac{y_i(w^\top x_i + b)}{\|w\|} \geq \gamma, \quad \forall i$$

这等价于：

$$\max_{w,b} \quad \frac{\hat{\gamma}}{\|w\|} \quad \text{s.t.} \quad y_i(w^\top x_i + b) \geq \hat{\gamma}, \quad \forall i$$

为简化计算，令 $\hat{\gamma} = 1$（这不会影响优化问题的解，因为 $\|w\|$ 会相应调整），得到：

$$\boxed{\min_{w,b} \frac{1}{2}\|w\|^2 \quad \text{s.t.} \quad y_i(w^\top x_i + b) \geq 1, \quad \forall i}$$

---

## 三、硬间隔 SVM（Hard Margin SVM）

### 3.1 原始优化问题

**硬间隔 SVM** 假设数据是**线性可分**的，即存在一个超平面能够完美分离两类数据。其优化问题为：

$$\boxed{\begin{aligned}
\min_{w,b} \quad & \frac{1}{2}\|w\|^2 \\
\text{s.t.} \quad & y_i(w^\top x_i + b) \geq 1, \quad i = 1, 2, \ldots, n
\end{aligned}}$$

这是一个**凸二次规划**（Convex Quadratic Programming）问题：
- 目标函数：$\frac{1}{2}\|w\|^2$ 是严格凸的
- 约束条件：线性不等式约束

该问题的解存在且唯一。

### 3.2 几何解释

在最优解处：
- **支持向量**（Support Vectors）：恰好满足 $y_i(w^\top x_i + b) = 1$ 的样本点
- **间隔边界**（Margin Boundaries）：超平面 $w^\top x + b = 1$ 和 $w^\top x + b = -1$
- **最大间隔**：$2\gamma = \frac{2}{\|w\|}$

---

## 四、拉格朗日对偶推导

### 4.1 拉格朗日函数

引入拉格朗日乘子 $\alpha_i \geq 0$，构造拉格朗日函数：

$$\mathcal{L}(w, b, \alpha) = \frac{1}{2}\|w\|^2 - \sum_{i=1}^{n}\alpha_i[y_i(w^\top x_i + b) - 1]$$

其中 $\alpha = (\alpha_1, \alpha_2, \ldots, \alpha_n)^\top$。

### 4.2 原始问题的拉格朗日形式

原始问题可以写成：

$$\min_{w,b} \max_{\alpha \geq 0} \mathcal{L}(w, b, \alpha)$$

由于目标函数是凸的，约束是仿射的，根据**强对偶定理**（Strong Duality Theorem），如果原始问题有解，则：

$$\min_{w,b} \max_{\alpha \geq 0} \mathcal{L}(w, b, \alpha) = \max_{\alpha \geq 0} \min_{w,b} \mathcal{L}(w, b, \alpha)$$

### 4.3 对 $w$ 和 $b$ 求极小

对 $w$ 求偏导并令其为 0：

$$\frac{\partial \mathcal{L}}{\partial w} = w - \sum_{i=1}^{n}\alpha_i y_i x_i = 0 \implies \boxed{w^* = \sum_{i=1}^{n}\alpha_i y_i x_i}$$

对 $b$ 求偏导并令其为 0：

$$\frac{\partial \mathcal{L}}{\partial b} = -\sum_{i=1}^{n}\alpha_i y_i = 0 \implies \boxed{\sum_{i=1}^{n}\alpha_i y_i = 0}$$

### 4.4 代入原函数

将 $w^*$ 代入 $\mathcal{L}$：

$$\mathcal{L}(\alpha) = \frac{1}{2}\left\|\sum_{i=1}^{n}\alpha_i y_i x_i\right\|^2 - \sum_{i=1}^{n}\alpha_i y_i\left(\left(\sum_{j=1}^{n}\alpha_j y_j x_j\right)^\top x_i + b\right) + \sum_{i=1}^{n}\alpha_i$$

展开第一项：

$$\frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j x_i^\top x_j - \sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j x_i^\top x_j + \sum_{i=1}^{n}\alpha_i$$

利用 $\sum_{i=1}^{n}\alpha_i y_i = 0$ 消去 $b$ 相关项，整理得：

$$\mathcal{L}(\alpha) = \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j x_i^\top x_j$$

### 4.5 对偶优化问题

因此，**对偶问题**为：

$$\boxed{\begin{aligned}
\max_{\alpha} \quad & \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j x_i^\top x_j \\
\text{s.t.} \quad & \alpha_i \geq 0, \quad i = 1, 2, \ldots, n \\
& \sum_{i=1}^{n}\alpha_i y_i = 0
\end{aligned}}$$

这是一个关于 $\alpha$ 的二次优化问题。

### 4.6 求得原始解

解得 $\alpha^*$ 后，原始问题的解为：

$$w^* = \sum_{i=1}^{n}\alpha_i^* y_i x_i$$

偏置 $b^*$ 可以通过支持向量求得：

$$b^* = y_k - w^\top x_k \quad \text{for any support vector } x_k \text{ with } \alpha_k > 0$$

---

## 五、KKT 条件与支持向量

### 5.1 KKT 条件详解

对于 SVM 原始-对偶问题，**Karush-Kuhn-Tucker（KKT）条件**是解的最优性必要条件：

1. **原始约束**：
   $$y_i(w^\top x_i + b) - 1 \geq 0, \quad \forall i$$

2. **对偶可行**：
   $$\alpha_i \geq 0, \quad \forall i$$

3. **互补松弛**（Complementary Slackness）：
   $$\alpha_i [y_i(w^\top x_i + b) - 1] = 0, \quad \forall i$$

4. **原始可行**（稳定性条件）：
   $$\frac{\partial \mathcal{L}}{\partial w} = 0: \quad w - \sum_{i=1}^{n}\alpha_i y_i x_i = 0$$
   $$\frac{\partial \mathcal{L}}{\partial b} = 0: \quad \sum_{i=1}^{n}\alpha_i y_i = 0$$

### 5.2 支持向量的性质

根据互补松弛条件：

- **若 $\alpha_i = 0$**：样本点不在间隔边界上，对分类超平面没有贡献
- **若 $0 < \alpha_i < C$**（软间隔情况）：样本点在间隔边界上
- **若 $\alpha_i > 0$**（硬间隔情况）：样本点满足 $y_i(w^\top x_i + b) = 1$，即在间隔边界上，称为**支持向量**

支持向量是训练集中最"困难"的样本点，它们决定了最大间隔超平面的位置。

---

## 六、软间隔 SVM（Soft Margin SVM）

### 6.1 引入松弛变量

硬间隔 SVM 要求数据线性可分，当数据不完全线性可分时，需要引入**松弛变量** $\xi_i \geq 0$ 来允许部分样本违反间隔约束。

软间隔 SVM 的约束变为：

$$y_i(w^\top x_i + b) \geq 1 - \xi_i, \quad \forall i$$

其中 $\xi_i$ 是第 $i$ 个样本的松弛变量。

### 6.2 优化目标

为惩罚违反约束的样本，在目标函数中加入正则化项：

$$\boxed{\begin{aligned}
\min_{w,b,\xi} \quad & \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i \\
\text{s.t.} \quad & y_i(w^\top x_i + b) \geq 1 - \xi_i, \quad i = 1, 2, \ldots, n \\
& \xi_i \geq 0, \quad i = 1, 2, \ldots, n
\end{aligned}}$$

其中 $C > 0$ 是**正则化参数**（也称惩罚参数）：
- $C$ 越大：对误分类的惩罚越重，模型越"硬"
- $C$ 越小：允许更多样本违反约束，模型越"软"

### 6.3 软间隔的对偶问题

构造拉格朗日函数：

$$\mathcal{L}(w, b, \xi, \alpha, \mu) = \frac{1}{2}\|w\|^2 + C\sum_{i=1}^{n}\xi_i - \sum_{i=1}^{n}\alpha_i[y_i(w^\top x_i + b) - 1 + \xi_i] - \sum_{i=1}^{n}\mu_i \xi_i$$

其中 $\alpha_i \geq 0$，$\mu_i \geq 0$ 是拉格朗日乘子。

求导并令其为 0：

$$\frac{\partial \mathcal{L}}{\partial w} = 0 \implies w = \sum_{i=1}^{n}\alpha_i y_i x_i$$

$$\frac{\partial \mathcal{L}}{\partial b} = 0 \implies \sum_{i=1}^{n}\alpha_i y_i = 0$$

$$\frac{\partial \mathcal{L}}{\partial \xi_i} = 0 \implies C - \alpha_i - \mu_i = 0 \implies \alpha_i \leq C$$

### 6.4 软间隔对偶问题

软间隔 SVM 的对偶问题为：

$$\boxed{\begin{aligned}
\max_{\alpha} \quad & \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j x_i^\top x_j \\
\text{s.t.} \quad & 0 \leq \alpha_i \leq C, \quad i = 1, 2, \ldots, n \\
& \sum_{i=1}^{n}\alpha_i y_i = 0
\end{aligned}}$$

相比硬间隔，软间隔的对偶问题多了 $\alpha_i \leq C$ 的约束。

### 6.5 软间隔的 KKT 条件

软间隔的互补松弛条件为：

$$\alpha_i [y_i(w^\top x_i + b) - 1 + \xi_i] = 0, \quad \forall i$$
$$\mu_i \xi_i = 0, \quad \forall i$$

由此可得：
- **若 $\alpha_i = 0$**：样本被正确分类且在间隔边界外
- **若 $0 < \alpha_i < C$**：样本在间隔边界上，$\xi_i = 0$，$\mu_i > 0$
- **若 $\alpha_i = C$**：样本在间隔边界内或被误分类，$\xi_i > 0$

---

## 七、核技巧（Kernel Trick）

### 7.1 从线性到非线性

当数据在原始特征空间中线性不可分时，可以通过**特征映射** $\phi(x)$ 将数据映射到高维甚至无穷维的特征空间：

$$\phi: \mathbb{R}^d \rightarrow \mathcal{H}$$

在高维空间中，数据可能变得线性可分，从而使用线性 SVM 进行分类。

### 7.2 核函数的定义

定义**核函数**（Kernel Function）为：

$$k(x_i, x_j) = \langle \phi(x_i), \phi(x_j) \rangle = \phi(x_i)^\top \phi(x_j)$$

核函数计算的是映射后特征空间中向量的内积，无需显式计算 $\phi(x)$。

### 7.3 对偶问题的核化

将 $x_i^\top x_j$ 替换为 $k(x_i, x_j)$，核化后的对偶问题为：

$$\boxed{\begin{aligned}
\max_{\alpha} \quad & \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i=1}^{n}\sum_{j=1}^{n}\alpha_i \alpha_j y_i y_j k(x_i, x_j) \\
\text{s.t.} \quad & 0 \leq \alpha_i \leq C, \quad i = 1, 2, \ldots, n \\
& \sum_{i=1}^{n}\alpha_i y_i = 0
\end{aligned}}$$

分类决策函数变为：

$$f(x) = w^\top \phi(x) + b = \sum_{i=1}^{n}\alpha_i y_i \phi(x_i)^\top \phi(x) + b = \sum_{i=1}^{n}\alpha_i y_i k(x_i, x) + b$$

### 7.4 核函数的有效性条件

根据 **Mercer 定理**，核函数 $k(x, y)$ 有效的充要条件是：对于任意有限样本集 $\{x_1, x_2, \ldots, x_n\}$，核矩阵（Gram 矩阵）：

$$K = \begin{bmatrix} k(x_1, x_1) & k(x_1, x_2) & \cdots & k(x_1, x_n) \\ k(x_2, x_1) & k(x_2, x_2) & \cdots & k(x_2, x_n) \\ \vdots & \vdots & \ddots & \vdots \\ k(x_n, x_1) & k(x_n, x_2) & \cdots & k(x_n, x_n) \end{bmatrix}$$

是**半正定的**（Positive Semi-Definite）。

---

## 八、常用核函数

### 8.1 线性核（Linear Kernel）

$$k_{\text{linear}}(x_i, x_j) = x_i^\top x_j$$

特点：
- 形式最简单，计算效率高
- 适用于高维稀疏数据（如文本分类）
- 等价于原始空间中的线性分类器

### 8.2 多项式核（Polynomial Kernel）

$$k_{\text{poly}}(x_i, x_j) = (\gamma x_i^\top x_j + r)^d$$

其中：
- $\gamma > 0$：缩放参数
- $r \geq 0$：核常数项
- $d \in \mathbb{N}$：多项式阶数

特点：
- 可以捕捉特征之间的交互
- 核矩阵不是稀疏的
- 参数较多，需要仔细调参

### 8.3 高斯径向基核（RBF Kernel）

$$k_{\text{RBF}}(x_i, x_j) = \exp\left(-\frac{\|x_i - x_j\|^2}{2\sigma^2}\right) = \exp(-\gamma \|x_i - x_j\|^2)$$

其中 $\gamma = \frac{1}{2\sigma^2}$。

特点：
- 将数据映射到无穷维空间
- 只有两个超参数（$C$ 和 $\gamma$）
- 对大多数问题表现良好，是最常用的核函数
- 具有局部特性，测试样本只与附近的训练样本相关

### 8.4 核函数对比

| 核函数 | 表达式 | 特点 | 适用场景 |
|--------|--------|------|----------|
| 线性核 | $x_i^\top x_j$ | 简单高效 | 高维稀疏数据 |
| 多项式核 | $(\gamma x_i^\top x_j + r)^d$ | 交互特征 | 低维数据 |
| RBF 核 | $\exp(-\gamma \|x_i - x_j\|^2)$ | 通用性强 | 通用场景 |

### 8.5 其他核函数

**Sigmoid 核**：
$$k(x_i, x_j) = \tanh(\gamma x_i^\top x_j + r)$$

**拉普拉斯核**：
$$k(x_i, x_j) = \exp\left(-\frac{\|x_i - x_j\|}{\sigma}\right)$$

**字符串核**：用于文本、DNA序列等字符串数据

---

## 九、数值求解：SMO 算法

### 9.1 SMO 的基本思想

**Sequential Minimal Optimization（SMO）** 算法由 John Platt 于 1998 年提出，是求解 SVM 对偶问题最常用的方法。

SMO 的核心思想是：**每次只优化两个拉格朗日乘子** $\alpha_i$ 和 $\alpha_j$，固定其他乘子，因为两个变量的优化问题有解析解。

### 9.2 两个变量的优化

考虑两个变量 $\alpha_1$ 和 $\alpha_2$ 的子问题。根据约束 $\sum_{i=1}^{n}\alpha_i y_i = 0$：

$$\alpha_1 y_1 + \alpha_2 y_2 = -\sum_{i=3}^{n}\alpha_i y_i = \zeta \quad (\text{常数})$$

因此 $\alpha_1$ 和 $\alpha_2$ 在一条直线上取值。

设 $y_1 \neq y_2$（若 $y_1 = y_2$，类似推导），则：

$$\alpha_1 - \alpha_2 = \frac{\zeta}{y_1} \quad \text{或} \quad \alpha_2 - \alpha_1 = \frac{\zeta}{y_2}$$

$\alpha_2$ 的可行域为：

$$L \leq \alpha_2 \leq H$$

其中：
- 若 $y_1 \neq y_2$：
  $$L = \max(0, \alpha_2^{\text{old}} - \alpha_1^{\text{old}}), \quad H = \min(C, C + \alpha_2^{\text{old}} - \alpha_1^{\text{old}})$$
- 若 $y_1 = y_2$：
  $$L = \max(0, \alpha_1^{\text{old}} + \alpha_2^{\text{old}} - C), \quad H = \min(C, \alpha_1^{\text{old}} + \alpha_2^{\text{old}})$$

### 9.3 解析解

目标函数关于 $\alpha_2$ 是二次函数，可以求得解析解：

$$\alpha_2^{\text{new}} = \alpha_2^{\text{old}} + \frac{y_2(E_1 - E_2)}{\eta}$$

其中：
- $E_i = f(x_i) - y_i$ 是预测误差
- $\eta = 2k(x_1, x_2) - k(x_1, x_1) - k(x_2, x_2)$ 是二阶导数

剪切后的解：

$$\alpha_2^{\text{new,clipped}} = \begin{cases} H & \text{if } \alpha_2^{\text{new}} > H \\ \alpha_2^{\text{new}} & \text{if } L \leq \alpha_2^{\text{new}} \leq H \\ L & \text{if } \alpha_2^{\text{new}} < L \end{cases}$$

然后更新 $\alpha_1$：

$$\alpha_1^{\text{new}} = \alpha_1^{\text{old}} + y_1 y_2 (\alpha_2^{\text{old}} - \alpha_2^{\text{new,clipped}})$$

### 9.4 启发式选择变量

SMO 使用启发式策略选择要优化的变量：

1. **外循环**：选择第一个违反 KKT 条件的 $\alpha_i$
   - 优先选择 $0 < \alpha_i < C$ 的样本（non-bound 样本），因为它们更可能违反 KKT
   - 遍历所有样本直到没有违反 KKT 的样本
   - 在遍历过程中，检查所有 $0 < \alpha_i < C$ 的样本

2. **内循环**：选择第二个变量 $\alpha_j$ 使得 $|E_i - E_j|$ 最大
   - 如果所有 $\alpha_j$ 都已遍历且未找到合适的改进，选择随机 $\alpha_j$

### 9.5 偏置 $b$ 的更新

每次更新 $\alpha_1$ 和 $\alpha_2$ 后，重新计算偏置：

$$b_1 = y_1 - \sum_{i=3}^{n}\alpha_i y_i k(x_i, x_1)$$

$$b_2 = y_2 - \sum_{i=3}^{n}\alpha_i y_i k(x_i, x_2)$$

如果 $0 < \alpha_1^{\text{new}} < C$ 且 $0 < \alpha_2^{\text{new}} < C$：

$$b^{\text{new}} = \frac{b_1 + b_2}{2}$$

否则，选择界内的 $\alpha$ 对应的 $b$。

### 9.6 SMO 算法流程

```
输入: 训练数据 (x_i, y_i), i = 1,...,n, 参数 C, 容差 tol
初始化: α = 0, b = 0
num_changed = 0

while num_changed > 0 or examine_all:
    num_changed = 0
    if examine_all == True:
        for i in range(n):
            num_changed += examine_example(i)
    else:
        for i in range(n):
            if 0 < α[i] < C:  # non-bound 样本
                num_changed += examine_example(i)
    
    if examine_all == True:
        examine_all = False
    elif num_changed == 0:
        examine_all = True

输出: α, b
```

---

## 十、Python 实现

### 10.1 使用 scikit-learn 实现 SVM

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 生成模拟数据集
np.random.seed(42)

# 数据集1：线性可分数据
X1, y1 = make_classification(
    n_samples=200, n_features=2, n_informative=2, 
    n_redundant=0, n_clusters_per_class=1, 
    class_sep=1.5, random_state=42
)
y1 = np.where(y1 == 0, -1, 1)

# 数据集2：非线性可分数据（双月形）
X2, y2 = make_moons(n_samples=200, noise=0.1, random_state=42)
y2 = np.where(y2 == 0, -1, 1)


def plot_decision_boundary(X, y, model, title, ax):
    """绘制决策边界"""
    h = 0.02  # 网格步长
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', 
               marker='o', label='Class +1', edgecolors='k', s=50)
    ax.scatter(X[y == -1, 0], X[y == -1, 1], c='red', 
               marker='s', label='Class -1', edgecolors='k', s=50)
    
    # 标记支持向量
    sv = model.support_vectors_
    ax.scatter(sv[:, 0], sv