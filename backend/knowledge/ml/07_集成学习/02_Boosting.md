# Boosting 方法：从 AdaBoost 到 XGBoost 完整指南

---

## 1. Boosting 的核心思想

### 1.1 什么是 Boosting

Boosting（提升方法）是一种**集成学习**策略，其核心思想是将多个**弱学习器**（weak learner，通常指比随机猜测略好的模型）组合成一个**强学习器**（strong learner）。

### 1.2 串行训练与关注错误样本

与 Bagging 的并行训练不同，Boosting 采用**串行训练**策略：

```
┌─────────────────────────────────────────────────────────────┐
│                     Boosting 训练流程                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   训练集 → 第1个学习器 → 预测 → 计算错误 → 更新样本权重        │
│                              ↓                               │
│                        关注错误样本                           │
│                              ↓                               │
│                    第2个学习器 → 预测 → 计算错误 → 更新权重    │
│                              ↓                               │
│                        继续关注错误                           │
│                              ↓                               │
│                           ...                                │
│                              ↓                               │
│                    最终组合所有学习器                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**关键机制**：
- 每个学习器重点关注前一个学习器**分类错误**的样本
- 被错分的样本获得**更高权重**，下一轮学习器被迫关注这些困难样本
- 最终通过**加权投票**或**加权求和**组合所有学习器

### 1.3 偏差与方差视角

机器学习中，模型的误差可以分解为：
$$Err(x) = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}$$

| 方法 | 策略 | 主要效果 |
|------|------|----------|
| **Bagging** | 平均多个模型，降低方差 | 减少方差 |
| **Boosting** | 串行学习，逐步修正，降低偏差 | 减少偏差 |

Boosting 的核心是**降低偏差**（Bias Reduction）。通过不断关注错误样本，模型逐渐逼近真实函数。

### 1.4 形式化定义

给定训练集 $D = \{(x_1, y_1), (x_2, y_2), \ldots, (x_N, y_N)\}$，Boosting 的目标是：

$$\hat{F}(x) = \sum_{t=1}^{T} \alpha_t h_t(x)$$

其中：
- $h_t(x)$：第 $t$ 个弱学习器
- $\alpha_t$：第 $t$ 个学习器的权重
- $T$：总共的学习器数量

---

## 2. AdaBoost（Adaptive Boosting）

AdaBoost 由 Freund 和 Schapire 于 1997 年提出，是 Boosting 算法的经典代表。

### 2.1 指数损失函数视角

AdaBoost 可以从**指数损失函数**的角度严格推导出来。

**为什么选择指数损失？**

对于二分类问题（$y \in \{-1, +1\}$），考虑期望风险：
$$R_{exp}(f) = \mathbb{E}_{x,y}[\exp(-y f(x))]$$

其中 $f(x)$ 是分类器的实值输出（未经过 sign 变换）。

**最优分类器**：对 $f(x)$ 求导并令其为 0：
$$\frac{\partial R_{exp}}{\partial f(x)} = -e^{-f(x)} P(y=+1|x) + e^{f(x)} P(y=-1|x) = 0$$

解得：
$$f^*(x) = \frac{1}{2} \ln \frac{P(y=+1|x)}{P(y=-1|x)} = \frac{1}{2} \ln \frac{\eta(x)}{1-\eta(x)}$$

其中 $\eta(x) = P(y=+1|x)$ 是后验概率。

最终分类器：
$$H^*(x) = \text{sign}(f^*(x)) = \text{sign}\left(\frac{1}{2} \ln \frac{\eta(x)}{1-\eta(x)}\right)$$

这正是 Bayes 最优分类器！因此，**最小化指数损失等价于逼近 Bayes 分类器**。

### 2.2 前向分步算法推导

AdaBoost 可以看作**前向分步算法**（Forward Stagewise Algorithm）在指数损失下的特例。

**前向分步算法的目标**：
$$\min_{\alpha, h} \sum_{i=1}^{N} \exp\left(-y_i \sum_{t=1}^{T} \alpha_t h_t(x_i)\right)$$

由于加法形式在指数函数内，直接优化困难，采用**前向逐步**策略：

已知前 $t-1$ 步的加法模型：
$$f_{t-1}(x) = \sum_{k=1}^{t-1} \alpha_k h_k(x)$$

**第 $t$ 步**只需求解：
$$\min_{\alpha_t, h_t} \sum_{i=1}^{N} \exp\left(-y_i \left(f_{t-1}(x_i) + \alpha_t h_t(x_i)\right)\right)$$

令 $w_i^{(t)} = \exp(-y_i f_{t-1}(x_i))$（不依赖于 $\alpha_t, h_t$），简化为：
$$\min_{\alpha_t, h_t} \sum_{i=1}^{N} w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))$$

### 2.3 求解弱分类器 $h_t$

固定 $\alpha_t$，优化 $h_t$：
$$\min_{h_t} \sum_{i=1}^{N} w_i^{(t)} \mathbb{I}(y_i \neq h_t(x_i))$$

**这正是加权错误率最小化**！选择使加权错误率最小的弱分类器：
$$\epsilon_t = \frac{\sum_{i=1}^{N} w_i^{(t)} \mathbb{I}(y_i \neq h_t(x_i))}{\sum_{i=1}^{N} w_i^{(t)}}$$

### 2.4 求解权重 $\alpha_t$

固定 $h_t$，对 $\alpha_t$ 求导：
$$\frac{\partial}{\partial \alpha_t} \sum_{i=1}^{N} w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i)) = 0$$

将样本分为**正确分类**（$y_i = h_t(x_i)$）和**错误分类**（$y_i \neq h_t(x_i)$）两类：

$$\sum_{y_i = h_t(x_i)} w_i^{(t)} e^{-\alpha_t} + \sum_{y_i \neq h_t(x_i)} w_i^{(t)} e^{\alpha_t}$$

对 $\alpha_t$ 求导并令为 0：
$$-\sum_{y_i = h_t(x_i)} w_i^{(t)} e^{-\alpha_t} + \sum_{y_i \neq h_t(x_i)} w_i^{(t)} e^{\alpha_t} = 0$$

整理得：
$$e^{\alpha_t} \sum_{y_i \neq h_t(x_i)} w_i^{(t)} = e^{-\alpha_t} \sum_{y_i = h_t(x_i)} w_i^{(t)}$$

$$e^{2\alpha_t} = \frac{\sum_{y_i = h_t(x_i)} w_i^{(t)}}{\sum_{y_i \neq h_t(x_i)} w_i^{(t)}} = \frac{1 - \epsilon_t}{\epsilon_t}$$

因此：
$$\boxed{\alpha_t = \frac{1}{2} \ln \frac{1-\epsilon_t}{\epsilon_t}}$$

**性质**：
- 当 $\epsilon_t < 0.5$ 时，$\alpha_t > 0$
- $\epsilon_t$ 越小，$\alpha_t$ 越大，该学习器的话语权越大
- 当 $\epsilon_t = 0.5$（随机猜测），$\alpha_t = 0$，该学习器被丢弃

### 2.5 样本权重更新

权重更新公式：
$$w_i^{(t+1)} = w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))$$

**直观理解**：
- 若样本被正确分类（$y_i = h_t(x_i)$）：$w_i^{(t+1)} = w_i^{(t)} e^{-\alpha_t}$，权重**减小**
- 若样本被错误分类（$y_i \neq h_t(x_i)$）：$w_i^{(t+1)} = w_i^{(t)} e^{\alpha_t}$，权重**增大**

用指数形式表示：
$$\boxed{w_i^{(t+1)} = w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))}$$

### 2.6 最终分类器

$$H(x) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$$

或写成加权投票形式。

### 2.7 AdaBoost 算法完整流程

```
┌──────────────────────────────────────────────────────────────────┐
│                        AdaBoost 算法                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  输入: 训练集 D = {(x₁,y₁), ..., (xₙ,yₙ)}, yᵢ ∈ {-1, +1}          │
│        弱学习器算法 LEARN                                          │
│        最大迭代次数 T                                              │
│                                                                  │
│  初始化: wᵢ⁽¹⁾ = 1/n, i = 1, ..., n  (均匀初始权重)               │
│                                                                  │
│  FOR t = 1, 2, ..., T DO:                                        │
│                                                                  │
│    1. 使用权重 w⁽ᵗ⁾ 训练弱分类器 hₜ = LEARN(D, w⁽ᵗ⁾)              │
│                                                                  │
│    2. 计算分类器误差:                                              │
│       εₜ = Σᵢ wᵢ⁽ᵗ⁾ · 𝟙(yᵢ ≠ hₜ(xᵢ))                              │
│                                                                  │
│    3. 计算弱分类器权重:                                            │
│       αₜ = (1/2) · ln((1-εₜ)/εₜ)                                 │
│                                                                  │
│    4. 更新样本权重:                                                │
│       wᵢ⁽ᵗ⁺¹⁾ = wᵢ⁽ᵗ⁾ · exp(-αₜ · yᵢ · hₜ(xᵢ))                   │
│                                                                  │
│    5. 归一化权重:                                                  │
│       wᵢ⁽ᵗ⁺¹⁾ = wᵢ⁽ᵗ⁺¹⁾ / Σⱼ wⱼ⁽ᵗ⁺¹⁾                             │
│                                                                  │
│  END FOR                                                         │
│                                                                  │
│  输出: H(x) = sign(Σₜ αₜ hₜ(x))                                   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 2.8 AdaBoost 的收敛性

AdaBoost 具有以下理论性质：

**定理（AdaBoost 收敛性）**：
训练误差满足：
$$R_{emp}(H) \leq \prod_{t=1}^{T} \sqrt{\epsilon_t(1-\epsilon_t)}$$

**证明**：
训练误差：
$$R_{emp}(H) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}(y_i \neq \text{sign}(F(x_i)))$$

其中 $F(x) = \sum_{t=1}^{T} \alpha_t h_t(x)$。

定义边缘（margin）：
$$\gamma_i = y_i F(x_i) = y_i \sum_{t=1}^{T} \alpha_t h_t(x_i)$$

则：
$$R_{emp}(H) \leq \frac{1}{N} \sum_{i=1}^{N} e^{-\gamma_i} = \prod_{t=1}^{T} \sqrt{\epsilon_t(1-\epsilon_t)}$$

**推论**：随着迭代进行，若每轮的 $\epsilon_t < 0.5 - \delta$（有保证的改进），则训练误差指数级下降。

---

## 3. 梯度提升（Gradient Boosting）

### 3.1 从函数空间理解

传统的梯度下降是在**参数空间**优化：
$$\theta \leftarrow \theta - \eta \cdot \nabla_\theta J(\theta)$$

梯度提升将这一思想推广到**函数空间**：直接优化函数 $F(x)$ 本身！

$$F \leftarrow F - \eta \cdot G$$

其中 $G$ 是函数空间的"梯度"。

### 3.2 梯度下降的函数空间类比

**参数空间梯度下降**：
$$J(\theta) = \sum_{i=1}^{N} L(y_i, F(x_i; \theta))$$
$$\theta_{m} = \theta_{m-1} - \eta \cdot \nabla_\theta \sum_{i=1}^{N} L(y_i, F(x_i; \theta_{m-1}))$$

**函数空间梯度下降**：
$$F_m(x) = F_{m-1}(x) - \eta \cdot \left[\frac{\partial L(y, F(x))}{\partial F(x)}\right]_{F(x)=F_{m-1}(x)}$$

这里 $\frac{\partial L(y, F(x))}{\partial F(x)}$ 是函数空间中的**梯度**，它本身是一个函数。

### 3.3 残差拟合的直觉

考虑**平方损失** $L(y, F(x)) = \frac{1}{2}(y - F(x))^2$：

梯度：
$$\frac{\partial L}{\partial F} = -(y - F(x)) = -(y - F_{m-1}(x))$$

**负梯度就是残差**：
$$-g_m(x_i) = -(y_i - F_{m-1}(x_i)) = r_i^{(m)}$$

因此，对于平方损失，梯度提升等价于**拟合残差**！

### 3.4 一般损失函数的梯度

| 损失函数 | $L(y, F(x))$ | 负梯度 $-g_m(x_i)$ |
|----------|--------------|---------------------|
| 平方损失 | $\frac{1}{2}(y-F)^2$ | $y - F(x)$ |
| 绝对损失 | $|y-F|$ | $\text{sign}(y-F(x))$ |
| Huber 损失 | 见定义 | 调整后的残差 |
| 对数损失 | $\ln(1+e^{-yF})$ | $y \cdot \sigma(-yF)$ |

### 3.5 梯度提升通用框架

```
┌──────────────────────────────────────────────────────────────────┐
│                    Gradient Boosting 算法                        │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  输入: 训练集 D = {(x₁,y₁), ..., (xₙ,yₙ)}                         │
│        损失函数 L(y, F(x))                                       │
│        基学习器 h(x; θ)                                          │
│        迭代次数 M                                                │
│                                                                  │
│  1. 初始化:                                                       │
│     F₀(x) = argmin_γ Σᵢ L(yᵢ, γ)                                │
│     (选择常数 γ 使损失最小)                                       │
│                                                                  │
│  2. FOR m = 1, 2, ..., M DO:                                     │
│                                                                  │
│    a) 计算负梯度（伪残差）:                                        │
│       rᵢᵐ = -[∂L(yᵢ, F(xᵢ))/∂F(xᵢ)]_{F=F_{m-1}}                  │
│       i = 1, 2, ..., N                                           │
│                                                                  │
│    b) 用基学习器拟合伪残差:                                        │
│       θₘ = argmin_θ Σᵢ L(rᵢᵐ, h(xᵢ; θ))                          │
│                                                                  │
│    c) 求解步长（线搜索）:                                         │
│       γₘ = argmin_γ Σᵢ L(yᵢ, F_{m-1}(xᵢ) + γ·h(xᵢ; θₘ))         │
│                                                                  │
│    d) 更新模型:                                                   │
│       Fₘ(x) = F_{m-1}(x) + η · γₘ · h(x; θₘ)                     │
│                                                                  │
│  END FOR                                                         │
│                                                                  │
│  输出: F_M(x)                                                    │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### 3.6 梯度提升的数学推导

**目标函数**：
$$\min_{F} \sum_{i=1}^{N} L(y_i, F(x_i))$$

**第 $m$ 步**：已知 $F_{m-1}$，求解 $F_m = F_{m-1} + \nu \cdot h_m$

对 $F_{m-1}(x_i) + \nu \cdot h_m(x_i)$ 在 $F_{m-1}(x_i)$ 处做**一阶泰勒展开**：

$$L(y_i, F_{m-1} + \nu h_m) \approx L(y_i, F_{m-1}) + \nu h_m(x_i) \cdot \frac{\partial L}{\partial F}\bigg|_{F_{m-1}}$$

因此：
$$\sum_{i=1}^{N} L(y_i, F_{m-1} + \nu h_m) \approx \sum_{i=1}^{N} L(y_i, F_{m-1}) + \nu \sum_{i=1}^{N} h_m(x_i) \cdot g_i$$

其中 $g_i = \frac{\partial L}{\partial F}\big|_{F_{m-1}}$。

要最小化这个近似，我们需要 $h_m(x_i)$ 与 $-g_i$ 相关（因为 $\nu > 0$）：

$$\sum_{i=1}^{N} h_m(x_i) \cdot (-g_i)$$

**定义伪残差**：
$$r_i^{(m)} = -\frac{\partial L(y_i, F)}{\partial F}\bigg|_{F=F_{m-1}}$$

用基学习器 $h_m$ 拟合 $r_i^{(m)}$。

### 3.7 GBDT（Gradient Boosting Decision Tree）

GBDT 是梯度提升与**决策树**结合的产物，是目前最成功的机器学习算法之一。

**特点**：
- 基学习器：决策树（通常是 CART 树）
- 树的加法模型：$F_m(x) = F_{m-1}(x) + \nu \cdot T_m(x; \Theta_m)$
- $\nu$ 是学习率（ shrinkage ），防止过拟合

**GBDT 分类**：
| 类型 | 损失函数 | 拟合目标 |
|------|----------|----------|
| GBDT 回归 | 平方损失 | 残差 $y - F(x)$ |
| GBDT 二分类 | 对数损失 | $\tilde{y} = y \cdot \sigma(-yF(x))$ |
| GBDT 多分类 | softmax 损失 | 多维负梯度 |

---

## 4. XGBoost 关键改进

XGBoost（eXtreme Gradient Boosting）是陈天奇等人 2016 年提出的，是对传统 GBDT 的系统性工程优化和理论改进。

### 4.1 二阶泰勒展开

传统 GBDT 使用一阶导数（梯度），XGBoost 使用**二阶泰勒展开**：

$$L(y_i, F_{m-1} + h_m) \approx L(y_i, F_{m-1}) + g_i h_m(x_i) + \frac{1}{2} h_i h_m^2(x_i)$$

其中：
$$g_i = \frac{\partial L(y_i, F)}{\partial F}\bigg|_{F=F_{m-1}}$$
$$h_i = \frac{\partial^2 L(y_i, F)}{\partial F^2}\bigg|_{F=F_{m-1}}$$

**移除常数项**后，优化目标变为：
$$\sum_{i=1}^{N} \left[ g_i h_m(x_i) + \frac{1}{2} h_i h_m^2(x_i) \right] + \Omega(h_m)$$

其中 $\Omega$ 是正则化项。

### 4.2 正则化目标函数

XGBoost 的目标函数包含**树的复杂度正则化**：

$$\mathcal{L}(\Theta) = \sum_{i=1}^{N} L(y_i, \hat{y}_i) + \sum_{m=1}^{M} \Omega(h_m)$$

其中单棵树的正则化项：
$$\Omega(h) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

- $T$：叶子节点数量
- $w_j$：第 $j$ 个叶子的权重
- $\gamma$：惩罚叶子数量的系数
- $\lambda$：L2 正则化系数

**直观理解**：
- $\gamma T$：惩罚叶子数，鼓励更简单的树结构
- $\frac{1}{2}\lambda \sum w_j^2$：惩罚叶子权重，防止单棵树过于极端

### 4.3 树的分裂增益

设树 $h$ 有 $T$ 个叶子，每个样本 $i$ 落在叶子 $q(x_i)$ 上。

**重新组织目标函数**（按叶子分组）：
$$\mathcal{L} = \sum_{j=1}^{T} \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T$$

其中：
$$G_j = \sum_{i \in R_j} g_i$$
$$H_j = \sum_{i \in R_j} h_i$$

**单叶子最优权重**（对 $w_j$ 求导）：
$$w_j^* = -\frac{G_j}{H_j + \lambda}$$

**最优目标函数值**：
$$\mathcal{L}^* = -\frac{1}{2}\sum_{j=1}^{T} \frac{G_j^2}{H_j + \lambda} + \gamma T$$

### 4.4 分裂增益计算

考虑特征 $k$ 在值 $d$ 处分裂为左右子树：

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L+G_R)^2}{H_L+H_R + \lambda}\right] - \gamma$$

- 第一项：左子树分数
- 第二项：右子树分数
- 第三项：不分裂的分数
- 第四项：分裂带来的复杂度惩罚

**分裂策略**：选择使 Gain 最大的特征和分裂点。

### 4.5 列采样与行采样

**列采样（Column Subsampling）**：
- 每次分裂时，只考虑一部分特征
- 类似于 Random Forest
- 减少过拟合，加速计算

**行采样（Row Subsampling）**：
- 每次迭代使用训练数据的子集
- 通过 `subsample` 参数控制（通常 0.5-0.8）
- 减少过拟合，增加树的多样性

### 4.6 缺失值处理

XGBoost 对缺失值有内置处理机制：

**训练时**：
- 将缺失值样本分别放入左子树和右子树
- 选择使增益更大的方向
- 记录下来用于预测

**预测时**：
- 将缺失值样本放入默认方向

### 4.7 XGBoost 完整目标函数

$$\mathcal{L}(\phi) = \sum_{i=1}^{N} L(y_i, \hat{y}_i) + \sum_{m=1}^{M} \Omega(h_m)$$

展开：
$$= \sum_{i=1}^{N} \left[ g_i f_m(x_i) + \frac{1}{2} h_i f_m^2(x_i) \right] + \gamma T_m + \frac{1}{2}\lambda \sum_{j=1}^{T_m} w_{mj}^2 + \text{常数}$$

---

## 5. LightGBM 与 CatBoost 简介

### 5.1 LightGBM

LightGBM 由微软于 2017 年提出，以**高效**著称。

**核心创新**：

| 特性 | 描述 |
|------|------|
| **GOSS（Gradient-based One-Side Sampling）** | 保留大梯度样本，随机采样小梯度样本 |
| **EFB（Exclusive Feature Bundling）** | 将互斥特征合并，减少特征数量 |
| **Leaf-wise 生长策略** | 每次选择叶子增益最大的节点分裂（而非按层） |
| **Histogram 近似** | 连续特征离散化到 bins，加速计算 |

**Leaf-wise vs Level-wise**：

```
Level-wise:                    Leaf-wise:
    A                              A
   / \                            / \
  B   C        (按层分裂)         B   C
 / \ / \                        /   / \
D  E F  G                      D   E   F
                                 \
                                  G
```

**代码示例**：
```python
import lightgbm as lgb

params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1
}

train_data = lgb.Dataset(X_train, label=y_train)
model = lgb.train(params, train_data, num_boost_round=100)
```

### 5.2 CatBoost

CatBoost 由 Yandex 于 2017 年提出，专注于**类别特征**处理。

**核心创新**：

| 特性 | 描述 |
|------|------|
| **Ordered Boosting** | 避免预测偏移（Prediction Shift）问题 |
| **类别特征原生支持** | 自动处理类别特征，无需独热编码 |
| **对称树** | 强制叶子节点深度相同，减少过拟合 |
| **自动处理缺失值** | 内置缺失值处理策略 |

**Ordered Target Statistics**：
$$TS_k(x) = \frac{\sum_{i=1}^{n} \mathbb{I}_{x_i=k} \cdot y_i + a \cdot P}{\sum_{i=1}^{n} \mathbb{I}_{x_i=k} + a}$$

其中 $a$ 是平滑参数，$P$ 是先验。

**代码示例**：
```python
from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=100,
    learning_rate=0.05,
    cat_features=[0, 2, 5]  # 类别特征的索引
)
model.fit(X_train, y_train, eval_set=(X_val, y_val))
```

### 5.3 三者对比

| 特性 | XGBoost | LightGBM | CatBoost |
|------|---------|----------|----------|
| 分裂策略 | Level-wise | Leaf-wise | Symmetric Tree |
| 类别特征 | 需编码 | 需编码 | 原生支持 |
| 缺失值 | 内置处理 | 内置处理 | 内置处理 |
| 速度 | 较快 | 最快 | 较慢 |
| 内存 | 较高 | 较低 | 较高 |
| 正则化 | L1/L2 | L1/L2 | 多层次 |

---

## 6. Bagging vs Boosting 对比

### 6.1 核心差异

| 维度 | Bagging | Boosting |
|------|---------|----------|
| **训练方式** | 并行 | 串行 |
| **关注点** | 降低方差 | 降低偏差 |
| **样本权重** | Bootstrap 采样，每个模型独立 |