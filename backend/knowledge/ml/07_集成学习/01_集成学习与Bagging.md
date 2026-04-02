# 集成学习基础与 Bagging：系统指南

---

集成学习（Ensemble Learning）是机器学习中最为强大且应用广泛的范式之一。其核心思想朴素而深刻：将多个"弱"学习器组合为一个"强"学习器，使整体性能超越任何单一模型。本文系统阐述集成学习的理论基础、Bagging 及其经典变体（随机森林、Extra Trees），并提供完整的 Python 实现。

---

## 1. 集成学习的核心思想

### 1.1 三个臭皮匠顶个诸葛亮

集成学习的哲学根基可以追溯到**群体智慧（Wisdom of the Crowd）**效应。1906 年，统计学家 Francis Galton 在一次集市实验中观察到：将大量非专家的个体估计（如猜测一头牛的重量）取平均值后，结果往往惊人的准确，甚至优于大多数专家的判断。

在机器学习中，这一思想体现为：

> **通过构建并组合多个学习器（基学习器），使集成模型的泛化能力优于任何一个组成它的基学习器。**

设基学习器的预测为 $h_1(\mathbf{x}), h_2(\mathbf{x}), \ldots, h_T(\mathbf{x})$，集成模型的最终预测为：
$$
H(\mathbf{x}) = \text{Combine}\left(h_1(\mathbf{x}), h_2(\mathbf{x}), \ldots, h_T(\mathbf{x})\right)
$$

这种"组合"的方式可以是投票、平均或更复杂的元学习策略。

### 1.2 偏差-方差分解视角

理解集成学习的有效性，最有力的工具是**偏差-方差分解**。

对于回归问题，期望预测误差可以分解为：
$$
\mathbb{E}\left[(y - \hat{f}(\mathbf{x}))^2\right] = \text{Bias}^2(\hat{f}) + \text{Var}(\hat{f}) + \sigma^2
$$

其中：
- **偏差（Bias）**：模型预测值的期望与真实值之间的差异，反映了模型的**近似误差**
- **方差（Variance）**：模型预测值围绕其期望的波动程度，反映了模型的**估计误差**
- $\sigma^2$：**噪声方差**，不可约误差

```
        高偏差 + 低方差              低偏差 + 高方差            低偏差 + 低方差
    （欠拟合，线性模型）        （过拟合，复杂模型）       （集成学习目标）
          ┃                            ┃                        ┃
      ○  ○  ○                      ●   ●   ●                  ◉  ◉  ◉
      ○  ○  ○          集成        ●   ●   ●    ──→           ◉  ◉  ◉
      ○  ○  ○                      ●   ●   ●                  ◉  ◉  ◉
      (预测聚集，远离靶心)      (预测分散，包围靶心)        (预测聚集，命中靶心)
```

**集成学习的核心目标**：在降低方差的同时，不显著增加偏差——即追求"低偏差 + 低方差"的理想状态。

### 1.3 集成的条件：基学习器要有差异性

集成学习有一条铁律：**基学习器之间必须存在差异性（Diversity）**。

如果所有基学习器预测完全相同，那么无论集成多少个模型，结果都不会改善。差异性意味着不同模型在不同数据子集或特征子集上学到了不同的"知识"，它们的**错误不相关**，从而在集成时能够"互补"。

差异性的来源主要包括：

| 差异性来源 | 典型方法 | 效果 |
|------------|----------|------|
| **样本扰动** | 自助采样（Bootstrap） | 不同基学习器看到不同训练子集 |
| **特征扰动** | 随机特征子集选择 | 不同基学习器使用不同特征 |
| **算法扰动** | 不同模型类型（决策树+SVM+线性回归） | 不同归纳偏置 |
| **参数扰动** | 不同初始化/超参数 | 同一算法的不同局部最优 |

> **没有差异性的集成 = 形式上的集成，实质上的重复。**

---

## 2. Bagging（Bootstrap Aggregating）

### 2.1 算法概述

Bagging 由 Leo Breiman 于 1996 年提出，是**并行式集成学习**的代表性方法。其核心机制通过**自助采样（Bootstrap Sampling）**为每个基学习器生成不同的训练子集，从而引入差异性。

### 2.2 自助采样（Bootstrap Sampling）

给定包含 $m$ 个样本的训练集 $\mathcal{D} = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \ldots, (\mathbf{x}_m, y_m)\}$，**自助采样**的过程为：

> 从 $\mathcal{D}$ 中**有放回**地随机抽取 $m$ 个样本，构建一个与原数据集大小相同的训练子集 $\mathcal{D}_b$。

关键性质：
- 每次自助采样中，**每个样本被选中的概率**为：
$$
P(\text{样本 } i \text{ 被选中}) = 1 - \left(1 - \frac{1}{m}\right)^m \xrightarrow{m \to \infty} 1 - e^{-1} \approx 0.632
$$
- 也就是说，**约 63.2% 的原始样本会出现在每个自助采样子集中**
- 约 36.8% 的样本（**Out-of-Bag 样本**）不会出现在给定的采样子集中

### 2.3 并行训练与聚合

Bagging 的完整流程如下：

```
┌──────────────────────────────────────────────────────────────┐
│                        Bagging 算法流程                       │
├──────────────────────────────────────────────────────────────┤
│  输入：训练集 D = {(x₁,y₁), ..., (xₘ,yₘ)}                      │
│        基学习算法 ℓ                                          │
│        基学习器数量 T                                        │
│                                                              │
│  for b = 1 to T do:                                          │
│      D_b ← m 个样本的自助采样（从 D 有放回抽取）               │
│      h_b ← ℓ(D_b)    # 在 D_b 上训练基学习器                  │
│  end for                                                      │
│                                                              │
│  输出：H(x) = Combine(h₁(x), ..., h_T(x))                     │
└──────────────────────────────────────────────────────────────┘
```

各基学习器的训练是**完全独立的**，因此可以并行进行，这使得 Bagging 在计算上非常高效。

### 2.4 聚合策略

聚合策略的选择取决于任务类型：

**分类任务——多数投票（Majority Voting）：**
$$
H(\mathbf{x}) = \arg\max_{c \in \mathcal{C}} \sum_{b=1}^{T} \mathbb{I}\left(h_b(\mathbf{x}) = c\right)
$$
其中 $\mathbb{I}(\cdot)$ 是指示函数。当类别数为 2 时，等价于**简单多数投票**。

更精细的策略包括：
- **加权投票**：$H(\mathbf{x}) = \arg\max_c \sum_{b=1}^T w_b \cdot \mathbb{I}(h_b(\mathbf{x}) = c)$
- **软投票**：基于预测概率的平均：$H(\mathbf{x}) = \arg\max_c \frac{1}{T}\sum_{b=1}^T P_b(c|\mathbf{x})$

**回归任务——简单平均（Simple Averaging）：**
$$
H(\mathbf{x}) = \frac{1}{T}\sum_{b=1}^{T} h_b(\mathbf{x})
$$

### 2.5 偏差不变，方差降低

这是 Bagging 理论分析中最核心的结论。假设：
- 我们有 $T$ 个独立的基学习器，它们对同一输入 $\mathbf{x}$ 的预测构成一组**独立同分布（i.i.d.）**的随机变量 $X_1, X_2, \ldots, X_T$
- 每个 $X_i$ 的方差为 $\sigma^2$，均值为 $\mu$

**平均预测的方差为：**
$$
\text{Var}\left(\bar{X}\right) = \text{Var}\left(\frac{1}{T}\sum_{i=1}^{T} X_i\right) = \frac{1}{T^2}\sum_{i=1}^{T}\text{Var}(X_i) = \frac{1}{T^2} \cdot T \cdot \sigma^2 = \frac{\sigma^2}{T}
$$

> **方差降低到原来的 $1/T$！**

这就是 Bagging 强大之处：通过平均操作，**方差被显著压缩**，而**偏差保持不变**（因为 $\mathbb{E}[\bar{X}] = \mu$，均值运算不改变期望）。

实际应用中，基学习器并非完全独立（因为它们共享原始数据集的部分样本），但 Bootstrap 采样仍然引入了足够的相关性降低，使得方差减少的效果非常显著。

### 2.6 偏差-方差权衡的可视化理解

```
预测误差 = Bias² + Variance / T + Noise

  误差
   ↑
   │                                          ╭──────── 总误差（U型曲线）
   │                                        ╱
   │                                      ╱
   │                                    ╱   ← Bagging: 方差被 T 除
   │                                  ╱
   │                                ╱
   │                              ╱
   │                            ╱ ─ ─ ─ ─ ─ ─ ─ 偏差项（恒定）
   │                          ╱
   │                        ╱
   │                      ╱
   │                    ╱
   │                  ╱
   │                ╱
   │ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
   └────────────────────────────────────────→ T（基学习器数量）
                  最优点
```

> **注意**：当 $T$ 过大时，基学习器之间的相关性增加，边际方差降低收益递减，且计算成本上升。通常 $T \in [50, 500]$ 即可获得大部分收益。

---

## 3. 随机森林（Random Forest）

### 3.1 在 Bagging 基础上增加特征随机性

随机森林由 Leo Breiman 于 2001 年正式提出，是 Bagging 的最成功变体之一。其核心创新是在**样本扰动**的基础上增加了**特征扰动**：

**标准 Bagging**：基学习器每次分裂时，在所有候选特征中选择最优分裂点。

**随机森林**：基学习器每次分裂时，**仅从一个随机特征子集**中选择最优分裂点。

| 特性 | Bagging（决策树版本） | 随机森林 |
|------|----------------------|----------|
| 样本采样 | ✅ Bootstrap | ✅ Bootstrap |
| 特征采样 | ❌ 所有特征 | ✅ 随机特征子集 |
| 分裂策略 | 全特征搜索 | 候选特征子集中搜索 |

设总特征数为 $d$：
- **分类任务**：通常选择 $k = \lfloor \log_2 d \rfloor + 1$ 或 $k = \sqrt{d}$ 个候选特征
- **回归任务**：通常选择 $k = \lfloor d/3 \rfloor$ 个候选特征

**为什么增加特征随机性有效？**

特征随机性进一步增强了基学习器之间的差异性。如果不加特征随机性，所有决策树可能都倾向于选择"最强"的特征，导致树与树之间高度相关——这会削弱集成的效果。特征随机性**强制树去探索"次优"特征**，从而发现数据中不同层面的规律。

### 3.2 特征重要性计算（基于基尼不纯度减少）

随机森林通过**平均不纯度减少（Mean Decrease Impurity, MDI）**来度量特征重要性。

对于特征 $j$，其重要性定义为：
$$
\text{Importance}(X_j) = \frac{1}{T}\sum_{b=1}^{T} \sum_{t \in \mathcal{T}_b} \Delta I_t \cdot \mathbb{I}(\text{节点 } t \text{ 在特征 } X_j \text{ 上分裂})
$$

其中：
- $\mathcal{T}_b$：第 $b$ 棵树的所有节点
- $\Delta I_t = I(\text{父节点}) - \frac{N_{\text{left}}}{N_t} I(\text{左子节点}) - \frac{N_{\text{right}}}{N_t} I(\text{右子节点})$：分裂后不纯度的减少量
- $I(\cdot)$ 通常为**基尼不纯度**：
$$
I_{\text{Gini}}(S) = 1 - \sum_{c=1}^{C} p_c^2
$$
其中 $p_c$ 是集合 $S$ 中类别 $c$ 的比例。

**直观理解**：在所有树的分裂过程中，如果特征 $X_j$ 经常被使用且每次都带来较大的不纯度减少，那么它就是"重要"的。

### 3.3 Out-of-Bag（OOB）误差估计

OOB 是随机森林的一个**免交叉验证（Cross-Validation-Free）**误差估计方法。

**原理**：对于第 $b$ 个基学习器，约有 36.8% 的样本从未出现在其训练集中。这些样本就是该学习器的 **OOB 样本**。我们可以使用这些 OOB 样本来评估该基学习器的性能。

**OOB 误差估计步骤**：
1. 对于每个样本 $\mathbf{x}_i$，找出所有**没有使用** $\mathbf{x}_i$ 训练的基学习器
2. 用这些基学习器对 $\mathbf{x}_i$ 进行预测并聚合
3. 计算 OOB 预测的误差率

Breiman 的理论证明，**OOB 误差估计与 $T$ 倍交叉验证的估计非常接近**，且计算成本远低于交叉验证（只需约 $1/e$ 的额外计算）。

### 3.4 关键超参数

| 超参数 | 说明 | 典型值（分类） | 典型值（回归） |
|--------|------|---------------|---------------|
| `n_estimators` | 基学习器数量 | 100–500 | 100–500 |
| `max_features` | 分裂时候选特征数 | `sqrt(d)` | `d/3` |
| `max_depth` | 树的最大深度 | `None`（不限） | `None` |
| `min_samples_split` | 分裂所需最小样本数 | 2–10 | 2–10 |
| `min_samples_leaf` | 叶节点最小样本数 | 1–5 | 1–5 |
| `bootstrap` | 是否使用 Bootstrap | `True` | `True` |

**参数调节建议**：
- `n_estimators`：越大越好（方差降低），但超过某个点后收益递减
- `max_features`：越小 → 树之间差异性越大 → 集成方差更低，但可能导致偏差轻微上升
- `max_depth`：**控制树复杂度的关键**，过深 → 过拟合；过浅 → 欠拟合

---

## 4. Extra Trees（极端随机树）

### 4.1 与随机森林的区别

Extra Trees（Extremely Randomized Trees，由 Geurts、Ernst & Wehenkel 于 2006 年提出）是随机森林的进一步"随机化"变体。

| 特性 | 随机森林 | Extra Trees |
|------|----------|-------------|
| **分裂点选择** | 在特征子集中搜索最优分裂点 | **随机选择分裂阈值**（不搜索） |
| **样本使用** | Bootstrap 采样 | **全量数据**（不使用 Bootstrap） |
| **计算成本** | 较高（需搜索最优分裂） | **更低**（分裂点是随机的） |
| **偏差** | 通常较低（通过搜索找到好分裂） | 略高（随机分裂可能偏离最优） |
| **方差** | 低 | **更低**（更强的随机性） |

### 4.2 数学表达

设特征 $X_j$ 的候选分裂点集合为 $[x_j^{\min}, x_j^{\max}]$：

- **随机森林**：分裂点 $s_j = \arg\max_{s \in [x_j^{\min}, x_j^{\max}]} \Delta I(s)$
- **Extra Trees**：分裂点 $s_j \sim \mathcal{U}(x_j^{\min}, x_j^{\max})$，**随机均匀选取**

Extra Trees 的核心思想是：**通过强随机性换取更低的方差**。虽然每次分裂可能不是"最优"的，但这种"极端随机"使得树与树之间的差异性最大化，从而在集成层面获得更低的方差。

### 4.3 适用场景

- 数据集**非常大**时，Extra Trees 的训练速度显著快于随机森林
- 当**特征维度很高**时（如基因组数据），Extra Trees 的随机分裂策略更高效
- 当**基学习器偏差较高但方差极低**的需求场景

---

## 5. Bagging 的理论分析

### 5.1 泛化误差的界限

基于 Breiman（1996）的理论，对于二分类问题的多数投票聚合，我们有如下**PAC 风格**的泛化误差上界：

设基学习器的训练误差为 $\epsilon$，基学习器数量为 $T$，令 $\gamma = \frac{1}{2} - \epsilon$（边缘），则集成模型的泛化误差满足：
$$
P_{\text{error}} \leq \exp\left(-T \cdot \left(\frac{1}{2} - \epsilon\right)^2\right) = \exp\left(-T \cdot \gamma^2\right)
$$

这个界表明：
- **$T$ 越大，泛化误差上界越紧**
- **每个基学习器优于随机猜测（$\epsilon < 0.5$，即 $\gamma > 0$）是必要条件**

### 5.2 偏差-方差的严谨推导

考虑回归任务，真实函数为 $f(\mathbf{x})$，噪声为 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，观测数据 $y = f(\mathbf{x}) + \epsilon$。

单个基学习器 $\hat{h}_b(\mathbf{x})$ 的期望预测误差：
$$
\mathbb{E}\left[(y - \hat{h}_b(\mathbf{x}))^2\right] = \underbrace{\left(f(\mathbf{x}) - \mathbb{E}[\hat{h}_b]\right)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\left[\left(\hat{h}_b - \mathbb{E}[\hat{h}_b]\right)^2\right]}_{\text{Var}} + \sigma^2
$$

对于 Bagging 集成 $\bar{h}(\mathbf{x}) = \frac{1}{T}\sum_{b=1}^T \hat{h}_b(\mathbf{x})$：

**偏差**：
$$
\text{Bias}(\bar{h}) = f(\mathbf{x}) - \mathbb{E}[\bar{h}(\mathbf{x})] = f(\mathbf{x}) - \frac{1}{T}\sum_{b=1}^T \mathbb{E}[\hat{h}_b(\mathbf{x})] = \text{Bias}(\hat{h}_b)
$$
（假设所有基学习器同分布，偏差不变）

**方差**（假设基学习器预测之间的协方差为 $\text{Cov}(\hat{h}_i, \hat{h}_j) = c$，对 $i \neq j$）：
$$
\text{Var}(\bar{h}) = \frac{1}{T^2}\left(\sum_{b=1}^T \text{Var}(\hat{h}_b) + \sum_{i \neq j} \text{Cov}(\hat{h}_i, \hat{h}_j)\right)
$$
$$
= \frac{1}{T^2}\left(T \cdot \sigma^2 + T(T-1) \cdot c\right) = \frac{\sigma^2}{T} + \frac{T-1}{T} \cdot c
$$

当 $c = 0$（完全独立）时：$\text{Var}(\bar{h}) = \sigma^2 / T$

当 $c > 0$（存在正相关）时：方差降低效果被削弱，但仍然有效

### 5.3 为什么决策树特别适合 Bagging？

| 决策树的特性 | 对 Bagging 的影响 |
|-------------|-------------------|
| 高方差 | 通过集成平均化降低方差 |
| 对训练数据敏感 | Bootstrap 采样产生显著差异 |
| 非线性、不连续 | 能捕捉复杂模式 |
| 无参数约束（若不限深度） | 产生最大多样性 |

深度不剪枝的决策树是**高方差、低偏差**的模型，这正是 Bagging 的"完美目标"——Bagging 擅长压缩高方差成分，而对低偏差部分无负面影响。

---

## 6. 优缺点与适用场景

### 6.1 优点

| 优点 | 说明 |
|------|------|
| 🎯 **泛化能力强** | 方差降低，显著提升泛化性能 |
| ⚡ **并行化天然** | 各基学习器独立训练，可充分利用多核/多机 |
| 🔧 **对超参数不敏感** | `n_estimators` 增加几乎总能提升性能 |
| 📊 **自带 OOB 估计** | 无需交叉验证即可评估性能（随机森林） |
| 🔍 **特征重要性** | 可直接获取特征重要性排序 |
| 🛡️ **抗过拟合** | 对噪声数据和异常值鲁棒 |
| 🌐 **无需特征缩放** | 树模型对特征尺度不敏感 |

### 6.2 缺点

| 缺点 | 说明 |
|------|------|
| 🧮 **计算成本高** | 需要训练 $T$ 个模型，$T$ 越大越慢 |
| 📦 **模型体积大** | 最终模型由 $T$ 棵树组成，存储和推理成本高 |
| 🔮 **可解释性差** | 单棵树可解释，但 $T$ 棵树的集成难以直观理解 |
| 📈 **边际收益递减** | $T$ 超过某阈值后，增加 $T$ 收益甚微 |
| 🐢 **对不平衡数据敏感** | 默认设置下可能偏向多数类 |

### 6.3 适用场景

| 场景 | 推荐方法 | 原因 |
|------|---------|------|
| 中小规模表格数据（结构化数据） | 随机森林 / Extra Trees | **首选方法**，性能优异 |
| 高维稀疏数据（如文本） | 线性模型集成 | 树模型不适合高维稀疏 |
| 特征重要性分析 | 随机森林 | 提供内置的特征重要性 |
| 实时预测系统 | 单棵决策树 / 轻量集成 | Bagging 模型推理延迟高 |
| 数据集较大 | Extra Trees | 训练速度快 |
| 数据噪声较多 | 随机森林 + OOB | 鲁棒性强 |

> **经验法则**：在 Kaggle 等竞赛中，随机森林和梯度提升树（如 XGBoost、LightGBM）几乎总是参赛者的第一选择。对于"表格数据"问题，随机森林至今仍是强力的基准模型。

---

## 7. Python 实现

### 7.1 从零实现 Bagging

```python
"""
Bagging 实现：从零构建完整的 Bagging 分类器和回归器
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.datasets import load_breast_cancer, make_regression, make_classification
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 7.1.1 从零实现 Bagging 分类器
# ============================================================

class BaggingClassifier:
    """从零实现的 Bagging 分类器（基于决策树）"""
    
    def __init__(self, n_estimators=10, max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators = []
        
    def _bootstrap_sample(self, X, y, rng):
        """自助采样：返回采样后的数据子集"""
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]
    
    def fit(self, X, y):
        """训练 T 个基学习器"""
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.estimators = []
        
        for i in range(self.n_estimators):
            # Bootstrap 采样
            X_boot, y_boot = self._bootstrap_sample(X, y, rng)
            
            # 训练基学习器（决策树）
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                random_state=self.random_state + i if self.random_state else None
            )
            tree.fit(X_boot, y_boot)
            self.estimators.append(tree)
            
        return self
    
    def predict(self, X):
        """多数投票预测"""
        # 收集所有基学习器的预测
        predictions = np.array([est.predict(X) for est in self.estimators])
        # 多数投票
        return self.classes_[np.apply_along_axis(
            lambda col: np.bincount(col).argmax(), 0, predictions
        )]
    
    def predict_proba(self, X):
        """软投票：预测概率的平均"""
        probas = np.array([est.predict_proba(X) for est in self.estimators])
        return probas.mean(axis=0)


# ============================================================
# 7.1.2 从零实现 Bagging 回归器
# ============================================================

class BaggingRegressor:
    """从零实现的 Bagging 回归器"""
    
    def __init__(self, n_estimators=10, max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators = []
    
    def _bootstrap_sample(self, X, y, rng):
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]
    
    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.estimators = []
        
        for i in range(self.n_estimators):
            X_boot, y_boot = self._bootstrap_sample(X, y, rng)
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                random_state=self.random_state + i if self.random_state else None
            )
            tree.fit(X_boot, y_boot)
            self.estimators.append(tree)
            
        return self
    
    def predict(self, X):
        """简单平均"""
        predictions = np.array([est.predict(X) for est in self.estimators])
        return predictions.mean(axis=0)


# ============================================================
# 7.1.3 从零实现随机森林分类器
# ============================================================

class RandomForestClassifier_Custom:
    """从零实现随机森林分类器"""
    
    def __init__(self, n_estimators=10, max_features='sqrt', 
                 max_depth=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators = []
        
    def _get_max_features(self, n_features):
        """确定每次分裂的候选特征数"""
        if self.max_features == 'sqrt':
            return max(1, int(np.sqrt(n_features)))
        elif self.max_features == 'log2':
            return max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        else:
            return n_features  # 所有特征
            
    def _bootstrap_sample(self, X, y, rng):
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]
    
    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        self.max_features_ = self._get_max_features(self.n_features_)
        self.estimators = []
        
        for i in range(self.n_estimators):
            # Bootstrap 采样
            X_boot, y_boot = self._bootstrap