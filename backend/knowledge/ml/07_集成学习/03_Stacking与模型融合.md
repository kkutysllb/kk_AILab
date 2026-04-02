# Stacking 与模型融合技术全景指南

---

> **写在前面**：模型融合（Ensemble Learning）是 Kaggle 等机器学习竞赛中决定最终排名的核心技术之一，也是工业界提升系统稳定性的常用手段。本文将从原理出发，系统梳理 Stacking、Blending、Voting、Average 等融合范式，并给出完整的 Python 实现与竞赛实战技巧。

---

## 1. Stacking（堆叠泛化）

### 1.1 核心思想

Stacking 由 Wolpert 于 1992 年提出，其核心思想是**将多个不同模型的预测结果作为新的特征，输入到一个"元学习器"（Meta-Learner）中进行二次学习**。形象地说，就像一个团队中的"项目经理"综合各专业工程师的报告来做最终决策。

### 1.2 两层结构

```
┌─────────────────────────────────────────────────────┐
│                  Stacking 两层结构                    │
├─────────────────────────────────────────────────────┤
│                                                     │
│   输入数据 X                                          │
│       │                                               │
│       ▼                                               │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐              │
│  │基学习器1 │  │基学习器2 │  │基学习器3 │   Level-0   │
│  │(Model₁) │  │(Model₂) │  │(Model₃) │              │
│  └────┬────┘  └────┬────┘  └────┬────┘              │
│       │            │            │                    │
│       ▼            ▼            ▼                    │
│   预测值 P₁      预测值 P₂    预测值 P₃  ──→ 新特征   │
│       │            │            │                    │
│       └────────────┼────────────┘                    │
│                    ▼                                  │
│              ┌─────────┐                              │
│              │元学习器  │                        Level-1│
│              │(Meta)   │                              │
│              └────┬────┘                              │
│                   ▼                                   │
│               最终预测                                 │
│                                                     │
└─────────────────────────────────────────────────────┘
```

**各层职责**：

| 层级 | 名称 | 作用 | 常见模型 |
|------|------|------|----------|
| Level-0 | 基学习器（Base Learners） | 捕捉数据中的不同模式，产生预测结果 | 决策树、LR、SVM、KNN、GBDT、NN 等 |
| Level-1 | 元学习器（Meta-Learner） | 综合基学习器的预测，输出最终结果 | 线性模型（LR/Ridge）、LightGBM、NN 等 |

### 1.3 交叉验证生成元特征（防止数据泄露）

这是 Stacking 最关键的技术细节。如果直接用基学习器在全部训练数据上预测来生成元特征，会导致**数据泄露**（Data Leakage）——元学习器看到的"答案"包含了它本不该知道的信息。交叉验证是解决这一问题的标准方案。

```
┌─────────────────────────────────────────────────────────────────┐
│              5-Fold Stacking 元特征生成流程（防泄露）              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  原始训练数据划分为 5 折：                                         │
│  ┌───────────┬───────────┬───────────┬───────────┬───────────┐   │
│  │  Fold 1   │  Fold 2   │  Fold 3   │  Fold 4   │  Fold 5   │   │
│  │  (验证)   │          训练数据                    │  (验证)  │   │
│  └───────────┴───────────┴───────────┴───────────┴───────────┘   │
│                                                                 │
│  第1折验证：                                                      │
│    用 Fold 2~5 训练基学习器 → 在 Fold 1 上预测 → 得到 P₁         │
│  第2折验证：                                                      │
│    用 Fold 1,3~5 训练基学习器 → 在 Fold 2 上预测 → 得到 P₂       │
│  第3折验证：                                                      │
│    用 Fold 1~2,4~5 训练基学习器 → 在 Fold 3 上预测 → 得到 P₃     │
│  第4折验证：                                                      │
│    用 Fold 1~3,5 训练基学习器 → 在 Fold 4 上预测 → 得到 P₄       │
│  第5折验证：                                                      │
│    用 Fold 1~4 训练基学习器 → 在 Fold 5 上预测 → 得到 P₅         │
│                                                                 │
│  合并：P₁ || P₂ || P₃ || P₄ || P₅  → 完整的元特征（与原始数据等长）│
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**为什么这样做？**

- 每个样本 $x_i$ 的元特征 $z_i$ 是由**从未在 $x_i$ 上训练过**的模型预测产生的
- 这确保了元学习器的训练数据是"干净的"，避免了过拟合

### 1.4 多层 Stacking

在复杂场景下，可以堆叠多层 Stacking：

```
数据 → [基学习器层] → [元特征1] → [第二层元学习器] → [元特征2] → [第三层] → 最终预测
                            ↓
                     可以再混合原始特征
                     （在 sklearn 中用 `passthrough=True`）
```

```
┌─────────────────────────────────────────────────────┐
│                 多层 Stacking 结构                    │
├─────────────────────────────────────────────────────┤
│                                                     │
│   Level-0: [LR] [RF] [GBDT] [SVM] [KNN]            │
│              │    │    │    │    │                  │
│              └────┴────┴────┴────┘                  │
│                      │                              │
│                      ▼                              │
│   Level-1: [LightGBM] ──→ 元特征                     │
│              │    │                                  │
│              │    └─ 还可以拼接原始特征（passthrough） │
│              ▼                                       │
│   Level-2: [Ridge/Logistic] ──→ 最终预测             │
│                                                     │
└─────────────────────────────────────────────────────┘
```

> ⚠️ **实践建议**：层数一般不超过 3 层。层数过多会导致误差逐级传播和计算成本指数增长。

---

## 2. Blending（简化版 Stacking）

### 2.1 核心思想

Blending 是 Stacking 的简化变体，由 Netflix 竞赛团队推广开来。它不使用 K-Fold 交叉验证，而是使用**固定的留出集（Hold-out Set）**来生成元特征。

### 2.2 流程对比

```
┌────────────────────────────┬──────────────────────────────────────┐
│          Stacking           │             Blending                  │
├────────────────────────────┼──────────────────────────────────────┤
│  K-Fold CV 生成元特征        │  单次 Hold-out 分割生成元特征         │
│  所有数据都参与训练           │  固定比例数据专门留出                 │
│  元特征更"平滑"（噪声被平均）  │  元特征方差可能较大                   │
│  计算成本较高（K倍训练）      │  计算成本低（单次训练）               │
│  方差较低                    │  方差较高                             │
└────────────────────────────┴──────────────────────────────────────┘
```

```
┌─────────────────────────────────────────────────────────────────┐
│                    Blending 流程图                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  原始训练数据                                                    │
│      │                                                          │
│      ├─── 80% 训练集 ──→ [基学习器训练] ──→ 在 20% 上预测 ──→ 元特征│
│      │                        │                                  │
│      │                        └─── 在测试集上预测 ──→ 测试元特征   │
│      │                                                           │
│      └─── 20% 验证集（留出集）                                     │
│                  │                                                │
│                  └────────── 元学习器训练 ──→ 最终模型            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.3 优缺点对比

| 维度 | Stacking | Blending |
|------|----------|----------|
| 数据利用效率 | ✅ 100%（所有数据都参与训练） | ⚠️ 部分数据未充分参与基学习器训练 |
| 防泄露程度 | ✅ 严格（K-Fold） | ⚠️ 较弱（单次 Hold-out） |
| 计算成本 | 高（K 倍训练） | 低 |
| 方差 | 低 | 高 |
| 实现复杂度 | 较高 | 较低 |
| 适用场景 | 竞赛、高精度需求 | 快速原型、线上部署 |

---

## 3. 投票集成（Voting）

### 3.1 硬投票（Hard Voting）

每个基学习器投票给一个类别，最终结果由**多数票**决定。

```
预测场景（3分类）：样本 → 类别A

基学习器1 预测: A  → 投 A
基学习器2 预测: B  → 投 B  
基学习器3 预测: A  → 投 A
基学习器4 预测: A  → 投 A
基学习器5 预测: C  → 投 C

票数统计: A=3, B=1, C=1  →  最终结果: A（多数票）
```

### 3.2 软投票（Soft Voting）

每个基学习器输出各类别的**概率**，取概率平均后选择最高概率的类别。

```
基学习器1 输出: [P(A)=0.4, P(B)=0.3, P(C)=0.3]
基学习器2 输出: [P(A)=0.6, P(B)=0.2, P(C)=0.2]
基学习器3 输出: [P(A)=0.5, P(B)=0.3, P(C)=0.2]
基学习器4 输出: [P(A)=0.7, P(B)=0.1, P(C)=0.2]
基学习器5 输出: [P(A)=0.3, P(B)=0.4, P(C)=0.3]

平均概率: [0.50, 0.26, 0.24]  →  最终结果: A
```

> ⚠️ **关键区别**：软投票需要基学习器支持 `predict_proba()`，但通常效果优于硬投票，因为它利用了概率信息而非仅看最终类别。

### 3.3 加权投票

为不同基学习器分配不同权重，高权重模型的投票更具影响力：

$$P_{final}(class) = \sum_{m=1}^{M} w_m \cdot P_m(class)$$

其中 $\sum w_m = 1$

---

## 4. 平均集成

### 4.1 简单平均（Simple Averaging）

对所有模型的预测值直接求平均，适用于回归任务或概率输出：

$$\hat{y} = \frac{1}{M} \sum_{m=1}^{M} \hat{y}_m$$

```python
# 回归场景
final_prediction = (pred_rf + pred_gbdt + pred_xgb + pred_lgb) / 4
```

### 4.2 加权平均（Weighted Averaging）

根据各模型在验证集上的性能分配权重，性能越好权重越大：

```python
# 根据验证集 RMSE 分配权重（RMSE 越小越好）
rmse_scores = [0.82, 0.75, 0.71, 0.68]

# 方法1: 归一化权重（1/RMSE）
inv_rmse = [1/r for r in rmse_scores]
weights = [v / sum(inv_rmse) for v in inv_rmse]
# weights ≈ [0.213, 0.233, 0.246, 0.257]

final_prediction = sum(w * p for w, p in zip(weights, predictions))

# 方法2: 基于排名分配权重
# weights = [0.1, 0.2, 0.3, 0.4]（排名靠前权重更大）

# 方法3: 基于交叉验证分数的 softmax 权重
from scipy.special import softmax
weights = softmax(-1 * np.array(rmse_scores) * 10)  # 温度参数调节
```

**权重来源的几种方式**：

| 方法 | 说明 | 优点 | 缺点 |
|------|------|------|------|
| 验证集性能（1/误差） | 误差越小权重越大 | 简单直观 | 容易过拟合到验证集 |
| 交叉验证分数 | 多折平均更稳定 | 更鲁棒 | 计算成本高 |
| 固定/经验权重 | 人工设定 | 可控性强 | 需要经验 |
| 贪心搜索 | 逐步添加模型搜索最优组合 | 自动化 | 可能陷入局部最优 |
| 堆叠元学习器 | 自动学习最优权重 | 最优 | 最复杂 |

---

## 5. 模型多样性的来源

> **核心原则**：集成学习的有效性建立在**多样性（Diversity）**之上。如果所有模型犯同样的错误，集成毫无意义。

```
┌─────────────────────────────────────────────────────┐
│              模型多样性来源金字塔                      │
├─────────────────────────────────────────────────────┤
│                                                     │
│                    算法多样性                         │
│                  ↗         ↖                        │
│           超参数多样性    特征子集多样性               │
│                  ↖         ↗                        │
│               训练数据多样性                          │
│                                                     │
└─────────────────────────────────────────────────────┘
```

### 5.1 不同算法

不同算法本质上是在不同的假设空间中搜索解，它们的**归纳偏置（Inductive Bias）**不同：

```python
# 多样化的基学习器组合
base_learners = [
    LogisticRegression(),          # 线性模型
    RandomForestClassifier(),       # Bagging 类
    GradientBoostingClassifier(),   # Boosting 类
    SVC(probability=True),          # 核方法
    KNeighborsClassifier(),         # 基于距离
    GaussianNB(),                   # 概率模型
    MLPClassifier(),                # 神经网络
    XGBClassifier(),                # 梯度提升
    LightGBMClassifier(),           # LightGBM
]
```

### 5.2 不同超参数

同一算法、不同超参数配置的模型也能带来多样性：

```python
# 同一算法（决策树）的不同配置
diverse_trees = [
    DecisionTreeClassifier(max_depth=3, min_samples_leaf=10),
    DecisionTreeClassifier(max_depth=5, min_samples_leaf=20),
    DecisionTreeClassifier(max_depth=8, min_samples_leaf=5),
    DecisionTreeClassifier(max_depth=None, min_samples_leaf=50),
    DecisionTreeClassifier(max_depth=10, min_samples_leaf=1),
]
```

### 5.3 不同特征子集

不同模型使用不同的特征子集，增加多样性：

```python
# 基于特征选择的多样性
from sklearn.feature_selection import SelectKBest, f_classif

features_sets = {
    'set_A': features[:20],    # 前20个特征
    'set_B': features[10:35],  # 中间25个特征
    'set_C': features[20:50],  # 后30个特征
    'set_D': features,         # 全部特征
    'set_E': SelectKBest(f_classif, k=30).fit_transform(X, y),  # 统计选择
}
```

### 5.4 不同训练数据

使用不同的数据子集训练模型：

| 方法 | 描述 | 特点 |
|------|------|------|
| Bootstrap 采样 | 有放回抽样（Bagging 的基础） | 经典、成熟 |
| K-Fold 划分 | 每次用不同折训练 | 可控、确定 |
| 特征扰动 | 对输入特征加噪声 | 增加鲁棒性 |
| 类别平衡 | 对少数类过采样/对多数类欠采样 | 处理不平衡 |
| 噪声标签 | 对部分标签加随机噪声 | 提高泛化 |

### 5.5 多样性量化指标

```python
import numpy as np
from sklearn.metrics import pairwise_distances

def compute_diversity_score(predictions):
    """
    计算预测的多样性：使用预测不一致率
    Q-statistic 的简化版
    """
    n_models = len(predictions)
    n_samples = len(predictions[0])
    
    disagreement = 0
    pairs = 0
    
    for i in range(n_models):
        for j in range(i + 1, n_models):
            disagreement += np.mean(predictions[i] != predictions[j])
            pairs += 1
    
    return disagreement / pairs  # 越高表示多样性越好

# 示例
preds = [pred_lr, pred_rf, pred_xgb, pred_svm, pred_knn]
div_score = compute_diversity_score(preds)
print(f"模型间不一致率: {div_score:.3f}")  # 理想值通常在 0.3~0.5
```

---

## 6. 竞赛中的集成策略（Kaggle 实战经验）

### 6.1 集成架构实战

```
┌─────────────────────────────────────────────────────────┐
│             Kaggle 竞赛典型集成架构                       │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  输入特征（原始 + 工程特征）                               │
│       │                                                  │
│       ├──────────────────┐                              │
│       ▼                  ▼                              │
│  ┌─────────┐      ┌─────────┐                          │
│  │ 特征集A  │      │ 特征集B  │    ← 多套特征工程        │
│  └────┬────┘      └────┬────┘                          │
│       │                 │                               │
│  ┌────┴────┐      ┌────┴────┐                          │
│  │ 树模型组 │      │ NN模型组  │    ← 不同模型族          │
│  │(GBDT系) │      │ (MLP系)  │                          │
│  └────┬────┘      └────┬────┘                          │
│       │                 │                               │
│       ▼                 ▼                               │
│  Level-0 预测矩阵（多个模型的 OOF 预测）                   │
│       │                                                  │
│       ├─ → 直接投票 / 平均（粗融合）                       │
│       │                                                  │
│       └─ → Level-1 元学习器（细融合）                      │
│                    │                                     │
│                    ▼                                     │
│              最终提交结果                                  │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 6.2 实战技巧清单

#### 技巧 1：异构模型比同构模型效果更好

```python
# ❌ 低效：所有模型都是 GBDT 变体
weak_learners = [XGB1, XGB2, XGB3, XGB4, LightGBM1, LightGBM2]

# ✅ 高效：多样化算法组合
diverse_learners = [
    XGBClassifier(...), LightGBMClassifier(...), CatBoostClassifier(...),
    LogisticRegression(...), RandomForestClassifier(...), 
    ExtraTreesClassifier(...), RidgeClassifier(...), SVC(...),
    KNeighborsClassifier(...), MLPClassifier(...),
]
```

#### 技巧 2：使用 OOF（Out-of-Fold）预测构建元特征

```python
# 核心代码框架
from sklearn.model_selection import KFold
import numpy as np

def get_oof_predictions(model, X, y, n_splits=5):
    """生成 OOF 预测（避免数据泄露）"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    
    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model_clone = clone(model)  # 必须 clone，否则共用状态
        model_clone.fit(X_train, y_train)
        oof_preds[val_idx] = model_clone.predict(X_val)
    
    return oof_preds

# 为每个基学习器生成 OOF 预测
oof_matrix = np.column_stack([
    get_oof_predictions(model, X_train, y_train)
    for model in base_learners
])
```

#### 技巧 3：融合多个随机种子

```python
# 同一模型多次训练不同随机种子，结果做平均
seeds = [42, 2023, 7, 13, 100]
predictions = []

for seed in seeds:
    model = XGBClassifier(random_state=seed, ...)
    model.fit(X_train, y_train)
    predictions.append(model.predict(X_test))

# 平均（或投票）
final_pred = np.mean(predictions, axis=0)  # 回归
final_pred = np.mode(predictions, axis=0)  # 分类（硬投票）
```

#### 技巧 4：分阶段融合

```
第一阶段：单模型调参优化（每个模型都尽量调好）
    ↓
第二阶段：粗融合（简单平均/投票）获得基线分数
    ↓
第三阶段：细融合（Stacking）进一步提升
    ↓
第四阶段：加权调整（根据线下/线上分数微调权重）
    ↓
第五阶段：伪标签 + 重训练（可选，高级技巧）
```

#### 技巧 5：伪标签（Pseudo Labeling）

```python
# 使用高置信度预测扩充训练集
# 适用于测试集远大于训练集的场景

# 1. 用当前最佳模型预测测试集
test_proba = best_model.predict_proba(X_test)

# 2. 筛选高置信度样本
confidence_threshold = 0.95
high_conf_mask = test_proba.max(axis=1) > confidence_threshold
pseudo_labels = test_proba[high_conf_mask].argmax(axis=1)

# 3. 将伪标签样本加入训练集
X_extended = np.vstack([X_train, X_test[high_conf_mask]])
y_extended = np.concatenate([y_train, pseudo_labels])

# 4. 重新训练模型
model.fit(X_extended, y_extended)
```

#### 技巧 6：Rank Average（排名平均）

当模型输出的概率尺度不一致时，直接平均效果不佳，**排名平均**可以消除这种差异：

```python
from scipy.stats import rankdata

def rank_average(predictions_list):
    """排名平均：对各模型预测进行排名后平均"""
    n_samples = len(predictions_list[0])
    ranked = np.zeros(n_samples)
    
    for preds in predictions_list:
        ranked += rankdata(preds)  # 转为排名（1~n）
    
    return ranked / len(predictions_list)

# 应用
final_rank = rank_average([pred_lr, pred_rf, pred_xgb, pred_lgb])
```

#### 技巧 7：集成时的防过拟合策略

```python
# 策略1：分层的交叉验证
# 外层：线上评估；内层：模型训练+融合

# 策略2：使用不同的 K 值
k_folds = [5, 7, 10]  # 多种折数分别训练后融合

# 策略3：分层抽样保持类别比例
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

---

## 7. Python 实现

### 7.1 完整 Stacking 实现（从零到生产）

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, VotingClassifier, StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
import warnings
warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════
#  第1步：定义基学习器（多样化组合）
# ═══════════════════════════════════════════════════════════

def get_base_learners():
    """返回多样化的基学习器列表"""
    return [
        ('lr', Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=1.0, max_iter=1000, random_state=42))
        ])),
        ('rf', RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        )),
        ('et', ExtraTreesClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            random_state=42, n_jobs=-1
        )),
        ('gbdt', GradientBoostingClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1,
            random_state=42
        )),
        ('knn', Pipeline([
            ('scaler', StandardScaler()),
            ('clf', KNeighborsClassifier(n_neighbors=7, n_jobs=-1))
        ])),
        ('mlp', Pipeline([
            ('scaler', StandardScaler()),
            ('clf', MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=500,
                random_state=42, early_stopping=True
            ))
        ])),
    ]


# ═══════════════════════════════════════════════════════════
#  第2步：手动实现完整 Stacking 流程
# ═══════════════════════════════════════════════════════════

def stacking_manual(X_train, y_train, X_test, base_learners, meta_learner,
                    n_splits=5, stratify=True):
    """
    手动实现完整的 Stacking 流程
    
    参数:
        X_train: 训练特征 (n_samples, n_features)
        y_train: 训练标签 (n_samples,)
        X_test: 测试特征 (n_test_samples, n_features)
        base_learners: 基学习器列表 [(name, model), ...]
        meta_learner: 元学习器
        n_splits: K-Fold 折数
        stratify: 是否分层抽样
    
    返回:
        meta_train_features: 训练集的元特征
        meta_test_features: 测试集的元特征
    """
    n_train = len(X_train)
    n_test = len(X_test)
    n_base = len(base_learners)
    
    # 用于存储测试集预测（每个 fold 的预测求平均）
    meta_test = np.zeros((n_test, n_base))
    
    # 用于存储训练集元特征
    meta_train = np.zeros((n_train, n_base))
    
    # 选择 KFold 策略
    if stratify:
        kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = kfold.split(X_train, y_train)
    else:
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        splits = kfold.split(X_train)
    
    print(f"开始 {n_splits}-折 Stacking 训练...")
    
    for base_idx, (name, model) in enumerate(base_learners):
        print(f"  处理基学习器 {base_idx + 1}/{n_base}: {name}")
        
        # OOF（Out-of-Fold）预测
        oof_preds = np.zeros(n_train)
        test_preds = np.zeros(n_test)
        
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            # 克隆模型（避免共用状态）
            model_clone = clone(model)
            
            # 训练
            if hasattr(model_clone, 'fit'):
                model_clone.fit(X_tr, y_tr)
            
            # 在验证集上预测 → 生成元特征
            if hasattr(model_clone, 'predict'):
                oof_preds[val_idx] =