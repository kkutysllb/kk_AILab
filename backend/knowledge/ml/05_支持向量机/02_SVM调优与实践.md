# SVM 参数调优与实践完整指南

支持向量机（Support Vector Machine, SVM）是一种强大的监督学习算法，广泛应用于分类和回归任务。其核心思想是在特征空间中寻找最优分离超平面，使各类样本之间的间隔（margin）最大化。SVM的性能高度依赖于参数选择，合理的参数调优可以将模型效果从"勉强可用"提升到"接近最优"。

本文档将从理论原理出发，系统讲解SVM的关键参数含义、调优方法、实战技巧，并提供完整的Python代码流程，帮助读者从理论走向实践，掌握SVM调参的核心技能。

---

## 一、关键参数解析

### 1.1 C（正则化强度）

**C参数**是SVM中最核心的超参数之一，它控制了模型在训练误差和泛化能力之间的平衡。

**数学定义**：C是对松弛变量（slack variable）ξ的惩罚系数。优化目标为：

$$\min_{w, b, \xi} \frac{1}{2}||w||^2 + C\sum_{i=1}^{n}\xi_i$$

**参数影响**：

| C值 | 决策边界 | 偏差-方差权衡 | 适用场景 |
|-----|----------|---------------|----------|
| **小C（如0.001, 0.01）** | 较宽的间隔，允许更多训练错误 | 高偏差、低方差 | 数据噪声大、疑似过拟合、需要更强泛化能力 |
| **大C（如1, 10, 100）** | 较窄的间隔，严格拟合训练数据 | 低偏差、高方差 | 数据干净、样本量大、需要更精细的分类边界 |

**实践经验**：

- C的搜索范围通常设置为 `np.logspace(-4, 4, 9)` 即 [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
- 建议从C=1开始尝试，根据验证集表现进行调整
- 当训练准确率很高但测试准确率很低时，说明C过大导致过拟合，应减小C

**代码示例**：

```python
from sklearn.svm import SVC
import numpy as np

# 不同C值的对比
for C in [0.01, 1, 100]:
    svc = SVC(C=C, kernel='rbf')
    svc.fit(X_train, y_train)
    train_acc = svc.score(X_train, y_train)
    val_acc = svc.score(X_val, y_val)
    n_support = len(svc.support_vectors_)
    print(f"C={C:>6}: 训练准确率={train_acc:.4f}, 验证准确率={val_acc:.4f}, 支持向量数={n_support}")
```

### 1.2 gamma（RBF核宽度）

**gamma参数**仅在使用RBF（径向基函数）核和多项式核时生效，它控制了单个训练点的影响范围。

**数学定义**（RBF核）：
$$K(x, x') = \exp(-\gamma ||x - x'||^2)$$

**参数影响**：

| gamma值 | 决策边界 | 模型复杂度 | 适用场景 |
|---------|----------|------------|----------|
| **小gamma（如0.001）** | 平滑、宽泛的影响范围 | 低复杂度，高偏差 | 数据点较少、欠拟合、需要更平滑的决策边界 |
| **大gamma（如10）** | 尖锐、局部化的影响范围 | 高复杂度，低偏差 | 数据点密集、容易过拟合、捕捉局部结构 |

**重要关系**：gamma与C需要联合调优，它们之间存在交互作用：
- 高gamma + 高C：非常复杂的决策边界，极易过拟合
- 低gamma + 低C：非常简单的决策边界，可能欠拟合
- 平衡的组合才能获得最佳泛化性能

**gamma的尺度问题**：

```python
# 经验法则：gamma = 1 / (n_features * X.var())
# 或使用 sklearn 的自动设置
gamma_default = 1 / X_train.shape[1]

# 搜索范围建议
gamma_range = np.logspace(-5, 3, 9)  # [1e-5, 1e-4, ..., 1e3]
```

### 1.3 kernel（核函数选择）

核函数决定了SVM在高维空间中的计算方式，直接影响模型的表达能力。

**常用核函数对比**：

| 核函数 | 公式 | 特点 | 适用场景 |
|--------|------|------|----------|
| **linear（线性核）** | $K(x, x') = x^T x'$ | 速度快，不易过拟合 | 高维稀疏数据（文本分类）、特征数远大于样本数 |
| **rbf（径向基核）** | $K(x, x') = \exp(-\gamma||x-x'||^2)$ | 通用性强，非线性 | 通用场景，数据量中等 |
| **poly（多项式核）** | $K(x, x') = (\gamma x^T x' + r)^d$ | 可捕捉特征交互 | 图像数据、特征交互重要 |
| **sigmoid** | $K(x, x') = \tanh(\gamma x^T x' + r)$ | 类似神经网络 | 较少使用 |

**核函数选择的决策树**：

```
开始
  │
  ├─ 特征数 >> 样本数？
  │    └─ 是 ──→ 线性核（可能需要更多正则化）
  │
  ├─ 数据量适中，需要非线性？
  │    └─ 是 ──→ RBF核（首选）
  │
  ├─ 需要解释性？
  │    └─ 是 ──→ 线性核（权重可直接解释）
  │
  └─ 先验知识表明需要特征交互？
       └─ 是 ──→ 多项式核
```

**代码示例**：

```python
from sklearn.svm import SVC
from sklearn.kernel_approximation import RBFSampler, Nystroem

# 线性核
svc_linear = SVC(kernel='linear', C=1.0)

# RBF核（默认）
svc_rbf = SVC(kernel='rbf', C=1.0, gamma='scale')

# 多项式核
svc_poly = SVC(kernel='poly', degree=3, gamma='auto', coef0=1, C=1.0)

# 大规模数据使用核近似
rbf_sampler = RBFSampler(gamma=0.1, n_components=500)
X_transformed = rbf_sampler.fit_transform(X_train)
```

---

## 二、参数调优方法

### 2.1 网格搜索（GridSearchCV）

网格搜索是系统遍历所有参数组合的方法，保证找到搜索范围内的最优参数。

**核心概念**：

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np

# 定义参数网格
param_grid = {
    'svc__C': [0.1, 1, 10],
    'svc__gamma': ['scale', 'auto', 0.01, 0.1],
    'svc__kernel': ['rbf']
}

# 创建管道（确保特征缩放）
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC())
])

# 分层K折交叉验证
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 网格搜索
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,           # 并行计算
    verbose=1,
    return_train_score=True
)

grid_search.fit(X_train, y_train)
```

**调优技巧**：

1. **分阶段搜索**：先用大步长粗搜索，再在最优区域附近细搜索
   ```python
   # 第一阶段：粗搜索
   param_grid_coarse = {
       'svc__C': [0.01, 1, 100, 10000],
       'svc__gamma': [0.001, 1, 1000]
   }
   
   # 第二阶段：细搜索（在最优C附近）
   param_grid_fine = {
       'svc__C': [50, 100, 150],
       'svc__gamma': [0.5, 1, 2]
   }
   ```

2. **使用LogScale定义搜索范围**：
   ```python
   C_range = np.logspace(-2, 4, 13)      # 从0.01到10000
   gamma_range = np.logspace(-5, 2, 15)  # 从1e-5到100
   ```

3. **使用scoring参数指定评估指标**：
   ```python
   scoring = {
       'accuracy': 'accuracy',
       'f1': 'f1',
       'roc_auc': 'roc_auc'
   }
   ```

### 2.2 随机搜索（RandomizedSearchCV）

当参数空间很大时，随机搜索比网格搜索更高效。研究表明，在相同的迭代次数下，随机搜索更容易找到最优参数。

**核心概念**：

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, loguniform, expon

# 定义参数分布
param_distributions = {
    'svc__C': loguniform(1e-3, 1e4),      # 对数均匀分布
    'svc__gamma': loguniform(1e-5, 1e3),
    'svc__kernel': ['rbf', 'poly'],
    'svc__degree': [2, 3, 4],             # poly核专用
}

# 随机搜索
random_search = RandomizedSearchCV(
    pipeline,
    param_distributions,
    n_iter=100,              # 随机采样100组参数
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X_train, y_train)

# 查看最优参数
print(f"最优参数: {random_search.best_params_}")
print(f"最优CV分数: {random_search.best_score_:.4f}")
```

**为什么随机搜索更高效**：

| 搜索方法 | 效果 |
|----------|------|
| 网格搜索 | 固定步长，可能在不重要维度浪费搜索预算 |
| 随机搜索 | 随机采样，在高维空间更可能覆盖重要区域 |

**经验建议**：
- 迭代次数设为参数组合总数的10-20%
- 使用对数均匀分布搜索C和gamma
- 对于类别不平衡问题，结合class_weight参数

### 2.3 贝叶斯优化（Bayesian Optimization）

贝叶斯优化是更智能的调参方法，它利用历史搜索信息指导下一步搜索，是一种序列模型优化方法。

**推荐库：optuna**：

```python
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    """目标函数"""
    C = trial.suggest_float('C', 1e-3, 1e4, log=True)
    gamma = trial.suggest_float('gamma', 1e-5, 1e3, log=True)
    kernel = trial.suggest_categorical('kernel', ['rbf', 'poly'])
    
    if kernel == 'poly':
        degree = trial.suggest_int('degree', 2, 5)
    else:
        degree = 3
    
    model = SVC(C=C, gamma=gamma, kernel=kernel, degree=degree)
    
    # 使用交叉验证评估
    scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy', n_jobs=-1)
    return scores.mean()

# 创建研究并优化
sampler = TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler)
study.optimize(objective, n_trials=100, show_progress_bar=True)

print(f"最优参数: {study.best_params}")
print(f"最优CV分数: {study.best_value:.4f}")

# 可视化优化过程
optuna.visualization.plot_optimization_history(study)
optuna.visualization.plot_parallel_coordinate(study)
```

**贝叶斯优化的优势**：

1. **智能探索**：利用历史信息优先搜索有希望的区域
2. **适应性强**：自动平衡探索（exploration）和利用（exploitation）
3. **高效**：通常比随机搜索更快找到最优参数

**与其他方法的对比**：

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| 网格搜索 | 全面，保证最优 | 计算量大，高维效率低 | 参数少（≤3） |
| 随机搜索 | 实现简单，高效 | 依赖随机性 | 参数多，空间大 |
| 贝叶斯优化 | 最高效，智能 | 实现复杂 | 参数多，追求最优 |

---

## 三、特征缩放的必要性

### 3.1 为什么SVM对尺度敏感

SVM基于距离计算，支持向量的影响范围由核函数决定。如果特征尺度差异巨大，模型会被大尺度特征主导。

**示例说明**：

```
特征A：房价（万元），范围 [50, 500]
特征B：房间数量，范围 [1, 6]

欧式距离计算时，特征A的微小变化就会覆盖特征B的全部影响
```

### 3.2 推荐方法

**StandardScaler（标准化）**：

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

# 标准化（均值0，标准差1）- 最常用
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 归一化（0-1范围）- 对异常值敏感
scaler = MinMaxScaler()

# 鲁棒缩放（使用中位数和四分位距）- 抗异常值
scaler = RobustScaler()
```

### 3.3 完整的Pipeline处理

**关键原则**：缩放器必须在交叉验证的每个fold中单独拟合！

```python
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# ✅ 正确做法：使用Pipeline确保缩放器在CV中正确处理
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(C=1.0, kernel='rbf'))
])

# Pipeline会在CV的每个fold中自动处理
cv_scores = cross_val_score(pipeline, X, y, cv=5)

# ❌ 错误做法：先缩放再交叉验证（数据泄露）
X_scaled = scaler.fit_transform(X)
cv_scores = cross_val_score(SVC(), X_scaled, y, cv=5)  # 数据泄露！
```

### 3.4 不同核函数的缩放要求

| 核函数 | 缩放要求 | 原因 |
|--------|----------|------|
| 线性核 | 必须 | 特征权重直接比较 |
| RBF核 | 必须 | 距离计算依赖特征尺度 |
| 多项式核 | 必须 | 涉及特征乘积 |
| sigmoid核 | 必须 | 类似神经网络 |

---

## 四、不平衡数据处理

### 4.1 class_weight参数

SVM提供内置的类别权重调整机制，可以自动平衡不同类别的惩罚力度。

```python
from sklearn.svm import SVC
import numpy as np

# 计算类别权重
from sklearn.utils.class_weight import compute_class_weight

classes = np.unique(y_train)
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))

# 方式1：使用balanced自动计算
svc_balanced = SVC(kernel='rbf', class_weight='balanced', C=1.0)

# 方式2：手动指定权重
svc_manual = SVC(kernel='rbf', class_weight={0: 1, 1: 10}, C=1.0)

# 方式3：在GridSearchCV中尝试不同权重
param_grid = {
    'svc__C': [0.1, 1, 10],
    'svc__class_weight': ['balanced', {0: 1, 1: 5}, {0: 1, 1: 10}]
}
```

### 4.2 评估指标选择

对于不平衡数据，准确率（accuracy）不再是可靠的指标。

```python
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict

# 获取交叉验证预测
y_pred = cross_val_predict(svc_balanced, X_scaled, y, cv=5)

# 详细分类报告
print(classification_report(y, y_pred, target_names=['负类', '正类']))

# 混淆矩阵
cm = confusion_matrix(y, y_pred)
print(f"混淆矩阵:\n{cm}")

# 推荐使用的指标
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve, average_precision_score

f1 = f1_score(y, y_pred)
print(f"F1 Score: {f1:.4f}")
```

### 4.3 SMOTE过采样结合

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# 结合SMOTE和SVM
pipeline = ImbPipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('svc', SVC(class_weight='balanced'))
])

# 使用imblearn的Pipeline确保正确处理
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='f1')
```

---

## 五、大规模数据的SVM

### 5.1 LinearSVC（线性核优化）

当数据量大或特征维度高时，使用LinearSVC比SVC(kernel='linear')快得多。

```python
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# 基本使用
linear_svc = LinearSVC(C=1.0, max_iter=10000, dual=True)

# 对于大规模数据，设置dual=False更高效
# （当 n_samples < n_features 时）
linear_svc = LinearSVC(C=1.0, max_iter=10000, dual=False)

# 添加概率输出（用于ROC/AUC计算）
calibrated_svc = CalibratedClassifierCV(linear_svc, cv=5)
calibrated_svc.fit(X_train, y_train)
proba = calibrated_svc.predict_proba(X_test)
```

### 5.2 SGDClassifier（SGD优化）

SGDClassifier使用随机梯度下降，适合超大规模数据。

```python
from sklearn.linear_model import SGDClassifier

# hinge loss 等效于线性SVM
sgd_svm = SGDClassifier(
    loss='hinge',           # SVM的铰链损失
    penalty='l2',           # L2正则化
    alpha=0.0001,           # 正则化强度（类似1/C）
    max_iter=1000,
    tol=1e-3,
    n_jobs=-1
)

# 增量学习（适合流数据）
for X_batch, y_batch in stream_data():
    sgd_svm.partial_fit(X_batch, y_batch, classes=[0, 1])
```

### 5.3 核近似方法

对于需要RBF核非线性能力的大规模数据，可以使用核近似。

```python
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.linear_model import SGDClassifier

# 方法1：RBFSampler + 线性分类器
rbf_sampler = RBFSampler(gamma='scale', n_components=500, random_state=42)
X_rbf = rbf_sampler.fit_transform(X_train)

# 然后使用快速的线性分类器
sgd = SGDClassifier(loss='hinge', max_iter=1000)
sgd.fit(X_rbf, y_train)

# 方法2：Nystroem近似
nystroem = Nystroem(kernel='rbf', gamma='scale', n_components=500, random_state=42)
X_nyst = nystroem.fit_transform(X_train)

svc = SVC(kernel='linear')
svc.fit(X_nyst, y_train)
```

### 5.4 大规模数据处理策略总结

| 数据规模 | 推荐方法 | 原因 |
|----------|----------|------|
| n < 10,000 | 标准SVC(RBF) | 精确求解，效果好 |
| 10,000 < n < 100,000 | LinearSVC 或 SGD | 线性核足够快 |
| 100,000 < n < 1,000,000 | SGD + 核近似 | 可扩展 |
| n > 1,000,000 | 核近似 + 在线学习 | 内存友好 |

---

## 六、核函数选择指南

### 6.1 决策框架

```
┌─────────────────────────────────────────────────────────────┐
│                    SVM核函数选择决策树                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. 数据特征是什么类型？                                      │
│     ├─ 文本/高维稀疏 → 线性核                                │
│     └─ 数值型/结构化 → 继续                                 │
│                                                             │
│  2. 样本量是多少？                                           │
│     ├─ 小样本（<10000）→ RBF核 或 多项式核                   │
│     └─ 大样本 → 核近似 或 LinearSVC                          │
│                                                             │
│  3. 是否有先验知识？                                         │
│     ├─ 需要特征交互 → 多项式核                               │
│     ├─ 类别分布复杂 → RBF核（首选）                          │
│     └─ 追求可解释性 → 线性核                                 │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 6.2 线性核场景

**适用场景**：
- 文本分类（TF-IDF特征）
- 基因表达数据
- 特征维度 >> 样本数
- 需要模型可解释性

```python
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

# 文本分类示例
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(train_texts)
X_test_tfidf = vectorizer.transform(test_texts)

# LinearSVC（推荐用于文本）
clf = LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)
clf.fit(X_train_tfidf, y_train)
```

### 6.3 RBF核场景

**适用场景**：
- 通用首选
- 非线性关系
- 特征尺度相似
- 中等规模数据

```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 数据预处理
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# RBF核
clf = SVC(kernel='rbf', C=1.0, gamma='scale')
clf.fit(X_train_scaled, y_train)
```

### 6.4 多项式核场景

**适用场景**：
- 图像数据
- 需要显式特征交互
- 阶数较低（d=2,3）

```python
from sklearn.svm import SVC

# 多项式核
clf = SVC(
    kernel='poly',
    degree=3,          # 3阶多项式
    gamma='auto',
    coef0=1,           # 核函数常数项
    C=1.0
)
```

### 6.5 核函数参数对比

| 核函数 | 关键参数 | 参数说明 |
|--------|----------|----------|
| linear | C | 正则化强度 |
| rbf | C, gamma | gamma控制影响范围 |
| poly | C, gamma, degree, coef0 | degree是多项式阶数 |
| sigmoid | C, gamma, coef0 | 类似tanh激活函数 |

---

## 七、实战案例

### 7.1 文本分类实战（垃圾邮件检测）

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# 加载数据
categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
newsgroups = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)

X = newsgroups.data
y = newsgroups.target

print(f"样本数: {len(X)}, 类别数: {len(np.unique(y))}")

# 构建Pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
    ('svc', LinearSVC(class_weight='balanced', max_iter=5000))
])

# 参数网格
param_grid = {
    'tfidf__max_features': [5000, 10000],
    'tfidf__min_df': [2, 5],
    'svc__C': [0.1, 1, 10]
}

# 网格搜索
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1)
grid_search.fit(X, y)

print(f"最优参数: {grid_search.best_params_}")
print(f"最优F1分数: {grid_search.best_score_:.4f}")

# 在测试集上评估
test_data = fetch_20newsgroups(subset='test', categories=categories)
y_pred = grid_search.predict(test_data.data)

print("\n分类报告:")
print(classification_report(test_data.target, y_pred, target_names=categories))
```

### 7.2 图像分类实战（手写数字识别）

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# 加载数据
digits = load_digits()
X, y = digits.data, digits.target

print(f"图像尺寸: {8}x{8}, 样本数: {len(X)}, 类别数: {len(np.unique(y))}")

# 数据划分
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 特征缩放（重要！）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 网格搜索调参
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': np.logspace(-5, 2, 8),
    'kernel': ['rbf']
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    SVC(),
    param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_scaled, y_train)

print(f"\n最优参数: {grid_search.best_params_}")
print(f"最优CV准确率: {grid_search.best_score_:.4f}")

# 测试集评估
y_pred = grid_search.predict(X_test_scaled)
print(f"\n测试集准确率: {accuracy_score(y_test, y_pred):.4f}")
print("\n分类报告:")