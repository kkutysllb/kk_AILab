# ML 实验面板增强实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 AILab ML 模块实现 16 个模板化实验卡片，覆盖监督学习、无监督学习、模型评估和概率图模型四大类算法。

**Architecture:** 后端新增 ml_runner 算法实现和 pgm_runner 概率图模型服务，前端新增 TemplateGallery 组件以卡片形式展示所有实验模板。

**Tech Stack:** Python (FastAPI, sklearn, pgmpy, hmmlearn), React (TypeScript, Ant Design, ECharts)

---

## 文件结构

```
backend/
├── app/
│   ├── api/
│   │   └── ml.py              # 修改: 新增 templates 路由
│   └── services/
│       ├── ml_runner.py       # 修改: 新增 7 个算法
│       └── pgm_runner.py      # 新建: 概率图模型服务
└── config/
    └── ml_templates.json      # 新建: 16 个模板配置

frontend/src/
├── api/
│   └── ml/
│       └── template.ts        # 新建: 模板 API
├── components/
│   └── ml/
│       ├── TemplateGallery.tsx  # 新建: 模板画廊主容器
│       ├── ExperimentCard.tsx   # 新建: 实验卡片组件
│       ├── CodeBlock.tsx        # 新建: 代码展示组件
│       ├── RunDrawer.tsx        # 新建: 运行抽屉
│       └── DetailModal.tsx      # 新建: 详情弹窗
├── pages/ml/
│   └── index.tsx             # 修改: 保持不变
├── components/tabs/
│   └── ExperimentsTab.tsx    # 修改: 集成模板画廊
└── types/
    └── ml.ts                 # 新建/修改: 模板类型
```

---

## 任务概览

| 阶段 | 任务数 | 说明 |
|------|--------|------|
| Phase 1: 后端基础 | 5 | 新增算法、创建服务、配置文件 |
| Phase 2: 前端组件 | 6 | 模板画廊及子组件 |
| Phase 3: 集成测试 | 2 | 集成到 ExperimentsTab、测试 |

---

## Phase 1: 后端基础

### Task 1: 创建 ml_templates.json 配置文件

**Files:**
- Create: `backend/config/ml_templates.json`

```json
{
  "templates": [
    {
      "id": "ml-01",
      "name": "线性回归",
      "category": "supervised",
      "subCategory": "regression",
      "algorithm": "linear_regression",
      "purpose": "通过最小二乘法拟合线性模型，理解回归与分类的区别，掌握 R²、MSE 等评估指标",
      "dataset": {
        "name": "make_regression",
        "description": "自动生成的回归数据集，包含连续目标变量",
        "source": "sklearn.datasets.make_regression",
        "autoLoad": true,
        "features": ["n_samples", "n_features", "noise", "random_state"]
      },
      "defaultParams": {
        "n_samples": 1000,
        "n_features": 4,
        "noise": 0.1,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-02",
      "name": "逻辑回归",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "logistic_regression",
      "purpose": "理解分类问题的本质，掌握 sigmoid 函数和交叉熵损失",
      "dataset": {
        "name": "make_classification",
        "description": "二分类数据集，可选 Adult 数据集进行真实场景练习",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true,
        "uploadRequired": "Adult 数据集（UCI Adult Income）需要手动上传",
        "features": ["n_samples", "n_features", "n_classes", "random_state"]
      },
      "defaultParams": {
        "n_samples": 1000,
        "n_features": 4,
        "n_classes": 2,
        "C": 1.0,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-03",
      "name": "决策树",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "decision_tree",
      "purpose": "理解决策树的信息增益、基尼系数等分裂准则",
      "dataset": {
        "name": "load_iris",
        "description": "经典鸢尾花数据集，150 样本，4 特征，3 类别",
        "source": "sklearn.datasets.load_iris",
        "autoLoad": true
      },
      "defaultParams": {
        "max_depth": 5,
        "min_samples_split": 2,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-04",
      "name": "随机森林",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "random_forest",
      "purpose": "理解集成学习的 bagging 思想，掌握随机森林的特征重要性分析",
      "dataset": {
        "name": "load_iris",
        "description": "鸢尾花数据集",
        "source": "sklearn.datasets.load_iris",
        "autoLoad": true
      },
      "defaultParams": {
        "n_estimators": 100,
        "max_depth": 10,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "初级"
    },
    {
      "id": "ml-05",
      "name": "SVM",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "svm",
      "purpose": "理解最大间隔分类器和核函数的作用",
      "dataset": {
        "name": "make_classification",
        "description": "分类数据集（演示用）",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 500,
        "C": 1.0,
        "kernel": "rbf",
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "初级"
    },
    {
      "id": "ml-06",
      "name": "KNN",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "knn",
      "purpose": "理解基于实例的学习和距离度量",
      "dataset": {
        "name": "make_classification",
        "description": "分类数据集",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 500,
        "n_neighbors": 5,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-07",
      "name": "朴素贝叶斯",
      "category": "supervised",
      "subCategory": "classification",
      "algorithm": "naive_bayes",
      "purpose": "理解贝叶斯定理和条件独立性假设",
      "dataset": {
        "name": "make_classification",
        "description": "分类数据集",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 1000,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-08",
      "name": "K-Means 聚类",
      "category": "unsupervised",
      "subCategory": "clustering",
      "algorithm": "kmeans",
      "purpose": "理解聚类算法的无监督学习范式，掌握肘部法则确定 K 值",
      "dataset": {
        "name": "make_blobs",
        "description": "聚类数据集，自动生成 K 个簇",
        "source": "sklearn.datasets.make_blobs",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 500,
        "n_clusters": 4,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-09",
      "name": "PCA 降维",
      "category": "unsupervised",
      "subCategory": "dimensionality_reduction",
      "algorithm": "pca",
      "purpose": "理解主成分分析的降维思想和方差解释率",
      "dataset": {
        "name": "make_classification",
        "description": "高维数据集（演示降维效果）",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 500,
        "n_features": 10,
        "n_components": 2,
        "random_state": 42
      },
      "difficulty": "初级"
    },
    {
      "id": "ml-10",
      "name": "DBSCAN 聚类",
      "category": "unsupervised",
      "subCategory": "clustering",
      "algorithm": "dbscan",
      "purpose": "理解基于密度的聚类，能够发现任意形状的簇",
      "dataset": {
        "name": "make_blobs",
        "description": "聚类数据集",
        "source": "sklearn.datasets.make_blobs",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 500,
        "eps": 0.5,
        "min_samples": 5,
        "random_state": 42
      },
      "difficulty": "初级"
    },
    {
      "id": "ml-11",
      "name": "交叉验证",
      "category": "evaluation",
      "subCategory": "model_selection",
      "algorithm": "cross_validation",
      "purpose": "理解交叉验证防止过拟合，掌握 K-Fold 验证",
      "dataset": {
        "name": "load_iris",
        "description": "鸢尾花数据集",
        "source": "sklearn.datasets.load_iris",
        "autoLoad": true
      },
      "defaultParams": {
        "cv": 5,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-12",
      "name": "ROC 曲线",
      "category": "evaluation",
      "subCategory": "classification_metrics",
      "algorithm": "roc_curve",
      "purpose": "理解分类阈值、TPR、FPR 的关系，掌握 AUC 评估",
      "dataset": {
        "name": "make_classification",
        "description": "二分类数据集",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 1000,
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "入门"
    },
    {
      "id": "ml-13",
      "name": "学习曲线",
      "category": "evaluation",
      "subCategory": "model_selection",
      "algorithm": "learning_curve",
      "purpose": "诊断模型偏差-方差问题，判断是否欠拟合或过拟合",
      "dataset": {
        "name": "make_classification",
        "description": "分类数据集",
        "source": "sklearn.datasets.make_classification",
        "autoLoad": true
      },
      "defaultParams": {
        "n_samples": 1000,
        "train_sizes": [0.1, 0.3, 0.5, 0.7, 1.0],
        "test_size": 0.2,
        "random_state": 42
      },
      "difficulty": "初级"
    },
    {
      "id": "ml-14",
      "name": "贝叶斯网络",
      "category": "pgm",
      "subCategory": "bayesian_network",
      "algorithm": "bayesian_network",
      "purpose": "理解有向图模型的条件独立性，掌握概率推理",
      "dataset": {
        "name": "student_model",
        "description": "经典 Student 模型（D->I->G->L），无需外部数据",
        "source": "pgmpy 内置示例",
        "autoLoad": true
      },
      "defaultParams": {
        "query_type": "probability",
        "evidence": {}
      },
      "difficulty": "中级"
    },
    {
      "id": "ml-15",
      "name": "隐马尔可夫模型",
      "category": "pgm",
      "subCategory": "hmm",
      "algorithm": "hmm",
      "purpose": "理解隐状态序列和观测序列的关系，掌握前向算法和维特比解码",
      "dataset": {
        "name": "weather_activity",
        "description": "天气-活动预测案例（晴天/雨天 -> 散步/购物/宅家）",
        "source": "手工构造",
        "autoLoad": true
      },
      "defaultParams": {
        "model_type": "discrete"
      },
      "difficulty": "中级"
    },
    {
      "id": "ml-16",
      "name": "马尔可夫链",
      "category": "pgm",
      "subCategory": "markov_chain",
      "algorithm": "markov_chain",
      "purpose": "理解马尔可夫性和平稳分布，通过可视化观察收敛过程",
      "dataset": {
        "name": "gaussian_ar1",
        "description": "高斯 AR(1) 过程，无需外部数据",
        "source": "手工构造",
        "autoLoad": true
      },
      "defaultParams": {
        "n_steps": 1000,
        "initial_state": 0
      },
      "difficulty": "中级"
    }
  ]
}
```

- [ ] **Step 1: 创建 backend/config 目录（如不存在）**

```bash
mkdir -p backend/config
```

- [ ] **Step 2: 创建 ml_templates.json 配置文件**

将上述 JSON 写入 `backend/config/ml_templates.json`

- [ ] **Step 3: 提交**

```bash
git add backend/config/ml_templates.json
git commit -m "feat(ml): 添加 16 个实验模板配置"
```

---

### Task 2: 扩展 ml_runner.py 新增算法实现

**Files:**
- Modify: `backend/app/services/ml_runner.py`

- [ ] **Step 1: 添加 KNN 算法**

在 `ml_runner.py` 中添加 `run_knn` 函数：

```python
def run_knn(n_samples=500, n_neighbors=5, test_size=0.2, random_state=42):
    """KNN (K-Nearest Neighbors) 分类算法"""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score, classification_report

    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_classes=2,
        random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return {
        "algorithm": "KNN",
        "accuracy": accuracy,
        "classification_report": classification_report(y_test, y_pred),
        "n_neighbors": n_neighbors,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
```

- [ ] **Step 2: 添加朴素贝叶斯算法**

```python
def run_naive_bayes(n_samples=1000, test_size=0.2, random_state=42):
    """朴素贝叶斯分类算法（高斯朴素贝叶斯）"""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.metrics import accuracy_score, classification_report

    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_classes=2,
        random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return {
        "algorithm": "Naive Bayes",
        "accuracy": accuracy,
        "classification_report": classification_report(y_test, y_pred),
        "class_prior": model.class_prior_.tolist(),
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
```

- [ ] **Step 3: 添加 PCA 降维算法**

```python
def run_pca(n_samples=500, n_features=10, n_components=2, random_state=42):
    """PCA 主成分分析降维"""
    from sklearn.datasets import make_classification
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_classes=2,
        random_state=random_state
    )

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA 降维
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    explained_variance_ratio = pca.explained_variance_ratio_.tolist()
    cumulative_variance = sum(explained_variance_ratio)

    return {
        "algorithm": "PCA",
        "original_features": n_features,
        "reduced_features": n_components,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_variance": cumulative_variance,
        "pca_components_shape": list(pca.components_.shape),
        "transformed_data_shape": list(X_pca.shape)
    }
```

- [ ] **Step 4: 添加 DBSCAN 聚类算法**

```python
def run_dbscan(n_samples=500, eps=0.5, min_samples=5, random_state=42):
    """DBSCAN 密度聚类算法"""
    from sklearn.datasets import make_blobs
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import silhouette_score

    X, y = make_blobs(
        n_samples=n_samples,
        centers=4,
        cluster_std=0.6,
        random_state=random_state
    )

    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    # 计算轮廓系数（排除噪声点）
    if n_clusters > 1:
        mask = labels != -1
        silhouette = silhouette_score(X[mask], labels[mask])
    else:
        silhouette = None

    return {
        "algorithm": "DBSCAN",
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "silhouette_score": silhouette,
        "eps": eps,
        "min_samples": min_samples
    }
```

- [ ] **Step 5: 添加交叉验证功能**

```python
def run_cross_validation(cv=5, test_size=0.2, random_state=42):
    """交叉验证评估"""
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.ensemble import RandomForestClassifier

    data = load_iris()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = RandomForestClassifier(n_estimators=100, random_state=random_state)

    # 交叉验证
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv)

    # 最终测试集评估
    model.fit(X_train, y_train)
    test_score = model.score(X_test, y_test)

    return {
        "algorithm": "Cross Validation",
        "cv_folds": cv,
        "cv_scores": cv_scores.tolist(),
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "test_score": test_score,
        "dataset": "Iris"
    }
```

- [ ] **Step 6: 添加 ROC 曲线功能**

```python
def run_roc_curve(n_samples=1000, test_size=0.2, random_state=42):
    """ROC 曲线和 AUC 评估"""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve, auc
    import numpy as np

    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_classes=2,
        random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # 采样减少返回数据量
    step = max(1, len(fpr) // 100)
    fpr_sampled = fpr[::step].tolist()
    tpr_sampled = tpr[::step].tolist()

    return {
        "algorithm": "ROC Curve",
        "auc": float(roc_auc),
        "fpr": fpr_sampled,
        "tpr": tpr_sampled,
        "optimal_threshold": float(thresholds[np.argmax(tpr - fpr)])
    }
```

- [ ] **Step 7: 添加学习曲线功能**

```python
def run_learning_curve(n_samples=1000, train_sizes=None, test_size=0.2, random_state=42):
    """学习曲线分析"""
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split, learning_curve
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    if train_sizes is None:
        train_sizes = [0.1, 0.3, 0.5, 0.7, 1.0]

    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_classes=2,
        random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(max_iter=1000, random_state=random_state)

    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=train_sizes,
        cv=5,
        scoring='accuracy'
    )

    train_scores_mean = train_scores.mean(axis=1).tolist()
    train_scores_std = train_scores.std(axis=1).tolist()
    test_scores_mean = test_scores.mean(axis=1).tolist()
    test_scores_std = test_scores.std(axis=1).tolist()

    return {
        "algorithm": "Learning Curve",
        "train_sizes": train_sizes_abs.tolist(),
        "train_scores_mean": train_scores_mean,
        "train_scores_std": train_scores_std,
        "test_scores_mean": test_scores_mean,
        "test_scores_std": test_scores_std
    }
```

- [ ] **Step 8: 在 MLRunner 类中注册新算法**

找到 `MLRunner` 类，添加算法映射：

```python
class MLRunner:
    ALGORITHMS = {
        "linear_regression": self.run_linear_regression,
        "logistic_regression": self.run_logistic_regression,
        "decision_tree": self.run_decision_tree,
        "random_forest": self.run_random_forest,
        "svm": self.run_svm,
        "kmeans": self.run_kmeans,
        # 新增
        "knn": self.run_knn,
        "naive_bayes": self.run_naive_bayes,
        "pca": self.run_pca,
        "dbscan": self.run_dbscan,
        "cross_validation": self.run_cross_validation,
        "roc_curve": self.run_roc_curve,
        "learning_curve": self.run_learning_curve,
    }
```

- [ ] **Step 9: 提交**

```bash
git add backend/app/services/ml_runner.py
git commit -m "feat(ml): 扩展 ml_runner 新增 7 个算法实现"
```

---

### Task 3: 创建 pgm_runner.py 概率图模型服务

**Files:**
- Create: `backend/app/services/pgm_runner.py`

- [ ] **Step 1: 创建 pgm_runner.py**

```python
"""概率图模型服务 (Probabilistic Graphical Models Runner)"""
import json
from typing import Dict, Any, Optional, List


class PGMRunner:
    """概率图模型运行器"""

    def __init__(self):
        self.results = {}

    def run_bayesian_network(self, query_type: str = "probability", evidence: Optional[Dict] = None) -> Dict[str, Any]:
        """
        贝叶斯网络推理 - 使用经典的 Student 模型
        模型结构: D -> I -> G -> L
                  I -> S
        D: 智力 (0=低, 1=高)
        I: 课程难度 (0=简单, 1=困难)
        G: 成绩 (0-2: A/B/C)
        S: SAT 分数 (0=低, 1=高)
        L: 推荐信 (0=差, 1=好)
        """
        try:
            from pgmpy.models import BayesianNetwork
            from pgmpy.factors.discrete import TabularCPD
            from pgmpy.inference import VariableElimination
        except ImportError:
            return {
                "error": "pgmpy 库未安装，请运行: pip install pgmpy",
                "algorithm": "Bayesian Network"
            }

        if evidence is None:
            evidence = {}

        # 定义模型结构
        model = BayesianNetwork([
            ('D', 'I'),   # 智力 -> 课程难度
            ('I', 'G'),   # 课程难度 -> 成绩
            ('D', 'S'),   # 智力 -> SAT
            ('G', 'L')    # 成绩 -> 推荐信
        ])

        # 智力先验概率 P(D)
        d_cpd = TabularCPD(
            variable='D',
            variable_card=2,
            values=[[0.6], [0.4]],
            state_names={'D': ['low', 'high']}
        )

        # 课程难度 P(I|D)
        i_cpd = TabularCPD(
            variable='I',
            variable_card=2,
            values=[[0.7, 0.4], [0.3, 0.6]],
            evidence=['D'],
            evidence_card=[2],
            state_names={'I': ['easy', 'hard'], 'D': ['low', 'high']}
        )

        # 成绩 P(G|I,D)
        g_cpd = TabularCPD(
            variable='G',
            variable_card=3,
            values=[
                [0.3, 0.9, 0.05, 0.5],  # G=A
                [0.4, 0.08, 0.25, 0.3], # G=B
                [0.3, 0.02, 0.7, 0.2]   # G=C
            ],
            evidence=['I', 'D'],
            evidence_card=[2, 2],
            state_names={'G': ['A', 'B', 'C'], 'I': ['easy', 'hard'], 'D': ['low', 'high']}
        )

        # SAT 分数 P(S|D)
        s_cpd = TabularCPD(
            variable='S',
            variable_card=2,
            values=[[0.8, 0.3], [0.2, 0.7]],
            evidence=['D'],
            evidence_card=[2],
            state_names={'S': ['low', 'high'], 'D': ['low', 'high']}
        )

        # 推荐信 P(L|G)
        l_cpd = TabularCPD(
            variable='L',
            variable_card=2,
            values=[
                [0.9, 0.6, 0.3, 0.05],  # L=差
                [0.1, 0.4, 0.7, 0.95]    # L=好
            ],
            evidence=['G'],
            evidence_card=[3],
            state_names={'L': ['bad', 'good'], 'G': ['A', 'B', 'C']}
        )

        # 添加 CPD 到模型
        model.add_cpds(d_cpd, i_cpd, g_cpd, s_cpd, l_cpd)

        # 检查模型是否有效
        assert model.check_model()

        # 执行推理
        inference = VariableElimination(model)

        if query_type == "probability":
            # 查询学生获得推荐信的分布
            result = inference.query(variables=['L'], evidence=evidence)
            prob_dict = {str(i): float(result.values[i]) for i in range(len(result.values))}

            return {
                "algorithm": "Bayesian Network",
                "model": "Student Model (D->I->G->L, D->S)",
                "query_type": "probability",
                "evidence": evidence if evidence else "无（先验分布）",
                "result": {
                    "推荐信-差": prob_dict.get("0", 0),
                    "推荐信-好": prob_dict.get("1", 0)
                },
                "model_valid": True
            }

        elif query_type == "marginal":
            # 查询边缘概率
            result = inference.query(variables=['G'])
            return {
                "algorithm": "Bayesian Network",
                "model": "Student Model",
                "query_type": "marginal",
                "result": {f"G={i}": float(result.values[i]) for i in range(len(result.values))},
                "model_valid": True
            }

        return {"error": f"未知的查询类型: {query_type}"}

    def run_hmm(self, observations: Optional[List[int]] = None, model_type: str = "discrete") -> Dict[str, Any]:
        """
        隐马尔可夫模型 - 天气-活动预测案例
        隐藏状态: 晴天(0), 雨天(1)
        观测序列: 散步(0), 购物(1), 宅家(2)
        """
        import numpy as np

        if observations is None:
            # 默认观测序列: 散步, 购物, 宅家
            observations = [0, 1, 2]

        # HMM 参数（天气-活动案例）
        states = ['Sunny', 'Rainy']
        observations_seq = ['Walk', 'Shop', 'Clean']

        # 初始概率
        pi = np.array([0.6, 0.4])

        # 状态转移矩阵
        A = np.array([
            [0.7, 0.3],  # Sunny -> Sunny, Rainy
            [0.4, 0.6]   # Rainy -> Sunny, Rainy
        ])

        # 观测发射矩阵
        B = np.array([
            [0.6, 0.3, 0.1],  # Sunny -> Walk, Shop, Clean
            [0.1, 0.4, 0.5]   # Rainy -> Walk, Shop, Clean
        ])

        def forward(obs_seq, pi, A, B):
            """前向算法"""
            T = len(obs_seq)
            N = len(pi)

            alpha = np.zeros((T, N))
            alpha[0] = pi * B[:, obs_seq[0]]

            for t in range(1, T):
                for j in range(N):
                    alpha[t, j] = np.sum(alpha[t-1] * A[:, j]) * B[j, obs_seq[t]]

            prob = np.sum(alpha[T-1])
            return alpha, prob

        def viterbi(obs_seq, pi, A, B):
            """维特比算法"""
            T = len(obs_seq)
            N = len(pi)

            delta = np.zeros((T, N))
            psi = np.zeros((T, N), dtype=int)

            delta[0] = pi * B[:, obs_seq[0]]

            for t in range(1, T):
                for j in range(N):
                    delta[t, j] = np.max(delta[t-1] * A[:, j]) * B[j, obs_seq[t]]
                    psi[t, j] = np.argmax(delta[t-1] * A[:, j])

            # 回溯
            path = np.zeros(T, dtype=int)
            path[T-1] = np.argmax(delta[T-1])
            for t in range(T-2, -1, -1):
                path[t] = psi[t+1, path[t+1]]

            return path, delta

        # 计算观测序列概率（前向算法）
        alpha, obs_prob = forward(observations, pi, A, B)

        # 解码最可能的隐藏状态序列（维特比）
        best_path, delta = viterbi(observations, pi, A, B)

        return {
            "algorithm": "Hidden Markov Model",
            "model": "Weather-Activity (Sunny/Rainy -> Walk/Shop/Clean)",
            "observations": [observations_seq[o] for o in observations],
            "observation_probability": float(obs_prob),
            "most_likely_states": [states[s] for s in best_path],
            "initial_prob": pi.tolist(),
            "transition_matrix": A.tolist(),
            "emission_matrix": B.tolist(),
            "delta": delta.tolist()
        }

    def run_markov_chain(self, n_steps: int = 1000, initial_state: float = 0.0) -> Dict[str, Any]:
        """
        马尔可夫链 - 可视化高斯 AR(1) 过程的平稳分布收敛
        X_t = mu + phi * X_{t-1} + epsilon_t
        """
        import numpy as np

        np.random.seed(42)

        # AR(1) 参数
        mu = 0.0
        phi = 0.9
        sigma = 1.0

        # 模拟路径
        states = [initial_state]
        for _ in range(n_steps):
            epsilon = np.random.normal(0, sigma)
            next_state = mu + phi * states[-1] + epsilon
            states.append(next_state)

        states = np.array(states)

        # 计算统计量
        sample_mean = float(np.mean(states[100:]))  # 去掉burn-in
        sample_var = float(np.var(states[100:]))
        theoretical_var = sigma ** 2 / (1 - phi ** 2)

        # 采样用于可视化（减少数据量）
        step = max(1, n_steps // 200)
        sampled_states = states[::step].tolist()

        return {
            "algorithm": "Markov Chain",
            "model": "Gaussian AR(1) Process",
            "parameters": {
                "mu": mu,
                "phi": phi,
                "sigma": sigma
            },
            "n_steps": n_steps,
            "sample_mean": sample_mean,
            "sample_variance": sample_var,
            "theoretical_variance": theoretical_var,
            "sampled_states": sampled_states,
            "convergence_analysis": {
                "burn_in": 100,
                "note": "建议去掉前100步作为burn-in"
            }
        }


# 单例
pgm_runner = PGMRunner()
```

- [ ] **Step 2: 提交**

```bash
git add backend/app/services/pgm_runner.py
git commit -m "feat(ml): 添加概率图模型服务 pgm_runner"
```

---

### Task 4: 创建 ml_templates API 路由

**Files:**
- Modify: `backend/app/api/ml.py`

- [ ] **Step 1: 在 ml.py 顶部添加导入**

```python
import json
from pathlib import Path
```

- [ ] **Step 2: 添加加载模板配置的辅助函数**

```python
def load_ml_templates():
    """加载 ML 实验模板配置"""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "ml_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)
```

- [ ] **Step 3: 添加模板 API 路由**

在 `router = APIRouter()` 定义后添加：

```python
@router.get("/templates", summary="获取所有 ML 实验模板")
async def get_templates():
    """获取所有机器学习实验模板"""
    templates_data = load_ml_templates()
    return success_response(templates_data["templates"])


@router.get("/templates/{template_id}", summary="获取单个模板详情")
async def get_template(template_id: str):
    """获取指定实验模板的详细信息"""
    templates_data = load_ml_templates()
    templates = templates_data["templates"]

    template = next((t for t in templates if t["id"] == template_id), None)
    if not template:
        return error_response(f"模板 {template_id} 不存在", 404)

    return success_response(template)


@router.post("/run-template/{template_id}", summary="运行模板实验")
async def run_template(
    template_id: str,
    params: Optional[Dict[str, Any]] = None
):
    """
    运行指定的模板实验
    如果提供了 params，会覆盖模板的默认参数
    """
    templates_data = load_ml_templates()
    templates = templates_data["templates"]

    template = next((t for t in templates if t["id"] == template_id), None)
    if not template:
        return error_response(f"模板 {template_id} 不存在", 404)

    # 合并参数
    run_params = {**template.get("defaultParams", {}), **(params or {})}
    algorithm = template["algorithm"]

    # 调用对应的算法
    if algorithm in MLRunner().ALGORITHMS:
        result = MLRunner().run(algorithm, **run_params)
    elif algorithm == "bayesian_network":
        result = pgm_runner.run_bayesian_network(
            query_type=run_params.get("query_type", "probability"),
            evidence=run_params.get("evidence", {})
        )
    elif algorithm == "hmm":
        result = pgm_runner.run_hmm(
            observations=run_params.get("observations"),
            model_type=run_params.get("model_type", "discrete")
        )
    elif algorithm == "markov_chain":
        result = pgm_runner.run_markov_chain(
            n_steps=run_params.get("n_steps", 1000),
            initial_state=run_params.get("initial_state", 0)
        )
    else:
        return error_response(f"不支持的算法: {algorithm}", 400)

    # 保存实验记录
    experiment = Experiment(
        user_id=get_current_user().id,
        name=template["name"],
        module="ml",
        algorithm=algorithm,
        config=run_params,
        status="completed",
        results=result
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    return success_response({
        "experiment_id": experiment.id,
        "status": "completed",
        "results": result
    })
```

- [ ] **Step 4: 添加 pgm_runner 导入**

```python
from app.services.pgm_runner import pgm_runner
```

- [ ] **Step 5: 提交**

```bash
git add backend/app/api/ml.py
git commit -m "feat(api): 添加 ML 模板 API 路由"
```

---

### Task 5: 安装概率图模型依赖

**Files:**
- Modify: `backend/requirements.txt`

- [ ] **Step 1: 添加 pgmpy 和 hmmlearn**

```
pgmpy>=0.1.23
hmmlearn>=0.3.0
```

- [ ] **Step 2: 提交**

```bash
git add backend/requirements.txt
git commit -m "chore: 添加 pgmpy 和 hmmlearn 依赖"
```

---

## Phase 2: 前端组件

### Task 6: 创建前端模板类型定义

**Files:**
- Create: `frontend/src/types/ml.ts`

- [ ] **Step 1: 创建类型定义**

```typescript
export interface DatasetInfo {
  name: string;
  description: string;
  source: string;
  autoLoad: boolean;
  uploadRequired?: string;
  features?: string[];
}

export interface ExperimentTemplate {
  id: string;
  name: string;
  category: 'supervised' | 'unsupervised' | 'evaluation' | 'pgm';
  subCategory: string;
  algorithm: string;
  purpose: string;
  dataset: DatasetInfo;
  defaultParams: Record<string, any>;
  difficulty: '入门' | '初级' | '中级' | '高级';
  code?: string;
}

export interface TemplateCategory {
  key: string;
  label: string;
  count: number;
}

export interface ExperimentResult {
  algorithm: string;
  [key: string]: any;
}
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/types/ml.ts
git commit -m "feat(frontend): 添加 ML 模板类型定义"
```

---

### Task 7: 创建模板 API 服务

**Files:**
- Create: `frontend/src/api/ml/template.ts`

- [ ] **Step 1: 创建 API 服务**

```typescript
import axios from '../axios';
import { ExperimentTemplate, ExperimentResult } from '../../types/ml';

export const templateApi = {
  /** 获取所有模板 */
  getTemplates: () => {
    return axios.get<ExperimentTemplate[]>('/ml/templates');
  },

  /** 获取单个模板详情 */
  getTemplate: (templateId: string) => {
    return axios.get<ExperimentTemplate>(`/ml/templates/${templateId}`);
  },

  /** 运行模板实验 */
  runTemplate: (templateId: string, params?: Record<string, any>) => {
    return axios.post<{
      experiment_id: string;
      status: string;
      results: ExperimentResult;
    }>(`/ml/run-template/${templateId}`, params);
  },
};
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/api/ml/template.ts
git commit -m "feat(frontend): 添加模板 API 服务"
```

---

### Task 8: 创建 CodeBlock 代码展示组件

**Files:**
- Create: `frontend/src/components/ml/CodeBlock.tsx`

- [ ] **Step 1: 创建 CodeBlock 组件**

```typescript
import React from 'react';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';

interface CodeBlockProps {
  code: string;
  language?: string;
  maxHeight?: number;
}

const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  language = 'python',
  maxHeight = 200,
}) => {
  return (
    <div style={{
      borderRadius: 8,
      overflow: 'hidden',
      maxHeight: maxHeight ? `${maxHeight}px` : undefined,
      overflowY: maxHeight ? 'auto' : undefined,
    }}>
      <SyntaxHighlighter
        language={language}
        style={vscDarkPlus}
        customStyle={{
          margin: 0,
          padding: '16px',
          fontSize: 13,
          lineHeight: 1.5,
        }}
        showLineNumbers
      >
        {code}
      </SyntaxHighlighter>
    </div>
  );
};

export default CodeBlock;
```

- [ ] **Step 2: 检查是否需要安装依赖**

如果项目没有 `react-syntax-highlighter`，需要添加：

```bash
cd frontend && npm install react-syntax-highlighter @types/react-syntax-highlighter
```

- [ ] **Step 3: 提交**

```bash
git add frontend/src/components/ml/CodeBlock.tsx
git commit -m "feat(frontend): 添加 CodeBlock 代码展示组件"
```

---

### Task 9: 创建 ExperimentCard 实验卡片组件

**Files:**
- Create: `frontend/src/components/ml/ExperimentCard.tsx`

- [ ] **Step 1: 创建 ExperimentCard 组件**

```typescript
import React, { useState } from 'react';
import { Card, Tag, Button, Tooltip, message } from 'antd';
import { PlayCircleOutlined, EyeOutlined, CheckCircleOutlined } from '@ant-design/icons';
import CodeBlock from './CodeBlock';
import { ExperimentTemplate } from '../../types/ml';
import { templateApi } from '../../api/ml/template';

const { Meta } = Card;

interface ExperimentCardProps {
  template: ExperimentTemplate;
  onRun?: (templateId: string, results: any) => void;
  onDetail?: (template: ExperimentTemplate) => void;
}

const categoryColors: Record<string, string> = {
  supervised: 'blue',
  unsupervised: 'green',
  evaluation: 'orange',
  pgm: 'purple',
};

const categoryLabels: Record<string, string> = {
  supervised: '监督学习',
  unsupervised: '无监督学习',
  evaluation: '模型评估',
  pgm: '概率图模型',
};

const defaultCode: Record<string, string> = {
  linear_regression: `from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# 生成数据
X, y = make_regression(n_samples=1000, n_features=4, noise=0.1)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# 训练模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)`,

  logistic_regression: `from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=4)
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)`,

  decision_tree: `from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)`,

  random_forest: `from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

accuracy = model.score(X_test, y_test)`,

  svm: `from sklearn.svm import SVC
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500)
model = SVC(kernel='rbf')
model.fit(X, y)`,

  knn: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X, y)`,

  naive_bayes: `from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000)
model = GaussianNB()
model.fit(X, y)`,

  kmeans: `from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=500, centers=4)
model = KMeans(n_clusters=4)
labels = model.fit_predict(X)`,

  pca: `from sklearn.decomposition import PCA
from sklearn.datasets import make_classification

X, _ = make_classification(n_samples=500, n_features=10)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)`,

  dbscan: `from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=500)
model = DBSCAN(eps=0.5, min_samples=5)
labels = model.fit_predict(X)`,

  cross_validation: `from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

model = RandomForestClassifier(n_estimators=100)
scores = cross_val_score(model, X, y, cv=5)`,

  roc_curve: `from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.metrics import roc_curve, auc

X, y = make_classification(n_samples=1000)
model = LogisticRegression()
model.fit(X, y)
y_prob = model.predict_proba(X)[:, 1]
fpr, tpr, _ = roc_curve(y, y_prob)
roc_auc = auc(fpr, tpr)`,

  learning_curve: `from sklearn.model_selection import learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000)
model = LogisticRegression(max_iter=1000)
train_sizes, train_scores, test_scores = learning_curve(
    model, X, y, train_sizes=[0.1, 0.3, 0.5, 0.7, 1.0]
)`,

  bayesian_network: `from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# 定义模型结构
model = BayesianNetwork([
    ('D', 'I'), ('I', 'G'), ('D', 'S'), ('G', 'L')
])

# 添加条件概率表...
model.add_cpds(d_cpd, i_cpd, g_cpd, s_cpd, l_cpd)

# 推理
inference = VariableElimination(model)
result = inference.query(variables=['L'], evidence={'D': 'high'})`,

  hmm: `import numpy as np

# HMM 参数
pi = np.array([0.6, 0.4])  # 初始概率
A = np.array([[0.7, 0.3], [0.4, 0.6]])  # 转移矩阵
B = np.array([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])  # 发射矩阵

# 前向算法
def forward(obs_seq, pi, A, B):
    alpha = np.zeros((len(obs_seq), len(pi)))
    alpha[0] = pi * B[:, obs_seq[0]]
    # ...
    return alpha

# 维特比解码
def viterbi(obs_seq, pi, A, B):
    # ...`,

  markov_chain: `import numpy as np

# AR(1) 过程: X_t = mu + phi * X_{t-1} + epsilon
mu, phi, sigma = 0.0, 0.9, 1.0
states = [0.0]
for _ in range(1000):
    epsilon = np.random.normal(0, sigma)
    states.append(mu + phi * states[-1] + epsilon)`,
};

const ExperimentCard: React.FC<ExperimentCardProps> = ({
  template,
  onRun,
  onDetail,
}) => {
  const [loading, setLoading] = useState(false);
  const code = template.code || defaultCode[template.algorithm] || '# 暂无代码';

  const handleRun = async () => {
    setLoading(true);
    try {
      const response = await templateApi.runTemplate(template.id);
      message.success('实验运行成功');
      onRun?.(template.id, response.data.results);
    } catch (error: any) {
      message.error(error.response?.data?.message || '运行失败');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card
      hoverable
      style={{ height: '100%' }}
      actions={[
        <Button
          type="primary"
          icon={<PlayCircleOutlined />}
          loading={loading}
          onClick={handleRun}
        >
          运行实验
        </Button>,
        <Button icon={<EyeOutlined />} onClick={() => onDetail?.(template)}>
          查看详情
        </Button>,
      ]}
    >
      <Meta
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <span>{template.name}</span>
            <Tag color={categoryColors[template.category]}>
              {categoryLabels[template.category]}
            </Tag>
            <Tag color="default">{template.difficulty}</Tag>
          </div>
        }
        description={
          <div style={{ marginTop: 12 }}>
            <div style={{ marginBottom: 8 }}>
              <strong style={{ fontSize: 12 }}>📌 实验目的</strong>
              <p style={{ fontSize: 13, color: '#666', margin: '4px 0 8px 0' }}>
                {template.purpose}
              </p>
            </div>

            <div style={{ marginBottom: 8 }}>
              <strong style={{ fontSize: 12 }}>📊 数据集</strong>
              <p style={{ fontSize: 13, color: '#666', margin: '4px 0' }}>
                {template.dataset.source}
              </p>
              <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                {template.dataset.autoLoad ? (
                  <>
                    <CheckCircleOutlined style={{ color: '#52c41a', fontSize: 12 }} />
                    <span style={{ fontSize: 12, color: '#52c41a' }}>自动获取</span>
                  </>
                ) : (
                  <>
                    <span style={{ fontSize: 12, color: '#faad14' }}>需上传</span>
                    {template.dataset.uploadRequired && (
                      <Tooltip title={template.dataset.uploadRequired}>
                        <span style={{ fontSize: 12, color: '#999', marginLeft: 4 }}>
                          (?)
                        </span>
                      </Tooltip>
                    )}
                  </>
                )}
              </div>
            </div>

            <div>
              <strong style={{ fontSize: 12 }}>💻 核心代码</strong>
              <div style={{ marginTop: 4 }}>
                <CodeBlock code={code} maxHeight={120} />
              </div>
            </div>
          </div>
        }
      />
    </Card>
  );
};

export default ExperimentCard;
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/components/ml/ExperimentCard.tsx
git commit -m "feat(frontend): 添加 ExperimentCard 实验卡片组件"
```

---

### Task 10: 创建 TemplateGallery 模板画廊组件

**Files:**
- Create: `frontend/src/components/ml/TemplateGallery.tsx`

- [ ] **Step 1: 创建 TemplateGallery 组件**

```typescript
import React, { useEffect, useState } from 'react';
import { Row, Col, Input, Tabs, Spin, message } from 'antd';
import { SearchOutlined } from '@ant-design/icons';
import ExperimentCard from './ExperimentCard';
import DetailModal from './DetailModal';
import RunDrawer from './RunDrawer';
import { templateApi } from '../../api/ml/template';
import { ExperimentTemplate, ExperimentResult } from '../../types/ml';

const { Search } = Input;
const { TabPane } = Tabs;

const categories = [
  { key: 'all', label: '全部' },
  { key: 'supervised', label: '监督学习' },
  { key: 'unsupervised', label: '无监督学习' },
  { key: 'evaluation', label: '模型评估' },
  { key: 'pgm', label: '概率图模型' },
];

const TemplateGallery: React.FC = () => {
  const [templates, setTemplates] = useState<ExperimentTemplate[]>([]);
  const [filteredTemplates, setFilteredTemplates] = useState<ExperimentTemplate[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeCategory, setActiveCategory] = useState('all');
  const [searchText, setSearchText] = useState('');

  const [selectedTemplate, setSelectedTemplate] = useState<ExperimentTemplate | null>(null);
  const [detailModalVisible, setDetailModalVisible] = useState(false);
  const [runDrawerVisible, setRunDrawerVisible] = useState(false);
  const [experimentResult, setExperimentResult] = useState<ExperimentResult | null>(null);

  useEffect(() => {
    loadTemplates();
  }, []);

  useEffect(() => {
    filterTemplates();
  }, [templates, activeCategory, searchText]);

  const loadTemplates = async () => {
    try {
      const response = await templateApi.getTemplates();
      setTemplates(response.data);
      setFilteredTemplates(response.data);
    } catch (error: any) {
      message.error('加载实验模板失败');
    } finally {
      setLoading(false);
    }
  };

  const filterTemplates = () => {
    let filtered = templates;

    // 分类筛选
    if (activeCategory !== 'all') {
      filtered = filtered.filter((t) => t.category === activeCategory);
    }

    // 搜索筛选
    if (searchText) {
      const lower = searchText.toLowerCase();
      filtered = filtered.filter(
        (t) =>
          t.name.toLowerCase().includes(lower) ||
          t.purpose.toLowerCase().includes(lower) ||
          t.algorithm.toLowerCase().includes(lower)
      );
    }

    setFilteredTemplates(filtered);
  };

  const handleRun = (templateId: string, results: ExperimentResult) => {
    const template = templates.find((t) => t.id === templateId);
    if (template) {
      setSelectedTemplate(template);
      setExperimentResult(results);
      setRunDrawerVisible(true);
    }
  };

  const handleDetail = (template: ExperimentTemplate) => {
    setSelectedTemplate(template);
    setDetailModalVisible(true);
  };

  const getCategoryCount = (key: string) => {
    if (key === 'all') return templates.length;
    return templates.filter((t) => t.category === key).length;
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 50 }}>
        <Spin size="large" />
      </div>
    );
  }

  return (
    <div style={{ padding: 24 }}>
      {/* 搜索框 */}
      <Search
        placeholder="搜索实验名称或算法..."
        prefix={<SearchOutlined />}
        style={{ marginBottom: 24, maxWidth: 400 }}
        onChange={(e) => setSearchText(e.target.value)}
      />

      {/* 分类标签 */}
      <Tabs
        activeKey={activeCategory}
        onChange={setActiveCategory}
        style={{ marginBottom: 16 }}
      >
        {categories.map((cat) => (
          <TabPane
            key={cat.key}
            tab={`${cat.label} (${getCategoryCount(cat.key)})`}
          />
        ))}
      </Tabs>

      {/* 实验卡片网格 */}
      <Row gutter={[16, 16]}>
        {filteredTemplates.map((template) => (
          <Col key={template.id} xs={24} sm={12} md={8} lg={6}>
            <ExperimentCard
              template={template}
              onRun={handleRun}
              onDetail={handleDetail}
            />
          </Col>
        ))}
      </Row>

      {filteredTemplates.length === 0 && (
        <div style={{ textAlign: 'center', padding: 50, color: '#999' }}>
          没有找到匹配的实验模板
        </div>
      )}

      {/* 详情弹窗 */}
      <DetailModal
        template={selectedTemplate}
        visible={detailModalVisible}
        onClose={() => setDetailModalVisible(false)}
      />

      {/* 运行抽屉 */}
      <RunDrawer
        template={selectedTemplate}
        result={experimentResult}
        visible={runDrawerVisible}
        onClose={() => setRunDrawerVisible(false)}
      />
    </div>
  );
};

export default TemplateGallery;
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/components/ml/TemplateGallery.tsx
git commit -m "feat(frontend): 添加 TemplateGallery 模板画廊组件"
```

---

### Task 11: 创建 DetailModal 详情弹窗组件

**Files:**
- Create: `frontend/src/components/ml/DetailModal.tsx`

- [ ] **Step 1: 创建 DetailModal 组件**

```typescript
import React from 'react';
import { Modal, Descriptions, Tag, Collapse, Button } from 'antd';
import { ExperimentTemplate } from '../../types/ml';
import CodeBlock from './CodeBlock';

const { Panel } = Collapse;

interface DetailModalProps {
  template: ExperimentTemplate | null;
  visible: boolean;
  onClose: () => void;
}

const defaultCode: Record<string, string> = {
  // ... 与 ExperimentCard 相同的代码映射
};

const DetailModal: React.FC<DetailModalProps> = ({
  template,
  visible,
  onClose,
}) => {
  if (!template) return null;

  const code = template.code || defaultCode[template.algorithm] || '# 暂无代码';

  const paramDescriptions = Object.entries(template.defaultParams || {}).map(
    ([key, value]) => ({
      key,
      label: key,
      children: String(value),
    })
  );

  return (
    <Modal
      title={template.name}
      open={visible}
      onCancel={onClose}
      width={800}
      footer={[
        <Button key="close" onClick={onClose}>
          关闭
        </Button>,
      ]}
    >
      <Descriptions column={2} bordered size="small" style={{ marginBottom: 16 }}>
        <Descriptions.Item label="分类">
          <Tag color={
            template.category === 'supervised' ? 'blue' :
            template.category === 'unsupervised' ? 'green' :
            template.category === 'evaluation' ? 'orange' : 'purple'
          }>
            {template.category === 'supervised' ? '监督学习' :
             template.category === 'unsupervised' ? '无监督学习' :
             template.category === 'evaluation' ? '模型评估' : '概率图模型'}
          </Tag>
        </Descriptions.Item>
        <Descriptions.Item label="难度">
          <Tag>{template.difficulty}</Tag>
        </Descriptions.Item>
        <Descriptions.Item label="算法" span={2}>
          {template.algorithm}
        </Descriptions.Item>
      </Descriptions>

      <Collapse defaultActiveKey={['purpose']} style={{ marginBottom: 16 }}>
        <Panel header="实验目的" key="purpose">
          <p>{template.purpose}</p>
        </Panel>

        <Panel header="数据集信息" key="dataset">
          <Descriptions column={1} size="small">
            <Descriptions.Item label="名称">{template.dataset.name}</Descriptions.Item>
            <Descriptions.Item label="描述">{template.dataset.description}</Descriptions.Item>
            <Descriptions.Item label="来源">{template.dataset.source}</Descriptions.Item>
            <Descriptions.Item label="获取方式">
              {template.dataset.autoLoad ? '自动获取' : '需要上传'}
              {template.dataset.uploadRequired && ` - ${template.dataset.uploadRequired}`}
            </Descriptions.Item>
          </Descriptions>
        </Panel>

        <Panel header="默认参数" key="params">
          <Descriptions column={2} size="small">
            {paramDescriptions.map((item) => (
              <Descriptions.Item key={item.key} label={item.label}>
                {item.children}
              </Descriptions.Item>
            ))}
          </Descriptions>
        </Panel>

        <Panel header="完整代码" key="code">
          <CodeBlock code={code} maxHeight={400} />
        </Panel>
      </Collapse>
    </Modal>
  );
};

export default DetailModal;
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/components/ml/DetailModal.tsx
git commit -m "feat(frontend): 添加 DetailModal 详情弹窗组件"
```

---

### Task 12: 创建 RunDrawer 运行抽屉组件

**Files:**
- Create: `frontend/src/components/ml/RunDrawer.tsx`

- [ ] **Step 1: 创建 RunDrawer 组件**

```typescript
import React from 'react';
import { Drawer, Descriptions, Tag, Spin, Result, Button } from 'antd';
import { ExperimentTemplate, ExperimentResult } from '../../types/ml';

interface RunDrawerProps {
  template: ExperimentTemplate | null;
  result: ExperimentResult | null;
  visible: boolean;
  onClose: () => void;
}

const RunDrawer: React.FC<RunDrawerProps> = ({
  template,
  result,
  visible,
  onClose,
}) => {
  if (!template) return null;

  return (
    <Drawer
      title={`实验结果: ${template.name}`}
      placement="right"
      width={600}
      onClose={onClose}
      open={visible}
    >
      {result ? (
        <>
          <Descriptions column={1} bordered size="small" style={{ marginBottom: 16 }}>
            <Descriptions.Item label="算法">{result.algorithm}</Descriptions.Item>
            {result.accuracy !== undefined && (
              <Descriptions.Item label="准确率">
                <Tag color="blue">{(result.accuracy * 100).toFixed(2)}%</Tag>
              </Descriptions.Item>
            )}
            {result.auc !== undefined && (
              <Descriptions.Item label="AUC">
                <Tag color="green">{result.auc.toFixed(4)}</Tag>
              </Descriptions.Item>
            )}
            {result.cv_mean !== undefined && (
              <Descriptions.Item label="交叉验证均值">
                <Tag color="blue">{result.cv_mean.toFixed(4)}</Tag>
                <span style={{ marginLeft: 8, color: '#999' }}>
                  (±{result.cv_std?.toFixed(4) || 0})
                </span>
              </Descriptions.Item>
            )}
            {result.n_clusters !== undefined && (
              <Descriptions.Item label="聚类数">
                <Tag color="green">{result.n_clusters}</Tag>
              </Descriptions.Item>
            )}
            {result.silhouette_score !== undefined && (
              <Descriptions.Item label="轮廓系数">
                <Tag color="blue">{result.silhouette_score?.toFixed(4) || 'N/A'}</Tag>
              </Descriptions.Item>
            )}
            {result.n_steps !== undefined && (
              <Descriptions.Item label="模拟步数">
                {result.n_steps}
              </Descriptions.Item>
            )}
            {result.sample_mean !== undefined && (
              <>
                <Descriptions.Item label="样本均值">
                  {result.sample_mean.toFixed(4)}
                </Descriptions.Item>
                <Descriptions.Item label="样本方差">
                  {result.sample_variance.toFixed(4)}
                </Descriptions.Item>
                <Descriptions.Item label="理论方差">
                  {result.theoretical_variance.toFixed(4)}
                </Descriptions.Item>
              </>
            )}
          </Descriptions>

          {/* 额外结果信息 */}
          {result.classification_report && (
            <div style={{ marginBottom: 16 }}>
              <h4>分类报告</h4>
              <pre style={{
                background: '#f5f5f5',
                padding: 12,
                borderRadius: 4,
                overflow: 'auto',
                fontSize: 12
              }}>
                {result.classification_report}
              </pre>
            </div>
          )}

          {result.explained_variance_ratio && (
            <div style={{ marginBottom: 16 }}>
              <h4>方差解释率</h4>
              <Descriptions column={1} size="small">
                <Descriptions.Item label="各主成分">
                  {result.explained_variance_ratio.map((v: number, i: number) => (
                    <Tag key={i} style={{ margin: '0 4px' }}>
                      PC{i+1}: {(v * 100).toFixed(2)}%
                    </Tag>
                  ))}
                </Descriptions.Item>
                <Descriptions.Item label="累计">
                  <Tag color="blue">
                    {(result.cumulative_variance * 100).toFixed(2)}%
                  </Tag>
                </Descriptions.Item>
              </Descriptions>
            </div>
          )}

          {result.most_likely_states && (
            <div style={{ marginBottom: 16 }}>
              <h4>最可能的隐藏状态序列</h4>
              <p>
                {result.observations?.join(' → ')} →
                {result.most_likely_states?.join(' → ')}
              </p>
            </div>
          )}

          {result.result && typeof result.result === 'object' && (
            <div style={{ marginBottom: 16 }}>
              <h4>概率分布</h4>
              <Descriptions column={1} size="small">
                {Object.entries(result.result).map(([key, value]) => (
                  <Descriptions.Item key={key} label={key}>
                    {(value as number).toFixed(4)}
                  </Descriptions.Item>
                ))}
              </Descriptions>
            </div>
          )}
        </>
      ) : (
        <div style={{ textAlign: 'center', padding: 50 }}>
          <Spin tip="运行中..." />
        </div>
      )}
    </Drawer>
  );
};

export default RunDrawer;
```

- [ ] **Step 2: 提交**

```bash
git add frontend/src/components/ml/RunDrawer.tsx
git commit -m "feat(frontend): 添加 RunDrawer 运行抽屉组件"
```

---

## Phase 3: 集成与测试

### Task 13: 集成 TemplateGallery 到 ExperimentsTab

**Files:**
- Modify: `frontend/src/components/tabs/ExperimentsTab.tsx`

- [ ] **Step 1: 修改 ExperimentsTab.tsx**

将现有的 3 步向导替换为 TemplateGallery：

```typescript
import React from 'react';
import TemplateGallery from '../ml/TemplateGallery';

const ExperimentsTab: React.FC = () => {
  return <TemplateGallery />;
};

export default ExperimentsTab;
```

或者保留向导模式，通过 tab 切换：

```typescript
import React, { useState } from 'react';
import { Tabs } from 'antd';
import TemplateGallery from '../ml/TemplateGallery';
import LegacyWizard from './LegacyWizard'; // 保留原有向导

const { TabPane } = Tabs;

const ExperimentsTab: React.FC = () => {
  const [activeTab, setActiveTab] = useState('templates');

  return (
    <Tabs activeKey={activeTab} onChange={setActiveTab}>
      <TabPane tab="实验模板" key="templates">
        <TemplateGallery />
      </TabPane>
      <TabPane tab="自定义实验" key="wizard">
        <LegacyWizard />
      </TabPane>
    </Tabs>
  );
};

export default ExperimentsTab;
```

**推荐采用纯模板模式**，直接替换。

- [ ] **Step 2: 提交**

```bash
git add frontend/src/components/tabs/ExperimentsTab.tsx
git commit -m "refactor(frontend): 将 ExperimentsTab 替换为 TemplateGallery"
```

---

### Task 14: 验证和测试

- [ ] **Step 1: 安装前端依赖**

```bash
cd frontend && npm install react-syntax-highlighter @types/react-syntax-highlighter
```

- [ ] **Step 2: 安装后端依赖**

```bash
cd backend && pip install pgmpy hmmlearn
```

- [ ] **Step 3: 启动后端服务测试 API**

```bash
cd backend && python -m uvicorn app.main:app --reload
```

测试端点：
- `GET /api/ml/templates` - 获取所有模板
- `GET /api/ml/templates/ml-01` - 获取单个模板
- `POST /api/ml/run-template/ml-01` - 运行模板实验

- [ ] **Step 4: 启动前端服务**

```bash
cd frontend && npm run dev
```

- [ ] **Step 5: 测试 UI**

1. 访问 ML 模块的 ExperimentsTab
2. 验证分类筛选正常工作
3. 验证搜索功能正常
4. 点击"运行实验"验证 API 调用
5. 验证结果展示正常

---

## 实施检查清单

- [ ] ml_templates.json 配置文件创建
- [ ] ml_runner.py 新增 7 个算法实现
- [ ] pgm_runner.py 创建并实现 3 个概率图模型
- [ ] ml.py API 路由新增模板相关端点
- [ ] requirements.txt 添加 pgmpy, hmmlearn
- [ ] frontend/types/ml.ts 类型定义
- [ ] frontend/api/ml/template.ts API 服务
- [ ] frontend/components/ml/CodeBlock.tsx
- [ ] frontend/components/ml/ExperimentCard.tsx
- [ ] frontend/components/ml/TemplateGallery.tsx
- [ ] frontend/components/ml/DetailModal.tsx
- [ ] frontend/components/ml/RunDrawer.tsx
- [ ] ExperimentsTab.tsx 集成
- [ ] 依赖安装完成
- [ ] 端到端测试通过
