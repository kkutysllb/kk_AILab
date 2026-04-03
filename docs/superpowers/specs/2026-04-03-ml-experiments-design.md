# ML 实验面板增强设计方案

## 1. 概述与目标

为 AILab 平台的机器学习模块设计一套**模板化的交互实验卡片系统**，让学生可以通过预配置的实验模板快速学习和运行机器学习实验。

**核心原则**：
- 模板模式：每个实验是预配置好的"一站式"学习卡片
- 数据集优先自动获取，无法获取的给出明确提示
- 代码即文档：卡片内展示核心代码，边学边做

---

## 2. 实验模板列表

### 监督学习 (7个)
| ID | 实验名称 | 算法 | 数据集 |
|----|----------|------|--------|
| ml-01 | 线性回归 | LinearRegression | sklearn生成 |
| ml-02 | 逻辑回归 | LogisticRegression | sklearn生成 / Adult(UCI) |
| ml-03 | 决策树 | DecisionTree | Iris |
| ml-04 | 随机森林 | RandomForest | Iris |
| ml-05 | SVM | SVC | sklearn生成 |
| ml-06 | KNN | KNeighborsClassifier | sklearn生成 |
| ml-07 | 朴素贝叶斯 | GaussianNB | sklearn生成 |

### 无监督学习 (3个)
| ID | 实验名称 | 算法 | 数据集 |
|----|----------|------|--------|
| ml-08 | K-Means 聚类 | KMeans | sklearn生成 |
| ml-09 | PCA 降维 | PCA | sklearn生成 |
| ml-10 | DBSCAN 聚类 | DBSCAN | sklearn生成 |

### 模型评估 (3个)
| ID | 实验名称 | 评估方法 | 数据集 |
|----|----------|----------|--------|
| ml-11 | 交叉验证 | cross_val_score | sklearn生成 |
| ml-12 | ROC 曲线 | roc_curve, auc | sklearn生成 |
| ml-13 | 学习曲线 | learning_curve | sklearn生成 |

### 概率图模型 (3个)
| ID | 实验名称 | 算法 | 数据集 |
|----|----------|------|--------|
| ml-14 | 贝叶斯网络 | BayesianNetwork (pgmpy) | Student模型(手工) |
| ml-15 | 隐马尔可夫模型 | HMM (hmmlearn) | 天气-活动(手工) |
| ml-16 | 马尔可夫链 | MarkovChain | 高斯AR(1)(手工) |

---

## 3. 数据集获取策略

### 自动获取（无需用户操作）
- `sklearn.datasets.make_*` 系列：后端自动生成
- `sklearn.datasets.load_iris`, `load_digits` 等：后端自动下载
- UCI 数据集：后端自动从镜像源下载

### 需要上传（显示提示）
| 数据集 | 提示信息 |
|--------|----------|
| Adult | 需要上传 Adult 数据集 CSV 文件（UCI Adult Income Dataset） |

### 无需数据集
- 贝叶斯网络：使用经典的 Student 模型（pgmpy 内置示例）
- HMM：使用天气-活动预测的经典案例
- 马尔可夫链：使用数学构造的随机过程

---

## 4. 后端 API 设计

### 4.1 获取所有实验模板
```
GET /api/ml/templates

Response: {
  code: 200,
  data: [
    {
      id: "ml-01",
      name: "线性回归",
      category: "supervised",
      subCategory: "regression",
      algorithm: "linear_regression",
      purpose: "通过最小二乘法拟合线性模型，理解回归与分类的区别",
      dataset: {
        name: "make_regression",
        description: "自动生成的回归数据集",
        source: "sklearn.datasets.make_regression",
        autoLoad: true
      },
      code: "...",
      defaultParams: { n_samples: 1000, noise: 0.1, ... },
      difficulty: "入门"
    },
    ...
  ]
}
```

### 4.2 运行模板实验
```
POST /api/ml/run-template/{template_id}

Request: {
  params?: object  // 可选，覆盖默认参数
}

Response: {
  code: 200,
  data: {
    experimentId: "exp_xxx",
    status: "completed",
    results: { ... }
  }
}
```

### 4.3 获取模板详情
```
GET /api/ml/templates/{template_id}

Response: {
  code: 200,
  data: {
    // 完整模板信息
    // 包含参数说明、参考文献、扩展阅读
  }
}
```

### 4.4 新增算法端点（ml_runner.py）
```python
# 新增算法实现
def run_knn(n_samples, n_neighbors, test_size, random_state):
    """KNN 实现"""

def run_naive_bayes(n_samples, test_size, random_state):
    """朴素贝叶斯实现"""

def run_pca(n_samples, n_components, random_state):
    """PCA 降维实现"""

def run_dbscan(n_samples, eps, min_samples, random_state):
    """DBSCAN 实现"""

def run_cross_validation(n_samples, cv, random_state):
    """交叉验证实现"""

def run_roc_curve(n_samples, random_state):
    """ROC曲线实现"""

def run_learning_curve(n_samples, random_state):
    """学习曲线实现"""
```

### 4.5 新增概率图模型服务（pgm_runner.py）
```python
# 新建文件
class PGMRunner:
    def run_bayesian_network(self, query_type, evidence):
        """贝叶斯网络推理"""

    def run_hmm(self, observations, model_type):
        """隐马尔可夫模型"""

    def run_markov_chain(self, n_steps, initial_state):
        """马尔可夫链可视化"""
```

---

## 5. 前端组件设计

### 5.1 组件结构
```
frontend/src/
├── components/
│   ├── ml/
│   │   ├── TemplateGallery.tsx    # 模板画廊（主容器）
│   │   ├── ExperimentCard.tsx     # 单个实验卡片
│   │   ├── CategoryFilter.tsx     # 分类筛选
│   │   ├── CodeBlock.tsx         # 代码展示
│   │   ├── RunDrawer.tsx          # 运行抽屉
│   │   └── DetailModal.tsx       # 详情弹窗
│   └── tabs/
│       └── ExperimentsTab.tsx     # 修改为模板画廊
```

### 5.2 模板卡片 UI
```
┌─────────────────────────────────────────┐
│ [线性回归]  ·  监督学习  ·  入门       │
├─────────────────────────────────────────┤
│ 📌 实验目的                              │
│ 通过最小二乘法拟合线性模型，理解回归与    │
│ 分类的区别，掌握模型评估指标 R²、MSE    │
│                                         │
│ 📊 数据集                               │
│ sklearn.datasets.make_regression        │
│ ✅ 自动生成 · 无需上传                  │
│                                         │
│ 💻 核心代码                              │
│ ┌─────────────────────────────────────┐ │
│ │ from sklearn.linear_model import    │ │
│ │     LinearRegression                │ │
│ │ model = LinearRegression()         │ │
│ │ model.fit(X_train, y_train)        │ │
│ │ y_pred = model.predict(X_test)     │ │
│ └─────────────────────────────────────┘ │
│                                         │
│      [▶ 运行实验]    [查看详情]         │
└─────────────────────────────────────────┘
```

### 5.3 分类筛选
- 全部 / 监督学习 / 无监督学习 / 模型评估 / 概率图模型
- 支持搜索框快速筛选

### 5.4 运行抽屉
- 显示当前参数（只读）
- 进度条展示执行状态
- 结果可视化（ECharts）

---

## 6. 数据库模型改动

### 新增表：ExperimentTemplate（可选，也可放配置文件）
如果使用数据库存储模板：
```sql
CREATE TABLE experiment_templates (
    id VARCHAR(20) PRIMARY KEY,
    name VARCHAR(100),
    category VARCHAR(50),
    sub_category VARCHAR(50),
    algorithm VARCHAR(50),
    purpose TEXT,
    dataset_info JSON,
    code TEXT,
    default_params JSON,
    difficulty VARCHAR(20),
    created_at DATETIME
);
```

建议：**模板配置放 YAML/JSON 文件**，不新增数据库表。

---

## 7. 文件改动清单

### 后端新增
| 文件 | 说明 |
|------|------|
| `backend/app/services/pgm_runner.py` | 概率图模型运行器 |
| `backend/config/ml_templates.json` | 16个实验模板配置 |

### 后端修改
| 文件 | 说明 |
|------|------|
| `backend/app/api/ml.py` | 新增 templates 路由 |
| `backend/app/services/ml_runner.py` | 新增 7 个算法实现 |

### 前端新增
| 文件 | 说明 |
|------|------|
| `frontend/src/components/ml/TemplateGallery.tsx` | 模板画廊 |
| `frontend/src/components/ml/ExperimentCard.tsx` | 实验卡片 |
| `frontend/src/components/ml/CodeBlock.tsx` | 代码展示 |
| `frontend/src/components/ml/RunDrawer.tsx` | 运行抽屉 |
| `frontend/src/components/ml/DetailModal.tsx` | 详情弹窗 |
| `frontend/src/api/ml/template.ts` | 模板 API |

### 前端修改
| 文件 | 说明 |
|------|------|
| `frontend/src/components/tabs/ExperimentsTab.tsx` | 改为模板画廊 |
| `frontend/src/types/ml.ts` | 新增模板类型 |

---

## 8. 实施计划

### Phase 1: 后端基础 (预计 4-6 小时)
1. 新增 ml_runner 算法实现（KNN、朴素贝叶斯、PCA、DBSCAN、交叉验证、ROC、学习曲线）
2. 创建 pgm_runner.py 实现贝叶斯网络、HMM、马尔可夫链
3. 创建 ml_templates.json 配置文件
4. 新增 API 路由

### Phase 2: 前端组件 (预计 6-8 小时)
1. 创建 TemplateGallery 主容器
2. 创建 ExperimentCard 组件
3. 创建 CodeBlock 代码展示组件
4. 创建 RunDrawer 运行抽屉
5. 创建 DetailModal 详情弹窗
6. 集成到 ExperimentsTab

### Phase 3: 测试与调优 (预计 2-3 小时)
1. 各实验模板运行测试
2. 数据集获取验证
3. UI 细节优化

---

## 9. 风险与注意事项

1. **pgmpy 依赖**：需要安装 pgmpy 库，可能需要额外配置
2. **HMM 库**：sklearn 的 HMM 已弃用，使用 hmmlearn 替代
3. **Adult 数据集**：如果无法自动下载，前端需显示上传提示
4. **代码展示**：16 个实验的代码量较大，考虑按需加载或折叠展示
