# Phase 2: ML模块完整版开发计划

> 开始日期: 2026-03-27
> 预计完成: Week 3-4
> 状态: 🚧 进行中

---

## 📋 总体目标

完成第一个生产级模块（ML模块），建立完整的开发流程和标准，为后续DL/RL/LLM模块提供参考模板。

**核心交付物**:
1. ✅ 4个核心算法的完整实现（线性回归、决策树、K-Means、随机森林）
2. ✅ 交互式实验界面（参数调节、实时可视化）
3. ✅ 完整的知识库文档（原理、推导、代码）
4. ✅ 双模式执行引擎（Python函数 + Jupyter Notebook）
5. ✅ 实验结果分析和对比功能

---

## 🎯 开发优先级

### P0 - 核心功能（Week 3）

**必须完成，阻塞后续开发**

#### 1. 线性回归实验 (2-3天)

**后端开发**:
- [ ] 创建 `backend/experiments/ml/linear_regression.py`
  - 数据生成器（可配置样本数、噪声、特征维度）
  - 线性回归训练函数（梯度下降/正规方程）
  - 结果可视化数据生成（散点图、拟合线、Loss曲线）
- [ ] 创建 `backend/experiments/ml/linear_regression.ipynb`
  - Jupyter Notebook交互式版本
  - 包含详细注释和可视化
- [ ] 扩展 `backend/app/api/ml.py`
  - POST `/api/ml/experiments` - 创建实验
  - POST `/api/ml/experiments/{id}/run` - 运行实验
  - GET `/api/ml/experiments/{id}/results` - 获取结果

**前端开发**:
- [ ] 优化 `ExperimentsTab.tsx`
  - 线性回归参数配置表单（学习率、迭代次数、样本数等）
  - 实验状态实时更新
- [ ] 创建可视化组件
  - 散点图 + 拟合线（ECharts）
  - Loss曲线实时更新
  - 参数vs性能对比图
- [ ] 结果展示优化
  - 模型参数展示
  - 评估指标（MSE、R²、MAE）
  - 预测vs真实值对比

**知识库**:
- [ ] 编写 `knowledge/ml/linear_regression.md`
  - 算法原理（最小二乘法）
  - 数学推导（梯度下降、正规方程）
  - Python实现代码
  - 应用场景和案例
  - 常见问题和优化技巧

**测试**:
- [ ] Python函数模式测试
- [ ] Jupyter Notebook模式测试
- [ ] 前后端集成测试

#### 2. 决策树实验 (2-3天)

**后端开发**:
- [ ] 创建 `backend/experiments/ml/decision_tree.py`
  - 数据生成器（分类数据集）
  - 决策树训练（sklearn或手动实现）
  - 树结构数据导出（JSON格式）
  - 决策路径追踪
- [ ] 创建 `backend/experiments/ml/decision_tree.ipynb`

**前端开发**:
- [ ] 决策树可视化组件
  - 树形图展示（D3.js或ECharts Tree）
  - 节点信息展示（特征、阈值、样本数）
  - 决策路径高亮
- [ ] 参数配置
  - 最大深度、最小样本分裂数、分裂标准
- [ ] 结果分析
  - 混淆矩阵
  - 特征重要性
  - 分类报告

**知识库**:
- [ ] 编写 `knowledge/ml/decision_tree.md`
  - 决策树原理（ID3、C4.5、CART）
  - 信息增益、基尼系数
  - 剪枝策略
  - 代码实现

### P1 - 扩展功能（Week 4）

**可以延后，但建议完成**

#### 3. K-Means聚类 (2天)

**后端开发**:
- [ ] 创建 `backend/experiments/ml/kmeans.py`
  - 聚类数据生成
  - K-Means算法实现
  - 聚类过程记录（每次迭代的中心点位置）
  - 评估指标（轮廓系数、肘部法则）

**前端开发**:
- [ ] 聚类可视化
  - 散点图（不同簇用不同颜色）
  - 中心点标记
  - 聚类过程动画（可选）
- [ ] 参数配置
  - 簇数量K
  - 初始化方法
  - 最大迭代次数

**知识库**:
- [ ] 编写 `knowledge/ml/kmeans.md`

#### 4. 随机森林 (2天)

**后端开发**:
- [ ] 创建 `backend/experiments/ml/random_forest.py`
  - 随机森林训练
  - 多棵树的结构导出
  - 特征重要性计算
  - OOB误差

**前端开发**:
- [ ] 随机森林可视化
  - 多棵树对比展示
  - 特征重要性柱状图
  - 投票过程可视化
- [ ] 参数配置
  - 树的数量
  - 最大深度
  - 特征采样比例

**知识库**:
- [ ] 编写 `knowledge/ml/random_forest.md`

### P2 - 优化功能（可选）

**时间允许的情况下完成**

- [ ] 实验对比功能
  - 多个实验结果并排对比
  - 参数vs性能曲线
- [ ] 实验历史记录
  - 实验列表筛选和排序
  - 实验删除和归档
- [ ] 导出功能
  - 导出实验报告（PDF/Markdown）
  - 导出模型文件
  - 导出可视化图表

---

## 🏗️ 技术实现细节

### 后端架构

#### 实验执行流程

```
用户创建实验
    ↓
保存到数据库（status: pending）
    ↓
提交到ARQ任务队列
    ↓
Worker执行实验
    ↓
通过WebSocket推送进度
    ↓
保存结果到数据库（status: done）
    ↓
前端获取结果并展示
```

#### 实验模板结构

```python
# backend/experiments/ml/linear_regression.py

def generate_data(n_samples=100, noise=0.1, **kwargs):
    """生成训练数据"""
    X = np.random.randn(n_samples, 1)
    y = 3 * X + 2 + noise * np.random.randn(n_samples, 1)
    return X, y

def train(X, y, learning_rate=0.01, n_iterations=1000, **kwargs):
    """训练模型"""
    # 梯度下降实现
    # 返回模型参数和训练历史
    pass

def visualize(X, y, model, history):
    """生成可视化数据"""
    return {
        'scatter': {'x': X.tolist(), 'y': y.tolist()},
        'line': {'x': X.tolist(), 'y': predictions.tolist()},
        'loss_curve': {'iterations': [...], 'loss': [...]},
    }

def run_experiment(config: dict):
    """主执行函数"""
    X, y = generate_data(**config)
    model, history = train(X, y, **config)
    viz_data = visualize(X, y, model, history)

    return {
        'model': model,
        'metrics': {'mse': ..., 'r2': ...},
        'visualizations': viz_data,
    }
```

#### API端点设计

```python
# POST /api/ml/experiments
{
  "name": "线性回归实验1",
  "algorithm": "linear_regression",
  "execution_mode": "python",  # or "jupyter"
  "config": {
    "n_samples": 100,
    "noise": 0.1,
    "learning_rate": 0.01,
    "n_iterations": 1000
  }
}

# Response
{
  "code": 0,
  "message": "success",
  "data": {
    "id": 1,
    "status": "pending",
    "created_at": "2026-03-27T10:00:00"
  }
}

# POST /api/ml/experiments/1/run
# Response
{
  "code": 0,
  "message": "实验已提交到队列",
  "data": {
    "task_id": "abc123",
    "status": "running"
  }
}

# GET /api/ml/experiments/1/results
# Response
{
  "code": 0,
  "data": {
    "id": 1,
    "status": "done",
    "metrics": {
      "mse": 0.123,
      "r2": 0.95,
      "mae": 0.089
    },
    "visualizations": {
      "scatter": {...},
      "line": {...},
      "loss_curve": {...}
    },
    "model": {
      "weights": [3.02],
      "bias": 1.98
    }
  }
}
```

### 前端架构

#### 实验流程

```
用户填写参数表单
    ↓
点击"运行实验"
    ↓
调用 POST /api/ml/experiments
    ↓
调用 POST /api/ml/experiments/{id}/run
    ↓
建立WebSocket连接监听进度
    ↓
实验完成后获取结果
    ↓
渲染可视化图表
```

#### 组件结构

```typescript
// ExperimentsTab.tsx
<ExperimentsTab>
  <CreateExperimentButton />
  <ExperimentList>
    <ExperimentCard>
      <ExperimentInfo />
      <RunButton />
      <ConfigButton />
      <DeleteButton />
    </ExperimentCard>
  </ExperimentList>
  <CreateExperimentModal>
    <AlgorithmSelector />
    <ParameterForm />  {/* 根据算法动态渲染 */}
  </CreateExperimentModal>
</ExperimentsTab>

// AnalysisTab.tsx
<AnalysisTab>
  <ExperimentSelector />
  <VisualizationPanel>
    <ScatterPlot />      {/* 线性回归 */}
    <TreeVisualization /> {/* 决策树 */}
    <ClusterPlot />      {/* K-Means */}
    <LossCurve />        {/* 通用 */}
  </VisualizationPanel>
  <MetricsPanel />
  <ComparisonPanel />
</AnalysisTab>
```

#### 参数表单配置

```typescript
// 算法参数配置
const algorithmConfigs = {
  linear_regression: {
    label: '线性回归',
    parameters: [
      { name: 'n_samples', label: '样本数', type: 'number', default: 100, min: 10, max: 1000 },
      { name: 'noise', label: '噪声', type: 'slider', default: 0.1, min: 0, max: 1, step: 0.01 },
      { name: 'learning_rate', label: '学习率', type: 'number', default: 0.01, min: 0.001, max: 1 },
      { name: 'n_iterations', label: '迭代次数', type: 'number', default: 1000, min: 100, max: 10000 },
    ]
  },
  decision_tree: {
    label: '决策树',
    parameters: [
      { name: 'max_depth', label: '最大深度', type: 'number', default: 5, min: 1, max: 20 },
      { name: 'min_samples_split', label: '最小分裂样本数', type: 'number', default: 2, min: 2, max: 100 },
      { name: 'criterion', label: '分裂标准', type: 'select', options: ['gini', 'entropy'], default: 'gini' },
    ]
  },
  // ...
}
```

### WebSocket实时通信

```typescript
// 前端监听实验进度
const ws = new WebSocket(`ws://localhost:8000/ws/experiments/${experimentId}`)

ws.onmessage = (event) => {
  const data = JSON.parse(event.data)

  switch(data.type) {
    case 'progress':
      updateProgress(data.progress)  // 0-100
      break
    case 'log':
      appendLog(data.message)
      break
    case 'result':
      displayResults(data.results)
      break
    case 'error':
      showError(data.error)
      break
  }
}
```

```python
# 后端推送进度
async def run_experiment_task(experiment_id: int):
    manager = WebSocketManager()

    # 推送开始消息
    await manager.send_to_experiment(experiment_id, {
        'type': 'progress',
        'progress': 0,
        'message': '实验开始'
    })

    # 执行实验
    for i in range(n_iterations):
        # 训练逻辑
        ...

        # 推送进度
        if i % 10 == 0:
            await manager.send_to_experiment(experiment_id, {
                'type': 'progress',
                'progress': int(i / n_iterations * 100),
                'message': f'迭代 {i}/{n_iterations}'
            })

    # 推送完成消息
    await manager.send_to_experiment(experiment_id, {
        'type': 'result',
        'results': results
    })
```

---

## 📚 知识库文档结构

### 文档模板

```markdown
# 算法名称

## 1. 算法原理

### 1.1 基本概念
- 定义
- 应用场景
- 优缺点

### 1.2 数学基础
- 核心公式
- 推导过程
- 几何直观

## 2. 算法实现

### 2.1 伪代码

### 2.2 Python实现
```python
# 完整代码示例
```

### 2.3 关键参数说明

## 3. 实验示例

### 3.1 数据准备
### 3.2 模型训练
### 3.3 结果分析

## 4. 进阶话题

### 4.1 优化技巧
### 4.2 常见问题
### 4.3 扩展阅读

## 5. 参考资料
```

---

## 🧪 测试计划

### 单元测试

```python
# tests/test_ml_experiments.py

def test_linear_regression_data_generation():
    X, y = generate_data(n_samples=100, noise=0.1)
    assert X.shape == (100, 1)
    assert y.shape == (100, 1)

def test_linear_regression_training():
    X, y = generate_data(n_samples=100, noise=0.1)
    model, history = train(X, y, learning_rate=0.01, n_iterations=1000)
    assert 'weights' in model
    assert 'bias' in model
    assert len(history['loss']) == 1000

def test_experiment_api():
    response = client.post('/api/ml/experiments', json={
        'name': 'test',
        'algorithm': 'linear_regression',
        'config': {'n_samples': 100}
    })
    assert response.status_code == 200
    assert response.json()['code'] == 0
```

### 集成测试

- [ ] 完整实验流程测试（创建→运行→获取结果）
- [ ] WebSocket通信测试
- [ ] 前后端集成测试

### 性能测试

- [ ] 大数据集训练性能
- [ ] 并发实验执行
- [ ] WebSocket连接数压力测试

---

## 📅 开发时间表

### Week 3 (Day 1-7)

**Day 1-2: 线性回归后端**
- 实验模板开发
- API端点实现
- 单元测试

**Day 3: 线性回归前端**
- 参数表单
- 可视化组件
- 集成测试

**Day 4-5: 决策树后端**
- 实验模板开发
- 树结构导出
- API实现

**Day 6-7: 决策树前端**
- 树形图可视化
- 参数配置
- 测试和优化

### Week 4 (Day 8-14)

**Day 8-9: K-Means**
- 后端实现
- 前端可视化

**Day 10-11: 随机森林**
- 后端实现
- 前端可视化

**Day 12-13: 知识库文档**
- 编写4个算法文档
- 代码示例和图表

**Day 14: 测试和优化**
- 完整流程测试
- 性能优化
- Bug修复

---

## ✅ 验收标准

### 功能完整性

- [ ] 4个算法全部实现并可运行
- [ ] 参数可配置且生效
- [ ] 可视化正确展示
- [ ] 实验结果可保存和查看

### 用户体验

- [ ] 操作流程顺畅，无明显卡顿
- [ ] 错误提示清晰友好
- [ ] 实验进度实时反馈
- [ ] 界面美观，布局合理

### 代码质量

- [ ] 代码结构清晰，注释完整
- [ ] 单元测试覆盖率 > 80%
- [ ] 无严重Bug
- [ ] 符合代码规范

### 文档完整性

- [ ] 4个算法文档完整
- [ ] API文档更新
- [ ] 用户使用指南

---

## 🚀 后续优化方向

### Phase 2.5 (可选)

- [ ] 更多算法（SVM、KNN、朴素贝叶斯）
- [ ] 模型保存和加载
- [ ] 超参数自动调优
- [ ] 实验模板市场（用户可分享实验配置）
- [ ] 实验笔记功能
- [ ] 协作功能（多人共享实验）

---

## 📝 开发日志

### 2026-03-27
- ✅ 完成Phase 2开发计划梳理
- ✅ 确定技术实现方案
- 🚧 准备开始线性回归实验开发

---

*本文档将持续更新开发进度...*
