# 实验创建增强功能实现总结

## 实现日期
2026-03-31

## 功能概述
将新建实验 Modal 改为 3 步 Wizard，支持：
1. 自定义超参数（根据算法动态表单）
2. 上传 CSV 数据集（可选，替代内置数据）
3. 上传 .py 脚本并直接执行（可选）

## 改动文件

### 后端（4 个文件）
1. **backend/app/api/ml.py**
   - 新增 `POST /ml/upload/dataset` 端点
   - 新增 `POST /ml/upload/script` 端点
   - 修改 `run_experiment` 支持 `execution_mode=script`

2. **backend/app/services/ml_runner.py**
   - 所有 6 个算法函数支持 `dataset_path` 参数
   - 检测到 `dataset_path` 时用 pandas 读取 CSV
   - 线性回归支持多特征数据集（取第一列用于可视化）

3. **backend/uploads/** 目录
   - `datasets/` - 存储上传的 CSV 文件
   - `scripts/` - 存储上传的 .py 脚本

### 前端（2 个文件）
1. **frontend/src/api/index.ts**
   - `moduleApi.uploadDataset(module, file)` - FormData 上传
   - `moduleApi.uploadScript(module, file)` - FormData 上传

2. **frontend/src/components/tabs/ExperimentsTab.tsx** （完全重写）
   - 3 步 Wizard Modal（Steps 组件）
   - Step 0：基本信息（名称/描述/算法/执行模式）
   - Step 1：参数配置（动态超参数表单 或 脚本上传）
   - Step 2：数据集（内置 或 CSV 上传）
   - HYPERPARAMS 定义表（6 种算法的完整参数）
   - ResultModal 增强（支持显示脚本输出）

## 核心特性

### 1. 动态超参数表单
```typescript
const HYPERPARAMS: Record<string, ParamDef[]> = {
  linear_regression: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'noise', label: '数据噪声', type: 'float', default: 20.0, min: 0, max: 100 },
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    // ...
  ],
  // ... 其他算法
}
```

### 2. CSV 数据集上传
- 后端返回：`{path, columns, preview}`
- 前端展示列名预览
- 最后一列作为目标变量（y），其余列作为特征（X）

### 3. 脚本执行模式
- 上传 .py 文件
- 后端通过 `subprocess.run()` 执行（超时 60s）
- 捕获 stdout/stderr 并展示在结果 Modal

## 验证方式

### 1. 启动服务
```bash
# 后端
cd backend && uvicorn app.main:app --reload --port 8000

# 前端
cd frontend && npm run dev
```

### 2. 测试场景
1. **内置数据 + 默认参数**：新建实验 → 选择算法 → 直接创建 → 运行
2. **自定义超参数**：Step 1 修改参数 → 创建 → 运行 → 验证结果反映参数变化
3. **上传 CSV 数据集**：Step 2 上传 `test_data.csv` → 查看列名预览 → 运行
4. **脚本执行模式**：Step 0 选择"自定义脚本" → Step 1 上传 `test_hello.py` → 运行 → 查看 stdout

### 3. 测试文件
- `backend/uploads/datasets/test_data.csv` - 示例数据集（10 行 3 列）
- `backend/uploads/scripts/test_hello.py` - 示例脚本（Hello World + 简单计算）

## 技术要点

1. **max_depth=0 处理**：前端传 0，后端转 `None`（`max_depth or None`）
2. **多特征回归可视化**：只取第一个特征列用于 2D 散点图
3. **Modal styles API**：Ant Design 6.x 不支持 `content` 属性，改用 `style`
4. **Upload beforeUpload**：返回 `false` 阻止自动上传，手动调用 API

## 下一步计划
1. 结果分析功能（AnalysisTab 完善）— 多实验对比图表
2. DL/RL/LLM 知识文档生成
3. 其他模块（DL/RL）的实验 runner

---

## 数据预处理功能（2026-03-31 新增）

### 功能概述
在 Step 2（数据集步骤）中增加数据预处理配置，支持：
1. 特征缩放（标准化/归一化）
2. 缺失值处理（均值/中位数填充/删除）
3. 异常值检测与处理（IQR/Z-score）

### 改动文件

#### 后端
1. **backend/app/services/ml_runner.py**
   - 新增 `preprocess_data(X, y, config)` 函数
   - 所有 6 个算法在数据加载后调用预处理
   - 支持 3 种预处理操作（按顺序执行）：
     - 缺失值处理 → 异常值检测 → 特征缩放

#### 前端
1. **frontend/src/components/tabs/ExperimentsTab.tsx**
   - wizardData 新增 `preprocessing` 字段
   - renderStep2 增加预处理配置面板
   - 上传数据集后展示 Checkbox 启用预处理
   - 预处理选项：
     - 特征缩放（Radio）：不缩放/标准化/归一化
     - 缺失值处理（Select）：不处理/均值/中位数/删除
     - 异常值检测（Select）：不处理/IQR/Z-score
     - 阈值配置（InputNumber）：IQR 倍数或 Z-score 阈值

### 预处理配置结构
```typescript
preprocessing: {
  enabled: boolean,
  scaler: 'none' | 'standard' | 'minmax',
  handle_missing: 'none' | 'mean' | 'median' | 'drop',
  handle_outliers: 'none' | 'iqr' | 'zscore',
  outlier_threshold: number,  // 默认 1.5 (IQR) 或 3.0 (Z-score)
}
```

### 预处理流程
1. **缺失值处理**（如果启用）
   - `mean`/`median`：使用 SimpleImputer 填充
   - `drop`：删除含缺失值的行

2. **异常值检测**（如果启用）
   - `iqr`：Q1 - threshold×IQR ~ Q3 + threshold×IQR
   - `zscore`：|z-score| < threshold

3. **特征缩放**（如果启用）
   - `standard`：StandardScaler（均值0，方差1）
   - `minmax`：MinMaxScaler（缩放到 [0, 1]）

### 测试文件
- `backend/uploads/datasets/test_data_with_issues.csv`
  - 包含缺失值（第3行 feature2，第6行 feature1）
  - 包含异常值（最后一行：100, 200, 300, 999.9）
  - 用于验证预处理功能

### 验证步骤
1. 新建实验 → 选择算法（如线性回归）
2. Step 2 → 上传 `test_data_with_issues.csv`
3. 勾选"启用数据预处理"
4. 配置：
   - 特征缩放：标准化
   - 缺失值处理：均值填充
   - 异常值检测：IQR 方法，阈值 1.5
5. 创建并运行实验
6. 查看结果 → 验证数据已被正确预处理（样本数减少，指标合理）

### UI 效果
- 预处理配置面板使用深色主题（#1f2937 背景）
- 只有上传数据集后才显示预处理选项
- 内置数据集也可以启用预处理（用于测试）
- 脚本模式下不显示预处理选项

---

## 结果分析功能（2026-03-31 新增）

### 功能概述
实现单实验详细分析功能，包括：
1. 实验结果完整展示（指标、可视化、模型信息）
2. LLM 智能分析实验结果（流式输出）
3. 专业的分析报告（结果评估、问题诊断、改进建议）

### 改动文件

#### 后端
1. **backend/app/api/ml.py**
   - 新增 `POST /ml/experiments/{id}/analyze` 端点
   - SSE 流式输出 LLM 分析结果
   - 构建包含实验完整信息的提示词
   - 调用 MiniMax API 生成分析报告

#### 前端
1. **frontend/src/components/tabs/AnalysisTab.tsx** （完全重写）
   - 左右分栏布局（实验结果 + AI 分析）
   - 实验选择器（下拉选择已完成实验）
   - AI 分析按钮（触发 LLM 分析）
   - 流式展示分析结果（ReactMarkdown 渲染）
   - 复用可视化图表组件

2. **frontend/src/components/ModulePage.tsx**
   - 传递 `module` 参数给 AnalysisTab

### 分析内容结构
LLM 分析报告包含以下部分：
1. **结果评估**：评价模型整体性能，指标是否达到预期
2. **优势分析**：指出模型表现好的方面
3. **问题诊断**：识别可能存在的问题（过拟合、欠拟合、数据问题等）
4. **改进建议**：提供具体的优化方向和参数调整建议
5. **总结**：给出简洁的结论和下一步行动建议

### 提示词设计
```python
prompt = f"""你是一位资深的机器学习专家，请对以下实验结果进行深入分析：

**实验信息：**
- 实验名称：{exp.name}
- 算法：{algorithm}
- 描述：{exp.description or '无'}

**实验配置：**
{json.dumps(config, indent=2, ensure_ascii=False)}

**评估指标：**
{json.dumps(metrics, indent=2, ensure_ascii=False)}

**模型信息：**
{json.dumps(model_info, indent=2, ensure_ascii=False)}

请从以下几个方面进行分析：
1. **结果评估**：评价模型的整体性能，指标是否达到预期
2. **优势分析**：指出模型表现好的方面
3. **问题诊断**：识别可能存在的问题（过拟合、欠拟合、数据问题等）
4. **改进建议**：提供具体的优化方向和参数调整建议
5. **总结**：给出简洁的结论和下一步行动建议

请用专业但易懂的语言，提供实用的分析和建议。"""
```

### UI 布局
```
┌─────────────────────────────────────────────────────────────┐
│ 选择实验: [下拉选择器]  [AI 智能分析按钮]                    │
├──────────────────────┬──────────────────────────────────────┤
│ 左侧（实验结果）      │ 右侧（AI 分析）                       │
│                      │                                      │
│ ┌──────────────────┐ │ ┌──────────────────────────────────┐ │
│ │ 实验信息         │ │ │ AI 智能分析                       │ │
│ │ - 名称、算法     │ │ │                                  │ │
│ │ - 描述、时间     │ │ │ [流式输出分析结果]                │ │
│ └──────────────────┘ │ │                                  │ │
│                      │ │ - 结果评估                        │ │
│ ┌──────────────────┐ │ │ - 优势分析                        │ │
│ │ 评估指标         │ │ │ - 问题诊断                        │ │
│ │ [指标卡片网格]   │ │ │ - 改进建议                        │ │
│ └──────────────────┘ │ │ - 总结                            │ │
│                      │ │                                  │ │
│ ┌──────────────────┐ │ └──────────────────────────────────┘ │
│ │ 可视化结果       │ │                                      │
│ │ [ECharts 图表]   │ │                                      │
│ └──────────────────┘ │                                      │
│                      │                                      │
│ ┌──────────────────┐ │                                      │
│ │ 模型信息         │ │                                      │
│ │ [Tag 标签]       │ │                                      │
│ └──────────────────┘ │                                      │
└──────────────────────┴──────────────────────────────────────┘
```

### 验证步骤
1. 启动后端和前端服务
2. 创建并运行一个实验（如线性回归）
3. 切换到「结果分析」Tab
4. 从下拉框选择已完成的实验
5. 点击「AI 智能分析」按钮
6. 观察左侧实验结果展示和右侧 AI 分析流式输出
7. 验证分析内容的专业性和实用性

### 技术要点
1. **SSE 流式输出**：后端使用 `StreamingResponse`，前端使用原生 Fetch + ReadableStream
2. **Markdown 渲染**：使用 `react-markdown` + `remark-gfm` 渲染 LLM 输出（支持表格）
3. **组件复用**：VisualizationChart 组件在 ExperimentsTab 和 AnalysisTab 中复用
4. **提示词工程**：精心设计的提示词确保 LLM 输出结构化、专业的分析报告
5. **<think> 标签过滤**：使用状态机方法过滤跨 chunk 的思考标签

---

## 训练/评估可视化图表（2026-03-31 新增）

### 功能概述
在结果分析页面添加训练和评估可视化图表，包括：
1. 训练集 vs 测试集对比（柱状图）
2. 预测值 vs 真实值（散点图）
3. 残差分布（直方图）

### 改动文件

#### 后端
1. **backend/app/services/ml_runner.py**
   - 所有算法返回新增 `analysis_data` 字段
   - 包含：train_metrics、test_metrics、residuals、predictions
   - 限制数据量（residuals 最多 50 个，predictions 完整保留）

2. **backend/app/api/ml.py**
   - `/experiments/{id}/run` 端点返回 `analysis_data`
   - `/experiments/{id}/results` 端点返回 `analysis_data`
   - **脚本模式增强**：执行脚本后也调用 `run_ml_algorithm` 生成图表数据

#### 前端
1. **frontend/src/types/index.ts**
   - ExperimentRunResult 新增 `analysis_data` 类型定义

2. **frontend/src/components/tabs/AnalysisTab.tsx**
   - 导入 `remarkGfm` 插件（支持 Markdown 表格）
   - 新增 3 个图表组件：
     - `TrainTestComparisonChart`：对比训练集和测试集指标
     - `PredictionScatterChart`：预测值 vs 真实值散点图 + 理想对角线
     - `ResidualChart`：残差分布直方图（20 个分箱）
   - 修复表格样式（完整边框、背景色、横向滚动）

3. **frontend/src/components/tabs/ExperimentsTab.tsx**
   - 已完成实验添加「重新运行」按钮
   - 导入 `ReloadOutlined` 图标

### analysis_data 数据结构
```typescript
analysis_data: {
  train_metrics: {
    r2: number,
    mse: number,
    mae: number,
    rmse: number
  },
  test_metrics: {
    r2: number,
    mse: number,
    mae: number,
    rmse: number
  },
  residuals: {
    train: number[],  // 最多 50 个
    test: number[]    // 完整
  },
  predictions: {
    train: {
      y_true: number[],  // 最多 50 个
      y_pred: number[]
    },
    test: {
      y_true: number[],  // 完整
      y_pred: number[]
    }
  }
}
```

### 图表说明

#### 1. 训练集 vs 测试集对比
- **类型**：分组柱状图
- **X 轴**：指标名称（r2, mse, mae, rmse）
- **Y 轴**：指标值
- **系列**：训练集（蓝色）、测试集（绿色）
- **用途**：快速判断模型是否过拟合/欠拟合

#### 2. 预测值 vs 真实值
- **类型**：散点图 + 参考线
- **X 轴**：真实值
- **Y 轴**：预测值
- **散点**：每个测试样本（蓝色）
- **对角线**：理想预测线 y=x（橙色虚线）
- **用途**：评估预测准确性，点越接近对角线越好

#### 3. 残差分布
- **类型**：直方图
- **X 轴**：残差值区间（20 个分箱）
- **Y 轴**：频数
- **系列**：测试集（蓝色）、训练集（绿色）
- **用途**：检查残差是否呈正态分布且集中在 0 附近

### 关键 Bug 修复

#### Bug 1：多特征 coef 的 round 错误
**文件**：`backend/app/services/ml_runner.py:205`
```python
# 修复前（报错）
"coef": round(float(model.coef_[0]) if X.shape[1] == 1 else [round(float(c), 4) for c in model.coef_], 4)

# 修复后
"coef": round(float(model.coef_[0]), 4) if X.shape[1] == 1 else [round(float(c), 4) for c in model.coef_]
```

#### Bug 2：脚本模式不生成图表数据
**文件**：`backend/app/api/ml.py:156-188`

**问题**：脚本模式只返回 stdout/stderr，没有调用 `run_ml_algorithm`

**修复**：脚本模式执行后，如果有 `algorithm` 配置，也调用 `run_ml_algorithm` 生成图表数据，合并脚本输出和算法结果

#### Bug 3：<think> 标签过滤不完整
**文件**：`backend/app/api/ml.py:302-337`

**问题**：简单正则 `re.sub()` 无法处理跨 chunk 的标签

**修复**：使用状态机 + 缓冲区方法，正确处理流式输出中的标签

#### Bug 4：Markdown 表格不渲染
**文件**：`frontend/src/components/tabs/AnalysisTab.tsx:11,214`

**问题**：`react-markdown` 默认不支持 GFM 表格语法

**修复**：导入并使用 `remark-gfm` 插件

### 验证步骤
1. 创建实验（Python 函数模式或脚本模式）
2. 运行实验
3. 切换到「结果分析」Tab
4. 选择实验
5. 查看左侧 3 个新图表
6. 点击「AI 智能分析」，验证表格正确渲染

### 数据流
```
用户运行实验
  ↓
后端 run_experiment
  ↓
├─ 脚本模式：subprocess.run() + run_ml_algorithm()
└─ Python 模式：run_ml_algorithm()
  ↓
ml_runner.py 返回 {metrics, visualization, model_info, analysis_data}
  ↓
保存到 exp.config['result']
  ↓
返回给前端（包含 analysis_data）
  ↓
前端 AnalysisTab 渲染 3 个图表
```

### 文件修改清单
| 文件 | 修改内容 |
|------|---------|
| `backend/app/api/ml.py` | 脚本模式增强、返回 analysis_data、<think> 过滤 |
| `backend/app/services/ml_runner.py` | 返回 analysis_data、修复 coef bug |
| `frontend/src/types/index.ts` | 添加 analysis_data 类型 |
| `frontend/src/components/tabs/AnalysisTab.tsx` | 3 个图表组件、remarkGfm、表格样式 |
| `frontend/src/components/tabs/ExperimentsTab.tsx` | 重新运行按钮 |
