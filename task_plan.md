# 交互实验功能增强 - 任务计划

## 项目概述
为交互实验模块添加自定义实验功能，用户可以选择预设实验或创建自定义实验

## 用户需求确认

### 数据预处理
- 基础预处理（缺失值填充、标准化/归一化、数据分割）

### 代码执行
- 异步执行（提交后后台执行，前端轮询获取结果）

### 历史记录
- 需要保存（保存实验配置、代码、数据集引用到数据库）

### 数据格式
- 多格式支持（CSV、JSON、Excel等）

### 代码模板
- 仅提供空模板

### 参数配置
- 完整参数（基础 + 优化器选择、正则化、early stopping等）

---

## 实现计划

### Phase 1: 基础架构

#### 1.1 新增 API 端点
- [ ] `POST /ml/custom-experiments` - 创建自定义实验
- [ ] `POST /ml/upload/dataset` - 支持多格式（已有 CSV，需扩展 JSON、Excel）
- [ ] `GET /ml/experiments/{id}/status` - 轮询实验状态
- [ ] `GET /ml/experiments/{id}/result` - 获取实验结果

#### 1.2 新增前端组件
- [ ] `CustomExperimentWizard.tsx` - 步骤向导组件
- [ ] `StepBasicInfo.tsx` - Step 1: 基本信息
- [ ] `StepDataset.tsx` - Step 2: 数据集选择/上传
- [ ] `StepPreprocessing.tsx` - Step 3: 数据预处理
- [ ] `StepCode.tsx` - Step 4: 代码输入
- [ ] `StepParams.tsx` - Step 5: 参数配置
- [ ] `StepReview.tsx` - Step 6: 确认并运行

#### 1.3 修改现有组件
- [ ] 修改 `DetailModal.tsx` - 添加实验类型选择（预设/自定义）
- [ ] 修改 `RunDrawer.tsx` - 支持自定义实验运行

### Phase 2: 步骤向导实现

#### Step 1: 基本信息
- 实验名称（输入框）
- 实验者（输入框）
- 实验描述（文本框，可选）

#### Step 2: 数据集
- 选择预设数据集（单选）
- 上传自定义数据集（多格式支持）
- 数据预览表格

#### Step 3: 数据预处理
- 缺失值处理（均值填充、中位数填充、删除）
- 标准化/归一化（StandardScaler、MinMaxScaler）
- 数据分割比例（train_test_split）

#### Step 4: 代码输入
- 空模板代码框架
- 支持粘贴代码
- 支持上传 .py 文件
- 简单的语法高亮（使用 CodeMirror 或 Monaco）

#### Step 5: 参数配置
- 基础参数：训练轮次、学习率、批次大小
- 优化器选择：SGD、Adam、RMSprop
- 正则化：L1、L2、Dropout
- Early Stopping：启用/禁用、patience、min_delta

#### Step 6: 确认并运行
- 显示所有配置汇总
- 确认后提交到后端
- 进入运行状态

### Phase 3: 后端实现

#### 3.1 自定义实验执行
- 接收实验配置
- 保存数据集到临时文件
- 执行用户代码
- 捕获输出和指标
- 异步返回结果

#### 3.2 数据预处理模块
- 实现缺失值填充
- 实现标准化/归一化
- 实现数据分割

---

## 文件结构

```
frontend/src/components/ml/
├── CustomExperimentWizard.tsx    # 向导主组件
├── steps/
│   ├── StepBasicInfo.tsx
│   ├── StepDataset.tsx
│   ├── StepPreprocessing.tsx
│   ├── StepCode.tsx
│   ├── StepParams.tsx
│   └── StepReview.tsx
├── DetailModal.tsx               # 修改：添加实验类型选择
└── RunDrawer.tsx                 # 修改：支持自定义实验

backend/app/api/
├── ml.py                         # 修改：添加自定义实验 API
└── services/
    ├── custom_runner.py          # 新增：自定义实验执行器
    └── preprocessing.py          # 新增：数据预处理服务
```

---

## 技术决策

1. **前端状态管理**: 使用 React useState + useReducer 管理向导步骤
2. **代码编辑器**: 使用 @uiw/react-codemirror 或类似库
3. **步骤导航**: 使用 antd Steps 组件
4. **数据上传**: 使用 FormData + axios
5. **异步执行**: 后端立即返回 experiment_id，前端轮询状态
6. **代码安全**: 后端使用受限的 Python 执行环境

---

## 待实现功能清单

### 前端
- [ ] CustomExperimentWizard 组件
- [ ] 6 个步骤子组件
- [ ] DetailModal 实验类型选择
- [ ] 数据集上传组件
- [ ] 代码编辑器组件

### 后端
- [ ] 自定义实验 API
- [ ] 多格式数据集解析
- [ ] 数据预处理服务
- [ ] 自定义代码执行器
- [ ] 实验状态轮询

---

## 开始时间
计划开始时间: 2026-04-06
