# AILab 项目开发计划书

> 版本: v1.0  
> 更新日期: 2026-03-25  
> 当前阶段: **Phase 1 已完成** → 准备进入 Phase 2

---

## 📋 项目概述

**项目名称**: AILab - AI学习实验室  
**项目定位**: 集理论学习、交互实验、知识沉淀于一体的全栈 AI 教育平台  
**核心理念**: 
- 学练结合 - 知识点与实验无缝衔接
- 交互式学习 - 参数可调、实时反馈、可视化呈现
- 知识沉淀 - 实验自动总结为知识文档
- AI 辅助 - LLM 作为学习助手贯穿全程

---

## 🏗️ 技术架构

### 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        前端层 (React + AntD)                      │
│  ┌──────────────┬──────────────┬──────────────┬──────────────┐  │
│  │   ML 模块     │   DL 模块     │   RL 模块     │   LLM 模块    │  │
│  │  · 知识点     │  · 知识点     │  · 知识点     │  · 知识点     │  │
│  │  · 知识库     │  · 知识库     │  · 知识库     │  · 知识库     │  │
│  │  · 交互实验   │  · 交互实验   │  · 交互实验   │  · 交互实验   │  │
│  │  · 可视化     │  · 可视化     │  · 可视化     │  · 对话界面   │  │
│  └──────────────┴──────────────┴──────────────┴──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ HTTP/WebSocket
┌─────────────────────────────────────────────────────────────────┐
│                      后端层 (FastAPI)                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │   API 路由层     │  │   业务逻辑层     │  │   服务层         │  │
│  │  · ML/DL/RL/LLM │  │  · 实验管理      │  │  · LLM Service  │  │
│  │  · Notebooks    │  │  · 知识库管理    │  │  · 执行引擎      │  │
│  │  · Files        │  │  · 结果分析      │  │  · 可视化服务    │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
│  ┌─────────────────┐  ┌─────────────────┐                        │
│  │   数据模型层     │  │   配置管理       │                        │
│  │  · SQLAlchemy   │  │  · .env 全局    │                        │
│  │  · SQLite/Postgre│  │  · 动态配置     │                        │
│  └─────────────────┘  └─────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      实验与存储层                                 │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  Jupyter Labs   │  │   Knowledge Base │  │   Results Store  │  │
│  │  (labs/)        │  │   (knowledge/)   │  │   (data/results) │  │
│  │  · 算法模板      │  │   · Markdown    │  │   · 模型文件     │  │
│  │  · 数据处理      │  │   · 向量索引    │  │   · 图表         │  │
│  │  · 训练脚本      │  │   · 元数据      │  │   · 日志         │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 技术栈

| 层级 | 技术选型 | 版本 |
|------|----------|------|
| **后端框架** | FastAPI | 0.115.0 |
| **前端框架** | React + Vite | 19.x |
| **UI 组件** | Ant Design | 6.x |
| **数据库** | SQLite → PostgreSQL | - |
| **ORM** | SQLAlchemy | 2.0.35 |
| **任务队列** | ARQ + Redis | 0.26.0 |
| **向量数据库** | Chroma | 0.5.11 |
| **认证** | JWT (python-jose) | 3.3.0 |
| **状态管理** | Zustand | latest |
| **LLM** | MiniMax API | M2.7 |

---

## 📊 开发路线图

### Phase 1: 基础设施 ✅ **已完成**

**时间**: 2026-03-25  
**状态**: ✅ 已完成

#### 后端完成项

| 功能 | 状态 | 说明 |
|------|------|------|
| 数据库模型 | ✅ | User, Experiment, ExperimentConfig, ExperimentResult, KnowledgeArticle, KnowledgeVector, UserProgress, SystemConfig |
| 用户认证 | ✅ | JWT Token, 注册/登录/获取用户信息/修改密码 API |
| 任务队列 | ✅ | ARQ + Redis 配置，Worker 配置 |
| 向量数据库 | ✅ | Chroma 集成，语义搜索功能 |
| 实验执行引擎 | ✅ | 双模式执行（Python函数 + Jupyter Kernel） |
| WebSocket | ✅ | 实时推送实验进度和日志 |
| API规范 | ✅ | 统一响应格式，错误处理，错误码定义 |

#### 前端完成项

| 功能 | 状态 | 说明 |
|------|------|------|
| 状态管理 | ✅ | Zustand + persist，用户认证状态持久化 |
| 登录/注册 | ✅ | 完整的登录注册页面，表单验证 |
| 4-Tab布局 | ✅ | 知识点讲解 / 知识库 / 交互实验 / 结果分析 |
| Markdown阅读器 | ✅ | 语法高亮、数学公式、代码块 |
| API客户端 | ✅ | 自动添加Token、统一错误处理 |
| 路由保护 | ✅ | 未登录自动跳转登录页 |

#### 关键文件

```
backend/
├── app/
│   ├── api/
│   │   ├── auth.py          # 认证API ✅
│   │   └── websocket.py     # WebSocket路由 ✅
│   ├── core/
│   │   ├── auth.py          # JWT工具 ✅
│   │   ├── response.py      # 统一响应格式 ✅
│   │   └── websocket.py     # WebSocket管理器 ✅
│   ├── models/
│   │   └── db.py            # 扩展的数据库模型 ✅
│   ├── services/
│   │   └── vector_store.py  # Chroma服务 ✅
│   └── tasks/
│       ├── config.py        # ARQ配置 ✅
│       ├── worker.py        # Worker设置 ✅
│       └── experiments.py   # 实验执行任务 ✅

frontend/
├── src/
│   ├── components/
│   │   ├── tabs/
│   │   │   ├── KnowledgeTab.tsx      # 知识点Tab ✅
│   │   │   ├── KnowledgeBaseTab.tsx  # 知识库Tab ✅
│   │   │   ├── ExperimentsTab.tsx    # 实验Tab ✅
│   │   │   └── AnalysisTab.tsx       # 分析Tab ✅
│   │   ├── MarkdownReader.tsx        # Markdown组件 ✅
│   │   └── ModulePage.tsx            # 重构的模块页面 ✅
│   ├── pages/
│   │   └── Login.tsx                 # 登录/注册页面 ✅
│   ├── stores/
│   │   ├── authStore.ts              # 认证状态 ✅
│   │   └── index.ts                  # ✅
│   ├── api/
│   │   └── index.ts                  # API客户端 ✅
│   └── App.tsx                       # 路由保护 ✅
```

---

### Phase 2: ML模块完整版 🚧 **计划中**

**时间**: Week 3-4  
**状态**: 🚧 待开始  
**目标**: 完成第一个生产级模块

#### 算法实现计划

| 算法 | 优先级 | 功能 | 预计时间 |
|------|--------|------|----------|
| 线性回归 | P0 | 交互式数据生成，参数调节，拟合可视化 | Week 3 |
| 决策树 | P0 | 树结构可视化，决策路径高亮 | Week 3 |
| K-Means | P1 | 聚类过程动画，中心点追踪 | Week 4 |
| 随机森林 | P1 | 特征重要性，多棵树对比 | Week 4 |

#### 知识库计划

- [ ] 线性回归算法文档（原理、数学推导、代码示例）
- [ ] 决策树算法文档
- [ ] K-Means算法文档
- [ ] 随机森林算法文档
- [ ] ML模块概述文档

#### 实验模板

```
experiments/
└── ml/
    ├── linear_regression.py      # Python函数执行模板
    ├── linear_regression.ipynb   # Jupyter Notebook模板
    ├── decision_tree.py
    ├── decision_tree.ipynb
    ├── kmeans.py
    ├── kmeans.ipynb
    ├── random_forest.py
    └── random_forest.ipynb
```

---

### Phase 3: DL模块基础 ⏳ **待规划**

**时间**: Week 5-6  
**状态**: ⏳ 待开始  
**目标**: 神经网络训练可视化

#### 核心功能

| 功能 | 描述 | 状态 |
|------|------|------|
| MNIST分类器 | 可调节层数、神经元、激活函数 | ⏳ |
| 训练可视化 | 实时Loss/Accuracy曲线 | ⏳ |
| 卷积可视化 | Feature Map展示 | ⏳ |
| 模型对比 | 保存多版本，对比指标 | ⏳ |

#### 技术挑战

- [ ] WebSocket实时数据推送
- [ ] GPU资源监控
- [ ] 训练过程动画

---

### Phase 4: RL模块 ⏳ **待规划**

**时间**: Week 7-8  
**状态**: ⏳ 待开始  
**目标**: 强化学习训练动画

#### 核心功能

| 功能 | 描述 | 状态 |
|------|------|------|
| CartPole | DQN训练，实时游戏画面 | ⏳ |
| 奖励分析 | 奖励曲线，滑动平均 | ⏳ |
| 策略可视化 | 状态-动作映射 | ⏳ |

#### 技术挑战

- [ ] 游戏环境渲染（前端）
- [ ] 训练过程录像/回放

---

### Phase 5: LLM模块 ⏳ **待规划**

**时间**: Week 9-10  
**状态**: ⏳ 待开始  
**目标**: 大模型应用平台

#### 核心功能

| 功能 | 描述 | 状态 |
|------|------|------|
| 对话系统 | 历史记录，参数调节 | ⏳ |
| RAG系统 | 文档上传，向量检索 | ⏳ |
| Prompt管理 | 模板库，A/B测试 | ⏳ |

#### 技术挑战

- [ ] 流式输出
- [ ] 向量数据库集成
- [ ] 文档分块与索引

---

### Phase 6: 系统集成 ⏳ **待规划**

**时间**: Week 11-12  
**状态**: ⏳ 待开始  
**目标**: 完善平台功能，提升体验

| 功能 | 描述 | 状态 |
|------|------|------|
| LLM智能助手 | 全局AI助手，上下文感知 | ⏳ |
| 实验推荐 | 基于学习进度推荐 | ⏳ |
| 知识图谱 | 知识点关联可视化 | ⏳ |
| 学习路径 | 课程规划，进度追踪 | ⏳ |
| 社区功能 | 实验分享，讨论区 | ⏳ |

---

## 🔧 配置说明

### 环境配置

复制 `.env.example` 到 `.env` 并配置：

```bash
cp .env.example .env
```

关键配置项：

| 配置项 | 说明 | 必填 |
|--------|------|------|
| `LLM_API_KEY` | MiniMax API Key | ✅ |
| `LLM_MODEL` | 模型名称 | 默认: MiniMax-M2.7-highspeed |
| `SECRET_KEY` | JWT密钥 | 生产环境必须修改 |
| `REDIS_URL` | Redis连接地址 | 默认: localhost:6379 |

### 启动命令（一键启动）

使用统一的启动脚本：

```bash
./start.sh
```

这个脚本会自动：
1. ✅ 检查并启动 Redis（如果未运行）
2. ✅ 启动后端 API (port 8000)
3. ✅ 启动 ARQ Worker（任务队列）
4. ✅ 启动前端 (port 5173)
5. ✅ 等待所有服务就绪后显示访问地址

**脚本特性：**
- 自动检测端口占用并释放
- 服务启动顺序管理（先Redis → 后端 → Worker → 前端）
- 优雅关闭（Ctrl+C 停止所有服务）
- 彩色日志输出区分不同服务

**访问地址：**
- 📱 前端界面: http://localhost:5173
- 🔌 后端 API: http://localhost:8000
- 📖 API 文档: http://localhost:8000/docs
- 🔧 健康检查: http://localhost:8000/health

### 手动启动（如需单独调试）

```bash
# Redis
redis-server

# 后端 API
cd backend && uvicorn app.main:app --reload --port 8000

# ARQ Worker
cd backend && arq app.tasks.worker.WorkerSettings

# 前端
cd frontend && npm run dev
```

---

## 📚 API 文档

### 认证接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/auth/register` | 用户注册 |
| POST | `/api/auth/login` | 用户登录 |
| GET | `/api/auth/me` | 获取当前用户 |
| PUT | `/api/auth/me` | 更新用户信息 |
| POST | `/api/auth/change-password` | 修改密码 |

### 模块通用接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/{module}/overview` | 模块概览 |
| GET | `/api/{module}/knowledge` | 知识文章列表 |
| GET | `/api/{module}/experiments` | 实验列表 |
| POST | `/api/{module}/experiments` | 创建实验 |
| POST | `/api/{module}/experiments/{id}/run` | 运行实验 |

### WebSocket 接口

| 路径 | 说明 |
|------|------|
| `/ws` | 通用WebSocket连接 |
| `/ws/experiments/{id}` | 实验专用连接 |

---

## 🎯 当前任务

### 立即开始（Phase 2）

1. **实现线性回归实验**
   - [ ] 后端: 线性回归执行函数
   - [ ] 后端: 数据生成器
   - [ ] 后端: 结果可视化数据生成
   - [ ] 前端: 参数配置表单
   - [ ] 前端: 散点图+拟合线可视化
   - [ ] 前端: Loss曲线实时更新

2. **编写知识文档**
   - [ ] 线性回归原理文档
   - [ ] 最小二乘法推导
   - [ ] Python实现代码

3. **测试双模式执行**
   - [ ] Python函数模式测试
   - [ ] Jupyter Notebook模式测试

---

## 📝 开发规范

### 代码组织

```
backend/
├── app/
│   ├── api/           # 路由层
│   ├── services/      # 业务逻辑
│   ├── models/        # 数据模型
│   ├── core/          # 配置、常量
│   ├── tasks/         # 异步任务（ARQ）
│   └── utils/         # 工具函数
├── experiments/       # 实验模板
└── tests/

frontend/
├── src/
│   ├── components/    # 通用组件
│   │   ├── common/    # 跨模块通用
│   │   └── charts/    # 图表组件
│   ├── pages/         # 页面组件
│   ├── hooks/         # 自定义Hooks
│   ├── stores/        # 状态管理
│   ├── api/           # API客户端
│   ├── types/         # TypeScript类型
│   └── utils/         # 工具函数
```

### Git 提交规范

```
feat: 新功能
fix: 修复bug
docs: 文档更新
style: 代码格式调整
refactor: 重构
perf: 性能优化
test: 测试相关
chore: 构建/工具相关
```

---

## 📈 进度追踪

```
Phase 1: 基础设施           [██████████] 100% ✅
Phase 2: ML模块完整版       [░░░░░░░░░░] 0% 🚧
Phase 3: DL模块基础         [░░░░░░░░░░] 0% ⏳
Phase 4: RL模块             [░░░░░░░░░░] 0% ⏳
Phase 5: LLM模块            [░░░░░░░░░░] 0% ⏳
Phase 6: 系统集成           [░░░░░░░░░░] 0% ⏳
```

---

## 🤝 贡献指南

### 开发流程

1. 从主分支创建功能分支
2. 完成功能开发
3. 本地测试通过
4. 提交 Pull Request
5. Code Review
6. 合并到主分支

### 测试要求

- 后端 API 需要单元测试
- 前端组件需要基础渲染测试
- 关键功能需要集成测试

---

## 📞 联系方式

- 项目文档: `/docs/`
- API 文档: http://localhost:8000/docs
- 问题反馈: 通过 Issue 提交

---

*本文档由 AI 助手自动生成，如有更新请以最新版本为准。*
