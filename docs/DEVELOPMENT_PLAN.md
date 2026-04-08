# AILab 开发计划书

> 版本: v2.0
> 更新日期: 2026-04-08
> 当前阶段: **Phase 1-5 已完成，Phase 6 进行中**

---

## 项目概述

**项目名称**: AILab - AI学习实验室
**项目定位**: 集理论学习、交互实验、视频课堂、知识沉淀于一体的全栈 AI 教育平台
**核心理念**:
- 学练结合 - 知识点与实验无缝衔接
- 交互式学习 - 参数可调、实时反馈、可视化呈现
- AI 辅助 - LLM 作为学习助手贯穿全程
- 视频课堂 - OpenMAIC 多智能体互动授课

---

## 技术架构

### 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        前端层 (React + AntD)                      │
│  ┌──────────────┬──────────────┬──────────────┬──────────────┐  │
│  │   ML 模块     │   DL 模块     │   RL 模块     │   LLM 模块    │  │
│  │  · 知识点     │  · 知识点     │  · 知识点     │  · 知识点     │  │
│  │  · 知识库     │  · 知识库     │  · 知识库     │  · 知识库     │  │
│  │  · 交互实验   │  · 交互实验   │  · 交互实验   │  · 交互实验   │  │
│  │  · 视频课堂   │  · 视频课堂   │  · 视频课堂   │  · 视频课堂   │  │
│  └──────────────┴──────────────┴──────────────┴──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼ HTTP/WebSocket
┌─────────────────────────────────────────────────────────────────┐
│                      后端层 (FastAPI)                             │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │   API 路由层     │  │   业务逻辑层     │  │   服务层         │  │
│  │  · ML/DL/RL/LLM │  │  · 实验管理      │  │  · LLM Service  │  │
│  │  · Knowledge    │  │  · 知识库管理    │  │  · 执行引擎      │  │
│  │  · Notebooks    │  │  · 结果分析      │  │  · Gymnasium    │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
│  ┌─────────────────┐  ┌─────────────────┐                        │
│  │   数据模型层     │  │   配置管理       │                        │
│  │  · SQLAlchemy   │  │  · .env         │                        │
│  │  · SQLite       │  │  · 模板配置      │                        │
│  └─────────────────┘  └─────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

### 技术栈

| 层级 | 技术选型 | 版本 |
|------|----------|------|
| **后端框架** | FastAPI | 0.115.0 |
| **前端框架** | React + Vite | 19.x / 5.x |
| **UI 组件** | Ant Design | 6.x |
| **数据库** | SQLite | - |
| **ORM** | SQLAlchemy | 2.0.35 |
| **任务队列** | ARQ + Redis | 0.26.0 |
| **向量数据库** | ChromaDB | 0.5.11 |
| **RL 环境** | Gymnasium | 0.29.0 |
| **LLM** | MiniMax API | M2.7 |
| **视频课堂** | OpenMAIC (Next.js) | 16 |

---

## 开发路线图

### Phase 1: 基础设施 ✅ **已完成**

**完成日期**: 2026-03-26

| 功能 | 状态 | 说明 |
|------|------|------|
| 数据库模型 | ✅ | User, Experiment, ExperimentConfig, KnowledgeArticle |
| 用户认证 | ✅ | JWT Token，单用户 Guest 模式 |
| 任务队列 | ✅ | ARQ + Redis 配置 |
| 向量数据库 | ✅ | ChromaDB 集成 |
| WebSocket | ✅ | 实时推送实验进度 |
| API 规范 | ✅ | 统一响应格式，错误处理 |

### Phase 2: ML 模块 ✅ **已完成**

**完成日期**: 2026-04-07

| 功能 | 状态 | 说明 |
|------|------|------|
| 知识点讲解 | ✅ | 树导航 + Markdown 阅读 + AI Q&A |
| 知识库 | ✅ | ChromaDB 向量搜索，标签筛选 |
| 模板实验 | ✅ | 线性回归、决策树、SVM、K-Means 等 10+ 算法 |
| 自定义实验 | ✅ | 5 步向导，Monaco Editor，异步执行 |
| 数据预处理 | ✅ | 缺失值、异常值、特征缩放 |
| 结果分析 | ✅ | 指标卡片、可视化图表、LLM AI 分析 |
| SSE 流式输出 | ✅ | 实时流式对话 |

### Phase 3: DL 模块 ✅ **已完成**

**完成日期**: 2026-04-07

| 功能 | 状态 | 说明 |
|------|------|------|
| 神经网络模板 | ✅ | CNN (LeNet~ResNet), RNN/LSTM, Transformer |
| DLTemplateGallery | ✅ | 模板画廊组件 |
| DLCustomExperimentWizard | ✅ | PyTorch 自定义实验 |
| 自适应设备选择 | ✅ | CUDA > MPS > CPU |
| 训练可视化 | ✅ | Loss/Accuracy 曲线、混淆矩阵、ROC 曲线 |
| dl-16~18 | ✅ | VAE、U-Net、Siamese Network |

### Phase 4: RL 模块 ✅ **已完成**

**完成日期**: 2026-04-07

| 功能 | 状态 | 说明 |
|------|------|------|
| 18 个算法模板 | ✅ | rl-01 ~ rl-18 |
| 表格方法 | ✅ | Q-Learning, SARSA, 策略迭代, 价值迭代 |
| 深度方法 | ✅ | DQN, Double DQN, Dueling DQN |
| 策略方法 | ✅ | Policy Gradient, Actor-Critic, A3C, PPO, DDPG, TD3, SAC |
| 经典环境 | ✅ | CartPole, Mountain Car, Lunar Lander |
| 动画播放器 | ✅ | gymnasium[classic-control] 渲染 |
| RLTemplateGallery | ✅ | 模板画廊组件 |
| RLCustomExperimentWizard | ✅ | 自定义实验向导 |

### Phase 5: LLM 模块 ✅ **已完成**

**完成日期**: 2026-04-07

| 功能 | 状态 | 说明 |
|------|------|------|
| 对话界面 | ✅ | ChatGPT 风格，SSE 流式 |
| Prompt 工程文档 | ✅ | 上下文工程、少样本示例等 |
| RAG 向量检索 | ✅ | ChromaDB 集成 |
| API 端点 | ✅ | /llm/chat, /llm/config |
| LLM 知识生成 | ✅ | knowledge_generator.py |

### Phase 6: 系统集成 🚧 **进行中**

**目标**: 完善平台功能，提升体验

| 功能 | 状态 | 说明 |
|------|------|------|
| OpenMAIC 视频课堂 | ✅ | 多智能体互动课堂，知识点传入 |
| 首页优化 | ✅ | 星空背景，系统地图卡片 |
| 深色主题统一 | ✅ | 全局深色主题适配 |
| WSL 跨系统支持 | ✅ | 后端支持 WSL 地址 |

#### 待完成
- [ ] 用户学习进度追踪
- [ ] 实验推荐系统
- [ ] 知识图谱可视化
- [ ] 社区功能（实验分享）

---

## API 文档

### 模块通用接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/{module}/overview` | 模块概览 |
| GET | `/api/{module}/knowledge` | 知识文章列表 |
| GET | `/api/{module}/experiments` | 实验列表 |
| POST | `/api/{module}/run-template` | 运行模板实验 |

### ML 专用接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/ml/custom-experiments` | 创建自定义实验 |
| GET | `/ml/custom-experiments/{id}/status` | 轮询实验状态 |
| POST | `/ml/upload/dataset-multi` | 多格式数据集上传 |
| GET | `/ml/experiments/{id}/results` | 获取实验结果 |
| POST | `/ml/experiments/{id}/analyze` | LLM 分析实验结果 |

### RL 专用接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/rl/run-template` | 运行 RL 模板实验 |
| GET | `/rl/get-result` | 获取 RL 实验结果 |

### 知识库接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/knowledge/list/{module}` | 知识库文章列表 |
| POST | `/api/knowledge/chat` | 知识库问答 (SSE) |
| POST | `/api/knowledge/append/{id}` | 追加内容到文章 |

### LLM 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/llm/chat` | 对话 (SSE 流式) |
| GET | `/api/llm/config` | 获取 LLM 配置 |

### WebSocket 接口

| 路径 | 说明 |
|------|------|
| `/ws` | 通用 WebSocket 连接 |
| `/ws/experiments/{id}` | 实验专用连接 |

---

## 配置说明

### 环境配置

```bash
cp .env.example .env
```

关键配置项：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `LLM_API_KEY` | MiniMax API Key | 必填 |
| `LLM_MODEL` | 模型名称 | MiniMax-M2.7-highspeed |
| `SECRET_KEY` | JWT 密钥 | 生产环境必须修改 |
| `REDIS_URL` | Redis 连接地址 | localhost:6379 |
| `BACKEND_PORT` | 后端端口 | 8897 |

### 启动命令

```bash
./start.sh
```

启动顺序：Redis → Backend (8897) → ARQ Worker → Frontend (5173) → OpenMAIC (3742)

### 访问地址

- 前端界面: http://localhost:5173
- 后端 API: http://localhost:8897
- API 文档: http://localhost:8897/docs
- OpenMAIC 课堂: http://localhost:3742

---

## 项目结构

```
kk_AILab/
├── backend/
│   ├── app/
│   │   ├── api/           # API 路由
│   │   │   ├── ml.py      # ML 实验 API
│   │   │   ├── dl.py      # DL 实验 API
│   │   │   ├── rl.py      # RL 实验 API
│   │   │   ├── llm.py     # LLM API
│   │   │   ├── knowledge.py # 知识库 API
│   │   │   ├── notebooks.py # Jupyter 执行 API
│   │   │   └── websocket.py # WebSocket 路由
│   │   ├── core/          # 核心模块
│   │   │   ├── auth.py
│   │   │   ├── config.py
│   │   │   ├── response.py
│   │   │   └── websocket.py
│   │   ├── models/        # 数据库模型
│   │   │   ├── database.py
│   │   │   └── db.py
│   │   ├── services/      # 业务逻辑
│   │   │   ├── ml_runner.py
│   │   │   ├── dl_runner.py
│   │   │   ├── rl_runner.py
│   │   │   ├── pgm_runner.py
│   │   │   ├── custom_runner.py
│   │   │   ├── preprocessing.py
│   │   │   ├── llm_service.py
│   │   │   ├── knowledge_generator.py
│   │   │   └── vector_store.py
│   │   ├── config/        # 模板配置
│   │   │   └── rl_templates.json
│   │   └── tasks/         # ARQ 任务
│   │       ├── config.py
│   │       └── worker.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   └── index.ts   # Axios 客户端
│   │   ├── components/
│   │   │   ├── ModulePage.tsx
│   │   │   ├── tabs/
│   │   │   │   ├── KnowledgeTab.tsx
│   │   │   │   ├── KnowledgeBaseTab.tsx
│   │   │   │   ├── ExperimentsTab.tsx
│   │   │   │   └── AnalysisTab.tsx
│   │   │   ├── ml/
│   │   │   │   ├── TemplateGallery.tsx
│   │   │   │   └── CustomExperimentWizard.tsx
│   │   │   ├── dl/
│   │   │   │   ├── DLTemplateGallery.tsx
│   │   │   │   └── DLCustomExperimentWizard.tsx
│   │   │   └── rl/
│   │   │       ├── RLTemplateGallery.tsx
│   │   │       ├── RLExperimentCard.tsx
│   │   │       ├── RLCustomExperimentWizard.tsx
│   │   │       └── RLAnimationPlayer.tsx
│   │   ├── pages/
│   │   │   ├── Dashboard.tsx
│   │   │   ├── Login.tsx
│   │   │   └── ml/dl/rl/llm/index.tsx
│   │   ├── stores/
│   │   │   └── authStore.ts
│   │   └── types/
│   │       └── index.ts
│   ├── package.json
│   └── vite.config.ts
├── OpenMAIC/              # OpenMAIC 视频课堂 (Next.js 16)
├── knowledge/             # 知识文档 (ml, dl, rl, llm)
├── uploads/               # 上传文件
├── docs/                  # 文档
├── start.sh               # 启动脚本
└── docker-compose.yml     # Redis
```

---

## 进度追踪

```
Phase 1: 基础设施           [██████████] 100% ✅
Phase 2: ML 模块           [██████████] 100% ✅
Phase 3: DL 模块           [██████████] 100% ✅
Phase 4: RL 模块           [██████████] 100% ✅
Phase 5: LLM 模块          [██████████] 100% ✅
Phase 6: 系统集成           [██░░░░░░░░]  20% 🚧
```

---

## 开发规范

### Git 提交规范

```
feat: 新功能
fix: 修复 bug
docs: 文档更新
style: 代码格式调整
refactor: 重构
perf: 性能优化
test: 测试相关
chore: 构建/工具相关
```

---

*本文档由 AI 助手自动生成，如有更新请以最新版本为准。*
