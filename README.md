# AILab

AI 学习实验室 — 机器学习 / 深度学习 / 强化学习 / 大模型 & Agent

## 项目简介

AILab 是一个交互式 AI 学习平台，提供四大领域的动手学习体验：
- **机器学习 (ML)** - 线性回归、决策树、SVM、K-Means 等算法
- **深度学习 (DL)** - CNN、RNN、Transformer 等神经网络
- **强化学习 (RL)** - Q-Learning、DQN、PPO、SAC 等算法
- **大语言模型 (LLM)** - 对话、Prompt 工程、RAG、Agent

**核心功能**：
- 知识讲解 — Markdown 文档 + AI 问答
- 交互实验 — 参数可调、实时反馈、可视化呈现
- 视频课堂 — OpenMAIC 多智能体互动课堂
- AI 分析 — LLM 辅助实验结果分析

## 技术栈

### 后端
- **框架**: FastAPI 0.115.0 + Uvicorn
- **数据库**: SQLite + SQLAlchemy ORM
- **任务队列**: ARQ (Redis 后端)
- **向量数据库**: ChromaDB
- **LLM**: OpenAI 客户端连接 MiniMax API
- **RL 环境**: Gymnasium

### 前端
- **框架**: React 19 + TypeScript
- **构建**: Vite 5
- **UI**: Ant Design 6
- **状态**: Zustand
- **图表**: ECharts
- **Markdown**: react-markdown + KaTeX
- **代码编辑**: Monaco Editor

## 快速启动

### 环境要求
- Node.js 18+
- Python 3.10+
- Redis
- conda 环境: `kk_AILab`

### 一键启动

```bash
./start.sh
```

脚本会自动启动：Redis → Backend (8897) → ARQ Worker → Frontend (5173) → OpenMAIC (3742)

### 手动启动

```bash
# Redis
redis-server

# 后端 (新终端)
cd backend
conda activate kk_AILab
uvicorn app.main:app --reload --port 8897

# ARQ Worker (新终端)
cd backend
conda activate kk_AILab
arq app.tasks.worker.WorkerSettings

# 前端 (新终端)
cd frontend
npm run dev
```

### 访问地址
- 前端界面: http://localhost:5173
- 后端 API: http://localhost:8897
- API 文档: http://localhost:8897/docs
- OpenMAIC 课堂: http://localhost:3742

## 项目结构

```
kk_AILab/
├── backend/                    # FastAPI 后端
│   ├── app/
│   │   ├── api/             # API 路由 (ml, dl, rl, llm, agent, knowledge, notebooks, websocket)
│   │   ├── core/            # 核心模块 (auth, config, logging, response, websocket)
│   │   ├── models/          # 数据库模型
│   │   ├── services/        # 业务逻辑 (ml_runner, dl_runner, rl_runner, llm_runner, agent_runner, ...)
│   │   └── tasks/           # ARQ 后台任务
│   ├── config/              # 实验模板配置 (rl_templates.json, llm_templates.json, agent_templates.json)
│   ├── scripts/             # 知识加载脚本
│   └── requirements.txt
├── frontend/                  # React 前端
│   ├── src/
│   │   ├── api/            # Axios API 客户端 (mlApi, dlApi, rlApi, llmApi, agentApi, ...)
│   │   ├── components/     # 组件 (ModulePage, tabs/, ml/, dl/, rl/, llm/, agent/)
│   │   ├── pages/          # 页面 (Login, Dashboard, ml, dl, rl, llm)
│   │   ├── stores/          # Zustand 状态管理
│   │   └── types/          # TypeScript 类型
│   ├── package.json
│   └── vite.config.ts
├── OpenMAIC/                # Open Multi-Agent Interactive Classroom (Next.js)
├── knowledge/                # 知识文档 (ml, dl, rl, llm)
├── uploads/                  # 上传文件 (datasets, experiments, codes)
├── docs/                     # 架构文档
├── start.sh                  # 服务启动脚本
└── docker-compose.yml        # Redis 容器配置
```

## 主要功能

### ML 模块
- 线性回归、逻辑回归、决策树、随机森林、K-Means、SVM、朴素贝叶斯、KNN、PCA
- 3 步向导创建实验 / 5 步自定义实验
- CSV 数据集上传 + 数据预处理
- 结果可视化：散点图、混淆矩阵、ROC 曲线、训练曲线
- LLM AI 实验分析 (SSE 流式)

### DL 模块
- CNN (LeNet, AlexNet, VGG, ResNet)、RNN/LSTM、Transformer
- 自动设备选择 (CUDA > MPS > CPU)
- DLTemplateGallery + DLCustomExperimentWizard
- PyTorch 自定义实验支持
- 训练曲线、混淆矩阵、ROC 曲线可视化

### RL 模块
- 18 个算法模板 (rl-01 ~ rl-18)
- 表格方法: Q-Learning, SARSA, 策略迭代, 价值迭代
- 深度方法: DQN, Double DQN, Dueling DQN
- 策略方法: Policy Gradient, Actor-Critic, A3C, PPO, DDPG, TD3, SAC
- 经典环境: CartPole, Mountain Car, Lunar Lander
- 动画播放器 + 训练曲线可视化

### LLM & Agent 模块
- ChatGPT 风格对话界面
- Prompt 工程知识文档
- RAG 向量检索
- MiniMax API 集成

**LLM 实验模板 (llm-01 ~ llm-08)**：
- fewshot_chat (少样本学习)
- cot_chat (思维链推理)
- structured_output (结构化输出)
- basic_chat (基础对话)
- contextual_chat (上下文对话)
- prompt_optimization (Prompt优化)
- text_classification (文本分类)
- summarization (文本摘要)

**Agent 实验模板 (agent-01 ~ agent-08)**：
- react (ReAct推理)
- tool_use (基础工具调用)
- memory (对话记忆)
- task_decomposition (任务分解)
- tot (思维树)
- multi_tool (多工具组合)
- reflexion (反思与改进)
- long_term_memory (长期记忆)

**MockTool 工具库**: calculator, search, weather, wiki

### 视频课堂
- OpenMAIC 多智能体互动课堂
- 知识点直接传入课堂
- 支持语音、白板、测验

## 配置

复制 `.env.example` 到 `.env` 并配置：

```bash
cp .env.example .env
```

关键配置：
- `LLM_API_KEY` - MiniMax API 密钥
- `LLM_MODEL` - 模型名称 (默认: MiniMax-M2.7-highspeed)
- `SECRET_KEY` - JWT 密钥
- `BACKEND_PORT` - 后端端口 (默认: 8897)

## 硬件

- 2x RTX 4090 GPU (各 24GB，共 48GB VRAM)
- conda 环境: `kk_AILab`

## 文档

- `/docs/DEVELOPMENT_PLAN.md` - 开发路线图
- `/docs/FRONTEND_ARCHITECTURE.md` - 前端架构
- `/docs/CONFIG.md` - 配置说明
- `/docs/superpowers/specs/` - 各模块设计文档

## 许可证

MIT
