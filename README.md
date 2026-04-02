# AILab

AI 学习实验室 — 机器学习 / 深度学习 / 强化学习 / 大模型 & Agent

## 项目结构

```
kk_AILab/
├── backend/          # FastAPI 后端
├── frontend/         # React + Ant Design 前端
├── labs/             # Jupyter Notebook 实验
│   ├── ml/           # 机器学习
│   ├── dl/           # 深度学习
│   ├── rl/           # 强化学习
│   └── llm/          # 大模型
└── knowledge/        # Markdown 知识库
    ├── ml/
    ├── dl/
    ├── rl/
    └── llm/
```

## 快速启动

```bash
# 激活 conda 环境
conda activate kk_AILab

# 启动后端
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 启动前端（新终端）
cd frontend
npm run dev

# 启动 Jupyter（新终端）
jupyter lab --notebook-dir=labs
```

- 前端：http://localhost:5173
- 后端 API 文档：http://localhost:8000/docs
- Jupyter Lab：http://localhost:8888

## 硬件配置

- 2x RTX 4090（各 24GB 显存，共 48GB）
- conda 环境：kk_AILab