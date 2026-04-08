# 项目技术栈

## 核心
- **AI学习平台**：ML/DL/RL/LLM 四大模块
- **前端**：React + Ant Design + Vite
- **后端**：FastAPI + SQLAlchemy + Pydantic
- **LLM**：MiniMax API (MiniMax-M2.7-highspeed)
- **向量库**：Chroma
- **任务队列**：ARQ (Redis-based)
- **数据库**：SQLite (sqlite:///)

## 关键配置
- `LLM_ENABLE_WEB_SEARCH=True` (默认) - 影响流式输出
- `LLM_MODEL=MiniMax-M2.7-highspeed`
- `LLM_BASE_URL=https://api.minimaxi.com/v1`

## 已完成功能
- ML/DL/RL/LLM 实验管理和结果分析
- 知识库文章阅读 + 问答
- 多智能体互动课堂 (SSE 流式)
