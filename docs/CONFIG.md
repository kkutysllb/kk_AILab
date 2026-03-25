# AILab 配置系统文档

## 概述

AILab 使用统一的 `.env` 文件管理所有配置，避免在代码中硬编码敏感信息。

## 配置文件

### 位置

项目根目录下的 `.env` 文件：
```
kk_AILab/
├── .env              # 主配置文件（已被 gitignore 排除）
├── .env.example      # 配置模板示例
└── ...
```

### 首次使用

1. 复制示例文件：
```bash
cp .env.example .env
```

2. 编辑 `.env`，填入你的实际配置

3. 验证配置：
```bash
cd backend
python test_llm.py
```

## 配置项说明

### LLM 配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `LLM_API_KEY` | MiniMax API 密钥 | 必填 |
| `LLM_BASE_URL` | API 基础 URL | `https://api.minimaxi.com/v1` |
| `LLM_MODEL` | 模型名称 | `MiniMax-M2.7-highspeed` |
| `LLM_ENABLE_WEB_SEARCH` | 是否启用网络搜索 | `true` |

### 网络搜索配置

MiniMax M2.7 使用 **Tool Calling** 方式启用网络搜索：

- 当 `LLM_ENABLE_WEB_SEARCH=true` 时，LLM 服务会自动通过 `search_web` 工具进行网络搜索
- 当前实现为模拟搜索，可后续接入真实搜索 API（如 SerpAPI、Bing Search 等）

### 数据库配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `DATABASE_URL` | 数据库连接 URL | `sqlite:///./ailab.db` |

### 后端服务配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `BACKEND_HOST` | 服务监听地址 | `0.0.0.0` |
| `BACKEND_PORT` | 服务端口 | `8000` |
| `CORS_ORIGINS` | 允许的跨域来源 | `http://localhost:5173` |

### Jupyter 配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `JUPYTER_PORT` | Jupyter Lab 端口 | `8888` |

### 日志配置

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `LOG_LEVEL` | 日志级别 | `INFO` |

## 代码中使用配置

### 后端

```python
from app.core.config import settings

# 获取配置
api_key = settings.LLM_API_KEY
model = settings.LLM_MODEL
```

### 环境特定配置

如需不同环境使用不同配置，可创建：
- `.env.development` - 开发环境
- `.env.production` - 生产环境

然后在启动时指定：
```bash
ENV=production python -m uvicorn app.main:app
```

## 安全注意事项

⚠️ **重要**：
- `.env` 文件包含敏感信息（API Key），**不要提交到 Git**
- 已配置 `.gitignore` 排除 `.env` 文件
- 如需分享配置模板，使用 `.env.example`（去除敏感值）

## API 接口

### 查看 LLM 配置

```bash
GET /api/llm/config
```

响应（敏感信息已隐藏）：
```json
{
  "model": "MiniMax-M2.7-highspeed",
  "base_url": "https://api.minimaxi.com/v1",
  "web_search_enabled": true,
  "api_key_configured": true
}
```

### 对话接口

```bash
POST /api/llm/chat
Content-Type: application/json

{
  "message": "你好",
  "enable_search": true,
  "temperature": 0.7
}
```

### 生成知识文档

```bash
POST /api/llm/generate-knowledge-doc
Content-Type: application/json

{
  "topic": "机器学习概述",
  "content": "原始内容...",
  "language": "zh"
}
```

### 内容总结

```bash
POST /api/llm/summarize
Content-Type: application/json

{
  "content": "需要总结的文本...",
  "max_length": 500
}
```

## 故障排查

### 配置未生效

1. 检查 `.env` 文件位置（必须在项目根目录）
2. 重启服务（配置在启动时加载）
3. 检查文件编码（应为 UTF-8）

### API Key 错误

```
ValueError: LLM_API_KEY 未配置
```

解决方法：在 `.env` 文件中设置 `LLM_API_KEY`

### 网络搜索未工作

检查：
1. `LLM_ENABLE_WEB_SEARCH=true` 已设置
2. 模型支持 Tool Calling（MiniMax M2.7 支持）
3. 查看响应中的 `<minimax:tool_call>` 标签确认触发了搜索
