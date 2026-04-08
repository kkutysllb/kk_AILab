"""
AILab FastAPI 主应用
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.exceptions import RequestValidationError

from app.core.config import settings
from app.core.response import (
    http_exception_handler,
    validation_exception_handler,
    generic_exception_handler
)
from app.core.logging_config import logger
from app.api import ml, dl, rl, llm, notebooks, websocket, knowledge, classroom, openmaic_integration

# 创建 FastAPI 应用
app = FastAPI(
    title="AILab API",
    version="0.1.0",
    description="AI 学习实验室后端 API - 多用户交互式学习平台",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 注册错误处理
app.add_exception_handler(StarletteHTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

# 配置 CORS
# 注意: WebSocket 不支持 wildcard "*", 需要明确指定来源
if settings.CORS_ORIGINS == "*":
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
else:
    origins = settings.cors_origin_list

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(ml.router, prefix="/api/ml", tags=["Machine Learning"])
app.include_router(dl.router, prefix="/api/dl", tags=["Deep Learning"])
app.include_router(rl.router, prefix="/api/rl", tags=["Reinforcement Learning"])
app.include_router(llm.router, prefix="/api/llm", tags=["Large Language Models"])
app.include_router(notebooks.router, prefix="/api/notebooks", tags=["Notebooks"])
app.include_router(knowledge.router, prefix="/api/knowledge", tags=["Knowledge Base"])
app.include_router(classroom.router, prefix="/api/classroom", tags=["Classroom"])
app.include_router(openmaic_integration.router, prefix="/api/openmaic", tags=["OpenMAIC Integration"])

# 注册 WebSocket 路由
app.include_router(websocket.router)


@app.get("/")
def root():
    """根路径"""
    return {
        "message": "AILab API is running",
        "version": "0.1.0",
        "docs": "/docs",
        "features": [
            "交互式实验",
            "知识库管理",
            "LLM 辅助学习",
            "WebSocket 实时推送"
        ]
    }


@app.get("/health")
def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "model": settings.LLM_MODEL,
        "web_search_enabled": settings.LLM_ENABLE_WEB_SEARCH,
        "features": {
            "experiments": True,
            "websocket": True,
            "vector_search": True
        }
    }


# 启动事件
@app.on_event("startup")
async def startup_event():
    """应用启动时执行"""
    logger.info("AILab API starting...")

    # 初始化数据库
    from app.models.database import init_db
    init_db()
    logger.info("Database initialized")

    # 初始化 Chroma
    try:
        from app.services.vector_store import init_chroma
        init_chroma()
        logger.info("Chroma initialized")
    except Exception as e:
        logger.warning(f"Chroma initialization failed: {e}")

    logger.info(f"LLM Model: {settings.LLM_MODEL}")
    logger.info(f"Backend running on port {settings.BACKEND_PORT}")
    logger.info("AILab API started successfully")


# 关闭事件
@app.on_event("shutdown")
async def shutdown_event():
    """应用关闭时执行"""
    logger.info("AILab API shutting down")
