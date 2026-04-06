"""
LLM API 路由
提供大模型相关接口
"""

from pydantic import BaseModel
from fastapi import APIRouter, HTTPException, Depends
from typing import Optional
from sqlalchemy.orm import Session

from app.services.llm_service import llm_service
from app.models.database import get_db
from app.models.db import KnowledgeArticle
from app.core.response import success_response

MODULE = "llm"
router = APIRouter()


class ChatRequest(BaseModel):
    """对话请求"""
    message: str
    context: Optional[str] = None
    enable_search: Optional[bool] = None
    temperature: float = 0.7


class ChatResponse(BaseModel):
    """对话响应"""
    response: str
    model: str


class KnowledgeDocRequest(BaseModel):
    """生成知识文档请求"""
    topic: str
    content: str
    language: str = "zh"


class SummarizeRequest(BaseModel):
    """总结内容请求"""
    content: str
    max_length: int = 500


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    与大模型对话
    
    - message: 用户消息
    - context: 上下文信息（可选）
    - enable_search: 是否启用网络搜索（默认使用全局配置）
    - temperature: 温度参数（0-1）
    """
    try:
        response = llm_service.answer_question(
            question=request.message,
            context=request.context,
            enable_search=request.enable_search
        )
        return ChatResponse(
            response=response,
            model=llm_service.model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate-knowledge-doc")
def generate_knowledge_doc(request: KnowledgeDocRequest):
    """
    生成知识文档
    
    将原始内容转换为结构化的知识库文档
    
    - topic: 文档主题/标题
    - content: 原始内容
    - language: 语言（zh/en，默认 zh）
    """
    try:
        doc = llm_service.generate_knowledge_doc(
            topic=request.topic,
            content=request.content,
            language=request.language
        )
        return {
            "topic": request.topic,
            "document": doc,
            "model": llm_service.model
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/summarize")
def summarize(request: SummarizeRequest):
    """
    总结内容
    
    - content: 需要总结的文本
    - max_length: 最大长度（字符数）
    """
    try:
        summary = llm_service.summarize_content(
            content=request.content,
            max_length=request.max_length
        )
        return {
            "summary": summary,
            "original_length": len(request.content),
            "model": llm_service.model
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/config")
def get_llm_config():
    """获取 LLM 配置信息（敏感信息已隐藏）"""
    from app.core.config import settings
    return {
        "model": settings.LLM_MODEL,
        "base_url": settings.LLM_BASE_URL,
        "web_search_enabled": settings.LLM_ENABLE_WEB_SEARCH,
        "api_key_configured": bool(settings.LLM_API_KEY)
    }


@router.get("/knowledge")
def list_knowledge(db: Session = Depends(get_db)):
    """获取 LLM 模块知识文章列表"""
    articles = db.query(KnowledgeArticle).filter(KnowledgeArticle.module == MODULE).all()
    return success_response(data=[
        {"id": a.id, "title": a.title, "file_path": a.file_path, "tags": a.tags or [], "difficulty": a.difficulty}
        for a in articles
    ])


@router.get("/overview")
def get_overview():
    """获取 LLM 模块概览"""
    return success_response(data={
        "module": "llm",
        "title": "大模型与Agent",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": ["LLM", "RAG", "Prompt", "Agent", "微调", "部署"]
    })


@router.get("/experiments")
def list_experiments():
    """LLM 模块暂无实验功能"""
    return success_response(data=[])
