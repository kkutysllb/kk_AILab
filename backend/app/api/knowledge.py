"""
知识库API
提供知识文档的生成、保存、查询等功能
"""

import json
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional

from app.models.database import get_db
from app.models.db import KnowledgeArticle
from app.services.knowledge_generator import knowledge_generator
from app.services.llm_service import llm_service
from app.core.response import success_response, error_response

router = APIRouter()


# ==================== 请求模型 ====================

class GenerateConceptRequest(BaseModel):
    """生成基础概念文档请求"""
    topic: str
    reference: Optional[str] = "李航《统计学习方法》"
    requirements: Optional[list[str]] = None


class GenerateAlgorithmRequest(BaseModel):
    """生成算法文档请求"""
    algorithm: str
    reference: Optional[str] = "李航《统计学习方法》"
    requirements: Optional[list[str]] = None


class SaveKnowledgeRequest(BaseModel):
    """保存知识文档请求"""
    module: str
    file_path: str
    content: str
    title: str
    category: Optional[str] = "concept"
    tags: Optional[list[str]] = []
    difficulty: Optional[str] = "beginner"


class BatchGenerateConceptsRequest(BaseModel):
    """批量生成基础概念文档请求"""
    module: str
    concepts: list[dict]  # [{topic, file_path, category, tags, reference}, ...]


class BatchGenerateAlgorithmsRequest(BaseModel):
    """批量生成算法文档请求"""
    module: str
    algorithms: list[dict]  # [{name, file_path, category, tags, reference}, ...]


# ==================== API端点 ====================

@router.post("/generate/concept")
def generate_concept(
    request: GenerateConceptRequest,
    db: Session = Depends(get_db)
):
    """
    生成基础概念文档

    Args:
        request: 生成请求
        db: 数据库会话

    Returns:
        生成的文档内容
    """
    try:
        content = knowledge_generator.generate_concept_doc(
            topic=request.topic,
            reference=request.reference,
            additional_requirements=request.requirements
        )

        return success_response(data={
            "topic": request.topic,
            "content": content,
            "length": len(content)
        })

    except Exception as e:
        return error_response(message=f"生成失败: {str(e)}", code=500)


@router.post("/generate/algorithm")
def generate_algorithm(
    request: GenerateAlgorithmRequest,
    db: Session = Depends(get_db)
):
    """
    生成算法文档

    Args:
        request: 生成请求
        db: 数据库会话

    Returns:
        生成的文档内容
    """
    try:
        content = knowledge_generator.generate_algorithm_doc(
            algorithm=request.algorithm,
            reference=request.reference,
            additional_requirements=request.requirements
        )

        return success_response(data={
            "algorithm": request.algorithm,
            "content": content,
            "length": len(content)
        })

    except Exception as e:
        return error_response(message=f"生成失败: {str(e)}", code=500)


@router.post("/save")
def save_knowledge(
    request: SaveKnowledgeRequest,
    db: Session = Depends(get_db)
):
    """
    保存知识文档

    Args:
        request: 保存请求
        db: 数据库会话

    Returns:
        保存结果
    """
    try:
        result = knowledge_generator.save_knowledge_doc(
            db=db,
            module=request.module,
            file_path=request.file_path,
            content=request.content,
            metadata={
                'title': request.title,
                'category': request.category,
                'tags': request.tags,
                'difficulty': request.difficulty
            }
        )

        return success_response(data=result, message="保存成功")

    except Exception as e:
        return error_response(message=f"保存失败: {str(e)}", code=500)


@router.post("/generate-and-save/concept")
def generate_and_save_concept(
    request: GenerateConceptRequest,
    module: str,
    file_path: str,
    category: str = "concept",
    tags: list[str] = [],
    difficulty: str = "beginner",
    db: Session = Depends(get_db)
):
    """
    生成并保存基础概念文档（一步完成）

    Args:
        request: 生成请求
        module: 模块名称
        file_path: 文件路径
        category: 分类
        tags: 标签
        difficulty: 难度
        db: 数据库会话

    Returns:
        生成和保存结果
    """
    try:
        # 生成文档
        content = knowledge_generator.generate_concept_doc(
            topic=request.topic,
            reference=request.reference,
            additional_requirements=request.requirements
        )

        # 保存文档
        result = knowledge_generator.save_knowledge_doc(
            db=db,
            module=module,
            file_path=file_path,
            content=content,
            metadata={
                'title': request.topic,
                'category': category,
                'tags': tags,
                'difficulty': difficulty
            }
        )

        return success_response(
            data={
                "content": content,
                "save_result": result
            },
            message="生成并保存成功"
        )

    except Exception as e:
        return error_response(message=f"操作失败: {str(e)}", code=500)


@router.post("/batch/generate-concepts")
def batch_generate_concepts(
    request: BatchGenerateConceptsRequest,
    db: Session = Depends(get_db)
):
    """
    批量生成基础概念文档

    Args:
        request: 批量生成请求
        db: 数据库会话

    Returns:
        批量生成结果
    """
    try:
        results = knowledge_generator.batch_generate_concepts(
            db=db,
            module=request.module,
            concepts=request.concepts
        )

        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = len(results) - success_count

        return success_response(
            data={
                "total": len(results),
                "success": success_count,
                "error": error_count,
                "results": results
            },
            message=f"批量生成完成: 成功{success_count}个，失败{error_count}个"
        )

    except Exception as e:
        return error_response(message=f"批量生成失败: {str(e)}", code=500)


@router.post("/batch/generate-algorithms")
def batch_generate_algorithms(
    request: BatchGenerateAlgorithmsRequest,
    db: Session = Depends(get_db)
):
    """
    批量生成算法文档

    Args:
        request: 批量生成请求
        db: 数据库会话

    Returns:
        批量生成结果
    """
    try:
        results = knowledge_generator.batch_generate_algorithms(
            db=db,
            module=request.module,
            algorithms=request.algorithms
        )

        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = len(results) - success_count

        return success_response(
            data={
                "total": len(results),
                "success": success_count,
                "error": error_count,
                "results": results
            },
            message=f"批量生成完成: 成功{success_count}个，失败{error_count}个"
        )

    except Exception as e:
        return error_response(message=f"批量生成失败: {str(e)}", code=500)


@router.get("/list/{module}")
def list_knowledge(
    module: str,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    获取知识文档列表

    Args:
        module: 模块名称
        category: 分类筛选（可选）
        difficulty: 难度筛选（可选）
        db: 数据库会话

    Returns:
        知识文档列表
    """
    try:
        query = db.query(KnowledgeArticle).filter(
            KnowledgeArticle.module == module,
            KnowledgeArticle.is_published == True
        )

        if category:
            query = query.filter(KnowledgeArticle.category == category)

        if difficulty:
            query = query.filter(KnowledgeArticle.difficulty == difficulty)

        articles = query.order_by(KnowledgeArticle.created_at.desc()).all()

        return success_response(data=[
            {
                "id": article.id,
                "title": article.title,
                "file_path": article.file_path,
                "summary": article.summary,
                "category": article.category,
                "tags": article.tags,
                "difficulty": article.difficulty,
                "reading_time": article.reading_time,
                "view_count": article.view_count,
                "created_at": article.created_at.isoformat()
            }
            for article in articles
        ])

    except Exception as e:
        return error_response(message=f"查询失败: {str(e)}", code=500)


@router.get("/detail/{article_id}")
def get_knowledge_detail(
    article_id: int,
    db: Session = Depends(get_db)
):
    """
    获取知识文档详情

    Args:
        article_id: 文章ID
        db: 数据库会话

    Returns:
        文档详情
    """
    try:
        article = db.query(KnowledgeArticle).filter(
            KnowledgeArticle.id == article_id
        ).first()

        if not article:
            return error_response(message="文档不存在", code=404)

        # 增加浏览次数
        article.view_count += 1
        db.commit()

        # 读取文件内容
        from pathlib import Path
        file_path = Path(f"knowledge/{article.file_path}")
        content = ""
        if file_path.exists():
            content = file_path.read_text(encoding='utf-8')

        return success_response(data={
            "id": article.id,
            "module": article.module,
            "title": article.title,
            "summary": article.summary,
            "content": content,
            "category": article.category,
            "tags": article.tags,
            "difficulty": article.difficulty,
            "reading_time": article.reading_time,
            "view_count": article.view_count,
            "created_at": article.created_at.isoformat(),
            "updated_at": article.updated_at.isoformat()
        })

    except Exception as e:
        return error_response(message=f"获取详情失败: {str(e)}", code=500)


# ==================== 知识点 Q&A ====================

class ChatRequest(BaseModel):
    """知识点 Q&A 请求"""
    article_id: int
    messages: list[dict]  # [{"role": "user/assistant", "content": "..."}]


class AppendRequest(BaseModel):
    """追加内容到知识文档请求"""
    content: str       # 要追加的 Markdown 内容
    question: Optional[str] = None  # 触发该回答的用户问题


@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    db: Session = Depends(get_db)
):
    """
    流式 Q&A：以知识文档为上下文，与 LLM 对话（SSE）

    Args:
        request: 包含 article_id 和对话历史
        db: 数据库会话

    Returns:
        SSE 流式响应，每个 data 块格式为 {"content": "..."}
        结束时发送 data: [DONE]
    """
    article = db.query(KnowledgeArticle).filter(
        KnowledgeArticle.id == request.article_id
    ).first()
    if not article:
        raise HTTPException(status_code=404, detail="文档不存在")

    # 读取文档内容（限制 4000 字符避免超出 token 限制）
    file_path = Path(f"knowledge/{article.file_path}")
    doc_content = file_path.read_text(encoding="utf-8") if file_path.exists() else ""
    if len(doc_content) > 4000:
        doc_content = doc_content[:4000] + "\n\n[文档内容已截断...]"

    system_prompt = f"""你是一位 AI 教学助手，正在帮助用户深入学习「{article.title}」。

以下是该知识点的文档内容，请基于此内容回答用户的问题：

---
{doc_content}
---

回答要求：
1. 用中文简洁回答，直击问题核心
2. 可使用 Markdown 格式（含 LaTeX 公式 $$...$$、代码块 ```python）
3. 如问题超出文档范围，可适当扩展但需说明
4. 不要重复文档中已有的大段内容，侧重补充和解释"""

    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in request.messages
    ]

    def generate():
        try:
            in_think = False
            think_buf = ""
            for chunk in llm_service.chat(
                messages, stream=True, enable_search=False, max_tokens=1024
            ):
                if not chunk:
                    continue
                # 跳过 <think>...</think> 标签内容
                if in_think:
                    if "</think>" in chunk:
                        in_think = False
                        remaining = chunk.split("</think>", 1)[1]
                        if remaining:
                            yield f"data: {json.dumps({'content': remaining}, ensure_ascii=False)}\n\n"
                    else:
                        think_buf += chunk
                else:
                    if "<think>" in chunk:
                        parts = chunk.split("<think>", 1)
                        if parts[0]:
                            yield f"data: {json.dumps({'content': parts[0]}, ensure_ascii=False)}\n\n"
                        in_think = True
                        after = parts[1] if len(parts) > 1 else ""
                        if "</think>" in after:
                            in_think = False
                            remaining = after.split("</think>", 1)[1]
                            if remaining:
                                yield f"data: {json.dumps({'content': remaining}, ensure_ascii=False)}\n\n"
                        else:
                            think_buf = after
                    else:
                        yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.post("/append/{article_id}")
def append_to_article(
    article_id: int,
    request: AppendRequest,
    db: Session = Depends(get_db)
):
    """
    将 Q&A 内容追加到知识文档末尾

    Args:
        article_id: 文章 ID
        request: 要追加的内容（含可选的用户问题）
        db: 数据库会话

    Returns:
        操作结果
    """
    article = db.query(KnowledgeArticle).filter(
        KnowledgeArticle.id == article_id
    ).first()
    if not article:
        return error_response(message="文档不存在", code=404)

    file_path = Path(f"knowledge/{article.file_path}")
    if not file_path.exists():
        return error_response(message="文档文件不存在", code=404)

    # 构建追加内容块
    append_text = "\n\n---\n\n"
    if request.question:
        append_text += f"**Q: {request.question}**\n\n"
    append_text += request.content.strip() + "\n"

    with open(file_path, "a", encoding="utf-8") as f:
        f.write(append_text)

    # 更新数据库时间戳
    from datetime import datetime
    article.updated_at = datetime.utcnow()
    db.commit()

    return success_response(message="已追加到知识库")
