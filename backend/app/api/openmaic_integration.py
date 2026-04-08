"""
OpenMAIC 集成 API
将 AILab 的知识点传递给 OpenMAIC 生成互动课堂
"""

import asyncio
import httpx
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.db import KnowledgeArticle
from app.core.response import success_response, error_response

router = APIRouter(tags=["openmaic_integration"])

# OpenMAIC 服务地址
OPENMAIC_BASE_URL = "http://localhost:3000"


class GenerateClassroomRequest(BaseModel):
    """生成课堂请求"""
    article_id: int
    topic: Optional[str] = None  # 可选覆盖主题
    language: str = "zh"  # 语言：zh/en


class ClassroomInfo(BaseModel):
    """课堂信息"""
    classroom_id: str
    url: str
    status: str


@router.post("/generate-classroom")
async def generate_classroom(
    req: GenerateClassroomRequest,
    db: Session = Depends(get_db),
):
    """
    从知识点文章生成 OpenMAIC 互动课堂
    
    流程:
    1. 从 AILab 数据库读取知识点文章
    2. 调用 OpenMAIC API 生成课堂
    3. 返回课堂访问 URL
    """
    # 1. 读取文章
    article = db.query(KnowledgeArticle).filter(
        KnowledgeArticle.id == req.article_id
    ).first()
    
    if not article:
        return error_response(code=404, message="文章不存在")
    
    # 读取文章内容
    from pathlib import Path
    ROOT_DIR = Path(__file__).parent.parent.parent
    file_path = ROOT_DIR / "knowledge" / article.file_path
    
    if not file_path.exists():
        return error_response(code=404, message="文章文件不存在")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        return error_response(code=500, message=f"读取文章失败: {str(e)}")
    
    # 2. 调用 OpenMAIC 生成课堂
    topic = req.topic or article.title
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # 调用 OpenMAIC 的生成 API
            response = await client.post(
                f"{OPENMAIC_BASE_URL}/api/generate-classroom",
                json={
                    "requirement": f"请基于以下内容生成一个互动课堂\n\n主题: {topic}\n\n内容:\n{content[:3000]}",
                    "language": req.language,
                    "mode": "self-hosted"
                }
            )
            
            if response.status_code not in [200, 201, 202]:
                return error_response(
                    code=response.status_code,
                    message=f"OpenMAIC 生成失败: {response.text}"
                )
            
            result = response.json()
            
            # 处理异步响应 (202 Accepted)
            if response.status_code == 202:
                job_id = result.get("jobId")
                poll_url = result.get("pollUrl")
                
                if not job_id or not poll_url:
                    return error_response(code=500, message="OpenMAIC 响应格式错误")
                
                # 轮询等待课堂生成完成
                for attempt in range(60):  # 最多等待 5 分钟
                    await asyncio.sleep(5)
                    
                    poll_response = await client.get(poll_url)
                    if poll_response.status_code == 200:
                        poll_result = poll_response.json()
                        status = poll_result.get("status")
                        
                        if status == "completed":
                            classroom_id = poll_result.get("classroomId")
                            classroom_url = f"{OPENMAIC_BASE_URL}/classroom/{classroom_id}"
                            
                            return success_response(data={
                                "classroom_id": classroom_id,
                                "url": classroom_url,
                                "status": "ready",
                                "article_id": article.id,
                                "article_title": article.title
                            })
                        elif status == "failed":
                            return error_response(
                                code=500,
                                message=f"课堂生成失败: {poll_result.get('error', '未知错误')}"
                            )
                        # status == "processing" or "queued"，继续等待
                
                return error_response(code=504, message="课堂生成超时，请稍后重试")
            
            # 同步响应 (200/201)
            classroom_id = result.get("id", "")
            classroom_url = f"{OPENMAIC_BASE_URL}/classroom/{classroom_id}"
            
            return success_response(data={
                "classroom_id": classroom_id,
                "url": classroom_url,
                "status": "generating",
                "article_id": article.id,
                "article_title": article.title
            })
            
    except httpx.ConnectError:
        return error_response(
            code=503,
            message="OpenMAIC 服务未启动，请先运行: cd OpenMAIC && pnpm dev"
        )
    except Exception as e:
        return error_response(code=500, message=f"生成失败: {str(e)}")


@router.get("/classroom-status/{classroom_id}")
async def get_classroom_status(classroom_id: str):
    """查询课堂生成状态"""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{OPENMAIC_BASE_URL}/api/classroom?id={classroom_id}"
            )
            
            if response.status_code == 404:
                return success_response(data={
                    "classroom_id": classroom_id,
                    "status": "generating"
                })
            
            if response.status_code == 200:
                result = response.json()
                return success_response(data={
                    "classroom_id": classroom_id,
                    "status": "ready",
                    "classroom": result.get("data", {}).get("classroom")
                })
            
            return error_response(code=response.status_code, message="查询失败")
            
    except Exception as e:
        return error_response(code=500, message=f"查询失败: {str(e)}")


@router.get("/classrooms")
async def list_classrooms(db: Session = Depends(get_db)):
    """列出所有已生成的课堂（本地记录）"""
    # 这里可以从数据库查询历史课堂记录
    # 暂时返回空列表
    return success_response(data={
        "classrooms": []
    })
