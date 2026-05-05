"""
全局统计 API
无用户认证依赖，返回整个系统的统计数据
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle
from app.core.response import success_response

router = APIRouter(tags=["stats"])

MODULES = ["ml", "dl", "rl", "llm", "agent"]


@router.get("/stats")
def get_global_stats(db: Session = Depends(get_db)):
    """获取全局统计数据（无认证，系统全部数据）"""
    # 总实验数
    total_experiments = db.query(func.count(Experiment.id)).scalar() or 0

    # 已完成实验数
    completed_experiments = (
        db.query(func.count(Experiment.id))
        .filter(Experiment.status == "done")
        .scalar() or 0
    )

    # 总文章数
    total_articles = db.query(func.count(KnowledgeArticle.id)).scalar() or 0

    # 模块数
    module_count = len(MODULES)

    # 各模块实验数量
    module_experiments = {}
    for mod in MODULES:
        count = (
            db.query(func.count(Experiment.id))
            .filter(Experiment.module == mod)
            .scalar() or 0
        )
        module_experiments[mod] = count

    # 各模块文章数量
    module_articles = {}
    for mod in MODULES:
        count = (
            db.query(func.count(KnowledgeArticle.id))
            .filter(KnowledgeArticle.module == mod)
            .scalar() or 0
        )
        module_articles[mod] = count

    return success_response(data={
        "total_experiments": total_experiments,
        "completed_experiments": completed_experiments,
        "total_articles": total_articles,
        "module_count": module_count,
        "modules": MODULES,
        "module_experiments": module_experiments,
        "module_articles": module_articles,
    })
