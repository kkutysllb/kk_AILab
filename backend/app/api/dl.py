from datetime import datetime
from typing import Optional, Dict, Any
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle
from app.core.auth import get_current_user
from app.core.response import success_response
from app.services.dl_runner import run_dl_algorithm

router = APIRouter()

MODULE = "dl"


def load_dl_templates():
    """加载深度学习实验模板配置"""
    # backend/app/api/dl.py -> backend/config/dl_templates.json
    config_path = Path(__file__).parent.parent.parent / "config" / "dl_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/overview")
def overview():
    return success_response({
        "module": MODULE,
        "title": "深度学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "神经网络基础", "CNN", "RNN/LSTM", "Transformer",
            "ResNet", "BERT", "目标检测", "图像分割", "生成模型"
        ]
    })


@router.get("/knowledge")
def list_knowledge(db: Session = Depends(get_db)):
    articles = db.query(KnowledgeArticle).filter(KnowledgeArticle.module == MODULE).all()
    return success_response(articles)


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)):
    exps = db.query(Experiment).filter(Experiment.module == MODULE).all()
    return success_response(exps)


@router.get("/experiments/{exp_id}/results")
def get_results(exp_id: int, db: Session = Depends(get_db)):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    # 提取 config.result 中的数据到顶层
    config_result = exp.config.get("result", {}) if exp.config else {}

    # 构建符合前端期望的数据结构
    result_data = {
        "id": exp.id,
        "name": exp.name,
        "description": exp.description,
        "status": exp.status,
        "metrics": exp.metrics or {},
        "model_info": config_result.get("model_info", {}),
        "visualization": config_result.get("visualization"),
        "config": exp.config,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    }
    return success_response(result_data)


@router.delete("/experiments/{exp_id}")
def delete_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    db.delete(exp)
    db.commit()
    return success_response({"message": "删除成功"})


# ── 模板路由 ──────────────────────────────────────────────────────────────────

@router.get("/templates", summary="获取所有 DL 实验模板")
async def get_templates():
    """获取所有深度学习实验模板"""
    templates_data = load_dl_templates()
    return success_response(templates_data["templates"])


@router.get("/templates/{template_id}", summary="获取单个模板详情")
async def get_template(template_id: str):
    """获取指定深度学习实验模板的详细信息"""
    templates_data = load_dl_templates()
    templates = templates_data.get("templates", [])

    for template in templates:
        if template.get("id") == template_id:
            return success_response(template)

    raise HTTPException(status_code=404, detail="模板不存在")


@router.post("/run-template/{template_id}", summary="运行模板实验")
async def run_template(
    template_id: str,
    params: Optional[Dict[str, Any]] = None,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """运行指定的深度学习模板实验"""
    templates_data = load_dl_templates()
    templates = templates_data.get("templates", [])

    template = None
    for t in templates:
        if t.get("id") == template_id:
            template = t
            break

    if not template:
        raise HTTPException(status_code=404, detail="模板不存在")

    # 创建实验
    exp = Experiment(
        module=MODULE,
        name=template.get("name", f"DL模板实验-{template_id}"),
        description=template.get("description", ""),
        execution_mode=template.get("execution_mode", "python"),
        config={**template.get("config", {}), **(params or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # 运行 DL 算法
    result = run_dl_algorithm(template.get("algorithm", ""), params or {})

    # 更新实验状态
    exp.status = "done"
    exp.completed_at = datetime.utcnow()
    if result:
        exp.metrics = result.get("metrics")
        exp.config = {**(exp.config or {}), "result": result}
    db.commit()
    db.refresh(exp)

    return success_response(data={
        "id": exp.id,
        "status": exp.status,
        "metrics": exp.metrics,
        "result": result,
    })
