"""
Agent API 路由
提供 Agent 相关实验接口
"""

import json
from datetime import datetime, timezone
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException, Depends
from typing import Optional, Dict, Any, List
from sqlalchemy.orm import Session
from pathlib import Path

from app.services.agent_runner import ALGORITHM_MAP
from app.models.database import get_db
from app.models.db import Experiment
from app.core.response import success_response
from app.core.auth import get_current_user

MODULE = "agent"
router = APIRouter()


def load_agent_templates():
    """加载 Agent 实验模板配置"""
    config_path = Path(__file__).parent.parent.parent / "config" / "agent_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _to_native(obj):
    """将 numpy/python 对象转换为 JSON 可序列化的原生 Python 类型"""
    import numpy as np
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_to_native(i) for i in obj]
    else:
        return obj


class AgentRunRequest(BaseModel):
    """Agent 实验运行请求"""
    task: str
    tools: List[str] = ["calculator"]
    max_steps: int = 5
    model: str = "MiniMax-M2.7-highspeed"
    temperature: float = 0.7
    max_tokens: int = 800


@router.get("/templates", summary="获取所有 Agent 实验模板")
async def get_templates():
    """获取所有 Agent 实验模板"""
    templates_data = load_agent_templates()
    return success_response(templates_data["templates"])


@router.get("/templates/{template_id}", summary="获取单个模板详情")
async def get_template(template_id: str):
    """获取指定 Agent 实验模板的详细信息"""
    templates_data = load_agent_templates()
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
    """运行指定的 Agent 模板实验"""
    templates_data = load_agent_templates()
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
        name=template.get("name", f"Agent实验-{template_id}"),
        description=template.get("purpose", ""),
        execution_mode="agent",
        config={**template.get("defaultParams", {}), **(params or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # 执行 Agent 算法
    try:
        algo_func = ALGORITHM_MAP.get(template.get("algorithm"))
        if not algo_func:
            raise HTTPException(status_code=400, detail=f"未知算法: {template.get('algorithm')}")

        run_params = params or template.get("defaultParams", {})
        result = algo_func(run_params)

        # 转换结果为原生 Python 类型
        result_native = _to_native(result)

        # 更新实验状态
        exp.status = "done"
        exp.completed_at = datetime.now(timezone.utc)
        exp.metrics = result_native.get("metrics", {})
        exp_config = dict(exp.config or {}) if exp.config else {}
        exp_config["result"] = result_native
        exp.config = exp_config
        db.commit()
        db.refresh(exp)

        return success_response(data={
            "id": exp.id,
            "name": exp.name,
            "status": exp.status,
            "metrics": result_native.get("metrics", {}),
            "result": result_native,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
            "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
        })
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/experiments")
def list_experiments(
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取 Agent 实验列表"""
    exps = db.query(Experiment).filter(
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id
    ).order_by(Experiment.created_at.desc()).all()
    return success_response(data=[
        {
            "id": e.id,
            "name": e.name,
            "description": e.description,
            "status": e.status,
            "created_at": e.created_at.isoformat() if e.created_at else None,
            "completed_at": e.completed_at.isoformat() if e.completed_at else None,
        }
        for e in exps
    ])


@router.get("/experiments/{exp_id}/results")
def get_experiment_results(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取 Agent 实验结果"""
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id
    ).first()

    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    config_result = exp.config.get("result", {}) if exp.config else {}

    return success_response(data={
        "id": exp.id,
        "name": exp.name,
        "description": exp.description,
        "status": exp.status,
        "metrics": _to_native(exp.metrics) if exp.metrics else {},
        "visualization": config_result.get("visualization"),
        "model_info": config_result.get("model_info"),
        "response": config_result.get("response"),
        "steps": config_result.get("steps"),
        "final_answer": config_result.get("final_answer"),
        "config": exp.config,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    })


@router.delete("/experiments/{exp_id}")
def delete_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """删除 Agent 实验"""
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    db.delete(exp)
    db.commit()
    return success_response({"message": "删除成功"})
