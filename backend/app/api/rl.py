from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.db import Experiment
from app.core.auth import get_current_user
from app.core.response import success_response
from app.services.rl_runner import (
    run_multi_armed_bandit,
    run_policy_iteration,
    run_value_iteration,
    run_q_learning,
    run_sarsa,
    run_dqn,
    run_double_dqn,
    run_dueling_dqn,
    run_policy_gradient,
    run_actor_critic,
    run_a3c,
    run_ppo,
    run_ddpg,
    run_td3,
    run_sac,
    run_cartpole,
    run_mountain_car,
    run_lunar_lander,
)
from app.config.rl_templates import load_rl_templates
import datetime

router = APIRouter(tags=["rl"])
MODULE = "rl"

ALGORITHM_MAP = {
    "multi_armed_bandit": run_multi_armed_bandit,
    "policy_iteration": run_policy_iteration,
    "value_iteration": run_value_iteration,
    "q_learning": run_q_learning,
    "sarsa": run_sarsa,
    "dqn": run_dqn,
    "double_dqn": run_double_dqn,
    "dueling_dqn": run_dueling_dqn,
    "policy_gradient": run_policy_gradient,
    "actor_critic": run_actor_critic,
    "a3c": run_a3c,
    "ppo": run_ppo,
    "ddpg": run_ddpg,
    "td3": run_td3,
    "sac": run_sac,
    "cartpole": run_cartpole,
    "mountain_car": run_mountain_car,
    "lunar_lander": run_lunar_lander,
}


@router.get("/templates", summary="获取所有 RL 实验模板")
async def get_templates():
    """获取所有强化学习实验模板"""
    templates_data = load_rl_templates()
    return success_response(templates_data["templates"])


@router.get("/templates/{template_id}", summary="获取单个模板详情")
async def get_template(template_id: str):
    """获取指定实验模板的详细信息"""
    templates_data = load_rl_templates()
    templates = templates_data.get("templates", [])

    for template in templates:
        if template.get("id") == template_id:
            return success_response(template)

    raise HTTPException(status_code=404, detail="模板不存在")


@router.post("/run-template/{template_id}", summary="运行模板实验")
async def run_template(
    template_id: str,
    params: dict = None,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """运行指定的 RL 模板实验"""
    templates_data = load_rl_templates()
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
        name=template.get("name", f"RL实验-{template_id}"),
        description=template.get("purpose", ""),
        execution_mode="python",
        config={**template.get("defaultParams", {}), **(params or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # 执行算法
    try:
        algo_func = ALGORITHM_MAP.get(template.get("algorithm"))
        if not algo_func:
            raise HTTPException(status_code=400, detail=f"未知算法: {template.get('algorithm')}")

        params = params or template.get("defaultParams", {})
        result = algo_func(params)

        # 更新实验状态
        exp.status = "done"
        exp.completed_at = datetime.utcnow()
        exp.metrics = result.get("metrics")
        exp.config["result"] = result
        db.commit()
        db.refresh(exp)

        return success_response(data={
            "id": exp.id,
            "name": exp.name,
            "status": exp.status,
            "metrics": exp.metrics,
            "result": result,
            "created_at": exp.created_at.isoformat() if exp.created_at else None,
            "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
        })
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/run/{exp_id}", summary="获取实验结果")
async def get_experiment_result(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取指定实验的结果"""
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id,
    ).first()

    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    result = exp.config.get("result") if exp.config else None

    return success_response(data={
        "id": exp.id,
        "name": exp.name,
        "status": exp.status,
        "metrics": exp.metrics,
        "result": result,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    })
