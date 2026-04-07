from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle
from app.core.auth import get_current_user
from app.core.response import success_response
from app.services.rl_runner import (
    _to_native,
    run_multi_armed_bandit,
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
from app.services.llm_service import LLMService
from datetime import datetime, timezone
import json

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


# ── 标准模块端点 ──────────────────────────────────────────────────────────────

@router.get("/overview")
def overview():
    return success_response(data={
        "module": MODULE,
        "title": "强化学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "多臂老虎机", "策略迭代", "价值迭代", "Q-Learning", "SARSA",
            "DQN", "Double DQN", "Dueling DQN", "Policy Gradient",
            "Actor-Critic", "A3C", "PPO", "DDPG", "TD3", "SAC"
        ]
    })


@router.get("/knowledge")
def list_knowledge(db: Session = Depends(get_db)):
    articles = db.query(KnowledgeArticle).filter(KnowledgeArticle.module == MODULE).all()
    return success_response(data=[
        {"id": a.id, "title": a.title, "file_path": a.file_path, "tags": a.tags or [], "difficulty": a.difficulty}
        for a in articles
    ])


@router.get("/experiments")
def list_experiments(current_user=Depends(get_current_user), db: Session = Depends(get_db)):
    exps = db.query(Experiment).filter(
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id,
    ).order_by(Experiment.created_at.desc()).all()

    result = []
    for e in exps:
        result.append({
            "id": e.id, "module": e.module, "name": e.name,
            "description": e.description, "status": e.status,
            "execution_mode": e.execution_mode, "config": e.config,
            "metrics": e.metrics,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        })

    return success_response(data=result)


@router.post("/experiments")
def create_experiment(
    req: dict,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = Experiment(
        module=MODULE,
        name=req.get("name", "RL实验"),
        description=req.get("description", ""),
        execution_mode=req.get("execution_mode", "python"),
        config=req.get("config", {}),
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return success_response(data={"id": exp.id, "name": exp.name, "status": exp.status})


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
    return success_response(data={"ok": True})


@router.get("/experiments/{exp_id}/results")
def get_results(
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
    config = exp.config or {}
    result_data = config.get("result", {})

    return success_response(data={
        "id": exp.id,
        "status": exp.status,
        "metrics": exp.metrics,
        "visualization": result_data.get("visualization"),
        "model_info": result_data.get("model_info"),
    })


@router.post("/experiments/{exp_id}/analyze")
async def analyze_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """使用 LLM 分析实验结果（SSE 流式输出）"""
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.status != "done":
        raise HTTPException(status_code=400, detail="实验尚未完成")

    # 构建分析提示词
    config = exp.config or {}
    result = config.get("result", {})
    algorithm = config.get("algorithm", "未知算法")

    prompt = f"""你是一位资深的强化学习专家，请对以下实验结果进行深入分析：

**实验信息：**
- 实验名称：{exp.name}
- 算法：{algorithm}
- 描述：{exp.description or '无'}

**实验配置：**
{json.dumps({k: v for k, v in config.items() if k not in ['result', 'algorithm']}, indent=2, ensure_ascii=False)}

**评估指标：**
{json.dumps(exp.metrics or {}, indent=2, ensure_ascii=False)}

**模型信息：**
{json.dumps(result.get("model_info", {}), indent=2, ensure_ascii=False)}

请从以下几个方面进行分析：
1. **结果评估**：评价智能体的整体性能，指标是否达到预期
2. **训练分析**：分析训练曲线，判断是否收敛，收敛速度如何
3. **策略分析**：分析学到的策略质量，是否符合预期
4. **问题诊断**：识别可能存在的问题（不收敛、过拟合、 reward 震荡等）
5. **改进建议**：提供具体的优化方向和参数调整建议
6. **总结**：给出简洁的结论和下一步行动建议

请用专业但易懂的语言，提供实用的分析和建议。"""

    async def generate():
        llm = LLMService()
        buffer = ""
        in_think = False

        for chunk in llm.chat(
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            enable_search=False
        ):
            buffer += chunk

            if '<think>' in buffer:
                in_think = True
                before_think = buffer.split('<think>')[0]
                if before_think.strip():
                    yield f"data: {json.dumps({'content': before_think}, ensure_ascii=False)}\n\n"
                buffer = buffer[len(before_think) + 7:]

            if '</think>' in buffer:
                in_think = False
                after_think = buffer.split('</think>', 1)[1] if '</think>' in buffer else ''
                buffer = after_think

            if not in_think and buffer:
                if len(buffer) > 10:
                    output = buffer[:-10]
                    buffer = buffer[-10:]
                    if output.strip():
                        yield f"data: {json.dumps({'content': output}, ensure_ascii=False)}\n\n"

        if not in_think and buffer.strip():
            yield f"data: {json.dumps({'content': buffer}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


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

        # 先转换 result 为原生 Python 类型，再保存到数据库
        result_native = _to_native(result)

        # 更新实验状态
        exp.status = "done"
        exp.completed_at = datetime.now(timezone.utc)
        exp.metrics = result_native.get("metrics")
        # 重新构建 config，确保 result 被正确保存
        exp_config = dict(exp.config or {}) if exp.config else {}
        exp_config["result"] = result_native
        exp.config = exp_config
        db.commit()
        db.refresh(exp)

        return success_response(data={
            "id": exp.id,
            "name": exp.name,
            "status": exp.status,
            "metrics": result_native.get("metrics"),
            "result": result_native,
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
        "metrics": _to_native(exp.metrics) if exp.metrics else None,
        "result": _to_native(result) if result else None,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    })
