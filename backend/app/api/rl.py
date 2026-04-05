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

router = APIRouter()

MODULE = "rl"


def load_rl_templates():
    """加载强化学习实验模板配置"""
    config_path = Path(__file__).parent.parent.parent / "config" / "rl_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/overview")
def overview():
    return success_response({
        "module": MODULE,
        "title": "强化学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "马尔可夫决策过程", "多臂老虎机", "Q-Learning", "SARSA",
            "DQN", "Policy Gradient", "Actor-Critic", "PPO", "A3C"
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
    return success_response(exp)
