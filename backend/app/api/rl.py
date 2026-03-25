from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle

router = APIRouter()

MODULE = "rl"


@router.get("/overview")
def overview():
    return {
        "module": MODULE,
        "title": "强化学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "马尔可夫决策过程", "Q-Learning", "DQN", "Policy Gradient",
            "PPO", "A3C", "Actor-Critic", "MCTS", "多智能体"
        ]
    }


@router.get("/knowledge")
def list_knowledge(db: Session = Depends(get_db)):
    articles = db.query(KnowledgeArticle).filter(KnowledgeArticle.module == MODULE).all()
    return articles


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)):
    exps = db.query(Experiment).filter(Experiment.module == MODULE).all()
    return exps


@router.get("/experiments/{exp_id}/results")
def get_results(exp_id: int, db: Session = Depends(get_db)):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    return exp
