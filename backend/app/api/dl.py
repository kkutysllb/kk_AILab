from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle

router = APIRouter()

MODULE = "dl"


@router.get("/overview")
def overview():
    return {
        "module": MODULE,
        "title": "深度学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "神经网络基础", "CNN", "RNN/LSTM", "Transformer",
            "ResNet", "BERT", "目标检测", "图像分割", "生成模型"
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
