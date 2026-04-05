"""
加载 LLM/Agent 知识文档到数据库
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.models.db import KnowledgeArticle


def load_llm_knowledge():
    """加载 LLM 知识文档到数据库"""
    db = SessionLocal()
    knowledge_dir = Path(__file__).parent.parent / "knowledge" / "llm"

    if not knowledge_dir.exists():
        print(f"目录不存在: {knowledge_dir}")
        return

    category_map = {
        "01_LLM基础架构与原理": "LLM基础架构与原理",
        "02_Prompt_Engineering": "Prompt_Engineering",
        "03_LLM微调与部署": "LLM微调与部署",
        "04_向量数据库": "向量数据库",
        "05_RAG与检索增强": "RAG与检索增强",
        "06_Agent基础": "Agent基础",
        "07_多Agent系统": "多Agent系统",
    }

    loaded = 0
    skipped = 0

    try:
        for cat_dir in knowledge_dir.iterdir():
            if not cat_dir.is_dir() or cat_dir.name.startswith("."):
                continue

            category = category_map.get(cat_dir.name, cat_dir.name)

            for md_file in cat_dir.glob("*.md"):
                if md_file.stem.startswith("00_") or "README" in md_file.stem:
                    continue

                existing = db.query(KnowledgeArticle).filter(
                    KnowledgeArticle.module == "llm",
                    KnowledgeArticle.file_path == f"llm/{cat_dir.name}/{md_file.name}"
                ).first()

                if existing:
                    skipped += 1
                    continue

                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()

                title = md_file.stem.split("_", 1)[-1]
                lines = content.strip().split("\n")
                for line in lines:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break

                article = KnowledgeArticle(
                    module="llm",
                    title=title,
                    content=content[:5000],
                    file_path=f"llm/{cat_dir.name}/{md_file.name}",
                    category=category,
                    tags=[],
                    difficulty="beginner",
                    is_published=True,
                )
                db.add(article)
                loaded += 1
                print(f"加载: {title}")

        db.commit()
        print(f"\n完成! 加载: {loaded}, 跳过: {skipped}")

    except Exception as e:
        print(f"错误: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    load_llm_knowledge()
