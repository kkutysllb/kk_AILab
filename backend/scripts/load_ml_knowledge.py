"""
加载机器学习知识文档到数据库
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.models.db import KnowledgeArticle


def load_ml_knowledge():
    """加载 ML 知识文档到数据库"""
    db = SessionLocal()
    knowledge_dir = Path(__file__).parent.parent / "knowledge" / "ml"

    if not knowledge_dir.exists():
        print(f"目录不存在: {knowledge_dir}")
        return

    # 分类映射
    category_map = {
        "01_机器学习基础": "机器学习基础",
        "02_线性模型": "线性模型",
        "03_树模型": "树模型",
        "04_支持向量机": "支持向量机",
        "05_聚类算法": "聚类算法",
        "06_概率图模型": "概率图模型",
        "math": "数学基础",
    }

    loaded = 0
    skipped = 0

    def process_directory(parent_path, module_prefix=""):
        nonlocal loaded, skipped
        for item in parent_path.iterdir():
            if item.is_file() and item.suffix == ".md":
                # 跳过 README
                if item.stem.startswith("00_") or "README" in item.stem:
                    continue

                file_path = f"ml/{module_prefix}/{item.name}" if module_prefix else f"ml/{item.name}"

                # 检查是否已存在
                existing = db.query(KnowledgeArticle).filter(
                    KnowledgeArticle.module == "ml",
                    KnowledgeArticle.file_path == file_path
                ).first()

                if existing:
                    skipped += 1
                    continue

                # 读取文件内容
                with open(item, "r", encoding="utf-8") as f:
                    content = f.read()

                # 提取标题
                title = item.stem.split("_", 1)[-1] if "_" in item.stem else item.stem
                lines = content.strip().split("\n")
                for line in lines:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break

                # 确定分类
                category = "其他"
                for cat_key, cat_val in category_map.items():
                    if cat_key in str(item):
                        category = cat_val
                        break

                # 创建数据库记录
                article = KnowledgeArticle(
                    module="ml",
                    title=title,
                    content=content[:5000],
                    file_path=file_path,
                    category=category,
                    tags=[],
                    difficulty="beginner",
                    is_published=True,
                )
                db.add(article)
                loaded += 1
                print(f"加载: {title}")

            elif item.is_dir() and not item.name.startswith("."):
                # 递归处理子目录
                sub_prefix = f"{module_prefix}/{item.name}" if module_prefix else item.name
                process_directory(item, sub_prefix)

    try:
        process_directory(knowledge_dir)
        db.commit()
        print(f"\n完成! 加载: {loaded}, 跳过: {skipped}")

    except Exception as e:
        print(f"错误: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    load_ml_knowledge()
