"""
加载深度学习知识文档到数据库
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.models.db import KnowledgeArticle


def load_dl_knowledge():
    """加载 DL 知识文档到数据库"""
    db = SessionLocal()
    knowledge_dir = Path(__file__).parent.parent / "knowledge" / "dl"

    if not knowledge_dir.exists():
        print(f"目录不存在: {knowledge_dir}")
        return

    # 分类映射
    category_map = {
        "01_基础概念": "基础概念",
        "02_基础结构": "基础结构",
        "03_损失函数": "损失函数",
        "04_优化器": "优化器",
        "05_经典模型": "经典模型",
        "06_序列模型": "序列模型",
        "07_注意力模型": "注意力模型",
        "08_生成模型": "生成模型",
    }

    loaded = 0
    skipped = 0

    try:
        # 遍历所有分类目录
        for cat_dir in knowledge_dir.iterdir():
            if not cat_dir.is_dir() or cat_dir.name.startswith("."):
                continue

            category = category_map.get(cat_dir.name, cat_dir.name)

            # 遍历该分类下的所有 md 文件
            for md_file in cat_dir.glob("*.md"):
                # 跳过 README
                if md_file.stem.startswith("00_") or "README" in md_file.stem:
                    continue

                # 检查是否已存在
                existing = db.query(KnowledgeArticle).filter(
                    KnowledgeArticle.module == "dl",
                    KnowledgeArticle.file_path == f"dl/{cat_dir.name}/{md_file.name}"
                ).first()

                if existing:
                    skipped += 1
                    continue

                # 读取文件内容
                with open(md_file, "r", encoding="utf-8") as f:
                    content = f.read()

                # 提取标题（第一个 # 开头）
                title = md_file.stem.split("_", 1)[-1]  # 去掉序号
                lines = content.strip().split("\n")
                for line in lines:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break

                # 创建数据库记录
                article = KnowledgeArticle(
                    module="dl",
                    title=title,
                    content=content[:5000],  # 存储前5000字符
                    file_path=f"dl/{cat_dir.name}/{md_file.name}",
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
    load_dl_knowledge()
