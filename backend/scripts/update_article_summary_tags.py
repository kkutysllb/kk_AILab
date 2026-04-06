"""
更新知识文章的 summary 和 tags 字段
从已加载的文章内容中提取 summary，从路径/文件名提取 tags
"""

import sys
import os
import re
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.models.db import KnowledgeArticle


def extract_summary(content: str, max_length: int = 200) -> str:
    """从 Markdown 内容中提取摘要"""
    lines = content.strip().split('\n')
    text_lines = []

    for line in lines:
        # 跳过标题
        if line.startswith('#'):
            continue
        # 跳过空行
        if not line.strip():
            if text_lines:  # 遇到第一个空行后停止
                break
            continue
        # 跳过代码块标记
        if line.startswith('```'):
            if text_lines:
                break
            continue
        # 跳过列表
        if line.strip().startswith(('- ', '* ', '1.', '2.', '3.')):
            if text_lines:
                break
            continue

        text_lines.append(line.strip())

        if len(' '.join(text_lines)) >= max_length:
            break

    summary = ' '.join(text_lines)
    if len(summary) > max_length:
        summary = summary[:max_length] + '...'
    return summary


def extract_tags(file_path: str, module: str) -> list:
    """从文件路径提取标签"""
    tags = []

    # 根据模块添加默认标签
    module_tags = {
        'ml': ['机器学习'],
        'dl': ['深度学习'],
        'rl': ['强化学习'],
        'llm': ['大语言模型'],
    }
    if module in module_tags:
        tags.extend(module_tags[module])

    # 从路径提取关键词作为标签
    path_lower = file_path.lower()

    # 数学类
    if 'math' in path_lower or 'calculus' in path_lower or 'linear_algebra' in path_lower:
        tags.append('数学基础')
    if 'probability' in path_lower:
        tags.append('概率统计')

    # 算法相关
    if any(k in path_lower for k in ['linear', 'regression', '回归']):
        tags.append('线性模型')
    if any(k in path_lower for k in ['tree', '决策', '随机森林', 'gbdt', 'xgboost']):
        tags.append('树模型')
    if any(k in path_lower for k in ['svm', 'support']):
        tags.append('支持向量机')
    if any(k in path_lower for k in ['cluster', '聚类', 'kmeans']):
        tags.append('聚类')
    if any(k in path_lower for k in ['bayes', '贝叶斯']):
        tags.append('概率模型')
    if any(k in path_lower for k in ['cnn', 'convolution']):
        tags.append('卷积神经网络')
    if any(k in path_lower for k in ['rnn', 'lstm', 'gru']):
        tags.append('循环神经网络')
    if any(k in path_lower for k in ['transformer', 'attention', '注意力']):
        tags.append('注意力机制')
    if any(k in path_lower for k in ['gan', '生成']):
        tags.append('生成模型')
    if any(k in path_lower for k in ['reinforce', 'q-learning', 'dqn', 'ppo']):
        tags.append('策略优化')
    if any(k in path_lower for k in ['prompt', 'chain-of-thought']):
        tags.append('Prompt工程')
    if any(k in path_lower for k in ['rag', 'retrieval']):
        tags.append('RAG')
    if any(k in path_lower for k in ['agent', '智能体']):
        tags.append('Agent')
    if any(k in path_lower for k in ['fine-tune', '微调', 'lora']):
        tags.append('模型微调')
    if any(k in path_lower for k in ['vector', 'embedding', '向量']):
        tags.append('向量数据库')

    # 去重
    return list(set(tags))[:5]  # 最多5个标签


def update_articles():
    """更新所有文章的 summary 和 tags"""
    db = SessionLocal()

    articles = db.query(KnowledgeArticle).all()
    updated = 0

    try:
        for article in articles:
            needs_update = False

            # 如果 summary 为空，从内容提取
            if not article.summary and article.content:
                article.summary = extract_summary(article.content)
                needs_update = True

            # 如果 tags 为空，从路径提取
            if not article.tags or len(article.tags) == 0:
                article.tags = extract_tags(article.file_path or '', article.module)
                needs_update = True

            if needs_update:
                updated += 1
                print(f"更新: {article.title}")
                print(f"  summary: {article.summary[:50] if article.summary else 'N/A'}...")
                print(f"  tags: {article.tags}")

        db.commit()
        print(f"\n完成! 更新了 {updated} 篇文章")

    except Exception as e:
        print(f"错误: {e}")
        db.rollback()
    finally:
        db.close()


if __name__ == "__main__":
    update_articles()
