"""
知识文档生成服务
利用LLM自动生成机器学习知识库内容
"""

import re
from pathlib import Path
from typing import Optional
from sqlalchemy.orm import Session

from app.services.llm_service import llm_service
from app.services.vector_store import vector_store
from app.models.db import KnowledgeArticle


class KnowledgeGenerator:
    """知识文档生成器"""

    # 基础概念生成Prompt模板
    CONCEPT_PROMPT_TEMPLATE = """你是一位机器学习领域的专家和技术文档撰写专家。
你精通李航的《统计学习方法》，能够将复杂的机器学习概念用清晰易懂的方式讲解。

请按照以下结构生成知识文档：

# {topic}

## 1. 概述
简要介绍该主题的核心概念和重要性（200-300字）

## 2. 基本概念
详细解释相关的基本概念和术语

## 3. 核心内容
深入讲解主题的核心知识点

## 4. 实际应用
举例说明在实际问题中的应用场景

## 5. 学习建议
给初学者的学习路径和注意事项

## 6. 扩展阅读
推荐相关的学习资源和参考文献

要求：
1. 使用Markdown格式
2. 内容准确、完整、易懂
3. 适合初学者阅读
4. 语言简洁清晰
5. 包含实际案例
6. 总字数控制在2000-3000字

参考资料：{reference}

{additional_requirements}

请生成完整的Markdown文档："""

    # 算法文档生成Prompt模板
    ALGORITHM_PROMPT_TEMPLATE = """你是一位机器学习专家，请生成关于「{algorithm}」算法的完整教学文档。

请按照以下结构生成文档：

# {algorithm}

## 1. 算法概述
- 算法定义和基本思想
- 算法的历史和发展
- 算法的应用场景

## 2. 数学原理
### 2.1 问题定义
明确算法要解决的问题

### 2.2 数学推导
使用LaTeX公式详细推导算法原理
- 目标函数
- 优化方法
- 收敛性分析

### 2.3 算法步骤
清晰列出算法的执行步骤（伪代码）

## 3. Python实现
### 3.1 基础实现
```python
# 提供完整的Python代码实现
# 包含详细注释
```

### 3.2 使用sklearn实现
```python
# 使用sklearn库的实现示例
```

## 4. 参数说明
详细说明算法的关键参数及其影响

## 5. 优缺点分析
- 优点
- 缺点
- 适用场景
- 不适用场景

## 6. 实际案例
提供一个完整的实际应用案例

## 7. 常见问题
列出学习和使用过程中的常见问题及解答

## 8. 扩展阅读
推荐相关论文、书籍和在线资源

格式要求：
1. 使用Markdown格式
2. 数学公式使用LaTeX语法（$$...$$）
3. 代码使用```python代码块
4. 内容准确、完整、易懂
5. 适合初学者到中级学习者阅读
6. 总字数控制在3000-5000字

参考资料：{reference}

{additional_requirements}

请生成完整的Markdown文档："""

    def __init__(self):
        self.llm = llm_service

    def _clean_llm_output(self, content: str) -> str:
        """
        清理LLM输出内容
        移除思考标签等非内容部分

        Args:
            content: 原始LLM输出

        Returns:
            清理后的内容
        """
        import re

        # 移除<think>...</think>标签及其内容
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)

        # 移除开头和结尾的空白
        content = content.strip()

        return content

    def generate_concept_doc(
        self,
        topic: str,
        reference: str = "李航《统计学习方法》",
        additional_requirements: list[str] = None
    ) -> str:
        """
        生成基础概念文档

        Args:
            topic: 主题名称
            reference: 参考资料
            additional_requirements: 额外要求列表

        Returns:
            Markdown格式的文档内容
        """
        # 构建额外要求文本
        req_text = ""
        if additional_requirements:
            req_text = "额外要求：\n" + "\n".join(f"- {req}" for req in additional_requirements)

        prompt = self.CONCEPT_PROMPT_TEMPLATE.format(
            topic=topic,
            reference=reference,
            additional_requirements=req_text
        )

        messages = [{"role": "user", "content": prompt}]

        content = self.llm.chat(
            messages,
            temperature=0.7,
            max_tokens=4096,
            enable_search=True  # 启用网络搜索获取最新信息
        )

        # 清理输出
        return self._clean_llm_output(content)

    def generate_algorithm_doc(
        self,
        algorithm: str,
        reference: str = "李航《统计学习方法》",
        additional_requirements: list[str] = None
    ) -> str:
        """
        生成算法文档

        Args:
            algorithm: 算法名称
            reference: 参考资料
            additional_requirements: 额外要求列表

        Returns:
            Markdown格式的文档内容
        """
        # 构建额外要求文本
        req_text = ""
        if additional_requirements:
            req_text = "额外要求：\n" + "\n".join(f"- {req}" for req in additional_requirements)

        prompt = self.ALGORITHM_PROMPT_TEMPLATE.format(
            algorithm=algorithm,
            reference=reference,
            additional_requirements=req_text
        )

        messages = [{"role": "user", "content": prompt}]

        content = self.llm.chat(
            messages,
            temperature=0.7,
            max_tokens=6144,  # 算法文档更长，需要更多tokens
            enable_search=True
        )

        # 清理输出
        return self._clean_llm_output(content)

    def save_knowledge_doc(
        self,
        db: Session,
        module: str,
        file_path: str,
        content: str,
        metadata: dict
    ) -> dict:
        """
        保存知识文档到文件系统和数据库

        Args:
            db: 数据库会话
            module: 模块名称（ml/dl/rl/llm）
            file_path: 相对路径（如 "01_基础概念/01_什么是机器学习.md"）
            content: 文档内容
            metadata: 元数据（title, category, tags, difficulty等）

        Returns:
            保存结果
        """
        # 1. 保存到文件系统
        full_path = Path(f"knowledge/{module}/{file_path}")
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding='utf-8')

        # 2. 提取摘要（取第一段或前200字）
        summary = self._extract_summary(content)

        # 3. 估算阅读时间（按300字/分钟计算）
        reading_time = max(1, len(content) // 300)

        # 4. 保存到数据库（去重：file_path 唯一）
        db_file_path = f"{module}/{file_path}"
        article = db.query(KnowledgeArticle).filter(
            KnowledgeArticle.file_path == db_file_path
        ).first()

        if article:
            # 更新已有记录
            article.title = metadata.get('title')
            article.summary = summary
            article.category = metadata.get('category', 'concept')
            article.tags = metadata.get('tags', [])
            article.difficulty = metadata.get('difficulty', 'beginner')
            article.reading_time = reading_time
        else:
            article = KnowledgeArticle(
                module=module,
                title=metadata.get('title'),
                summary=summary,
                file_path=db_file_path,
                category=metadata.get('category', 'concept'),
                tags=metadata.get('tags', []),
                difficulty=metadata.get('difficulty', 'beginner'),
                reading_time=reading_time,
                is_published=True
            )
            db.add(article)

        db.commit()
        db.refresh(article)

        # 5. 向量化并存储（用于语义搜索）
        try:
            # 生成文档ID
            import hashlib
            doc_id = hashlib.md5(f"{module}_{file_path}".encode()).hexdigest()

            vector_store.add_document(
                doc_id=doc_id,
                content=content,
                metadata={
                    'module': module,
                    'title': metadata.get('title'),
                    'file_path': f"{module}/{file_path}",
                    'article_id': article.id
                }
            )
        except Exception as e:
            print(f"向量化存储失败: {e}")

        return {
            'article_id': article.id,
            'file_path': f"{module}/{file_path}",
            'full_path': str(full_path.absolute()),
            'summary': summary,
            'reading_time': reading_time
        }

    def _extract_summary(self, content: str, max_length: int = 200) -> str:
        """
        从Markdown内容中提取摘要

        Args:
            content: Markdown内容
            max_length: 最大长度

        Returns:
            摘要文本
        """
        # 移除Markdown标题标记
        lines = content.split('\n')
        text_lines = []

        for line in lines:
            # 跳过标题行
            if line.startswith('#'):
                continue
            # 跳过空行
            if not line.strip():
                continue
            # 跳过代码块
            if line.startswith('```'):
                break

            text_lines.append(line.strip())

            # 如果已经收集了足够的内容，停止
            if len(' '.join(text_lines)) >= max_length:
                break

        summary = ' '.join(text_lines)

        # 截断到指定长度
        if len(summary) > max_length:
            summary = summary[:max_length] + '...'

        return summary

    def batch_generate_concepts(
        self,
        db: Session,
        module: str,
        concepts: list[dict]
    ) -> list[dict]:
        """
        批量生成基础概念文档

        Args:
            db: 数据库会话
            module: 模块名称
            concepts: 概念列表，每个元素包含 {topic, file_path, category, tags, reference}

        Returns:
            生成结果列表
        """
        results = []

        for concept in concepts:
            try:
                print(f"正在生成: {concept['topic']}...")

                # 生成文档内容
                content = self.generate_concept_doc(
                    topic=concept['topic'],
                    reference=concept.get('reference', '李航《统计学习方法》'),
                    additional_requirements=concept.get('requirements')
                )

                # 保存文档
                result = self.save_knowledge_doc(
                    db=db,
                    module=module,
                    file_path=concept['file_path'],
                    content=content,
                    metadata={
                        'title': concept['topic'],
                        'category': concept.get('category', 'concept'),
                        'tags': concept.get('tags', []),
                        'difficulty': concept.get('difficulty', 'beginner')
                    }
                )

                results.append({
                    'topic': concept['topic'],
                    'status': 'success',
                    'result': result
                })

                print(f"✓ 完成: {concept['topic']}")

            except Exception as e:
                print(f"✗ 失败: {concept['topic']} - {str(e)}")
                results.append({
                    'topic': concept['topic'],
                    'status': 'error',
                    'error': str(e)
                })

        return results

    def batch_generate_algorithms(
        self,
        db: Session,
        module: str,
        algorithms: list[dict]
    ) -> list[dict]:
        """
        批量生成算法文档

        Args:
            db: 数据库会话
            module: 模块名称
            algorithms: 算法列表，每个元素包含 {name, file_path, category, tags, reference}

        Returns:
            生成结果列表
        """
        results = []

        for algo in algorithms:
            try:
                print(f"正在生成: {algo['name']}...")

                # 生成文档内容
                content = self.generate_algorithm_doc(
                    algorithm=algo['name'],
                    reference=algo.get('reference', '李航《统计学习方法》'),
                    additional_requirements=algo.get('requirements')
                )

                # 保存文档
                result = self.save_knowledge_doc(
                    db=db,
                    module=module,
                    file_path=algo['file_path'],
                    content=content,
                    metadata={
                        'title': algo['name'],
                        'category': algo.get('category', 'algorithm'),
                        'tags': algo.get('tags', []),
                        'difficulty': algo.get('difficulty', 'intermediate')
                    }
                )

                results.append({
                    'algorithm': algo['name'],
                    'status': 'success',
                    'result': result
                })

                print(f"✓ 完成: {algo['name']}")

            except Exception as e:
                print(f"✗ 失败: {algo['name']} - {str(e)}")
                results.append({
                    'algorithm': algo['name'],
                    'status': 'error',
                    'error': str(e)
                })

        return results


# 全局知识生成器实例
knowledge_generator = KnowledgeGenerator()
