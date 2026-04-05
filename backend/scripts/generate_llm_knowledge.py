"""
批量生成 LLM/Agent 知识文档
使用项目的 LLM 服务生成所有知识文档
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.models.db import KnowledgeArticle


# 定义所有要生成的 LLM/Agent 知识文档
LLM_KNOWLEDGE_DOCS = [
    # 01_LLM基础架构与原理 (7篇)
    {"topic": "大语言模型概述", "file_path": "01_LLM基础架构与原理/01_大语言模型概述.md", "category": "LLM基础架构与原理", "tags": ["LLM", "NLP", "Transformer"], "difficulty": "beginner"},
    {"topic": "Transformer架构详解", "file_path": "01_LLM基础架构与原理/02_Transformer架构详解.md", "category": "LLM基础架构与原理", "tags": ["Transformer", "编码器", "解码器"], "difficulty": "intermediate"},
    {"topic": "注意力机制详解", "file_path": "01_LLM基础架构与原理/03_注意力机制详解.md", "category": "LLM基础架构与原理", "tags": ["Attention", "Self-Attention", "Multi-Head"], "difficulty": "intermediate"},
    {"topic": "位置编码", "file_path": "01_LLM基础架构与原理/04_位置编码.md", "category": "LLM基础架构与原理", "tags": ["Positional Encoding", "RoPE", "ALiBi"], "difficulty": "intermediate"},
    {"topic": "Tokenization与词表", "file_path": "01_LLM基础架构与原理/05_Tokenization与词表.md", "category": "LLM基础架构与原理", "tags": ["Tokenization", "BPE", "WordPiece"], "difficulty": "intermediate"},
    {"topic": "语言模型预训练", "file_path": "01_LLM基础架构与原理/06_语言模型预训练.md", "category": "LLM基础架构与原理", "tags": ["预训练", "MLM", "CLM", "Next Token Prediction"], "difficulty": "intermediate"},
    {"topic": "GPT系列模型演进", "file_path": "01_LLM基础架构与原理/07_GPT系列模型演进.md", "category": "LLM基础架构与原理", "tags": ["GPT", "GPT-2", "GPT-3", "GPT-4"], "difficulty": "intermediate"},

    # 02_Prompt_Engineering (6篇)
    {"topic": "Prompt工程基础", "file_path": "02_Prompt_Engineering/01_Prompt工程基础.md", "category": "Prompt_Engineering", "tags": ["Prompt", "零样本", "少样本"], "difficulty": "beginner"},
    {"topic": "Chain-of-Thought", "file_path": "02_Prompt_Engineering/02_Chain-of-Thought.md", "category": "Prompt_Engineering", "tags": ["CoT", "思维链", "推理"], "difficulty": "intermediate"},
    {"topic": "Tree-of-Thought", "file_path": "02_Prompt_Engineering/03_Tree-of-Thought.md", "category": "Prompt_Engineering", "tags": ["ToT", "思维树", "探索"], "difficulty": "intermediate"},
    {"topic": "Few-Shot Learning", "file_path": "02_Prompt_Engineering/04_Few-Shot_Learning.md", "category": "Prompt_Engineering", "tags": ["Few-Shot", "In-Context Learning", "示例"], "difficulty": "beginner"},
    {"topic": "Prompt压缩与优化", "file_path": "02_Prompt_Engineering/05_Prompt压缩与优化.md", "category": "Prompt_Engineering", "tags": ["Prompt优化", "压缩", "自动Prompt"], "difficulty": "intermediate"},
    {"topic": "Role_Prompting", "file_path": "02_Prompt_Engineering/06_Role_Prompting.md", "category": "Prompt_Engineering", "tags": ["Role", "角色扮演", "System Prompt"], "difficulty": "beginner"},

    # 03_LLM微调与部署 (6篇)
    {"topic": "LLM微调概述", "file_path": "03_LLM微调与部署/01_LLM微调概述.md", "category": "LLM微调与部署", "tags": ["微调", "Fine-tuning", "SFT"], "difficulty": "intermediate"},
    {"topic": "LoRA原理与实现", "file_path": "03_LLM微调与部署/02_LoRA原理与实现.md", "category": "LLM微调与部署", "tags": ["LoRA", "低秩适配", "QLoRA"], "difficulty": "intermediate"},
    {"topic": "QLoRA与量化技术", "file_path": "03_LLM微调与部署/03_QLoRA与量化技术.md", "category": "LLM微调与部署", "tags": ["QLoRA", "量化", "INT8", "INT4"], "difficulty": "advanced"},
    {"topic": "指令微调与数据集", "file_path": "03_LLM微调与部署/04_指令微调与数据集.md", "category": "LLM微调与部署", "tags": ["SFT", "指令数据", "数据集构建"], "difficulty": "intermediate"},
    {"topic": "模型部署与服务化", "file_path": "03_LLM微调与部署/05_模型部署与服务化.md", "category": "LLM微调与部署", "tags": ["部署", "vLLM", "TensorRT-LLM", "推理优化"], "difficulty": "advanced"},
    {"topic": "模型蒸馏", "file_path": "03_LLM微调与部署/06_模型蒸馏.md", "category": "LLM微调与部署", "tags": ["蒸馏", "Distillation", "知识蒸馏"], "difficulty": "advanced"},

    # 04_向量数据库 (5篇)
    {"topic": "向量数据库概述", "file_path": "04_向量数据库/01_向量数据库概述.md", "category": "向量数据库", "tags": ["向量数据库", "Embedding", "Milvus", "Pinecone"], "difficulty": "beginner"},
    {"topic": "向量嵌入与表示", "file_path": "04_向量数据库/02_向量嵌入与表示.md", "category": "向量数据库", "tags": ["Embedding", "文本嵌入", "向量表示"], "difficulty": "intermediate"},
    {"topic": "向量检索算法", "file_path": "04_向量数据库/03_向量检索算法.md", "category": "向量数据库", "tags": ["HNSW", "IVF", "ANN", "近似最近邻"], "difficulty": "intermediate"},
    {"topic": "向量索引优化", "file_path": "04_向量数据库/04_向量索引优化.md", "category": "向量数据库", "tags": ["索引优化", "过滤", "混合检索"], "difficulty": "intermediate"},
    {"topic": "向量数据库实战", "file_path": "04_向量数据库/05_向量数据库实战.md", "category": "向量数据库", "tags": ["ChromaDB", "FAISS", "实战案例"], "difficulty": "intermediate"},

    # 05_RAG与检索增强 (6篇)
    {"topic": "RAG概述", "file_path": "05_RAG与检索增强/01_RAG概述.md", "category": "RAG与检索增强", "tags": ["RAG", "检索增强", "Retrieval-Augmented"], "difficulty": "beginner"},
    {"topic": "RAG架构详解", "file_path": "05_RAG与检索增强/02_RAG架构详解.md", "category": "RAG与检索增强", "tags": ["RAG架构", "检索", "生成"], "difficulty": "intermediate"},
    {"topic": "文档切分策略", "file_path": "05_RAG与检索增强/03_文档切分策略.md", "category": "RAG与检索增强", "tags": ["Chunk", "切分", "上下文"], "difficulty": "intermediate"},
    {"topic": "检索策略优化", "file_path": "05_RAG与检索增强/04_检索策略优化.md", "category": "RAG与检索增强", "tags": ["混合检索", "重排序", "BM25"], "difficulty": "intermediate"},
    {"topic": "RAG评估与优化", "file_path": "05_RAG与检索增强/05_RAG评估与优化.md", "category": "RAG与检索增强", "tags": ["RAGAs", "评估指标", "优化"], "difficulty": "advanced"},
    {"topic": "Advanced_RAG", "file_path": "05_RAG与检索增强/06_Advanced_RAG.md", "category": "RAG与检索增强", "tags": ["Self-RAG", "Corrective-RAG", "Agentic-RAG"], "difficulty": "advanced"},

    # 06_Agent基础 (6篇)
    {"topic": "LLM_Agent概述", "file_path": "06_Agent基础/01_LLM_Agent概述.md", "category": "Agent基础", "tags": ["Agent", "LLM Agent", "智能体"], "difficulty": "beginner"},
    {"topic": "ReAct推理框架", "file_path": "06_Agent基础/02_ReAct推理框架.md", "category": "Agent基础", "tags": ["ReAct", "Reasoning", "Action"], "difficulty": "intermediate"},
    {"topic": "Tool_Use工具调用", "file_path": "06_Agent基础/03_Tool_Use工具调用.md", "category": "Agent基础", "tags": ["Tool Use", "Function Calling", "MCP"], "difficulty": "intermediate"},
    {"topic": "Memory系统", "file_path": "06_Agent基础/04_Memory系统.md", "category": "Agent基础", "tags": ["Memory", "记忆", "上下文管理"], "difficulty": "intermediate"},
    {"topic": "规划与反思", "file_path": "06_Agent基础/05_规划与反思.md", "category": "Agent基础", "tags": ["规划", "Reflection", "自我反思"], "difficulty": "intermediate"},
    {"topic": "Agent开发框架", "file_path": "06_Agent基础/06_Agent开发框架.md", "category": "Agent基础", "tags": ["LangChain", "LlamaIndex", "AutoGPT"], "difficulty": "intermediate"},

    # 07_多Agent系统 (5篇)
    {"topic": "多Agent系统概述", "file_path": "07_多Agent系统/01_多Agent系统概述.md", "category": "多Agent系统", "tags": ["Multi-Agent", "协作", "通信"], "difficulty": "beginner"},
    {"topic": "Agent协作模式", "file_path": "07_多Agent系统/02_Agent协作模式.md", "category": "多Agent系统", "tags": ["协作", "任务分解", "分工"], "difficulty": "intermediate"},
    {"topic": "Agent通信机制", "file_path": "07_多Agent系统/03_Agent通信机制.md", "category": "多Agent系统", "tags": ["通信", "消息传递", "协议"], "difficulty": "intermediate"},
    {"topic": "Multi-Agent框架", "file_path": "07_多Agent系统/04_Multi-Agent框架.md", "category": "多Agent系统", "tags": ["MetaGPT", "ChatDev", "AutoGen"], "difficulty": "intermediate"},
    {"topic": "多Agent应用场景", "file_path": "07_多Agent系统/05_多Agent应用场景.md", "category": "多Agent系统", "tags": ["应用", "软件开发", "数据分析"], "difficulty": "intermediate"},
]


# 概念文档 Prompt（LLM/Agent 领域）
LLM_CONCEPT_PROMPT = """你是一位大语言模型和AI Agent领域的专家，请生成关于「{topic}」的完整教学文档。

请按照以下结构生成文档：

# {topic}

## 1. 概述
简要介绍该主题的核心概念和重要性（200-300字）

## 2. 基本概念
详细解释相关的基本概念和术语，包含必要的数学公式（使用LaTeX $$...$$语法）

## 3. 核心内容
深入讲解主题的核心知识点，配合图示说明

## 4. 代码示例
提供Python代码示例
```python
# 示例代码
```

## 5. 实际应用
举例说明在实际问题中的应用场景

## 6. 小结
总结要点

要求：
1. 使用Markdown格式
2. 数学公式使用 $$...$$ 或 $...$
3. 代码使用 ```python 代码块
4. 内容准确、完整、易懂
5. 适合初学者阅读
6. 总字数控制在2000-3500字
7. 参考 LLM/AI Agent 领域的最新研究和实践

请生成完整的Markdown文档："""


# 算法/技术文档 Prompt
LLM_TECH_PROMPT = """你是一位大语言模型和AI Agent领域的专家，请生成关于「{topic}」的完整技术文档。

请按照以下结构生成文档：

# {topic}

## 1. 技术概述
- 技术定义和核心思想
- 发展历史和里程碑
- 应用场景

## 2. 技术原理
### 2.1 核心机制
详细解释技术的工作原理，包含数学公式

### 2.2 关键技术点
列出关键技术细节

### 2.3 优缺点分析

## 3. 代码实现
```python
# 提供完整的Python/JavaScript代码实现
```

## 4. 实践指南
详细说明如何使用，包括配置参数

## 5. 应用案例
提供1-2个实际应用案例

## 6. 扩展与前沿
介绍相关扩展技术和未来方向

格式要求：
1. Markdown格式
2. LaTeX公式（$$...$$ 或 $...$）
3. ```python 代码块
4. 2500-4000字
5. 参考最新研究和工程实践

请生成完整的Markdown文档："""


def generate_llm_knowledge():
    """批量生成 LLM/Agent 知识文档"""
    db = SessionLocal()
    knowledge_dir = Path(__file__).parent.parent / "knowledge" / "llm"

    print(f"LLM/Agent 知识目录: {knowledge_dir}")
    print(f"共 {len(LLM_KNOWLEDGE_DOCS)} 篇文档待生成\n")

    generated = 0
    skipped = 0
    failed = 0

    for i, doc in enumerate(LLM_KNOWLEDGE_DOCS):
        file_path = knowledge_dir / doc["file_path"]

        if file_path.exists() and file_path.stat().st_size > 100:
            print(f"[{i+1}/{len(LLM_KNOWLEDGE_DOCS)}] 跳过(已存在): {doc['topic']}")
            skipped += 1
            continue

        try:
            print(f"[{i+1}/{len(LLM_KNOWLEDGE_DOCS)}] 生成中: {doc['topic']}...")

            # 判断用哪个模板（技术类用TECH）
            tech_keywords = ["详解", "原理", "实现", "优化", "技术", "框架",
                           "LoRA", "QLoRA", "RAG", "Transformer", "Agent",
                           "Vector", "蒸馏", "部署", "量化", "Multi-Agent",
                           "ReAct", "CoT", "ToT", "Memory", "Tool", "GPT",
                           "HNSW", "ANN", "Embedding"]
            is_tech = any(kw in doc["topic"] for kw in tech_keywords)

            if is_tech:
                prompt = LLM_TECH_PROMPT.format(topic=doc["topic"])
            else:
                prompt = LLM_CONCEPT_PROMPT.format(topic=doc["topic"])

            from app.services.llm_service import llm_service
            content = llm_service.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=8192,
                enable_search=True
            )

            import re
            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
            content = content.strip()

            if len(content) < 500:
                print(f"  内容过短，可能生成失败: {len(content)} 字符")
                failed += 1
                continue

            # 保存到文件系统
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")

            # 保存到数据库
            db_file_path = f"llm/{doc['file_path']}"

            existing = db.query(KnowledgeArticle).filter(
                KnowledgeArticle.file_path == db_file_path
            ).first()

            lines = content.split("\n")
            title = doc["topic"]
            for line in lines:
                if line.startswith("# "):
                    title = line[2:].strip()
                    break

            summary = " ".join(content.split()[:100])[:200]

            if existing:
                existing.title = title
                existing.summary = summary
                existing.content = content[:5000]
                existing.category = doc["category"]
                existing.tags = doc["tags"]
                existing.difficulty = doc["difficulty"]
            else:
                article = KnowledgeArticle(
                    module="llm",
                    title=title,
                    summary=summary,
                    content=content[:5000],
                    file_path=db_file_path,
                    category=doc["category"],
                    tags=doc["tags"],
                    difficulty=doc["difficulty"],
                    is_published=True,
                )
                db.add(article)

            db.commit()
            print(f"  ✓ 完成 ({len(content)} 字符)")
            generated += 1

        except Exception as e:
            print(f"  ✗ 失败: {e}")
            db.rollback()
            failed += 1

    print(f"\n{'='*50}")
    print(f"完成! 生成: {generated}, 跳过: {skipped}, 失败: {failed}")
    print(f"文档保存在: {knowledge_dir}")

    db.close()


if __name__ == "__main__":
    generate_llm_knowledge()
