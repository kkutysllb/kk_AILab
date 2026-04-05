我将基于RAG评估与优化领域的最新研究和工程实践，为您生成完整的技术文档。

# RAG评估与优化

## 1. 技术概述

### 1.1 技术定义和核心思想

检索增强生成（Retrieval-Augmented Generation，RAG）是一种将大规模语言模型（LLM）与外部知识检索系统相结合的技术架构。RAG的核心思想是：当LLM需要回答用户问题时，首先从外部知识库中检索相关文档或信息片段，然后将这些检索到的上下文与原始问题一起输入给LLM进行生成。这一机制有效解决了纯LLM面临的几个核心问题：知识过时、幻觉产生、领域知识缺乏以及缺乏可验证性。

RAG评估与优化是确保RAG系统质量的关键环节。由于RAG系统涉及多个组件——包括嵌入模型（Embedding Model）、向量数据库（Vector Store）、检索器（Retriever）和生成器（Generator）——评估和优化需要从多个维度进行综合考量。评估的目标是衡量系统输出的准确性、相关性、完整性和可靠性，而优化的目标则是提升这些指标，同时控制计算成本和响应延迟。

### 1.2 发展历史和里程碑

RAG技术的演进可以分为几个重要阶段。2020年，Meta研究团队首次提出了RAG模型架构，将预训练的Dense Retriever与seq2seq生成器相结合，用于开放域问答任务。这一开创性工作证明了将显式知识存储与参数化语言模型结合的有效性。

2022年至2023年间，RAG技术经历了从学术研究到工业应用的重大转变。开发者开始探索使用向量数据库（如Pinecone、Weaviate、Milvus）作为知识存储，结合OpenAI的GPT系列模型构建实用的问答系统。这一时期涌现了大量RAG框架，包括LangChain、LlamaIndex、HayStack等，它们提供了构建RAG流水线的高层抽象。

2023年下半年至2024年，RAG评估框架开始成熟化。RAGAS（Retrieval-Augmented Generation Assessment）框架提出了基于LLM的评估方法，能够同时评估检索质量和生成质量。TruLens、LangSmith等工具也相继推出，为开发者提供了系统化的评估和监控能力。同期，优化技术如混合检索、查询重写、重排序（Reranking）、HyDE等成为提升RAG性能的标准方法。

### 1.3 应用场景

RAG技术在多个领域展现出广泛的应用价值。在企业知识管理方面，RAG系统能够从海量的内部文档、Wiki页面和数据库中检索相关信息，为员工提供精准的知识问答服务。典型的应用包括客服机器人、法律文档检索、财务报告分析等场景。

在医疗健康领域，RAG系统可以整合医学文献、临床指南和病例数据，辅助医生进行诊断决策和文献回顾。在金融领域，RAG被用于整合市场报告、新闻资讯和监管文件，帮助分析师快速获取相关信息并生成研究报告。

此外，RAG在智能教育、法律咨询、产品技术支持等领域也有深入应用。核心价值在于将LLM的语言理解与生成能力与组织机构积累的结构化和非结构化知识相结合，在保证答案可溯源性的同时，提供更准确、更具时效性的服务。

## 2. 技术原理

### 2.1 核心机制

RAG系统的完整工作流程包含四个核心阶段：文档处理与索引构建、查询向量化、语义检索和上下文增强生成。

**文档处理与索引构建**

原始文档首先需要经过分块（Chunking）处理，将长文本切分为适合检索和上下文窗口的短文本片段。分块策略的选择直接影响检索质量和生成效果。常见的分块方法包括：

- 固定长度分块：将文档按预设的token数量进行均匀切分
- 基于语义的分块：根据自然段落或章节边界进行切分
- 递归分块：按层级结构（如句子→段落→章节）递归切分

分块后的文本片段通过嵌入模型转换为高维向量表示，并存储到向量数据库中。设 $\mathbf{d}_i$ 表示第 $i$ 个文档片段的嵌入向量，则索引过程可表示为：

$$\mathcal{I} = \{\mathbf{d}_1, \mathbf{d}_2, \ldots, \mathbf{d}_n\}$$

**查询向量化与检索**

当用户提交查询 $q$ 时，首先将其通过相同的嵌入模型转换为向量 $\mathbf{q}$。然后，计算查询向量与所有文档片段向量的相似度，常用的相似度度量包括余弦相似度和点积：

$$\text{cosine\_similarity}(\mathbf{q}, \mathbf{d}_i) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\| \|\mathbf{d}_i\|}$$

或

$$\text{dot\_product}(\mathbf{q}, \mathbf{d}_i) = \mathbf{q} \cdot \mathbf{d}_i$$

检索器从索引中选取与查询向量最相似的 $k$ 个文档片段：

$$\mathcal{R} = \text{Top}_k(\{\text{similarity}(\mathbf{q}, \mathbf{d}_i) \mid i = 1, \ldots, n\})$$

**上下文增强生成**

将检索到的文档片段作为上下文信息，与原始查询一起构造成完整的提示词（Prompt）。典型的提示词模板为：

```
你是一个专业的问答助手。请根据以下参考信息回答用户的问题。

参考信息：
{retrieved_context}

用户问题：{query}

请基于参考信息给出准确、完整的回答。如果参考信息中没有相关内容，请明确指出。
```

生成模型接收构造好的输入并产生最终回答。整个过程的概率模型可表示为：

$$P(\text{answer} \mid q) = P_{\text{LLM}}(\text{answer} \mid q, \mathcal{R})$$

### 2.2 关键技术点

**混合检索策略**

单一使用向量检索（Semantic Search）可能在某些场景下表现不佳，特别是当需要精确关键词匹配时。混合检索（Hybrid Search）结合了稀疏检索（如BM25）和稠密检索的优点：

$$\text{score}(\mathbf{d}_i) = \alpha \cdot \text{BM25}(q, d_i) + (1-\alpha) \cdot \text{cosine\_similarity}(\mathbf{q}, \mathbf{d}_i)$$

其中 $\alpha$ 是平衡两种检索方式的权重参数。

**查询重写与扩展**

原始用户查询可能存在表述不清、歧义或缺少关键信息的问题。查询重写（Query Rewriting）技术通过LLM对查询进行改写，使其更适合检索。常见的查询重写策略包括：

- 同义词替换
- 查询分解：将复杂查询拆分为多个简单子查询
- 查询扩展：添加相关概念和术语

**重排序（Reranking）**

初步检索返回的候选文档可能包含大量相关但排序不优的结果。重排序模型（如Cross-Encoder）能够对查询-文档对进行更精细的相似度评估：

$$\text{rerank\_score}(q, d_i) = \text{CrossEncoder}([q; d_i])$$

重排序虽然计算成本较高，但能显著提升最终检索结果的质量。

**HyDE（Hypothetical Document Embeddings）**

HyDE是一种创新的检索增强技术，其核心思想是让LLM首先生成一个“假设性答案”，然后将这个假设答案而非原始查询用于向量检索。HyDE假设生成的答案在语义空间中与真实相关文档更为接近，从而提升检索召回率。

**Self-RAG与自适应检索**

Self-RAG是斯坦福大学提出的自适应RAG框架。模型学会了在生成过程中根据需要自主判断是否需要进行检索，以及何时需要检索。这种方法避免了不必要的检索开销，同时确保在需要时能够获取外部知识。

### 2.3 优缺点分析

**优点**

RAG技术具有多方面的显著优势。首先是知识时效性：RAG允许模型访问最新的信息而无需重新训练或微调，这使得系统能够提供具有时效性的答案。其次是答案可溯源性：用户可以查看模型引用的源文档，便于验证和审计。第三是降低幻觉风险：通过将生成内容限制在检索到的上下文中，RAG显著减少了模型产生错误信息或“幻觉”的可能性。第四是成本效益：相比完全的模型微调，RAG提供了一种更经济的方式来扩展模型的知识范围。

**缺点**

然而，RAG系统也存在一些固有的局限性。检索质量依赖嵌入模型和向量数据库的性能，如果知识库构建不当或检索策略不优，会直接影响最终效果。系统延迟较高：完整的RAG流程涉及多次向量计算和网络请求，相比纯生成模型响应时间更长。上下文长度限制也是一个挑战：受制于LLM的上下文窗口大小，能够注入的检索文档数量有限。此外，RAG系统涉及多个组件，架构复杂度和运维成本较高。最后，跨语言场景下，嵌入模型在不同语言上的性能可能存在差异，影响多语言应用的体验。

## 3. 代码实现

以下是一个完整的RAG评估与优化系统实现，涵盖索引构建、检索优化和评估指标计算：

```python
"""
RAG评估与优化系统实现
基于LangChain、RAGAS和多种优化技术
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable
from abc import ABC, abstractmethod
import hashlib
from datetime import datetime

# ============================================================
# 第一部分：数据模型与配置
# ============================================================

@dataclass
class Document:
    """文档数据模型"""
    id: str
    content: str
    metadata: Dict = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    
    @classmethod
    def from_text(cls, text: str, metadata: Optional[Dict] = None) -> "Document":
        """从文本创建文档，自动生成ID"""
        doc_id = hashlib.md5(text.encode()).hexdigest()[:12]
        return cls(id=doc_id, content=text, metadata=metadata or {})


@dataclass
class RetrievalResult:
    """检索结果数据模型"""
    document: Document
    score: float
    rank: int


@dataclass
class RAGEvaluationResult:
    """RAG评估结果数据模型"""
    context_precision: float      # 上下文精确度
    context_recall: float        # 上下文召回率
    faithfulness: float          # 忠实度
    answer_relevancy: float      # 答案相关性
    context_utilization: float    # 上下文利用率
    overall_score: float         # 综合评分
    metrics_details: Dict = field(default_factory=dict)


@dataclass
class RAGConfig:
    """RAG系统配置"""
    # 嵌入配置
    embedding_model: str = "text-embedding-ada-002"
    embedding_dimension: int = 1536
    
    # 检索配置
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.5
    enable_hybrid_search: bool = True
    bm25_weight: float = 0.3
    vector_weight: float = 0.7
    
    # 重排序配置
    enable_reranking: bool = True
    rerank_top_n: int = 3
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # 生成配置
    llm_model: str = "gpt-4"
    max_tokens: int = 1000
    temperature: float = 0.3
    system_prompt: str = "你是一个专业的问答助手。"
    
    # 评估配置
    evaluation_sample_size: int = 100
    evaluation_batch_size: int = 10


# ============================================================
# 第二部分：嵌入与向量存储
# ============================================================

class EmbeddingModel(ABC):
    """嵌入模型抽象基类"""
    
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """将文本嵌入为向量"""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """批量嵌入文本"""
        pass


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI嵌入实现"""
    
    def __init__(self, model: str = "text-embedding-ada-002", dimension: int = 1536):
        self.model = model
        self.dimension = dimension
    
    def embed(self, text: str) -> np.ndarray:
        # 实际使用时调用 OpenAI API
        # response = openai.Embedding.create(input=text, model=self.model)
        # return np.array(response['data'][0]['embedding'])
        raise NotImplementedError("需要配置OpenAI API密钥")
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        # 批量调用 OpenAI API
        raise NotImplementedError("需要配置OpenAI API密钥")


class LocalEmbedding(EmbeddingModel):
    """本地嵌入模型实现（使用Sentence Transformers）"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
        except ImportError:
            raise ImportError("请安装sentence-transformers: pip install sentence-transformers")
    
    def embed(self, text: str) -> np.ndarray:
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return [emb for emb in embeddings]


class VectorStore(ABC):
    """向量存储抽象基类"""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """添加文档到向量存储"""
        pass
    
    @abstractmethod
    def similarity_search(self, query_embedding: np.ndarray, top_k: int) -> List[RetrievalResult]:
        """向量相似度搜索"""
        pass
    
    @abstractmethod
    def delete(self, doc_ids: List[str]) -> None:
        """删除文档"""
        pass


class InMemoryVectorStore(VectorStore):
    """内存向量存储实现"""
    
    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model
        self.documents: Dict[str, Document] = {}
        self.embeddings: List[np.ndarray] = []
        self._index_ready = False
    
    def add_documents(self, documents: List[Document]) -> None:
        """添加文档并计算嵌入向量"""
        for doc in documents:
            if doc.embedding is None:
                doc.embedding = self.embedding_model.embed(doc.content)
            self.documents[doc.id] = doc
            self.embeddings.append(doc.embedding)
        self._index_ready = False
    
    def _build_index(self) -> np.ndarray:
        """构建索引（归一化向量矩阵）"""
        if not self._index_ready:
            self.embedding_matrix = np.array(self.embeddings)
            # L2归一化以支持余弦相似度
            norms = np.linalg.norm(self.embedding_matrix, axis=1, keepdims=True)
            self.embedding_matrix = self.embedding_matrix / (norms + 1e-10)
            self._index_ready = True
        return self.embedding_matrix
    
    def similarity_search(self, query_embedding: np.ndarray, top_k: int) -> List[RetrievalResult]:
        """执行余弦相似度搜索"""
        embedding_matrix = self._build_index()
        
        # 归一化查询向量
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        
        # 计算相似度分数
        similarities = embedding_matrix @ query_norm
        
        # 获取top_k结果
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return [
            RetrievalResult(
                document=self.documents[list(self.documents.keys())[idx]],
                score=float(similarities[idx]),
                rank=rank + 1
            )
            for rank, idx in enumerate(top_indices)
        ]
    
    def delete(self, doc_ids: List[str]) -> None:
        """删除指定文档"""
        for doc_id in doc_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
        self._index_ready = False


# ============================================================
# 第三部分：检索器实现
# ============================================================

class BM25Retriever:
    """BM25稀疏检索器"""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents: Dict[str, str] = {}
        self.doc_lengths: List[int] = []
        self.avg_doc_length: float = 0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.tokenized_docs: List[List[str]] = []
    
    def _tokenize(self, text: str) -> List[str]:
        """简单分词"""
        return text.lower().split()
    
    def _calculate_idf(self, n_docs: int) -> None:
        """计算IDF值"""
        for term, df in self.doc_freqs.items():
            self.idf[term] = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)
    
    def index(self, documents: List[Document]) -> None:
        """构建BM25索引"""
        n_docs = len(documents)
        self.documents = {doc.id: doc.content for doc in documents}
        self.tokenized_docs = [self._tokenize(doc.content) for doc in documents]
        
        # 计算文档长度
        self.doc_lengths = [len(tokens) for tokens in self.tokenized_docs]
        self.avg_doc_length = np.mean(self.doc_lengths)
        
        # 计算文档频率
        for tokens in self.tokenized_docs:
            for term in set(tokens):
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        
        self._calculate_idf(n_docs)
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """执行BM25搜索"""
        query_tokens = self._tokenize(query)
        scores = np.zeros(len(self.documents))
        
        for idx, doc_tokens in enumerate(self.tokenized_docs):
            score = 0.0
            doc_length = self.doc_lengths[idx]
            
            # 计算词频
            tf = {}
            for token in doc_tokens:
                tf[token] = tf.get(token, 0) + 1
            
            # 计算BM25得分
            for term in query_tokens:
                if term in tf:
                    tf_val = tf[term]
                    idf_val = self.idf.get(term, 0)
                    numerator = tf_val * (self.k1 + 1)
                    denominator = tf_val + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
                    score += idf_val * numerator / denominator
            
            scores[idx] = score
        
        # 获取top_k结果
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(list(self.documents.keys())[idx], scores[idx]) for idx in top_indices]


class HybridRetriever:
    """混合检索器（结合向量检索和BM25）"""
    
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: Optional[BM25Retriever] = None,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
    
    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """执行混合搜索"""
        results = {}
        
        # 向量检索
        vector_results = self.vector_store.similarity_search(query_embedding, top_k * 2)
        for result in vector_results:
            results[result.document.id] = {
                'document': result.document,
                'vector_score': result.score,
                'bm25_score': 0.0,
                'final_score': result.score * self.vector_weight
            }
        
        # BM25检索
        if self.bm25_retriever:
            bm25_results = self.bm25_retriever.search(query, top_k * 2)
            if bm25_results:
                max_bm25 = max(score for _, score in bm25_results)
                for doc_id, score in bm25_results:
                    if doc_id in results:
                        results[doc_id]['bm25_score'] = score / max_bm25
                        results[doc_id]['final_score'] += (score / max_bm25) * self.bm25_weight
                    else:
                        results[doc_id] = {
                            'document': self.vector_store.documents.get(doc_id),
                            'vector_score': 0.0,
                            'bm25_score': score / max_bm25,
                            'final_score': (score / max_bm25) * self.bm25_weight
                        }
        
        # 排序并返回top_k结果
        sorted_results = sorted(results.items(), key=lambda x: x[1]['final_score'], reverse=True)[:top_k]
        
        return [
            RetrievalResult(
                document=item['document'],
                score=item['final_score'],
                rank=idx + 1
            )
            for idx, (_, item) in enumerate(sorted_results)
            if item['document'] is not None
        ]


class QueryRewriter:
    """查询重写器"""
    
    def __init__(self, llm_client=None):
        self.llm_client = llm_client
    
    def rewrite(self, query: str, strategy: str = "expand") -> str:
        """
        重写查询
        
        Args:
            query: 原始查询
            strategy: 重写策略
                - "expand": 扩展查询，添加相关概念
                - "decompose": 分解复杂查询
                - "simplify": 简化查询表述
        """
        if strategy == "expand":
            return self._expand_query(query)
        elif strategy == "decompose":
            return self._decompose_query(query)
        elif strategy == "simplify":
            return self._simplify_query(query)
        return query
    
    def _expand_query(self, query: str) -> str:
        """扩展查询，添加同义词和相关概念"""
        # 实际实现中调用LLM进行查询扩展
        # 这里简化处理
        return f"{query}"
    
    def _decompose_query(self, query: str) -> List[str]:
        """分解复杂查询为多个子查询"""
        # 返回子查询列表
        return [query]
    
    def _simplify_query(self, query: str) -> str:
        """简化查询，去除冗余表述"""
        return query.strip()


# ============================================================
# 第四部分：RAG评估指标计算
# ============================================================

class RAGEvaluator:
    """RAG评估器"""
    
    def __init__(
        self,
        llm_client=None,
        embedding_model: Optional[EmbeddingModel] = None
    ):
        self.llm_client = llm_client
        self.embedding_model = embedding_model
    
    def evaluate(
        self,
        query: str,
        answer: str,
        retrieved_contexts: List[str],
        ground_truth: Optional[str] = None
    ) -> RAGEvaluationResult:
        """
        综合评估RAG系统性能
        
        Args:
            query: 用户查询
            answer: 生成的回答
            retrieved_contexts: 检索到的上下文列表
            ground_truth: 标准答案（如果有）
        """
        # 计算上下文精确度
        context_precision = self._calculate_context_precision(query, retrieved_contexts)
        
        # 计算忠实度
        faithfulness = self._calculate_faithfulness(answer, retrieved_contexts)
        
        # 计算答案相关性
        answer_relevancy = self._calculate_answer_relevancy(query, answer)
        
        # 计算上下文召回率（需要ground truth）
        context_recall = None
        if ground_truth:
            context_recall = self._calculate_context_recall(ground_truth, retrieved_contexts)
        
        # 计算上下文利用率
        context_utilization = self._calculate_context_utilization(answer, retrieved_contexts)
        
        # 计算综合评分
        metrics = [
            context_precision,
            faithfulness,
            answer_relevancy,
            context_utilization
        ]
        if context_recall is not None:
            metrics.append(context_recall)
        
        overall_score = np.mean(metrics)
        
        return RAGEvaluationResult(
            context_precision=context_precision,
            context_recall=context_recall or 0.0,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_utilization=context_utilization,
            overall_score=overall_score,
            metrics_details={
                'context_precision_detail': '评估检索结果与查询的相关程度',
                'faithfulness_detail': '评估答案对检索上下文的忠实程度',
                'answer_relevancy_detail': '评估答案对原始问题的相关性',
                'context_utilization_detail': '评估答案对检索上下文的使用程度'
            }
        )
    
    def _calculate_context_precision(self, query: str, contexts: List[str]) -> float:
        """
        计算上下文精确度
        评估每个检索结果与查询的相关程度
        """
        if not contexts:
            return 0.0
        
        precision_scores = []
        for i, ctx in enumerate(contexts):
            # 实际实现中使用LLM评估相关性
            # 这里使用简化的启发式方法
            query_terms = set(query.lower().split())
            ctx_terms = set(ctx.lower().split())
            
            # 计算Jaccard相似度作为近似
            overlap = len(query_terms & ctx_terms)
            jaccard = overlap / len(query_terms | ctx_terms) if (query_terms | ctx_terms) else 0
            
            # 按位置加权（越靠前的结果权重越高）
            position_weight = 1.0 / np.log2(i + 2)
            precision_scores.append(jaccard * position_weight)
        
        return float(np.mean(precision_scores)) if precision_scores else 0.0
    
    def _calculate_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """
        计算忠实度
        评估答案是否忠实于检索到的上下文，没有产生幻觉
        """
        if not answer or not contexts:
            return 0.0
        
        # 实际实现中使用LLM进行细粒度评估
        # 这里使用简化的方法：检查答案中的实体是否出现在上下文中
        
        context_text = " ".join(contexts).lower()
        answer_entities = self._extract_entities(answer)
        
        if not answer_entities:
            return 1.0  # 如果答案没有实体，假定忠实
        
        supported_entities = sum(
            1 for entity in answer_entities 
            if entity.lower() in context_text
        )
        
        return supported_entities / len(answer_entities)
    
    def _extract_entities(self, text: str) -> List[str]:
        """简单的实体提取（实际应使用NER模型）"""
        # 简化实现：提取连续的大写字母词组
        import re
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        return entities
    
    def _calculate_answer_relevancy(self, query: str, answer: str) -> float:
        """
        计算答案相关性
        评估答案是否完整地回答了查询
        """
        if not query or not answer:
            return 0.0
        
        # 提取查询意图关键词
        query_terms = set(query.lower().split())
        
        # 提取答案关键词
        answer_terms = set(answer.lower().split())
        
        # 计算覆盖率
        coverage = len(query_terms & answer_terms) / len(query_terms) if query_terms else 0
        
        # 计算答案长度合理性（既不过短也不过长的答案更可能相关）
        optimal_length = 100  # 假设最优长度
        length_penalty = 1.0 - min(abs(len(answer.split()) - optimal_length) / optimal_length, 1.0)
        
        return 0.7 * coverage + 0.3 * length_penalty
    
    def _calculate_context_recall(self, ground_truth: str, contexts: List[str]) -> float:
        """
        计算上下文召回率
        评估检索到的上下文是否覆盖了标准答案所需的信息
        """
        if not ground_truth or not contexts:
            return 0.0
        
        context_text = " ".join(contexts).lower()
        gt_terms = set(ground_truth.lower().split())
        
        covered = sum(1 for term in gt_terms if term in context_text)
        
        return covered / len(gt_terms) if gt_terms else 0.0
    
    def _calculate_context_utilization(self, answer: str, contexts: List[str]) -> float:
        """
        计算上下文利用率
        评估答案是否充分利用了检索到的上下文信息
        """
        if not answer or not contexts:
            return 0.0
        
        # 计算答案与上下文的词汇重叠度
        context_terms = set()
        for ctx in contexts:
            context_terms.update(ctx.lower().split())
        
        answer_terms = set(answer.lower().split())
        
        overlap = len(answer_terms & context_terms)
        
        return overlap / len(answer_terms) if answer_terms else 0.0


# ============================================================
# 第五部分：完整的RAG系统
# ============================================================

class RAGSystem:
    """完整的RAG系统"""
    
    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        
        # 初始化组件
        self.embedding_model = LocalEmbedding()
        self.vector_store = InMemoryVectorStore(self.embedding_model)
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRetriever(
            self.vector_store,
            self.bm25_retriever,
            self.config.vector_weight,
            self.config.bm25_weight
        )
        self.query_rewriter = QueryRewriter()
        self.evaluator = RAGEvaluator(embedding_model=self.embedding_model)
        
        # 状态管理
        self._is_indexed = False
    
    def index_documents(self, documents: List[Document]) -> None:
        """构建文档索引"""
        # 添加到向量存储
        self.vector_store.add_documents(documents)
        
        # 构建BM25索引
        self.bm25_retriever.index(documents)
        
        self._is_indexed = True
    
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        """执行检索"""
        if not self._is_indexed:
            raise RuntimeError("请先调用 index_documents 构建索引")
        
        top_k = top_k or self.config.retrieval_top_k
        
        # 查询重写
        rewritten_query = self.query_rewriter.rewrite(query)
        
        # 查询向量化
        query_embedding = self.embedding_model.embed(rewritten_query)
        
        # 混合检索
        results = self.hybrid_retriever.search(
            rewritten_query,
            query_embedding,
            top_k
        )
        
        return results
    
    def generate(
        self,
        query: str,
        retrieved_contexts: List[str],
        use_rag: bool = True
    ) -> str:
        """
        生成回答
        
        实际实现中调用LLM API
        """
        if use_rag and retrieved_contexts:
            context_str = "\n\n".join([
                f"[文档 {i+1}]: {ctx}" 
                for i, ctx in enumerate(retrieved_contexts)
            ])
            
            prompt = f"""{self.config.system_prompt}

参考信息：
{context_str}

用户问题：{query}

请基于参考信息给出准确、完整的回答。如果参考信息中没有相关内容，请明确指出。
"""
        else:
            prompt = f"{self.config.system_prompt}\n\n用户问题：{query}"
        
        # 实际调用LLM API
        # response = openai.ChatCompletion.create(
        #     model=self.config.llm_model,
        #     messages=[{"role": "user", "content": prompt}],
        #     max_tokens=self.config.max_tokens,
        #     temperature=self.config.temperature
        # )
        # return response.choices[0].message.content
        
        return "[模拟回答] 请配置LLM API以获取真实回答"
    
    def query(
        self,
        question: str,
        include_evaluation: bool = False,
        ground_truth: Optional[str] = None
    ) -> Dict:
        """
        完整的RAG查询流程
        
        Args:
            question: 用户问题
            include_evaluation: 是否包含评估结果
            ground_truth: 标准答案（用于评估）
        """
        # 检索
        retrieval_results = self.retrieve(question)
        contexts = [result.document.content for result in retrieval_results]
        
        # 生成
        answer = self.generate(question, contexts)
        
        result = {
            'question': question,
            'answer': answer,
            'retrieved_contexts': contexts,
            'retrieval_scores': [r.score for r in retrieval_results]
        }
        
        # 评估
        if include_evaluation:
            eval_result = self.evaluator.evaluate(
                question, answer, contexts, ground_truth
            )
            result['evaluation'] = {
                'context_precision': eval_result.context_precision,
                'faithfulness': eval_result.faithfulness,
                'answer_relevancy': eval_result.answer_relevancy,
                'overall_score': eval_result.overall_score
            }
        
        return result
    
    def evaluate_dataset(
        self,
        test_cases: List[Dict]
    ) -> Dict:
        """
        评估测试数据集
        
        Args:
            test_cases: 测试用例列表，每项包含 question, ground_truth
        """
        results = []
        
        for i, case in enumerate(test_cases):
            result = self.query(
                case['question'],
                include_evaluation=True,
                ground_truth=case.get('ground_truth')
            )
            results.append(result)
            
            if (i + 1) % 10 == 0:
                print(f"已评估 {i + 1}/{len(test_cases)} 个样本")
        
        # 汇总统计
        eval_scores = [r['evaluation']['overall_score'] for r in results if 'evaluation' in r]
        
        summary = {
            'total_samples': len(results),
            'average_score': np.mean(eval_scores) if eval_scores else 0.0,
            'min_score': np.min(eval_scores) if eval_scores else 0.0,
            'max_score': np.max(eval_scores) if eval_scores else 0.0,
            'detailed_results': results
        }
        
        return summary


# ============================================================
# 第六部分：使用示例
# ============================================================

def demo_usage():
    """演示RAG系统的基本用法"""
    
    # 创建配置
    config = RAGConfig(
        retrieval_top_k=5,
        enable_hybrid_search=True,
        vector_weight=0.7,
        bm25_weight=0.3
    )
    
    # 初始化系统
    rag_system = RAGSystem(config)
    
    # 准备文档
    documents = [
        Document.from_text(
            "RAG（检索增强生成）是一种结合检索系统和语言模型的技术。"
            "它可以提高生成内容的准确性和可溯源性。",
            metadata={"source": "tech_wiki", "category": "AI"}
        ),
        Document.from_text(
            "向量数据库用于存储文档的嵌入表示，支持高效的相似度搜索。"
            "常见的向量数据库包括Pinecone、Milvus和Weaviate。",
            metadata={"source": "tech_wiki", "category": "database"}
        ),
        Document.from_text(
            "嵌入模型将文本转换为稠密向量表示。"
            "常用的嵌入模型包括OpenAI的text-embedding-ada-002和开源的sentence-transformers。",
            metadata={"source": "tech_wiki", "category": "embedding"}
        ),
    ]
    
    # 构建索引
    rag_system.index_documents(documents)
    print("索引构建完成")
    
    # 执行查询
    result = rag_system.query(
        "什么是RAG技术？",
        include_evaluation=True
    )
    
    print(f"\n问题：{result['question']}")
    print(f"回答：{result['answer']}")
    print(f"检索得分：{result['retrieval_scores']}")
    
    if 'evaluation' in result:
        print(f"\n评估结果：")
        print(f"  - 上下文精确度：{result['evaluation']['context_precision']:.4f}")
        print(f"  - 忠实度：{result['evaluation']['faithfulness']:.4f}")
        print(f"  - 答案相关性：{result['evaluation']['answer_relevancy']:.4f}")
        print(f"  - 综合评分：{result['evaluation']['overall_score']:.4f}"