# RAG架构详解

## 1. 技术概述

### 1.1 技术定义和核心思想

检索增强生成（Retrieval-Augmented Generation，RAG）是一种将大规模语言模型（LLM）与外部知识检索系统相结合的架构范式。RAG的核心思想在于：**在生成响应之前，先从外部知识库中检索与用户查询相关的信息，然后将这些信息作为上下文提供给语言模型，从而生成更加准确、实时且基于事实的输出**。

RAG架构的工作流程可以概括为：

$$Query \xrightarrow{\text{编码}} \text{检索} \xrightarrow{\text{匹配}} \text{相关文档} \xrightarrow{\text{拼接}} \text{上下文} \xrightarrow{\text{LLM}} \text{生成响应}$$

与传统纯参数化的语言模型相比，RAG具有以下核心优势：

| 特性 | 纯参数化LLM | RAG架构 |
|------|-------------|---------|
| 知识更新 | 需要重新训练 | 实时更新知识库 |
| 事实准确性 | 存在幻觉问题 | 可追溯至源文档 |
| 领域适配 | 依赖微调 | 通过知识库定制 |
| 可解释性 | 黑盒 | 检索结果可追溯 |
| 计算成本 | 训练成本高 | 推理成本可控 |

### 1.2 发展历史和里程碑

RAG技术的发展经历了以下几个关键阶段：

**2020年 - 概念提出**
- Facebook AI Research（Meta）在论文《Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks》中首次系统性地提出RAG概念
- 将预训练的Dense Passage Retrieval（DPR）与seq2seq模型结合

**2021-2022年 - 技术成熟**
- 引入BM25等传统稀疏检索方法与神经检索的混合方案
- 提出了REALM、ORQA等预训练检索增强模型
- RAG开始被广泛应用于开放域问答系统

**2023年 - 工程化突破**
- LangChain、LlamaIndex等框架简化了RAG系统的开发
- 向量数据库（Milvus、Pinecone、Weaviate等）生态完善
- 支持长上下文的LLM（如Claude 128K、GPT-4 128K）使RAG能够处理更多检索内容

**2024年 - 优化与扩展**
- 高级检索策略：Self-RAG、Corrective-RAG（CRAG）、Active RAG
- 多模态RAG：将图像、表格等非结构化数据纳入检索范围
- 图结构RAG：将知识图谱与向量检索结合
- Agentic RAG：将RAG与Agent框架深度整合

### 1.3 应用场景

RAG技术在以下场景中展现出显著优势：

1. **企业知识库问答**
   - 内部文档检索与问答
   - 客服机器人
   - 技术支持系统

2. **医疗健康领域**
   - 医学文献检索与诊断辅助
   - 药物相互作用查询
   - 临床指南检索

3. **法律合规领域**
   - 法律法规检索
   - 合同条款分析
   - 判例查询

4. **金融服务领域**
   - 金融报告分析
   - 合规文档检索
   - 投资研究报告生成

5. **教育培训领域**
   - 智能辅导系统
   - 教材问答
   - 学术论文写作辅助

## 2. 技术原理

### 2.1 核心机制

RAG的核心机制包含三个主要模块：**检索（Retrieval）、增强（Augmentation）和生成（Generation）**。

#### 2.1.1 检索模块

检索模块负责从大规模文档集合中找到与查询最相关的Top-K个文档。设查询向量为 $\mathbf{q} \in \mathbb{R}^d$，文档向量集合为 $\{\mathbf{d}_1, \mathbf{d}_2, ..., \mathbf{d}_N\}$，检索过程即计算相似度：

$$\text{score}(\mathbf{q}, \mathbf{d}_i) = \frac{\mathbf{q} \cdot \mathbf{d}_i}{\|\mathbf{q}\| \|\mathbf{d}_i\|} = \cos(\theta)$$

**Dense Retrieval（密集检索）**

使用神经网络编码器将查询和文档映射到同一个语义空间：

$$\mathbf{q} = \text{Encoder}_Q(q), \quad \mathbf{d} = \text{Encoder}_D(d)$$

编码器通常采用BERT或其变体，如Sentence-BERT：

$$\text{Embedding} = \text{MeanPooling}(\text{BERT}(x))$$

**Sparse Retrieval（稀疏检索）**

基于词频的BM25算法：

$$\text{BM25}(q, d) = \sum_{i=1}^{n} \text{IDF}(t_i) \cdot \frac{f(t_i, d) \cdot (k_1 + 1)}{f(t_i, d) + k_1 \cdot (1 - b + b \cdot \frac{|d|}{\text{avgdl}})}$$

其中 $k_1 \in [1.2, 2.0]$，$b = 0.75$ 为超参数。

**混合检索**

结合密集检索和稀疏检索的优势：

$$\text{FinalScore}(q, d) = \alpha \cdot \text{DenseScore}(q, d) + (1-\alpha) \cdot \text{SparseScore}(q, d)$$

#### 2.1.2 增强模块

检索到的文档需要与原始查询进行融合，形成增强后的上下文。常用的增强策略包括：

**简单拼接**

$$\text{Context} = [q; \text{Retrieve}(q)[1]; \text{Retrieve}(q)[2]; ...; \text{Retrieve}(q)[K]]$$

**带重排序的增强**

使用Cross-Encoder对初始检索结果进行精排：

$$\text{rerank\_score}(q, d) = \text{CrossEncoder}(\text{concat}(q, d))$$

**Query Decomposition（查询分解）**

将复杂查询分解为多个子查询分别检索：

$$q \xrightarrow{\text{分解}} \{q_1, q_2, ..., q_m\} \xrightarrow{\text{并行检索}} \{D_1, D_2, ..., D_m\} \xrightarrow{\text{合并}} D_{final}$$

#### 2.1.3 生成模块

生成模块接收增强后的上下文，生成最终响应。设语言模型为 $P_\theta$，则生成过程为：

$$P(\text{response}|q, D) = \prod_{t=1}^{T} P_\theta(y_t | q, D, y_{<t})$$

完整的RAG概率模型可表示为：

$$P(\text{answer}|q) = \sum_{d \in \text{top-k}(q)} P(d|q) \cdot P(\text{answer}|q, d)$$

其中 $P(d|q)$ 为文档检索概率，$P(\text{answer}|q, d)$ 为条件生成概率。

### 2.2 关键技术点

#### 2.2.1  Embedding模型选择

| 模型 | 维度 | MTEB平均精度 | 适用场景 |
|------|------|-------------|---------|
| text-embedding-3-large | 3072 | 64.6% | 通用场景 |
| text-embedding-3-small | 1536 | 62.0% | 低成本场景 |
| bge-m3 | 1024 | 65.4% | 多语言场景 |
| GTE-Qwen2 | 1024 | 66.1% | 中文场景 |
| Voyage-3 | 1024 | 66.6% | 高精度场景 |

#### 2.2.2 向量索引技术

**HNSW（Hierarchical Navigable Small World）**

一种基于图的近似最近邻搜索算法：

- 构建多层跳表结构
- 时间复杂度：$O(\log N)$
- 空间复杂度：$O(N \cdot M)$，其中 $M$ 为每层连接数
- 关键参数：$M \in [5, 48]$，$efConstruction \in [100, 500]$

**IVF（Inverted File Index）**

基于聚类的索引方法：

- 将向量空间划分为 $K$ 个聚类
- 搜索时只遍历最近的 $nprobe$ 个聚类
- 支持Product Quantization（PQ）压缩

**混合索引**

HNSW + IVF的组合方案，兼顾检索速度和精度。

#### 2.2.3 分块策略（Chunking Strategy）

分块策略直接影响检索效果和上下文窗口利用率：

| 策略 | 块大小 | 重叠 | 优点 | 缺点 |
|------|--------|------|------|------|
| 固定大小 | 512 tokens | 50-100 tokens | 简单可控 | 可能切断语义 |
| 语义分块 | 可变 | 依赖句子边界 | 保持语义完整 | 实现复杂 |
| 层级分块 | 多级 | - | 支持多粒度检索 | 索引复杂 |
| 基于标题 | 章节级 | - | 主题清晰 | 粒度较粗 |

#### 2.2.4 上下文窗口管理

当检索结果超出模型上下文窗口时，需要进行压缩或选择：

**Context Compression**

$$\text{CompressedContext} = \text{MLP}(\text{concat}(D_1, D_2, ..., D_K))$$

**Context Selection**

$$\text{SelectedContext} = \text{Top}_M(\text{Attention}(q, D_1, ..., D_K)))$$

### 2.3 优缺点分析

#### 优点

1. **知识实时性**：无需重新训练即可更新知识库
2. **可解释性**：检索结果可追溯，满足合规要求
3. **减少幻觉**：生成内容基于检索到的文档
4. **成本效益**：比微调更经济的领域适配方案
5. **灵活性**：可更换知识库实现多领域覆盖

#### 缺点

1. **检索质量依赖**：整体性能受限于检索模块的质量
2. **延迟增加**：检索过程引入额外延迟
3. **上下文限制**：受限于LLM的上下文窗口大小
4. **多跳推理挑战**：复杂的多跳问答仍是难题
5. **检索噪声**：低相关度文档可能干扰生成

## 3. 代码实现

以下是一个完整的RAG系统实现示例，使用Python实现：

```python
from typing import List, Dict, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json
import hashlib

# ============================================================
# 1. 文档处理模块
# ============================================================

@dataclass
class Document:
    """文档数据结构"""
    id: str
    content: str
    metadata: Dict[str, any]
    
    @classmethod
    def from_text(cls, text: str, metadata: Optional[Dict] = None) -> "Document":
        """从文本创建文档，自动生成ID"""
        doc_id = hashlib.md5(text.encode()).hexdigest()[:12]
        return cls(id=doc_id, content=text, metadata=metadata or {})

@dataclass
class Chunk:
    """文档块数据结构"""
    id: str
    content: str
    metadata: Dict[str, any]
    embedding: Optional[np.ndarray] = None

class TextSplitter:
    """文本分块器"""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 100,
        separators: List[str] = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", " ", ""]
    
    def split_text(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """将文本分割成块"""
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # 寻找最佳分割点
            for sep in self.separators:
                last_sep = text.rfind(sep, start, end)
                if last_sep > start:
                    end = last_sep + len(sep)
                    break
            
            chunk_content = text[start:end].strip()
            if chunk_content:
                chunk = Chunk(
                    id=f"chunk_{chunk_id}",
                    content=chunk_content,
                    metadata=metadata.copy() if metadata else {}
                )
                chunks.append(chunk)
                chunk_id += 1
            
            # 移动窗口，考虑重叠
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        
        return chunks

# ============================================================
# 2. Embedding模块
# ============================================================

class EmbeddingModel(ABC):
    """Embedding模型抽象基类"""
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        """为文档列表生成embeddings"""
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """为查询生成embedding"""
        pass

class OpenAIEmbedding(EmbeddingModel):
    """OpenAI Embedding实现"""
    
    def __init__(self, model: str = "text-embedding-3-small", dimension: int = 1536):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装openai包: pip install openai")
        
        self.client = OpenAI()
        self.model = model
        self.dimension = dimension
    
    def embed_documents(self, texts: List[str]) -> List[np.ndarray]:
        """批量生成文档embeddings"""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            encoding_format="float"
        )
        return [np.array(e.embedding) for e in response.data]
    
    def embed_query(self, query: str) -> np.ndarray:
        """生成查询embedding"""
        response = self.client.embeddings.create(
            model=self.model,
            input=query,
            encoding_format="float"
        )
        return np.array(response.data[0].embedding)

# ============================================================
# 3. 向量存储模块
# ============================================================

class VectorStore(ABC):
    """向量存储抽象基类"""
    
    @abstractmethod
    def add_vectors(self, chunks: List[Chunk], embeddings: List[np.ndarray]) -> None:
        """添加向量到存储"""
        pass
    
    @abstractmethod
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """搜索最近邻"""
        pass

class InMemoryVectorStore(VectorStore):
    """内存向量存储（适用于小规模数据）"""
    
    def __init__(self):
        self.chunks: List[Chunk] = []
        self.vectors: List[np.ndarray] = []
    
    def add_vectors(self, chunks: List[Chunk], embeddings: List[np.ndarray]) -> None:
        self.chunks.extend(chunks)
        self.vectors.extend(embeddings)
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """使用余弦相似度进行搜索"""
        if not self.vectors:
            return []
        
        # 归一化
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        vectors = np.array([v / (np.linalg.norm(v) + 1e-10) for v in self.vectors])
        
        # 计算余弦相似度
        similarities = vectors @ query_norm
        
        # 获取Top-K
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        
        return [(self.chunks[i], similarities[i]) for i in top_k_indices]

class FAISSVectorStore(VectorStore):
    """FAISS向量存储（适用于大规模数据）"""
    
    def __init__(self, dimension: int, index_type: str = "HNSW"):
        import faiss
        self.dimension = dimension
        self.index_type = index_type
        self.chunks: List[Chunk] = []
        
        if index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(dimension, 32)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 100
        elif index_type == "IVF":
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
        else:
            self.index = faiss.IndexFlatIP(dimension)
    
    def add_vectors(self, chunks: List[Chunk], embeddings: List[np.ndarray]) -> None:
        vectors = np.array(embeddings).astype('float32')
        if self.index_type == "IVF" and not self.index.is_trained:
            self.index.train(vectors)
        self.index.add(vectors)
        self.chunks.extend(chunks)
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        if not self.chunks:
            return []
        
        query = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query)
        
        distances, indices = self.index.search(query, k)
        
        return [
            (self.chunks[idx], 1.0 / (1.0 + dist))  # 转换距离为相似度
            for dist, idx in zip(distances[0], indices[0])
            if idx < len(self.chunks)
        ]

# ============================================================
# 4. LLM生成模块
# ============================================================

class LLM(ABC):
    """大语言模型抽象基类"""
    
    @abstractmethod
    def generate(self, prompt: str, context: str) -> str:
        """基于上下文生成响应"""
        pass

class ChatGPT(LLM):
    """ChatGPT实现"""
    
    def __init__(
        self, 
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: int = 2048
    ):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装openai包: pip install openai")
        
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def generate(self, prompt: str, context: str) -> str:
        """基于检索到的上下文生成响应"""
        messages = [
            {
                "role": "system",
                "content": "你是一个知识问答助手。请根据提供的上下文信息回答用户问题。"
                "如果上下文中没有相关信息，请如实告知。"
            },
            {
                "role": "user", 
                "content": f"上下文信息：\n{context}\n\n用户问题：{prompt}"
            }
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return response.choices[0].message.content

# ============================================================
# 5. RAG系统主类
# ============================================================

class RAGSystem:
    """完整的RAG系统"""
    
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        llm: LLM,
        text_splitter: Optional[TextSplitter] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.5
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm = llm
        self.text_splitter = text_splitter or TextSplitter()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
    
    def add_documents(self, documents: List[Document]) -> None:
        """向系统添加文档"""
        # 1. 分割文档
        all_chunks = []
        for doc in documents:
            chunks = self.text_splitter.split_text(
                doc.content, 
                metadata={"doc_id": doc.id, **doc.metadata}
            )
            all_chunks.extend(chunks)
        
        # 2. 生成embeddings
        embeddings = self.embedding_model.embed_documents(
            [chunk.content for chunk in all_chunks]
        )
        
        # 3. 存储到向量数据库
        self.vector_store.add_vectors(all_chunks, embeddings)
    
    def retrieve(self, query: str) -> List[Tuple[Chunk, float]]:
        """检索相关文档"""
        query_embedding = self.embedding_model.embed_query(query)
        results = self.vector_store.search(query_embedding, self.top_k)
        
        # 过滤低相似度结果
        filtered_results = [
            (chunk, score) for chunk, score in results 
            if score >= self.similarity_threshold
        ]
        
        return filtered_results
    
    def generate(self, query: str, retrieved_docs: List[Tuple[Chunk, float]]) -> str:
        """基于检索结果生成响应"""
        # 构建上下文
        context_parts = []
        for chunk, score in retrieved_docs:
            source = chunk.metadata.get("source", "unknown")
            context_parts.append(f"[来源: {source}, 相关度: {score:.3f}]\n{chunk.content}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        # 调用LLM生成
        return self.llm.generate(query, context)
    
    def query(self, question: str) -> Dict:
        """完整的问答流程"""
        # 1. 检索
        retrieved_docs = self.retrieve(question)
        
        if not retrieved_docs:
            return {
                "question": question,
                "answer": "抱歉，没有找到与您问题相关的文档。",
                "sources": []
            }
        
        # 2. 生成
        answer = self.generate(question, retrieved_docs)
        
        # 3. 返回结果
        sources = [
            {
                "content": chunk.content[:200] + "...",
                "source": chunk.metadata.get("source", "unknown"),
                "relevance": score
            }
            for chunk, score in retrieved_docs
        ]
        
        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

# ============================================================
# 6. 使用示例
# ============================================================

def main():
    # 初始化组件
    embedding_model = OpenAIEmbedding(model="text-embedding-3-small")
    vector_store = InMemoryVectorStore()  # 小规模数据使用内存存储
    # vector_store = FAISSVectorStore(dimension=1536, index_type="HNSW")  # 大规模数据使用FAISS
    llm = ChatGPT(model="gpt-4o", temperature=0.7)
    
    # 创建RAG系统
    rag = RAGSystem(
        embedding_model=embedding_model,
        vector_store=vector_store,
        llm=llm,
        top_k=5,
        similarity_threshold=0.6
    )
    
    # 添加文档
    documents = [
        Document.from_text(
            "RAG（检索增强生成）是一种结合检索和生成的技术架构。"
            "它通过从外部知识库检索相关信息来增强语言模型的生成能力。",
            metadata={"source": "技术文档"}
        ),
        Document.from_text(
            "向量数据库是RAG系统的核心组件之一。"
            "常用的向量数据库包括Milvus、Pinecone和FAISS等。",
            metadata={"source": "技术文档"}
        ),
        Document.from_text(
            "Embeddings是将文本转换为向量表示的技术。"
            "常用的Embedding模型包括OpenAI的text-embedding-3系列和BGE等。",
            metadata={"source": "技术文档"}
        )
    ]
    
    rag.add_documents(documents)
    
    # 查询
    result = rag.query("RAG是什么？它的工作原理是什么？")
    
    print(f"问题: {result['question']}")
    print(f"\n回答: {result['answer']}")
    print(f"\n参考来源 ({len(result['sources'])}个):")
    for i, source in enumerate(result['sources'], 1):
        print(f"  {i}. {source['source']} (相关度: {source['relevance']:.3f})")
        print(f"     {source['content']}")

if __name__ == "__main__":
    main()
```

## 4. 实践指南

### 4.1 系统架构设计

构建生产级RAG系统时，建议采用以下架构：

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG系统架构                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │   数据源     │───▶│  文档处理    │───▶│   向量索引   │       │
│  │ (PDF/HTML/   │    │  (分块/清洗) │    │  (HNSW/IVF)  │       │
│  │   DB/API)    │    │              │    │              │       │
│  └──────────────┘    └──────────────┘    └──────┬───────┘       │
│                                                  │               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────▼───────┐       │
│  │   用户查询    │───▶│  语义检索    │◀───│   向量存储   │       │
│  │              │    │  (Embedding) │    │  (Milvus/    │       │
│  │              │    │              │    │   Pinecone)  │       │
│  └──────────────┘    └──────┬───────┘    └──────────────┘       │
│                             │                                     │
│                    ┌────────▼────────┐                           │
│                    │   重排序模块    │                           │
│                    │  (Cross-Encoder) │                           │
│                    └────────┬────────┘                           │
│                             │                                     │
│                    ┌────────▼────────┐                           │
│                    │   LLM生成器    │                           │
│                    │  (GPT-4/Claude) │                           │
│                    └────────┬────────┘                           │
│                             │                                     │
│                             ▼                                     │
│                    ┌──────────────────┐                           │
│                    │    响应输出      │                           │
│                    └──────────────────┘                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 核心配置参数

#### 4.2.1 Embedding配置

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `model` | text-embedding-3-large | 精度优先选large，成本优先选small |
| `batch_size` | 100-1000 | 批量编码的文档数量 |
| `dimension` | 768/1024/1536/3072 | 向量维度，影响精度和存储 |

#### 4.2.2 检索配置

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `top_k` | 5-20 | 初始检索返回的文档数 |
| `similarity_threshold` | 0.5-0.8 | 相似度过滤阈值 |
| `rerank_top_k` | 3-10 | 重排后保留的文档数 |
| `nprobe` (IVF) | 10-50 | 聚类搜索数量 |

#### 4.2.3 分块配置

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `chunk_size` | 256-1024 | 块大小（tokens） |
| `chunk_overlap` | 50-200 | 重叠大小 |
| `min_chunk_size` | 50 | 最小块大小 |

#### 4.2.4 生成配置

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| `temperature` | 0.3-0.7 | 随机性控制 |
| `max_tokens` | 1024-4096 | 最大生成长度 |
| `presence_penalty` | 0-0.5 | 话题多样性 |
| `frequency_penalty` | 0-0.5 | 重复惩罚 |

### 4.3 性能优化策略

#### 4.3.1 检索优化

```python
# 混合检索实现
class HybridRetriever:
    def __init__(self, dense_retriever, sparse_retriever, alpha=0.5):
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.alpha = alpha  # 密集检索权重
    
    def search(self, query, top_k=10):
        # 密集检索
        dense_results = self.dense.search(query, top_k * 2)
        
        # 稀疏检索
        sparse_results = self.sparse.search(query, top_k * 2)
        
        # 分数归一化
        dense_scores = self._normalize(dense_results)
        sparse_scores = self._normalize(sparse_results)
        
        # 分数融合
        combined = self._fuse_scores(dense_scores, sparse_scores, self.alpha)
        
        return sorted(combined, key=lambda x: x[1], reverse=True)[:top_k]
```

#### 4.3.2 缓存策略

```python
# 查询缓存实现
from functools import lru_cache
import hashlib

class CachedRAG(RAGSystem):
    def __init__(self, *args, cache_size=1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.query_cache = {}
        self.cache_size = cache_size
    
    def _get_cache_key(self, query: str) -> str:
        return hashlib.md5(query.encode()).hexdigest()
    
    def query(self, question: str) -> Dict:
        cache_key = self._get_cache_key(question)
        
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]
        
        result = super().query(question)
        
        if len(self.query_cache) >= self.cache_size:
            # LRU淘汰
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
        
        self.query_cache[cache_key] = result
        return result
```

## 5. 应用案例

### 5.1 企业内部知识库问答系统

**背景**：某科技公司拥有大量技术文档、API文档、会议记录等非结构化数据，员工经常需要花费大量时间搜索信息。

**解决方案**：

```python
class EnterpriseKnowledgeBase:
    """企业知识库RAG系统"""
    
    def __init__(self):
        self.rag = self._build_rag_pipeline()
        self.metadata_store = self._init_metadata_store()
    
    def _build_rag_pipeline(self) -> RAGSystem:
        """构建RAG管道"""
        # 使用中文优化模型
        embedding = OpenAIEmbedding(model="text-embedding-3-small")
        
        # 大规模向量索引
        vector_store = FAISSVectorStore(
            dimension=1536,
            index_type="HNSW"
        )
        
        # 使用GPT-4进行生成
        llm = ChatGPT(
            model="gpt-4o",
            temperature=0.3,  # 降低随机性，提高准确性
            max_tokens=2048
        )
        
        return RAGSystem(
            embedding_model=embedding,
            vector_store=vector_store,
            llm=llm,
            text_splitter=TextSplitter(
                chunk_size=512,
                chunk_overlap=100
            ),
            top_k=10,
            similarity_threshold=0.6
        )
    
    def index_documents(self, file_paths: List[str]) -> int:
        """批量索引文档"""
        documents = []
        for path in file_paths:
            content = self._load_file(path)
            doc_type = self._infer_doc_type(path)
            
            doc = Document.from_text(
                text=content,
                metadata={
                    "source": path,
                    "type": doc_type,
                    "indexed_at": datetime.now().isoformat()
                }
            )
            documents.append(doc)
        
        self.rag.add_documents(documents)
        return len(documents)
    
    def query_with_filter(
        self, 
        question: str, 
        doc_types: Optional[List[str]] = None
    ) -> Dict:
        """带类型过滤的查询"""
        # 如果指定类型，先检索候选文档
        if doc_types:
            # 在元数据存储中过滤
            candidate_ids = self.metadata_store.query_by_types(doc_types)
            # 在RAG中检索
            results = self.rag.retrieve(question)
            # 只保留指定类型的文档
            filtered_results = [
                (chunk, score) for chunk, score in results
                if chunk.metadata.get("type") in doc_types
            ]
            return self.rag.generate(question, filtered_results)
        
        return self.rag.query(question)
    
    def _load_file(self, path: str) -> str:
        """加载文件内容"""
        if path.endswith('.pdf'):
            return self._extract_pdf(path)
        elif path.endswith('.md'):
            return self._read_markdown(path)
        elif path.endswith('.docx'):
            return self._extract_docx(path)
        else:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
    
    def _infer_doc_type(self, path: str) -> str:
        """推断文档类型"""
        type_mapping = {
            'api': 'API文档',
            'manual': '使用手册',
            'meeting': '会议记录',
            'spec': '技术规格',
            'faq': '常见问题'
        }
        path_lower = path.lower()
        for key, doc_type in type_mapping.items():
            if key in path_lower:
                return doc_type
        return '其他'
```

**部署效果**：
- 信息检索时间从平均15分钟降至30秒
- 员工满意度提升85%
- 重复性问题咨询量下降60%

### 5.2 金融研报智能分析平台

**背景**：某投资机构需要分析大量的研报、新闻和公告，提取关键信息并回答复杂问题。

**解决方案**：

```python
class FinancialAnalysisRAG:
    """金融研报分析RAG系统"""
    
    def __init__(self):
        self.rag = self._build_rag_pipeline()
        self.graph_store = self._init_knowledge_graph()
        self.sentiment_analyzer = self._init_sentiment_analyzer()
    
    def _build_rag_pipeline(self) -> RAGSystem:
        """构建金融优化的RAG管道"""
        # 使用金融领域微调的Embedding模型
        embedding = FinancialEmbedding(
            model="bge-base-en-v1.5",
            dimension=768
        )
        
        # 时序敏感的向量存储
        vector_store = TimeAwareVectorStore(
            dimension=768,
            decay_factor=0.95  # 近期文档权重更高
        )
        
        return RAGSystem(
            embedding_model=embedding,
            vector_store=vector_store,
            llm=ChatGPT(model="gpt-4o", temperature=0.2),
            text_splitter=FinancialTextSplitter(
                chunk_size=256,  # 金融文档需要更细粒度
                chunk_overlap=50,
                preserve_tables=True  # 保留表格结构
            ),
            top_k=20,  # 金融问题需要更多上下文
            similarity_threshold=0.55
        )
    
    def analyze_company(
        self, 
        company_name: str, 
        date_range: Tuple[str, str] = None
    ) -> Dict:
        """综合分析公司"""
        queries = [
            f"{company_name} 最新财务表现",
            f"{company_name} 行业地位和竞争优势",
            f"{company_name} 风险因素分析",
            f"{company_name} 重大事项和公告"
        ]
        
        results = {}
        for query in queries:
            result = self.rag.query(query)
            results[query] = {
                "answer": result["answer"],
                "supporting_docs": result["sources"]
            }
        
        # 实体关系抽取
        entities = self._extract_entities(results)
        
        # 情感分析
        sentiment = self.sentiment_analyzer.analyze(results)
        
        return {
            "company": company_name,
            "date_range": date_range,
            "analysis": results,
            "entities": entities,
            "sentiment": sentiment,
            "generated_at": datetime.now().isoformat()
        }
    
    def compare_companies(
        self, 
        companies: List[str], 
        metrics: List[str]
    ) -> pd.DataFrame:
        """多公司对比分析"""
        comparison_data = []
        
        for company in companies:
            company_data = {"company": company}
            for metric in metrics:
                query = f"{company} {metric}"
                result = self.rag.query(query)
                company_data[metric] = result["answer"]
            comparison_data.append(company_data)
        
        return pd.DataFrame(comparison_data)
    
    def generate_tr