"""
Chroma 向量数据库服务
用于知识库的语义搜索
"""

import hashlib
from typing import List, Dict, Optional
from pathlib import Path

import chromadb

from app.core.config import settings


class VectorStore:
    """向量数据库服务类"""
    
    _instance = None
    
    def __new__(cls):
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._initialized = True
        self.client = None
        self.collection = None
        self._init_chroma()
    
    def _init_chroma(self):
        """初始化 Chroma 客户端"""
        persist_dir = settings.chroma_persist_path
        persist_dir.mkdir(parents=True, exist_ok=True)

        # 使用新版 API - PersistentClient
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name="knowledge_base",
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict] = None,
        embedding: Optional[List[float]] = None
    ) -> str:
        """
        添加文档到向量库
        
        Args:
            doc_id: 文档唯一ID
            content: 文档内容
            metadata: 元数据
            embedding: 预计算的向量（可选）
            
        Returns:
            文档ID
        """
        # 如果没有提供embedding，Chroma会自动使用默认模型计算
        self.collection.add(
            ids=[doc_id],
            documents=[content],
            metadatas=[metadata or {}],
            embeddings=[embedding] if embedding else None
        )
        return doc_id
    
    def add_documents(
        self,
        documents: List[Dict]
    ) -> List[str]:
        """
        批量添加文档
        
        Args:
            documents: 文档列表，每个文档包含 id, content, metadata
            
        Returns:
            文档ID列表
        """
        ids = [doc["id"] for doc in documents]
        contents = [doc["content"] for doc in documents]
        metadatas = [doc.get("metadata", {}) for doc in documents]
        embeddings = [doc.get("embedding") for doc in documents]
        
        # 过滤掉None的embeddings
        has_embeddings = all(e is not None for e in embeddings)
        
        self.collection.add(
            ids=ids,
            documents=contents,
            metadatas=metadatas,
            embeddings=embeddings if has_embeddings else None
        )
        return ids
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_dict: Optional[Dict] = None
    ) -> List[Dict]:
        """
        语义搜索
        
        Args:
            query: 搜索查询
            n_results: 返回结果数量
            filter_dict: 过滤条件
            
        Returns:
            搜索结果列表
        """
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=filter_dict
        )
        
        # 格式化结果
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if "distances" in results else None
            })
        
        return formatted_results
    
    def delete_document(self, doc_id: str):
        """删除文档"""
        self.collection.delete(ids=[doc_id])
    
    def get_document(self, doc_id: str) -> Optional[Dict]:
        """获取指定文档"""
        result = self.collection.get(ids=[doc_id])
        if result["ids"]:
            return {
                "id": result["ids"][0],
                "content": result["documents"][0],
                "metadata": result["metadatas"][0]
            }
        return None
    
    def update_document(
        self,
        doc_id: str,
        content: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """更新文档"""
        update_data = {}
        if content:
            update_data["documents"] = [content]
        if metadata:
            update_data["metadatas"] = [metadata]
        
        self.collection.update(
            ids=[doc_id],
            **update_data
        )
    
    def count(self) -> int:
        """获取文档总数"""
        return self.collection.count()
    
    def persist(self):
        """持久化数据到磁盘"""
        # Chroma 会自动持久化，但这里提供显式调用接口
        pass


# 全局向量存储实例
vector_store = VectorStore()


def init_chroma():
    """初始化 Chroma（在应用启动时调用）"""
    # 触发单例初始化
    _ = vector_store
    print(f"✅ Chroma initialized at {settings.chroma_persist_path}")
