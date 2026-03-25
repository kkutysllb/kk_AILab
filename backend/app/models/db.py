"""
数据库模型定义
包含用户、实验、知识库、学习进度等核心实体
"""

from sqlalchemy import Column, Integer, String, Text, DateTime, Float, JSON, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime

Base = declarative_base()


class User(Base):
    """用户表"""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(100))
    avatar = Column(String(500))  # 头像URL
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
    
    # 学习统计
    total_experiments = Column(Integer, default=0)
    completed_experiments = Column(Integer, default=0)
    total_articles_read = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_login = Column(DateTime)
    
    # 关系
    experiments = relationship("Experiment", back_populates="owner", cascade="all, delete-orphan")
    progress = relationship("UserProgress", back_populates="user", cascade="all, delete-orphan")


class Experiment(Base):
    """实验表 - 扩展版"""
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    module = Column(String(20), nullable=False, index=True)  # ml / dl / rl / llm
    name = Column(String(200), nullable=False)
    description = Column(Text)
    
    # 状态管理
    status = Column(String(20), default="pending", index=True)  # pending / running / paused / done / failed / cancelled
    
    # 关联
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    notebook_path = Column(String(500))  # 关联的Jupyter Notebook
    
    # 配置和结果（JSON存储灵活配置）
    config = Column(JSON, default=dict)  # 实验配置参数
    metrics = Column(JSON, default=dict)  # 结果指标
    result_files = Column(JSON, default=list)  # 结果文件路径列表
    logs = Column(Text)  # 运行日志
    error_message = Column(Text)  # 失败原因
    
    # 执行模式: "python" | "jupyter"
    execution_mode = Column(String(20), default="python")
    
    # 时间戳
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    
    # 关系
    owner = relationship("User", back_populates="experiments")
    config_detail = relationship("ExperimentConfig", back_populates="experiment", uselist=False, cascade="all, delete-orphan")
    results = relationship("ExperimentResult", back_populates="experiment", cascade="all, delete-orphan")


class ExperimentConfig(Base):
    """实验配置表 - 详细配置分离存储"""
    __tablename__ = "experiment_configs"

    id = Column(Integer, primary_key=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), unique=True, nullable=False)
    
    # 算法配置
    algorithm = Column(String(100), nullable=False)  # 算法名称，如 "linear_regression"
    algorithm_version = Column(String(20), default="1.0")
    
    # 数据集配置
    dataset = Column(JSON, default=dict)  # {"name": "iris", "source": "builtin", "params": {...}}
    
    # 超参数
    hyperparameters = Column(JSON, default=dict)  # 算法特定参数
    
    # 训练配置
    training_config = Column(JSON, default=dict)  # epochs, batch_size, learning_rate等
    
    # 可视化配置
    visualization = Column(JSON, default=dict)  # 需要可视化的图表类型
    
    # 环境配置（Jupyter模式）
    kernel_name = Column(String(50))  # Jupyter kernel
    requirements = Column(Text)  # 额外依赖
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # 关系
    experiment = relationship("Experiment", back_populates="config_detail")


class ExperimentResult(Base):
    """实验结果表 - 存储详细结果数据"""
    __tablename__ = "experiment_results"

    id = Column(Integer, primary_key=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    
    # 结果类型: "metrics" | "model" | "visualization" | "log"
    result_type = Column(String(50), nullable=False)
    
    # 结果名称
    name = Column(String(200), nullable=False)
    
    # 存储方式: "inline" | "file"
    storage_type = Column(String(20), default="inline")
    
    # 内联数据（小数据直接存JSON）
    data = Column(JSON)
    
    # 文件路径（大数据存文件）
    file_path = Column(String(500))
    file_size = Column(Integer)  # 字节
    mime_type = Column(String(100))
    
    # 元数据
    meta_info = Column(JSON, default=dict)  # 额外元信息
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # 关系
    experiment = relationship("Experiment", back_populates="results")


class KnowledgeArticle(Base):
    """知识文章表 - 扩展版"""
    __tablename__ = "knowledge_articles"

    id = Column(Integer, primary_key=True, index=True)
    module = Column(String(20), nullable=False, index=True)  # ml / dl / rl / llm
    
    # 内容
    title = Column(String(200), nullable=False)
    summary = Column(Text)  # 摘要（可LLM生成）
    content = Column(Text)  # Markdown内容（可选，大内容存文件）
    file_path = Column(String(500))  # Markdown文件路径
    
    # 分类和标签
    category = Column(String(50), index=True)  # 分类，如 "algorithm", "concept"
    tags = Column(JSON, default=list)
    difficulty = Column(String(20), default="beginner")  # beginner / intermediate / advanced
    
    # 关联
    related_experiments = Column(JSON, default=list)  # 关联实验ID列表
    prerequisites = Column(JSON, default=list)  # 前置知识文章ID
    
    # 统计
    view_count = Column(Integer, default=0)
    like_count = Column(Integer, default=0)
    reading_time = Column(Integer)  # 预计阅读时间（分钟）
    
    # 元数据
    is_published = Column(Boolean, default=True)
    author_id = Column(Integer, ForeignKey("users.id"))
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # 关系
    author = relationship("User")
    vectors = relationship("KnowledgeVector", back_populates="article", cascade="all, delete-orphan")


class KnowledgeVector(Base):
    """知识向量表 - 用于语义搜索"""
    __tablename__ = "knowledge_vectors"

    id = Column(Integer, primary_key=True)
    article_id = Column(Integer, ForeignKey("knowledge_articles.id"), nullable=False)
    
    # 分块信息
    chunk_index = Column(Integer, default=0)
    content = Column(Text, nullable=False)  # 分块文本内容
    
    # 向量存储在Chroma，这里存Chroma文档ID
    chroma_doc_id = Column(String(100), index=True)
    
    # 元数据
    meta_info = Column(JSON, default=dict)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # 关系
    article = relationship("KnowledgeArticle", back_populates="vectors")


class UserProgress(Base):
    """用户学习进度表"""
    __tablename__ = "user_progress"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    module = Column(String(20), nullable=False)
    
    # 当前学习位置
    current_article_id = Column(Integer, ForeignKey("knowledge_articles.id"))
    current_experiment_id = Column(Integer, ForeignKey("experiments.id"))
    
    # 已完成内容
    completed_articles = Column(JSON, default=list)
    completed_experiments = Column(JSON, default=list)
    
    # 学习笔记
    notes = Column(Text)
    
    # 学习统计
    total_study_time = Column(Integer, default=0)  # 学习时长（分钟）
    last_study_at = Column(DateTime)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # 关系
    user = relationship("User", back_populates="progress")
    current_article = relationship("KnowledgeArticle")
    current_experiment = relationship("Experiment")


class SystemConfig(Base):
    """系统配置表 - 动态配置"""
    __tablename__ = "system_configs"

    key = Column(String(100), primary_key=True)
    value = Column(JSON, nullable=False)
    description = Column(Text)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    updated_by = Column(Integer, ForeignKey("users.id"))
