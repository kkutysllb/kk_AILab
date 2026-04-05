"""
全局配置管理
从项目根目录的 .env 文件加载配置
"""

import os
from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent.parent.parent
ENV_FILE = ROOT_DIR / ".env"


class Settings(BaseSettings):
    """应用配置类"""
    
    # ── LLM 配置 ─────────────────────────────────────────────────────────────
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.minimaxi.com/v1"
    LLM_MODEL: str = "MiniMax-M2.7-highspeed"
    LLM_ENABLE_WEB_SEARCH: bool = True
    
    # ── 数据库配置 ───────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./ailab.db"
    
    # ── Redis 配置 ───────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    
    # ── Chroma 配置 ──────────────────────────────────────────────────────────
    CHROMA_PERSIST_DIRECTORY: str = "./chroma_db"
    
    # ── 认证配置 ─────────────────────────────────────────────────────────────
    SECRET_KEY: str = "your-secret-key-here-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 10080  # 7天
    
    # ── 后端服务配置 ─────────────────────────────────────────────────────────
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8897
    CORS_ORIGINS: str = "*"  # 开发模式允许所有来源
    
    # ── Jupyter 配置 ─────────────────────────────────────────────────────────
    JUPYTER_PORT: int = 8888
    
    # ── 日志配置 ─────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = str(ENV_FILE)
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    @property
    def cors_origin_list(self) -> list[str]:
        """获取 CORS 允许的域名列表"""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",")]
    
    @property
    def database_url_with_root(self) -> str:
        """获取相对于项目根目录的数据库 URL"""
        if self.DATABASE_URL.startswith("sqlite:///./"):
            db_name = self.DATABASE_URL.replace("sqlite:///./", "")
            return f"sqlite:///{ROOT_DIR}/{db_name}"
        return self.DATABASE_URL
    
    @property
    def chroma_persist_path(self) -> Path:
        """获取 Chroma 持久化目录路径"""
        path = Path(self.CHROMA_PERSIST_DIRECTORY)
        if not path.is_absolute():
            path = ROOT_DIR / path
        return path


@lru_cache()
def get_settings() -> Settings:
    """
    获取配置实例（单例模式）
    使用 lru_cache 确保配置只加载一次
    """
    settings = Settings()
    
    # 验证必要的配置
    if not settings.LLM_API_KEY:
        raise ValueError("LLM_API_KEY 未配置，请在 .env 文件中设置")
    
    return settings


# 全局配置对象
settings = get_settings()
