"""
ARQ 任务队列配置
"""

from arq import create_pool
from arq.connections import RedisSettings

from app.core.config import settings

# Redis 连接配置
redis_settings = RedisSettings.from_dsn(settings.REDIS_URL)

# ARQ 配置
class ArqConfig:
    """ARQ 配置类"""
    redis_settings = redis_settings
    
    # 任务函数列表
    functions = []
    
    # 队列名称
    queue_name = "ailab_tasks"
    
    # 最大并发任务数
    max_jobs = 10
    
    # 任务超时时间（秒）
    job_timeout = 3600  # 1小时
    
    # 任务保留时间（秒）
    keep_result = 3600  # 1小时


async def get_redis_pool():
    """获取 Redis 连接池"""
    return await create_pool(redis_settings)
