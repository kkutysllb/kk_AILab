"""
ARQ Worker 配置
启动命令: arq app.tasks.worker.WorkerSettings
"""

from arq.connections import RedisSettings

from app.core.config import settings
from app.tasks.experiments import (
    run_python_experiment,
    run_jupyter_experiment,
    generate_knowledge_from_experiment
)

# Redis 配置
redis_settings = RedisSettings.from_dsn(settings.REDIS_URL)


class WorkerSettings:
    """ARQ Worker 配置"""
    
    # Redis 连接
    redis_settings = redis_settings
    
    # 任务函数
    functions = [
        run_python_experiment,
        run_jupyter_experiment,
        generate_knowledge_from_experiment,
    ]
    
    # 队列名称
    queue_name = "ailab_tasks"
    
    # 最大并发任务数
    max_jobs = 5
    
    # 任务超时时间（秒）
    job_timeout = 3600  # 1小时
    
    # 结果保留时间
    keep_result = 3600
    
    # 轮询间隔（秒）
    poll_delay = 1.0
    
    # 任务重试配置
    retry_jobs = True
    max_tries = 3
