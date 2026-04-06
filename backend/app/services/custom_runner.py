"""
自定义实验执行器
支持异步执行用户代码，捕获输出和指标
"""

import ast
import code
import io
import sys
import traceback
import uuid
import json
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Callable
from datetime import datetime
import pandas as pd

# 全局任务存储（实际项目中应使用 Redis 或数据库）
TASKS: Dict[str, Dict[str, Any]] = {}


class CustomExperimentRunner:
    """自定义实验执行器"""

    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id
        self.task_info: Dict[str, Any] = {
            "id": experiment_id,
            "status": "pending",  # pending, running, done, failed
            "created_at": datetime.utcnow().isoformat(),
            "started_at": None,
            "completed_at": None,
            "result": None,
            "error": None,
            "stdout": "",
            "stderr": "",
            "metrics": {},
        }
        TASKS[experiment_id] = self.task_info
        self._thread: Optional[threading.Thread] = None

    def update_status(self, status: str):
        """更新任务状态"""
        self.task_info["status"] = status
        if status == "running":
            self.task_info["started_at"] = datetime.utcnow().isoformat()
        elif status in ("done", "failed"):
            self.task_info["completed_at"] = datetime.utcnow().isoformat()

    def set_result(self, result: Dict[str, Any]):
        """设置结果"""
        self.task_info["result"] = result

    def set_error(self, error: str):
        """设置错误"""
        self.task_info["error"] = error
        self.task_info["status"] = "failed"

    def append_stdout(self, text: str):
        """追加标准输出"""
        self.task_info["stdout"] += text

    def append_stderr(self, text: str):
        """追加错误输出"""
        self.task_info["stderr"] += text

    def set_metrics(self, metrics: Dict[str, float]):
        """设置指标"""
        self.task_info["metrics"] = metrics

    def run_async(self, config: Dict[str, Any]):
        """异步运行实验"""
        self._thread = threading.Thread(target=self._run, args=(config,))
        self._thread.daemon = True
        self._thread.start()

    def _run(self, config: Dict[str, Any]):
        """执行实验"""
        self.update_status("running")

        try:
            # 准备环境 - 仅包含基本模块，不预设任何变量
            local_vars = {
                "__name__": "__custom_experiment__",
                "__experiment_id__": self.experiment_id,
                "pd": pd,
            }

            # 如果有数据集，提供数据文件路径供用户自己加载
            train_path = config.get("train_path")
            test_path = config.get("test_path")
            if train_path:
                local_vars["__train_path__"] = train_path
            if test_path:
                local_vars["__test_path__"] = test_path

            # 执行用户代码
            user_code = config.get("code", "")
            if not user_code:
                raise ValueError("请提供要执行的代码")

            # 重定向输出
            stdout_capture = io.StringIO()
            stderr_capture = io.StringIO()

            old_stdout = sys.stdout
            old_stderr = sys.stderr

            try:
                sys.stdout = stdout_capture
                sys.stderr = stderr_capture

                # 执行代码
                exec(compile(user_code, "<experiment>", "exec"), local_vars)

                # 捕获输出
                self.append_stdout(stdout_capture.getvalue())
                self.append_stderr(stderr_capture.getvalue())

            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            # 提取指标（如果有）
            metrics = {}
            for key in ["accuracy", "precision", "recall", "f1", "mse", "rmse", "mae", "r2", "loss"]:
                if key in local_vars:
                    metrics[key] = float(local_vars[key])

            # 如果有 model 对象，尝试获取指标
            if "model" in local_vars:
                model = local_vars["model"]
                if hasattr(model, "score") and "X_test" in local_vars:
                    try:
                        metrics["model_score"] = float(model.score(local_vars["X_test"], local_vars.get("y_test", [])))
                    except:
                        pass

            self.set_metrics(metrics)
            self.set_result({
                "metrics": metrics,
                "stdout": self.task_info["stdout"],
                "stderr": self.task_info["stderr"],
            })
            self.update_status("done")

        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            self.append_stderr(error_msg)
            self.set_error(error_msg)

    @classmethod
    def get_task(cls, experiment_id: str) -> Optional[Dict[str, Any]]:
        """获取任务信息"""
        return TASKS.get(experiment_id)

    @classmethod
    def create_task(cls, experiment_id: str) -> "CustomExperimentRunner":
        """创建新任务"""
        return cls(experiment_id)


def run_custom_experiment_async(
    experiment_id: str,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    异步运行自定义实验的入口函数

    Args:
        experiment_id: 实验 ID
        config: {
            "code": str,                # 用户代码
            "train_path": str,          # 训练数据路径
            "test_path": str,           # 测试数据路径
            "feature_columns": list,     # 特征列
            "target_column": str,       # 目标列
            "params": dict,            # 额外参数
        }

    Returns:
        {"task_id": str, "status": str}
    """
    runner = CustomExperimentRunner.create_task(experiment_id)
    runner.run_async(config)

    return {
        "task_id": experiment_id,
        "status": "pending",
        "message": "实验已提交，正在运行"
    }


def get_experiment_status(experiment_id: str) -> Dict[str, Any]:
    """
    获取实验状态

    Returns:
        {
            "id": str,
            "status": str,
            "created_at": str,
            "started_at": str,
            "completed_at": str,
            "result": dict,
            "error": str,
            "metrics": dict,
            "stdout": str,
            "stderr": str,
        }
    """
    task = CustomExperimentRunner.get_task(experiment_id)
    if not task:
        return None

    return {
        "id": task["id"],
        "status": task["status"],
        "created_at": task["created_at"],
        "started_at": task["started_at"],
        "completed_at": task["completed_at"],
        "result": task["result"],
        "error": task["error"],
        "metrics": task["metrics"],
        "stdout": task["stdout"],
        "stderr": task["stderr"],
    }
