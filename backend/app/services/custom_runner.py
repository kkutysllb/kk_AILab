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
            # 准备环境
            local_vars = {
                "__name__": "__custom_experiment__",
                "__experiment_id__": self.experiment_id,
            }

            # 如果有预处理后的数据路径，加载数据
            train_path = config.get("train_path")
            test_path = config.get("test_path")
            feature_columns = config.get("feature_columns", [])
            target_column = config.get("target_column", "")

            if train_path and Path(train_path).exists():
                train_df = pd.read_csv(train_path)
                test_df = pd.read_csv(test_path) if test_path and Path(test_path).exists() else None

                local_vars["train_df"] = train_df
                local_vars["test_df"] = test_df
                local_vars["feature_columns"] = feature_columns
                local_vars["target_column"] = target_column

                # 准备 X_train, y_train, X_test, y_test
                if target_column and target_column in train_df.columns:
                    local_vars["X_train"] = train_df[feature_columns].values if feature_columns else train_df.values
                    local_vars["y_train"] = train_df[target_column].values
                    if test_df is not None and target_column in test_df.columns:
                        local_vars["X_test"] = test_df[feature_columns].values if feature_columns else test_df.values
                        local_vars["y_test"] = test_df[target_column].values
                else:
                    raise ValueError(
                        f"请在步骤2中选择目标列。当前数据集列: {list(train_df.columns)}"
                    )

            # 执行用户代码
            user_code = config.get("code", "")

            # 检查数据是否正确加载
            if config.get("train_path") and "X_train" not in local_vars:
                raise ValueError(
                    "数据加载失败：未设置目标列或目标列不存在于数据集中。"
                    "请在步骤2中选择正确的目标列。"
                )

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
