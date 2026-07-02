"""
自定义实验执行器
支持异步执行用户代码，捕获输出和指标
"""

import ast
import code
import io
import os
import sys
import traceback
import uuid
import json
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Callable
from datetime import datetime
import pandas as pd
from app.models.database import SessionLocal
from app.models.db import Experiment

# ⚠️ 警告：TASKS 是进程内内存字典，在多 Uvicorn worker / 进程环境下不共享。
#   threading.Thread 在 asyncio 框架中启动后台线程，无法被 await 或异常传播到调用方。
#   生产环境应使用 Redis（ARQ 已集成）替代此实现。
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

    def _sync_to_database(self):
        """同步任务状态到数据库"""
        try:
            db = SessionLocal()
            try:
                exp = db.query(Experiment).filter(Experiment.id == int(self.experiment_id)).first()
                if exp:
                    exp.status = self.task_info["status"]
                    exp.completed_at = datetime.utcnow()
                    if self.task_info["status"] == "done":
                        exp.metrics = self.task_info.get("metrics", {})
                        # 只更新 result 部分，保留其他 config 字段
                        if exp.config is None:
                            exp.config = {}
                        # 从 task_info.result 中获取完整结果（包括 images）
                        task_result = self.task_info.get("result", {})
                        exp.config.setdefault("result", {})
                        exp.config["result"] = {
                            "metrics": task_result.get("metrics", self.task_info.get("metrics", {})),
                            "stdout": task_result.get("stdout", ""),
                            "stderr": task_result.get("stderr", ""),
                            "images": task_result.get("images", []),
                        }
                    else:
                        exp.error_message = self.task_info.get("error", "")
                    db.commit()
            finally:
                db.close()
        except Exception as e:
            print(f"[ERROR] Failed to sync to database: {e}", file=sys.stderr)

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
            import torch
            import torchvision
            import torchvision.transforms as transforms

            # 自适应设备选择: CUDA > MPS > CPU
            if torch.cuda.is_available():
                device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                device = torch.device('mps')
            else:
                device = torch.device('cpu')

            local_vars = {
                "__name__": "__custom_experiment__",
                "__experiment_id__": self.experiment_id,
                "pd": pd,
                "torch": torch,
                "torchvision": torchvision,
                "transforms": transforms,
                "nn": torch.nn,
                "optim": torch.optim,
                "device": device,
                "__device_info__": {
                    "type": device.type,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                    "mps_available": torch.backends.mps.is_available(),
                },
            }

            # 只提供路径，不预设任何数据加载
            # 用户上传的数据集保持原文件名，在 uploads/datasets/ 目录
            local_vars["__upload_dir__"] = str(Path(__file__).parent.parent.parent.parent / "uploads" / "datasets")

            # 如果有预处理后的数据路径，也提供给用户（用于参考）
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
            old_cwd = os.getcwd()

            # matplotlib 图片捕获 - 保存到本地文件
            import matplotlib
            matplotlib.use('Agg')  # 非交互式后端
            import matplotlib.pyplot as plt
            import io as io_module
            import warnings

            # 实验结果输出目录 - 使用 file_name 作为目录名（如果存在）
            output_dir_name = config.get("file_name", self.experiment_id)
            experiment_output_dir = Path(__file__).parent.parent.parent.parent / "uploads" / "experiments" / output_dir_name
            images_dir = experiment_output_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)

            # 过滤 FigureCanvasAgg 非交互式警告
            warnings.filterwarnings('ignore', message='.*FigureCanvasAgg is non-interactive.*')

            # 调试输出（这在重定向之前，会写到 stderr）
            print(f"[DEBUG] _run started for experiment {self.experiment_id}, images_dir: {images_dir}", file=sys.stderr)

            # 保存的图片路径列表
            saved_image_paths = []
            saved_figure_nums = set()
            image_counter = [0]  # 用列表包装以便在闭包中修改

            def save_figure_to_file(fig_num):
                """保存指定编号的 figure 到文件"""
                if fig_num in saved_figure_nums:
                    return
                try:
                    fig_obj = plt.figure(fig_num)
                    fig_obj.canvas.draw()
                    image_path = images_dir / f"figure_{image_counter[0]}.png"
                    fig_obj.savefig(image_path, format='png', bbox_inches='tight', dpi=100)
                    saved_image_paths.append(str(image_path))
                    image_counter[0] += 1
                    saved_figure_nums.add(fig_num)
                except Exception as e:
                    print(f"保存图片失败: {e}", file=sys.stderr)

            def save_all_figures():
                """保存所有已存在的 figure"""
                print(f"[DEBUG] save_all_figures called, fignums: {plt.get_fignums()}", file=sys.stderr)
                for fig_num in plt.get_fignums():
                    save_figure_to_file(fig_num)
                print(f"[DEBUG] saved {len(saved_image_paths)} images", file=sys.stderr)

            # Hook plt.show - 保存所有图后再显示
            original_show = plt.show
            def patched_show(*args, **kwargs):
                save_all_figures()
                original_show(*args, **kwargs)
            plt.show = patched_show

            # Hook plt.savefig - 保存
            original_savefig = plt.savefig
            def patched_savefig(*args, **kwargs):
                fig = plt.gcf()
                save_figure_to_file(fig.number)
                return original_savefig(*args, **kwargs)
            plt.savefig = patched_savefig

            # 保存 stdout 输出到文件
            stdout_file = experiment_output_dir / "output.txt"

            try:
                sys.stdout = stdout_capture
                sys.stderr = stderr_capture

                # 切换到上传目录，这样用户可以用相对文件名如 'USA_Housing.csv'
                os.chdir(local_vars["__upload_dir__"])

                # 执行代码
                exec(compile(user_code, "<experiment>", "exec"), local_vars)

                # 捕获所有 matplotlib 图片
                save_all_figures()

                # 捕获输出并保存到文件
                stdout_content = stdout_capture.getvalue()
                stderr_content = stderr_capture.getvalue()
                stdout_file.write_text(stdout_content, encoding='utf-8')
                if stderr_content:
                    stderr_file = experiment_output_dir / "error.txt"
                    stderr_file.write_text(stderr_content, encoding='utf-8')

                # 追加到 task_info
                self.append_stdout(stdout_content)
                self.append_stderr(stderr_content)

                # 捕获输出
                self.append_stdout(stdout_capture.getvalue())
                self.append_stderr(stderr_capture.getvalue())

            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr
                os.chdir(old_cwd)
                plt.close('all')  # 关闭所有图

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

            # 保存输出到文件
            output_file = experiment_output_dir / "output.txt"
            output_file.write_text(self.task_info["stdout"], encoding='utf-8')
            error_file = experiment_output_dir / "error.txt"
            error_file.write_text(self.task_info["stderr"], encoding='utf-8')

            self.set_metrics(metrics)
            self.set_result({
                "metrics": metrics,
                "stdout": self.task_info["stdout"],
                "stderr": self.task_info["stderr"],
                "images": saved_image_paths,
                "output_dir": str(experiment_output_dir),
            })
            self.update_status("done")

            # 同步到数据库
            self._sync_to_database()

        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
            self.append_stderr(error_msg)
            self.set_error(error_msg)
            # 保存错误输出到文件
            try:
                output_file = experiment_output_dir / "output.txt"
                output_file.write_text(self.task_info["stdout"], encoding='utf-8')
                error_file = experiment_output_dir / "error.txt"
                error_file.write_text(self.task_info["stderr"], encoding='utf-8')
            except:
                pass
            # 同步失败状态到数据库
            self._sync_to_database()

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
    config: Dict[str, Any],
    file_name: Optional[str] = None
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
        file_name: 文件命名前缀（实验名称_实验者_时间戳）

    Returns:
        {"task_id": str, "status": str}
    """
    # 将 file_name 存入 config，供 _run 方法使用
    if file_name:
        config["file_name"] = file_name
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
            "images": list,  # base64 编码的图片列表
        }
    """
    print(f"[DEBUG] get_experiment_status called with id={experiment_id}, TASKS keys: {list(TASKS.keys())}", file=sys.stderr)
    task = CustomExperimentRunner.get_task(experiment_id)
    if not task:
        print(f"[DEBUG] task not found for {experiment_id}", file=sys.stderr)
        return {
            "id": experiment_id,
            "status": "not_found",
            "created_at": None,
            "started_at": None,
            "completed_at": None,
            "result": None,
            "error": "任务不存在",
            "metrics": {},
            "stdout": "",
            "stderr": "",
            "images": [],
        }

    print(f"[DEBUG] task found, status={task['status']}", file=sys.stderr)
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
        "images": task["result"].get("images", []) if task["result"] else [],
    }
