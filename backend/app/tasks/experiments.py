"""
实验执行相关任务
支持两种模式：
1. Python函数模式 - 直接调用Python函数执行
2. Jupyter Kernel模式 - 通过Jupyter Kernel执行Notebook
"""

import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from arq import create_pool

# 添加项目路径
ROOT_DIR = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))


async def run_python_experiment(ctx, experiment_id: int, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    运行 Python 函数模式的实验
    
    Args:
        ctx: ARQ上下文
        experiment_id: 实验ID
        config: 实验配置
        
    Returns:
        实验结果
    """
    import asyncio
    
    print(f"[Experiment {experiment_id}] Starting Python experiment...")
    
    # 更新实验状态为 running
    await _update_experiment_status(experiment_id, "running")
    
    try:
        # 根据算法类型动态导入对应的执行函数
        algorithm = config.get("algorithm")
        module = config.get("module", "ml")
        
        # 构建执行函数路径
        executor_path = ROOT_DIR / "experiments" / module / f"{algorithm}.py"
        
        if not executor_path.exists():
            raise FileNotFoundError(f"Algorithm executor not found: {executor_path}")
        
        # 动态导入执行模块
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            f"experiment_{experiment_id}", 
            executor_path
        )
        module_obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module_obj)
        
        # 调用执行函数
        if hasattr(module_obj, 'run'):
            # 在后台线程中执行（避免阻塞事件循环）
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,  # 使用默认线程池
                module_obj.run,
                config
            )
        else:
            raise AttributeError(f"Executor module must have a 'run' function")
        
        # 处理结果
        await _save_experiment_result(experiment_id, result)
        await _update_experiment_status(experiment_id, "done", result.get("metrics", {}))
        
        print(f"[Experiment {experiment_id}] Completed successfully")
        return {"status": "done", "experiment_id": experiment_id}
        
    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"[Experiment {experiment_id}] Failed: {error_msg}")
        await _update_experiment_status(experiment_id, "failed", error_message=error_msg)
        return {"status": "failed", "error": str(e)}


async def run_jupyter_experiment(ctx, experiment_id: int, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    运行 Jupyter Kernel 模式的实验
    
    Args:
        ctx: ARQ上下文
        experiment_id: 实验ID
        config: 实验配置，包含 notebook_path
        
    Returns:
        实验结果
    """
    print(f"[Experiment {experiment_id}] Starting Jupyter experiment...")
    
    await _update_experiment_status(experiment_id, "running")
    
    try:
        notebook_path = config.get("notebook_path")
        if not notebook_path:
            raise ValueError("notebook_path is required for Jupyter mode")
        
        nb_path = Path(notebook_path)
        if not nb_path.exists():
            raise FileNotFoundError(f"Notebook not found: {notebook_path}")
        
        # 使用 nbconvert 执行 notebook
        import subprocess
        
        output_dir = ROOT_DIR / "data" / "results" / str(experiment_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / "output.ipynb"
        
        # 构建执行命令
        cmd = [
            "jupyter", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--output", str(output_path),
            str(nb_path)
        ]
        
        # 设置环境变量
        env = os.environ.copy()
        env["EXPERIMENT_ID"] = str(experiment_id)
        env["EXPERIMENT_CONFIG"] = json.dumps(config)
        
        # 执行 notebook
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=config.get("timeout", 3600)
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Notebook execution failed: {result.stderr}")
        
        # 读取输出 notebook
        import nbformat
        with open(output_path, 'r') as f:
            output_nb = nbformat.read(f, as_version=4)
        
        # 提取输出结果
        outputs = []
        for cell in output_nb.cells:
            if cell.cell_type == "code" and cell.outputs:
                outputs.extend(cell.outputs)
        
        # 保存结果
        result_data = {
            "notebook_output": str(output_path),
            "outputs": outputs
        }
        
        await _save_experiment_result(experiment_id, result_data)
        await _update_experiment_status(experiment_id, "done", result_data.get("metrics", {}))
        
        print(f"[Experiment {experiment_id}] Jupyter experiment completed")
        return {"status": "done", "experiment_id": experiment_id}
        
    except subprocess.TimeoutExpired:
        error_msg = "Experiment timeout"
        await _update_experiment_status(experiment_id, "failed", error_message=error_msg)
        return {"status": "failed", "error": error_msg}
        
    except Exception as e:
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"[Experiment {experiment_id}] Failed: {error_msg}")
        await _update_experiment_status(experiment_id, "failed", error_message=error_msg)
        return {"status": "failed", "error": str(e)}


async def generate_knowledge_from_experiment(ctx, experiment_id: int) -> Dict[str, Any]:
    """
    从实验结果生成知识文档
    使用 LLM 分析实验结果并生成知识库文档
    """
    print(f"[Experiment {experiment_id}] Generating knowledge document...")
    
    try:
        # 获取实验信息
        from app.models.database import SessionLocal
        from app.models.db import Experiment
        from app.services.llm_service import llm_service
        
        db = SessionLocal()
        try:
            experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
            if not experiment:
                raise ValueError(f"Experiment {experiment_id} not found")
            
            # 构建提示
            prompt = f"""请根据以下实验信息生成一份知识文档：

实验名称：{experiment.name}
实验模块：{experiment.module}
实验描述：{experiment.description}
实验配置：{json.dumps(experiment.config, ensure_ascii=False, indent=2)}
实验结果：{json.dumps(experiment.metrics, ensure_ascii=False, indent=2)}

请生成一份结构化的知识文档，包括：
1. 实验目的和背景
2. 实验方法和配置
3. 实验结果分析
4. 关键发现和结论
5. 最佳实践建议

使用 Markdown 格式输出。"""
            
            # 调用 LLM 生成文档
            messages = [{"role": "user", "content": prompt}]
            doc_content = llm_service.chat(messages, temperature=0.7)
            
            # 保存文档
            kb_dir = ROOT_DIR / "knowledge" / experiment.module
            kb_dir.mkdir(parents=True, exist_ok=True)
            
            doc_filename = f"{experiment.name.replace(' ', '_')}_exp{experiment_id}.md"
            doc_path = kb_dir / doc_filename
            
            with open(doc_path, 'w', encoding='utf-8') as f:
                f.write(f"# {experiment.name}\n\n")
                f.write(f"**自动生成时间**: {datetime.now().isoformat()}\n\n")
                f.write(f"**关联实验**: #{experiment_id}\n\n")
                f.write("---\n\n")
                f.write(doc_content)
            
            print(f"[Experiment {experiment_id}] Knowledge document saved to {doc_path}")
            return {"status": "done", "document_path": str(doc_path)}
            
        finally:
            db.close()
            
    except Exception as e:
        print(f"[Experiment {experiment_id}] Failed to generate knowledge: {e}")
        return {"status": "failed", "error": str(e)}


async def _update_experiment_status(
    experiment_id: int, 
    status: str, 
    metrics: Dict = None,
    error_message: str = None
):
    """更新实验状态（数据库操作）"""
    from app.models.database import SessionLocal
    from app.models.db import Experiment
    
    db = SessionLocal()
    try:
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if experiment:
            experiment.status = status
            if metrics:
                experiment.metrics = metrics
            if error_message:
                experiment.error_message = error_message
            if status == "running":
                experiment.started_at = datetime.utcnow()
            if status in ("done", "failed"):
                experiment.completed_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


async def _save_experiment_result(experiment_id: int, result: Dict[str, Any]):
    """保存实验结果"""
    from app.models.database import SessionLocal
    from app.models.db import ExperimentResult
    
    db = SessionLocal()
    try:
        # 保存指标
        if "metrics" in result:
            result_entry = ExperimentResult(
                experiment_id=experiment_id,
                result_type="metrics",
                name="experiment_metrics",
                storage_type="inline",
                data=result["metrics"]
            )
            db.add(result_entry)
        
        # 保存可视化数据
        if "visualizations" in result:
            for viz in result["visualizations"]:
                viz_entry = ExperimentResult(
                    experiment_id=experiment_id,
                    result_type="visualization",
                    name=viz.get("name", "unnamed"),
                    storage_type="inline",
                    data=viz
                )
                db.add(viz_entry)
        
        # 保存模型文件路径
        if "model_path" in result:
            model_entry = ExperimentResult(
                experiment_id=experiment_id,
                result_type="model",
                name="trained_model",
                storage_type="file",
                file_path=result["model_path"]
            )
            db.add(model_entry)
        
        db.commit()
    finally:
        db.close()
