from datetime import datetime
from pydantic import BaseModel
from typing import Optional, Any, Dict
import shutil
import uuid
import sys
import subprocess
import json
import re
import io
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.db import Experiment, KnowledgeArticle
from app.core.auth import get_current_user
from app.core.response import success_response, error_response
from app.services.ml_runner import run_ml_algorithm
from app.services.llm_service import LLMService
from app.services.pgm_runner import pgm_runner
from app.services.preprocessing import preprocess_dataset
from app.services.custom_runner import run_custom_experiment_async, get_experiment_status

router = APIRouter()

MODULE = "ml"

UPLOAD_DIR = Path(__file__).parent.parent.parent.parent / "uploads"
CODE_DIR = UPLOAD_DIR.parent / "codes"
ALLOWED_SCRIPT_PREFIX = str(CODE_DIR.resolve())


def load_ml_templates():
    """加载 ML 实验模板配置"""
    # backend/app/api/ml.py -> backend/config/ml_templates.json
    config_path = Path(__file__).parent.parent.parent / "config" / "ml_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ── 请求模型 ──────────────────────────────────────────────────────────────────

class CreateExperimentRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    algorithm: str
    execution_mode: Optional[str] = "python"
    config: Optional[dict[str, Any]] = {}


class CreateCustomExperimentRequest(BaseModel):
    """创建自定义实验请求"""
    name: str                              # 实验名称
    description: Optional[str] = ""         # 实验描述
    experimenter: Optional[str] = ""        # 实验者
    # 数据集
    dataset_path: Optional[str] = ""        # 数据集路径（选择预设或上传后的路径）
    target_column: str = ""                 # 目标列
    # 预处理
    missing_strategy: Optional[str] = "mean" # 缺失值处理策略
    fill_value: Optional[float] = None      # 常量填充值
    normalize_method: Optional[str] = "standard"  # 标准化方法
    test_size: Optional[float] = 0.2        # 测试集比例
    # 代码
    code: str = ""                          # 用户代码
    # 参数
    params: Optional[dict[str, Any]] = {}    # 额外参数


# ── 上传端点 ──────────────────────────────────────────────────────────────────

@router.post("/upload/dataset")
async def upload_dataset(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    dest = UPLOAD_DIR / "datasets" / f"{uuid.uuid4().hex}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    import pandas as pd
    df = pd.read_csv(dest, nrows=5)
    return success_response(data={
        "path": str(dest),
        "columns": df.columns.tolist(),
        "preview": df.head(3).to_dict(),
    })


@router.post("/upload/script")
async def upload_script(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    dest = UPLOAD_DIR / "scripts" / f"{uuid.uuid4().hex}.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return success_response(data={"path": str(dest), "filename": file.filename})


@router.post("/upload/dataset-multi")
async def upload_dataset_multi(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    """支持多格式的数据集上传（CSV, JSON, Excel）"""
    import pandas as pd

    # 保持原始文件名
    original_name = file.filename
    suffix = Path(original_name).suffix.lower()
    dest = UPLOAD_DIR / "datasets" / original_name
    dest.parent.mkdir(parents=True, exist_ok=True)

    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    # 根据格式读取预览
    try:
        if suffix == ".csv":
            df = pd.read_csv(dest, nrows=5)
        elif suffix == ".json":
            df = pd.read_json(dest, nrows=5)
        elif suffix in (".xls", ".xlsx"):
            df = pd.read_excel(dest, nrows=5)
        else:
            raise ValueError(f"不支持的格式: {suffix}")

        return success_response(data={
            "path": str(dest),
            "filename": file.filename,
            "columns": df.columns.tolist(),
            "preview": df.head(3).to_dict(),
            "total_rows": len(pd.read_csv(dest)) if suffix == ".csv" else "unknown",
        })
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"文件读取失败: {str(e)}")


# ── 端点 ──────────────────────────────────────────────────────────────────────

@router.get("/overview")
def overview():
    return success_response(data={
        "module": MODULE,
        "title": "机器学习",
        "sections": ["知识点讲解", "知识库构建", "实验环境搭建", "实验结果分析"],
        "topics": [
            "线性回归", "逻辑回归", "决策树", "随机森林",
            "SVM", "KNN", "朴素贝叶斯", "聚类算法", "降维算法"
        ]
    })


@router.get("/knowledge")
def list_knowledge(db: Session = Depends(get_db)):
    articles = db.query(KnowledgeArticle).filter(KnowledgeArticle.module == MODULE).all()
    return success_response(data=[
        {"id": a.id, "title": a.title, "file_path": a.file_path, "tags": a.tags or [], "difficulty": a.difficulty}
        for a in articles
    ])


@router.get("/experiments")
def list_experiments(current_user=Depends(get_current_user), db: Session = Depends(get_db)):
    exps = db.query(Experiment).filter(
        Experiment.module == MODULE,
        Experiment.owner_id == current_user.id,
    ).order_by(Experiment.created_at.desc()).all()

    result = []
    for e in exps:
        exp_status = e.status
        exp_metrics = e.metrics

        # 对于 running 状态的实验，检查内存中的实际状态
        if e.status == "running" and e.execution_mode == "custom":
            task_status = get_experiment_status(str(e.id))
            if task_status and task_status["status"] in ("done", "failed"):
                # 同步到数据库
                e.status = task_status["status"]
                e.completed_at = datetime.utcnow()
                if task_status["status"] == "done":
                    e.metrics = task_status.get("metrics", {})
                    e.config = {**(e.config or {}), "result": {
                        "metrics": task_status.get("metrics", {}),
                        "stdout": task_status.get("stdout", ""),
                        "stderr": task_status.get("stderr", ""),
                    }}
                else:
                    e.error_message = task_status.get("error", "")
                db.commit()
                exp_status = e.status
                exp_metrics = e.metrics

        result.append({
            "id": e.id, "module": e.module, "name": e.name,
            "description": e.description, "status": exp_status,
            "execution_mode": e.execution_mode, "config": e.config,
            "metrics": exp_metrics,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        })

    return success_response(data=result)


@router.post("/experiments")
def create_experiment(
    req: CreateExperimentRequest,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = Experiment(
        module=MODULE,
        name=req.name,
        description=req.description,
        execution_mode=req.execution_mode,
        config={"algorithm": req.algorithm, **(req.config or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return success_response(data={"id": exp.id, "name": exp.name, "status": exp.status})


@router.post("/experiments/{exp_id}/run")
def run_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.status == "running":
        raise HTTPException(status_code=400, detail="实验正在运行中")

    # 更新状态为运行中
    exp.status = "running"
    exp.started_at = datetime.utcnow()
    db.commit()

    try:
        if exp.execution_mode == "script":
            script_path = (exp.config or {}).get("script_path")
            if not script_path or not Path(script_path).exists():
                raise ValueError("脚本文件不存在")

            # 安全校验：只允许执行 codes/ 目录下的脚本
            allowed_dir = CODE_DIR.resolve()
            resolved_path = Path(script_path).resolve()
            if not str(resolved_path).startswith(str(allowed_dir)):
                raise ValueError("不允许执行该路径的脚本")

            # 构建命令
            cmd = [sys.executable, script_path]

            # 如果有数据集路径，通过命令行参数传递
            dataset_path = (exp.config or {}).get("dataset_path")
            if dataset_path:
                cmd.extend(["--dataset", dataset_path])

            timeout = (exp.config or {}).get("timeout", settings.ML_TIMEOUT)
            proc = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=timeout
            )

            # 脚本模式也生成图表数据
            algorithm = (exp.config or {}).get("algorithm", "")
            if algorithm:
                # 使用相同的配置运行算法生成图表数据
                algo_config = {k: v for k, v in (exp.config or {}).items() if k not in ["algorithm", "script_path", "execution_mode"]}
                try:
                    result = run_ml_algorithm(algorithm, algo_config)
                    # 合并脚本输出和算法结果
                    exp.status = "done"
                    exp.metrics = result["metrics"]
                    exp.config = {**(exp.config or {}), "result": {
                        "metrics": result["metrics"],
                        "visualization": result["visualization"],
                        "model_info": {
                            "stdout": proc.stdout,
                            "stderr": proc.stderr,
                            **result["model_info"]
                        },
                        "analysis_data": result.get("analysis_data"),
                    }}
                    exp.completed_at = datetime.utcnow()
                    db.commit()
                    db.refresh(exp)
                    return success_response(data={
                        "id": exp.id, "status": "done",
                        "metrics": result["metrics"],
                        "visualization": result["visualization"],
                        "model_info": {
                            "stdout": proc.stdout,
                            "stderr": proc.stderr,
                            **result["model_info"]
                        },
                        "analysis_data": result.get("analysis_data"),
                    })
                except Exception as e:
                    # 如果算法运行失败，至少保存脚本输出
                    print(f"算法运行失败: {e}")

            # 如果没有算法或算法失败，只保存脚本输出
            exp.status = "done"
            exp.metrics = {}
            exp.config = {**(exp.config or {}), "result": {
                "metrics": {},
                "visualization": None,
                "model_info": {"stdout": proc.stdout, "stderr": proc.stderr},
            }}
            exp.completed_at = datetime.utcnow()
            db.commit()
            db.refresh(exp)
            return success_response(data={
                "id": exp.id, "status": "done",
                "metrics": {},
                "visualization": None,
                "model_info": {"stdout": proc.stdout, "stderr": proc.stderr},
            })

        algorithm = (exp.config or {}).get("algorithm", "")
        algo_config = {k: v for k, v in (exp.config or {}).items() if k != "algorithm"}
        result = run_ml_algorithm(algorithm, algo_config)

        # 保存结果
        exp.status = "done"
        exp.metrics = result["metrics"]
        exp.config = {**(exp.config or {}), "result": result}
        exp.completed_at = datetime.utcnow()
        db.commit()
        db.refresh(exp)

        return success_response(data={
            "id": exp.id,
            "status": "done",
            "metrics": result["metrics"],
            "visualization": result["visualization"],
            "model_info": result["model_info"],
            "analysis_data": result.get("analysis_data"),
        })
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=500, detail=f"实验运行失败: {str(e)}")


@router.delete("/experiments/{exp_id}")
def delete_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    db.delete(exp)
    db.commit()
    return success_response(data={"ok": True})


@router.get("/experiments/{exp_id}/results")
def get_results(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    config = exp.config or {}
    result_data = config.get("result", {})

    # 基础返回数据
    response_data = {
        "id": exp.id,
        "status": exp.status,
        "metrics": exp.metrics,
        "visualization": result_data.get("visualization"),
        "model_info": result_data.get("model_info"),
        "analysis_data": result_data.get("analysis_data"),
    }

    # 如果是自定义实验，额外返回 stdout、stderr 和 images
    if exp.execution_mode == "custom":
        # 获取图片的 base64 编码
        images_base64 = []
        images_paths = result_data.get("images", [])
        for img_path in images_paths:
            try:
                img_file = Path(img_path)
                if img_file.exists():
                    import base64
                    with open(img_file, "rb") as f:
                        images_base64.append(base64.b64encode(f.read()).decode("utf-8"))
            except Exception as e:
                print(f"读取图片失败: {e}")

        response_data.update({
            "stdout": result_data.get("stdout", ""),
            "stderr": result_data.get("stderr", ""),
            "images": images_base64,
            "execution_mode": "custom",
        })

    return success_response(data=response_data)


@router.post("/experiments/{exp_id}/analyze")
async def analyze_experiment(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """使用 LLM 分析实验结果（SSE 流式输出）"""
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    if exp.status != "done":
        raise HTTPException(status_code=400, detail="实验尚未完成")

    # 构建分析提示词
    config = exp.config or {}
    result = config.get("result", {})
    algorithm = config.get("algorithm", "未知算法")

    prompt = f"""你是一位资深的机器学习专家，请对以下实验结果进行深入分析：

**实验信息：**
- 实验名称：{exp.name}
- 算法：{algorithm}
- 描述：{exp.description or '无'}

**实验配置：**
{json.dumps({k: v for k, v in config.items() if k not in ['result', 'algorithm']}, indent=2, ensure_ascii=False)}

**评估指标：**
{json.dumps(exp.metrics or {}, indent=2, ensure_ascii=False)}

**模型信息：**
{json.dumps(result.get("model_info", {}), indent=2, ensure_ascii=False)}

请从以下几个方面进行分析：
1. **结果评估**：评价模型的整体性能，指标是否达到预期
2. **优势分析**：指出模型表现好的方面
3. **问题诊断**：识别可能存在的问题（过拟合、欠拟合、数据问题等）
4. **改进建议**：提供具体的优化方向和参数调整建议
5. **总结**：给出简洁的结论和下一步行动建议

请用专业但易懂的语言，提供实用的分析和建议。"""

    async def generate():
        llm = LLMService()
        buffer = ""  # 缓冲区用于处理跨 chunk 的标签
        in_think = False  # 标记是否在 <think> 标签内

        # 使用 chat 方法并设置 stream=True，enable_search=False
        for chunk in llm.chat(
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            enable_search=False
        ):
            buffer += chunk

            # 检查是否进入 think 标签
            if '<think>' in buffer:
                in_think = True
                # 输出 <think> 之前的内容
                before_think = buffer.split('<think>')[0]
                if before_think.strip():
                    yield f"data: {json.dumps({'content': before_think}, ensure_ascii=False)}\n\n"
                buffer = buffer[len(before_think) + 7:]  # 7 = len('<think>')

            # 检查是否离开 think 标签
            if '</think>' in buffer:
                in_think = False
                # 丢弃 </think> 之前的内容，保留之后的内容
                after_think = buffer.split('</think>', 1)[1] if '</think>' in buffer else ''
                buffer = after_think

            # 如果不在 think 标签内，且缓冲区有内容，输出
            if not in_think and buffer:
                # 保留最后 10 个字符以防标签被截断
                if len(buffer) > 10:
                    output = buffer[:-10]
                    buffer = buffer[-10:]
                    if output.strip():
                        yield f"data: {json.dumps({'content': output}, ensure_ascii=False)}\n\n"

        # 输出剩余缓冲区内容（如果不在 think 标签内）
        if not in_think and buffer.strip():
            yield f"data: {json.dumps({'content': buffer}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── 模板路由 ──────────────────────────────────────────────────────────────────

@router.get("/templates", summary="获取所有 ML 实验模板")
async def get_templates():
    """获取所有机器学习实验模板"""
    templates_data = load_ml_templates()
    return success_response(templates_data["templates"])


@router.get("/templates/{template_id}", summary="获取单个模板详情")
async def get_template(template_id: str):
    """获取指定实验模板的详细信息"""
    templates_data = load_ml_templates()
    templates = templates_data.get("templates", [])

    for template in templates:
        if template.get("id") == template_id:
            return success_response(template)

    raise HTTPException(status_code=404, detail="模板不存在")


@router.post("/run-template/{template_id}", summary="运行模板实验")
async def run_template(
    template_id: str,
    params: Optional[Dict[str, Any]] = None,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """运行指定的模板实验"""
    templates_data = load_ml_templates()
    templates = templates_data.get("templates", [])

    template = None
    for t in templates:
        if t.get("id") == template_id:
            template = t
            break

    if not template:
        raise HTTPException(status_code=404, detail="模板不存在")

    # 创建实验
    exp = Experiment(
        module=MODULE,
        name=template.get("name", f"模板实验-{template_id}"),
        description=template.get("description", ""),
        execution_mode=template.get("execution_mode", "python"),
        config={**template.get("config", {}), **(params or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # 根据模板类别选择运行器
    if template.get("category") == "pgm":
        # PGM 算法使用 pgm_runner
        algorithm = template.get("algorithm", "")
        if algorithm == "bayesian_network":
            result = pgm_runner.run_bayesian_network(**(params or {}))
        elif algorithm == "hmm":
            result = pgm_runner.run_hmm(**(params or {}))
        elif algorithm == "markov_chain":
            result = pgm_runner.run_markov_chain(**(params or {}))
        elif algorithm == "crf":
            result = pgm_runner.run_crf(**(params or {}))
        else:
            raise HTTPException(status_code=400, detail=f"未知的 PGM 算法: {algorithm}")
    else:
        # 普通 ML 算法使用 ml_runner
        result = run_ml_algorithm(template.get("algorithm", ""), params or {})

    # 更新实验状态
    exp.status = "done"
    exp.completed_at = datetime.utcnow()
    if result:
        exp.metrics = result.get("metrics")
        exp.config = {**(exp.config or {}), "result": result}
    db.commit()
    db.refresh(exp)

    return success_response(data={
        "id": exp.id,
        "status": exp.status,
        "metrics": exp.metrics,
        "result": result,
    })


# ── 自定义实验 API ─────────────────────────────────────────────────────────────

@router.post("/custom-experiments")
async def create_custom_experiment(
    req: CreateCustomExperimentRequest,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    创建并运行自定义实验

    完整流程：
    1. 创建实验记录
    2. 如果有数据集，进行预处理
    3. 异步执行用户代码
    4. 返回实验 ID 和状态
    """
    # 创建实验记录
    exp = Experiment(
        module=MODULE,
        name=req.name,
        description=req.description or f"自定义实验 - 实验者: {req.experimenter}",
        execution_mode="custom",
        config={
            "experimenter": req.experimenter,
            "code": req.code,
            "params": req.params or {},
        },
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # 生成文件名: 实验名称_实验者_时间戳.py
    experimenter = req.experimenter or "kk"
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in req.name)
    file_name = f"{safe_name}_{experimenter}_{timestamp}"

    # 保存用户代码到实验目录下
    code_file_path = None
    if req.code:
        try:
            experiment_dir = UPLOAD_DIR / "experiments" / file_name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            code_file_path = experiment_dir / f"{file_name}.py"
            code_file_path.write_text(req.code, encoding='utf-8')
            # 创建新的 config 字典以触发 SQLAlchemy 变更检测
            new_config = dict(exp.config)
            new_config["code_file"] = str(code_file_path)
            new_config["file_name"] = file_name
            exp.config = new_config
            db.commit()
        except Exception as e:
            print(f"保存代码文件失败: {e}")

    # 如果有数据集，进行预处理
    preprocess_result = None
    if req.dataset_path and Path(req.dataset_path).exists():
        try:
            preprocess_result = preprocess_dataset({
                "file_path": req.dataset_path,
                "target_column": req.target_column,
                "missing_strategy": req.missing_strategy or "mean",
                "fill_value": req.fill_value,
                "normalize_method": req.normalize_method or "standard",
                "test_size": req.test_size or 0.2,
            })
            # 更新实验配置中的数据路径
            exp.config["train_path"] = preprocess_result.get("train_path")
            exp.config["test_path"] = preprocess_result.get("test_path")
            exp.config["feature_columns"] = preprocess_result.get("feature_columns", [])
            exp.config["target_column"] = req.target_column
        except Exception as e:
            print(f"数据预处理失败: {e}")

    # 更新状态为运行中
    exp.status = "running"
    exp.started_at = datetime.utcnow()
    db.commit()

    # 异步执行自定义实验
    try:
        from app.services.custom_runner import run_custom_experiment_async

        run_custom_experiment_async(
            experiment_id=str(exp.id),
            config={
                "code": req.code,
                "train_path": exp.config.get("train_path"),
                "test_path": exp.config.get("test_path"),
                "feature_columns": exp.config.get("feature_columns", []),
                "target_column": exp.config.get("target_column", ""),
                "params": req.params or {},
            },
            file_name=file_name  # 传入命名规范的文件名
        )
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)
        db.commit()
        raise HTTPException(status_code=500, detail=f"启动实验失败: {str(e)}")

    return success_response(data={
        "id": exp.id,
        "status": "running",
        "message": "实验已提交，正在运行",
    })


@router.get("/custom-experiments/{exp_id}/status")
async def get_custom_experiment_status(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取自定义实验的运行状态（轮询）"""
    from app.services.custom_runner import get_experiment_status

    # 验证实验属于当前用户
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    # 获取实时状态
    print(f"[DEBUG] get_custom_experiment_status called for exp_id={exp_id}", file=sys.stderr)
    task_status = get_experiment_status(str(exp_id))
    print(f"[DEBUG] task_status={task_status}", file=sys.stderr)

    if task_status:
        # 同步状态到数据库
        if task_status["status"] in ("done", "failed"):
            exp.status = task_status["status"]
            exp.completed_at = datetime.utcnow()
            if task_status["status"] == "done":
                exp.metrics = task_status.get("metrics", {})
                # 保留原有的 config，只添加 result 字段
                if exp.config is None:
                    exp.config = {}
                exp.config["result"] = {
                    "metrics": task_status.get("metrics", {}),
                    "stdout": task_status.get("stdout", ""),
                    "stderr": task_status.get("stderr", ""),
                }
            else:
                exp.error_message = task_status.get("error", "")
            db.commit()

        return success_response(data={
            "id": exp_id,
            "status": task_status["status"],
            "metrics": task_status.get("metrics", {}),
            "stdout": task_status.get("stdout", ""),
            "stderr": task_status.get("stderr", ""),
            "images": task_status.get("images", []),
            "error": task_status.get("error"),
        })

    # 任务已从内存中移除，说明已完成或失败
    # 如果数据库状态还是 running，则更新为 done（假设成功完成）
    if exp.status == "running":
        exp.status = "done"
        exp.completed_at = datetime.utcnow()
        db.commit()

    return success_response(data={
        "id": exp_id,
        "status": exp.status,
    })


@router.get("/custom-experiments/{exp_id}/code")
async def download_custom_experiment_code(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """下载自定义实验的代码文件"""
    from starlette.responses import FileResponse

    # 验证实验属于当前用户
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    code_file = exp.config.get("code_file") if exp.config else None
    if not code_file or not Path(code_file).exists():
        raise HTTPException(status_code=404, detail="代码文件不存在")

    return FileResponse(
        path=code_file,
        filename=f"exp_{exp_id}.py",
        media_type="text/plain"
    )


@router.get("/custom-experiments/{exp_id}/images/{filename}")
async def get_custom_experiment_image(
    exp_id: int,
    filename: str,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """获取实验生成的图片"""
    from starlette.responses import FileResponse

    # 验证实验属于当前用户
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    # 使用 file_name 作为目录名（如果存在），否则使用 exp_id
    file_name = exp.config.get("file_name") if exp.config else None
    output_dir_name = file_name or str(exp_id)
    image_path = UPLOAD_DIR / "experiments" / output_dir_name / "images" / filename
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="图片不存在")

    return FileResponse(path=image_path, media_type="image/png")


@router.get("/custom-experiments/{exp_id}/download")
async def download_custom_experiment_all(
    exp_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """下载实验的所有结果（代码、输出、图片）"""
    import zipfile

    # 验证实验属于当前用户
    exp = db.query(Experiment).filter(
        Experiment.id == exp_id,
        Experiment.owner_id == current_user.id,
    ).first()
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")

    # 使用 file_name 作为目录名（如果存在），否则使用 exp_id
    file_name = exp.config.get("file_name") if exp.config else None
    output_dir_name = file_name or str(exp_id)
    output_dir = UPLOAD_DIR / "experiments" / output_dir_name
    if not output_dir.exists():
        raise HTTPException(status_code=404, detail="结果文件不存在")

    # 创建 zip 文件
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # 添加输出文件
        output_file = output_dir / "output.txt"
        if output_file.exists():
            zipf.write(output_file, "output.txt")

        error_file = output_dir / "error.txt"
        if error_file.exists():
            zipf.write(error_file, "error.txt")

        # 添加图片
        images_dir = output_dir / "images"
        if images_dir.exists():
            for img in images_dir.glob("*.png"):
                zipf.write(img, f"images/{img.name}")

        # 添加代码文件
        code_file = exp.config.get("code_file") if exp.config else None
        py_file_name = output_dir_name  # 使用与目录名相同的命名
        if code_file and Path(code_file).exists():
            zipf.write(code_file, f"{py_file_name}.py")
        else:
            # 如果 config 中没有 code_file，尝试默认路径
            # 对于旧实验，尝试 exp_{id}.py；对于新实验，使用命名规范
            default_code_file = CODE_DIR / f"{py_file_name}.py"
            if not default_code_file.exists() and py_file_name == str(exp_id):
                # 尝试旧格式的文件名
                default_code_file = CODE_DIR / f"exp_{exp_id}.py"
            if default_code_file.exists():
                zipf.write(default_code_file, f"{py_file_name}.py")

    zip_buffer.seek(0)

    # 生成下载文件名: 实验名称_实验者_时间戳_results.zip
    # 使用 RFC 5987 编码处理非 ASCII 字符
    download_name = f"{output_dir_name}_results.zip"
    from starlette.responses import StreamingResponse
    from urllib.parse import quote
    encoded_name = quote(download_name, safe='')
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=utf-8''{encoded_name}"}
    )
