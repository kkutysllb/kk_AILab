"""
API 统一响应格式
"""

from typing import Any, Optional
from datetime import datetime
from pydantic import BaseModel
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException


class ResponseModel(BaseModel):
    """统一响应模型"""
    code: int = 0
    message: str = "success"
    data: Any = None
    meta: Optional[dict] = None


def success_response(
    data: Any = None,
    message: str = "success",
    meta: Optional[dict] = None
) -> dict:
    """
    成功响应
    
    Args:
        data: 响应数据
        message: 响应消息
        meta: 元数据（如分页信息）
    """
    return {
        "code": 0,
        "message": message,
        "data": data,
        "meta": {
            "timestamp": int(datetime.utcnow().timestamp()),
            **(meta or {})
        }
    }


def error_response(
    code: int,
    message: str,
    data: Any = None,
    request_id: Optional[str] = None
) -> dict:
    """
    错误响应
    
    Args:
        code: 错误码
        message: 错误消息
        data: 额外错误数据
        request_id: 请求ID（用于追踪）
    """
    return {
        "code": code,
        "message": message,
        "data": data,
        "meta": {
            "timestamp": int(datetime.utcnow().timestamp()),
            "request_id": request_id
        }
    }


# 错误码定义
class ErrorCode:
    """错误码常量"""
    # 成功
    SUCCESS = 0
    
    # 客户端错误 (1xx)
    BAD_REQUEST = 400
    UNAUTHORIZED = 401
    FORBIDDEN = 403
    NOT_FOUND = 404
    METHOD_NOT_ALLOWED = 405
    CONFLICT = 409
    UNPROCESSABLE_ENTITY = 422
    TOO_MANY_REQUESTS = 429
    
    # 服务器错误 (5xx)
    INTERNAL_ERROR = 500
    NOT_IMPLEMENTED = 501
    SERVICE_UNAVAILABLE = 503
    
    # 业务错误 (10xx)
    USER_EXISTS = 1001
    USER_NOT_FOUND = 1002
    INVALID_PASSWORD = 1003
    EXPERIMENT_NOT_FOUND = 1101
    EXPERIMENT_RUNNING = 1102
    EXPERIMENT_FAILED = 1103
    DATASET_NOT_FOUND = 1201
    MODEL_NOT_FOUND = 1301


# 错误处理函数
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """处理 HTTP 异常"""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(
            code=exc.status_code,
            message=exc.detail
        )
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """处理请求参数验证异常"""
    errors = []
    for error in exc.errors():
        errors.append({
            "field": ".".join(str(x) for x in error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        })
    
    return JSONResponse(
        status_code=422,
        content=error_response(
            code=ErrorCode.UNPROCESSABLE_ENTITY,
            message="请求参数验证失败",
            data={"errors": errors}
        )
    )


async def generic_exception_handler(request: Request, exc: Exception):
    """处理通用异常"""
    from app.core.logging_config import logger
    import traceback
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    
    return JSONResponse(
        status_code=500,
        content=error_response(
            code=ErrorCode.INTERNAL_ERROR,
            message="服务器内部错误",
            data={"error_type": type(exc).__name__} if settings.LOG_LEVEL == "DEBUG" else None
        )
    )


# 导入 settings 用于判断是否为调试模式
from app.core.config import settings
