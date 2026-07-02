"""
FastAPI 基础健康检查测试
使用 pytest + httpx 的 AsyncClient 测试 API 响应
"""
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app


@pytest.mark.asyncio
async def test_root_endpoint():
    """测试根路径 / 返回 200"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"] == "AILab API is running"
    assert "version" in data


@pytest.mark.asyncio
async def test_docs_redirect():
    """测试 /docs 可访问"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/docs", follow_redirects=True)
    assert resp.status_code == 200
    # Swagger UI 页面包含 swagger-ui 标记
    assert "text/html" in resp.headers.get("content-type", "")


@pytest.mark.asyncio
async def test_404_response():
    """测试不存在的端点返回统一错误格式"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/nonexistent")
    assert resp.status_code == 404
    data = resp.json()
    assert "code" in data
    assert "message" in data


@pytest.mark.asyncio
async def test_cors_headers():
    """测试 CORS 头存在"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.options(
            "/",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
    allow_origin = resp.headers.get("access-control-allow-origin")
    assert allow_origin is not None
