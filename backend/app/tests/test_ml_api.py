"""ML API 路由测试"""
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app


@pytest.mark.asyncio
async def test_ml_template_list():
    """测试获取 ML 实验模板列表"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/api/ml/templates")
    assert resp.status_code == 200
    data = resp.json()
    # 期望有统一响应格式
    assert "code" in data
    assert "data" in data
    templates = data["data"]
    assert isinstance(templates, list)
    assert len(templates) > 0
    # 模板名称是中文的
    template_names = [t["name"] for t in templates]
    assert "线性回归" in template_names


@pytest.mark.asyncio
async def test_ml_experiment_create():
    """测试创建 ML 实验"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/api/ml/experiments",
            json={
                "name": "test_experiment",
                "algorithm": "linear_regression",
                "dataset": {
                    "name": "iris",
                    "source": "builtin",
                },
            },
        )
    # 创建实验应该成功
    assert resp.status_code in (200, 201)
    data = resp.json()
    assert data["code"] == 0
    assert data["data"].get("id") is not None
