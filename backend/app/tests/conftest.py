"""
pytest 共享 fixture — 所有后端测试共用
"""
import asyncio
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.models.database import Base
from sqlalchemy import create_engine

# 使用内存 SQLite 覆盖测试数据库
TEST_DATABASE_URL = "sqlite:///./test_ailab.db"


@pytest_asyncio.fixture(scope="session")
def event_loop():
    """单个 session 级事件循环，避免每个 fixture 创建新 loop"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def db_engine():
    """测试数据库引擎"""
    engine_test = create_engine(TEST_DATABASE_URL, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine_test)
    yield engine_test
    Base.metadata.drop_all(bind=engine_test)


@pytest_asyncio.fixture
async def async_client():
    """提供 AsyncClient 实例"""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
