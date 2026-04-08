"""
WebSocket API 路由
"""

import asyncio
import uuid
from typing import Dict, Any, Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, Query
from sqlalchemy.orm import Session

from app.core.websocket import manager, build_notification
from app.core.auth import get_current_user, decode_access_token
from app.models.database import get_db
from app.models.db import User

router = APIRouter()


def get_article_content(article):
    """读取文章文件内容"""
    from pathlib import Path
    ROOT_DIR = Path(__file__).parent.parent.parent
    # 知识文章存储在 backend/knowledge 目录下
    file_path = ROOT_DIR / "knowledge" / article.file_path
    if file_path.exists():
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"[ERROR] Failed to read article file: {e}")
    return ""


async def classroom_websocket_endpoint(
    websocket: WebSocket,
    temp_id: str,
    token: Optional[str] = Query(None),
):
    """
    课堂 WebSocket 连接，用于接收课堂实时事件
    """
    from app.api.classroom import manager as classroom_manager
    from app.services.agent_factory import generate_agents
    from app.services.classroom_orchestrator import ClassroomOrchestrator
    from app.models.db import KnowledgeArticle
    from app.models.database import SessionLocal

    await websocket.accept()
    classroom_manager.connect(temp_id, websocket)
    session_id = None
    print(f"[CLASSROOM] WebSocket connected: temp_id={temp_id}")

    try:
        print(f"[CLASSROOM] Waiting for init message...")
        init_data = await websocket.receive_json()
        print(f"[CLASSROOM] Received init_data: {init_data}")

        if init_data.get("type") != "init":
            await websocket.send_json({
                "type": "error",
                "data": {"message": "首次消息必须是 init 类型"}
            })
            return

        article_id = init_data.get("article_id")
        if not article_id:
            await websocket.send_json({
                "type": "error",
                "data": {"message": "缺少 article_id"}
            })
            return

        print(f"[CLASSROOM] Fetching article {article_id}...")
        db = SessionLocal()
        try:
            article = db.query(KnowledgeArticle).filter(
                KnowledgeArticle.id == article_id
            ).first()
        finally:
            db.close()
        print(f"[CLASSROOM] Article found: {article.title if article else None}")

        if not article:
            await websocket.send_json({
                "type": "error",
                "data": {"message": "文章不存在"}
            })
            return

        content = get_article_content(article)
        print(f"[CLASSROOM] Content length: {len(content)}")
        if not content:
            await websocket.send_json({
                "type": "error",
                "data": {"message": "无法读取文章内容"}
            })
            return

        print(f"[CLASSROOM] Generating agents...")
        agents = await generate_agents(
            topic=article.title,
            content=content[:2000]
        )
        print(f"[CLASSROOM] Agents generated: {len(agents)}")

        session_id = str(uuid.uuid4())[:8]
        print(f"[CLASSROOM] Created session_id: {session_id}")

        def event_callback(event: Dict[str, Any]):
            classroom_manager.broadcast(session_id, event)

        orchestrator = ClassroomOrchestrator(
            session_id=session_id,
            topic=article.title,
            content=content,
            agents=agents,
            event_callback=event_callback,
        )

        classroom_manager.add_orchestrator(temp_id, orchestrator)
        print(f"[CLASSROOM] Orchestrator added, sending session_init...")

        await websocket.send_json({
            "type": "session_init",
            "data": {
                "sessionId": session_id,
                "agents": [a.model_dump() for a in agents],
                "status": "ready"
            }
        })
        print(f"[CLASSROOM] session_init sent!")

        classroom_manager.orchestrators[session_id] = classroom_manager.orchestrators.pop(temp_id)

        # 启动 orchestrator（后台运行）
        asyncio.create_task(orchestrator.start())
        print(f"[CLASSROOM] orchestrator.start() scheduled")

        # 让事件循环有机会运行 orchestrator
        await asyncio.sleep(0.1)

        while True:
            try:
                data = await websocket.receive_json()
                msg_type = data.get("type")

                if msg_type == "user_message":
                    msg_content = data.get("content", "")
                    if msg_content and orchestrator.is_active:
                        await orchestrator.handle_user_message(msg_content)
                elif msg_type == "ping":
                    await websocket.send_json({"type": "pong"})

            except WebSocketDisconnect:
                break
            except Exception as e:
                print(f"[ERROR] WebSocket message error: {e}")
                try:
                    await websocket.send_json({
                        "type": "error",
                        "data": {"message": str(e)}
                    })
                except:
                    pass

    finally:
        classroom_manager.disconnect(temp_id, websocket)
        if temp_id in classroom_manager.connections:
            for ws in classroom_manager.connections[temp_id]:
                if session_id:
                    classroom_manager.disconnect(session_id, ws)
        classroom_manager.remove_session(temp_id)
        if session_id:
            classroom_manager.remove_session(session_id)


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket 连接端点
    
    连接后需要发送认证消息：
    {"type": "auth", "token": "your-jwt-token"}
    """
    await manager.connect(websocket)
    user_id = None
    
    try:
        while True:
            # 接收消息
            data = await websocket.receive_json()
            msg_type = data.get("type")
            
            # 处理认证
            if msg_type == "auth":
                token = data.get("token")
                payload = decode_access_token(token)
                if payload:
                    user_id = int(payload.get("sub"))
                    # 重新连接以绑定用户ID
                    manager.disconnect(websocket)
                    await manager.connect(websocket, user_id)
                    await manager.send_personal_message(
                        {"type": "auth_success", "user_id": user_id},
                        websocket
                    )
                else:
                    await manager.send_personal_message(
                        {"type": "auth_failed", "error": "Invalid token"},
                        websocket
                    )
            
            # 订阅实验更新
            elif msg_type == "subscribe_experiment":
                experiment_id = data.get("experiment_id")
                if experiment_id and user_id:
                    manager.subscribe_experiment(websocket, experiment_id)
                    await manager.send_personal_message(
                        {"type": "subscribed", "experiment_id": experiment_id},
                        websocket
                    )
            
            # 取消订阅
            elif msg_type == "unsubscribe_experiment":
                experiment_id = data.get("experiment_id")
                if experiment_id:
                    manager.unsubscribe_experiment(websocket, experiment_id)
            
            # 心跳
            elif msg_type == "ping":
                await manager.send_personal_message({"type": "pong"}, websocket)
            
            # 未知消息类型
            else:
                await manager.send_personal_message(
                    {"type": "error", "error": f"Unknown message type: {msg_type}"},
                    websocket
                )
                
    except WebSocketDisconnect:
        manager.disconnect(websocket, user_id)


@router.websocket("/ws/experiments/{experiment_id}")
async def experiment_websocket(websocket: WebSocket, experiment_id: int):
    """
    实验专用 WebSocket 连接
    用于接收特定实验的实时更新
    """
    await manager.connect(websocket)
    manager.subscribe_experiment(websocket, experiment_id)
    
    try:
        # 发送连接成功消息
        await manager.send_personal_message(
            {
                "type": "connected",
                "experiment_id": experiment_id,
                "message": f"Subscribed to experiment {experiment_id}"
            },
            websocket
        )
        
        # 保持连接，处理心跳
        while True:
            data = await websocket.receive_json()
            if data.get("type") == "ping":
                await manager.send_personal_message({"type": "pong"}, websocket)
                
    except WebSocketDisconnect:
        manager.unsubscribe_experiment(websocket, experiment_id)
        manager.disconnect(websocket)


@router.websocket("/ws/classroom/{temp_id}")
async def classroom_ws(websocket: WebSocket, temp_id: str):
    """
    课堂 WebSocket 连接
    路径: /ws/classroom/{temp_id}
    """
    await classroom_websocket_endpoint(websocket, temp_id)
