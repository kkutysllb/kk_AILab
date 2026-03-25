"""
WebSocket API 路由
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.orm import Session

from app.core.websocket import manager, build_notification
from app.core.auth import get_current_user, decode_access_token
from app.models.database import get_db
from app.models.db import User

router = APIRouter()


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
