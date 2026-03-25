"""
WebSocket 管理器
用于实时推送实验进度、日志等
"""

import json
from typing import Dict, List, Set
from fastapi import WebSocket, WebSocketDisconnect


class ConnectionManager:
    """WebSocket 连接管理器"""
    
    def __init__(self):
        # 所有活跃连接
        self.active_connections: List[WebSocket] = []
        # 按用户ID分组的连接
        self.user_connections: Dict[int, List[WebSocket]] = {}
        # 按实验ID分组的连接
        self.experiment_connections: Dict[int, Set[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket, user_id: int = None):
        """接受新的 WebSocket 连接"""
        await websocket.accept()
        self.active_connections.append(websocket)
        
        if user_id:
            if user_id not in self.user_connections:
                self.user_connections[user_id] = []
            self.user_connections[user_id].append(websocket)
    
    def disconnect(self, websocket: WebSocket, user_id: int = None):
        """断开 WebSocket 连接"""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        
        if user_id and user_id in self.user_connections:
            if websocket in self.user_connections[user_id]:
                self.user_connections[user_id].remove(websocket)
    
    def subscribe_experiment(self, websocket: WebSocket, experiment_id: int):
        """订阅实验更新"""
        if experiment_id not in self.experiment_connections:
            self.experiment_connections[experiment_id] = set()
        self.experiment_connections[experiment_id].add(websocket)
    
    def unsubscribe_experiment(self, websocket: WebSocket, experiment_id: int):
        """取消订阅实验更新"""
        if experiment_id in self.experiment_connections:
            self.experiment_connections[experiment_id].discard(websocket)
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        """发送消息给指定连接"""
        try:
            await websocket.send_json(message)
        except Exception:
            pass
    
    async def broadcast(self, message: dict):
        """广播消息给所有连接"""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        # 清理断开的连接
        for conn in disconnected:
            self.disconnect(conn)
    
    async def send_to_user(self, user_id: int, message: dict):
        """发送消息给指定用户的所有连接"""
        if user_id not in self.user_connections:
            return
        
        disconnected = []
        for connection in self.user_connections[user_id]:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        # 清理断开的连接
        for conn in disconnected:
            self.disconnect(conn, user_id)
    
    async def send_to_experiment(self, experiment_id: int, message: dict):
        """发送消息给订阅了指定实验的所有连接"""
        if experiment_id not in self.experiment_connections:
            return
        
        disconnected = []
        for connection in self.experiment_connections[experiment_id]:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)
        
        # 清理断开的连接
        for conn in disconnected:
            self.experiment_connections[experiment_id].discard(conn)


# 全局连接管理器实例
manager = ConnectionManager()


# 消息构建函数
def build_experiment_update(experiment_id: int, status: str, data: dict = None) -> dict:
    """构建实验更新消息"""
    return {
        "type": "experiment_update",
        "experiment_id": experiment_id,
        "status": status,
        "data": data or {},
        "timestamp": json.dumps({"__type__": "datetime", "value": str(__import__('datetime').datetime.utcnow())})
    }


def build_experiment_log(experiment_id: int, log_line: str, level: str = "info") -> dict:
    """构建实验日志消息"""
    return {
        "type": "experiment_log",
        "experiment_id": experiment_id,
        "level": level,
        "message": log_line,
        "timestamp": json.dumps({"__type__": "datetime", "value": str(__import__('datetime').datetime.utcnow())})
    }


def build_notification(title: str, message: str, notification_type: str = "info") -> dict:
    """构建通知消息"""
    return {
        "type": "notification",
        "notification_type": notification_type,  # info, success, warning, error
        "title": title,
        "message": message,
        "timestamp": json.dumps({"__type__": "datetime", "value": str(__import__('datetime').datetime.utcnow())})
    }
