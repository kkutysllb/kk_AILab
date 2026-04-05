"""
认证相关工具函数
包含密码哈希、JWT token生成/验证
"""

from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
import bcrypt
from sqlalchemy.orm import Session
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from app.core.config import settings
from app.models.database import get_db
from app.models.db import User

# OAuth2 scheme - 设置为可选
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """验证密码"""
    password_bytes = plain_password.encode('utf-8')
    hashed_bytes = hashed_password.encode('utf-8')
    return bcrypt.checkpw(password_bytes, hashed_bytes)


def get_password_hash(password: str) -> str:
    """获取密码哈希"""
    # bcrypt 限制密码长度为 72 字节
    password_bytes = password[:72].encode('utf-8')
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password_bytes, salt)
    return hashed.decode('utf-8')


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """创建JWT访问令牌"""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    return encoded_jwt


def decode_access_token(token: str) -> Optional[dict]:
    """解码JWT令牌"""
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        return payload
    except JWTError:
        return None


# 默认 Guest 用户 ID（单用户模式）
DEFAULT_GUEST_USER_ID = 1


async def get_current_user(
    token: Optional[str] = Depends(oauth2_scheme),
    db: Session = Depends(get_db)
) -> User:
    """
    获取当前用户（依赖注入）
    无 token 时返回默认 Guest 用户，支持单用户模式
    """
    # 无 token 或 token 无效时，返回默认用户
    if not token:
        # 尝试获取默认用户
        user = db.query(User).filter(User.id == DEFAULT_GUEST_USER_ID).first()
        if user:
            return user
        # 如果默认用户不存在，创建一个
        return _create_default_user(db)

    payload = decode_access_token(token)
    if payload is None:
        # token 无效时也返回默认用户
        user = db.query(User).filter(User.id == DEFAULT_GUEST_USER_ID).first()
        if user:
            return user
        return _create_default_user(db)

    user_id: str = payload.get("sub")
    if user_id is None:
        user = db.query(User).filter(User.id == DEFAULT_GUEST_USER_ID).first()
        if user:
            return user
        return _create_default_user(db)

    user = db.query(User).filter(User.id == int(user_id)).first()
    if user is None:
        user = db.query(User).filter(User.id == DEFAULT_GUEST_USER_ID).first()
        if user:
            return user
        return _create_default_user(db)

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="用户已被禁用"
        )

    return user


def _create_default_user(db: Session) -> User:
    """创建默认 Guest 用户"""
    # 检查是否已存在
    existing = db.query(User).filter(User.id == DEFAULT_GUEST_USER_ID).first()
    if existing:
        return existing

    from app.models.db import User as UserModel
    guest_user = UserModel(
        id=DEFAULT_GUEST_USER_ID,
        username="guest",
        email="guest@ailab.local",
        hashed_password=get_password_hash("guest"),
        is_active=True,
        is_superuser=False,
        total_experiments=0,
        completed_experiments=0,
        total_articles_read=0
    )
    db.add(guest_user)
    db.commit()
    db.refresh(guest_user)
    return guest_user


async def get_current_active_user(current_user: User = Depends(get_current_user)) -> User:
    """获取当前活跃用户"""
    if not current_user.is_active:
        raise HTTPException(status_code=400, detail="用户未激活")
    return current_user


async def get_current_superuser(current_user: User = Depends(get_current_user)) -> User:
    """获取当前超级用户（管理员）"""
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限"
        )
    return current_user
