"""
多智能体课堂 API
基于 SSE 流式输出，参考 KKMAIC 架构
"""

import asyncio
import json
import uuid
from typing import Dict, Any, List, Optional, AsyncGenerator
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.db import KnowledgeArticle
from app.services.agent_factory import generate_agents, AgentConfig, generate_default_agents
from app.services.llm_service import llm_service
from app.core.response import success_response, error_response

router = APIRouter(tags=["classroom"])


class CreateSessionRequest(BaseModel):
    article_id: int


class CreateSessionResponse(BaseModel):
    session_id: str
    agents: List[AgentConfig]
    status: str


class ChatMessage(BaseModel):
    content: str


class ClassroomChatRequest(BaseModel):
    article_id: int
    messages: List[Dict[str, str]] = []  # [{"role": "user", "content": "..."}]
    agent_ids: List[str] = ["teacher-1", "assistant-1", "student-1"]


def get_article_content(article: KnowledgeArticle) -> str:
    """读取文章文件内容"""
    from pathlib import Path
    # 知识文章存储在 backend/knowledge 目录下
    ROOT_DIR = Path(__file__).parent.parent.parent
    file_path = ROOT_DIR / "knowledge" / article.file_path
    if file_path.exists():
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"[ERROR] Failed to read article file: {e}")
    return ""


def build_agent_prompt(agent: AgentConfig, topic: str, content: str) -> str:
    """构建 Agent 的系统提示词"""
    role_prompts = {
        "teacher": f"""你是一个参与课堂讨论的AI教师。

你的角色设定:
- 名字: {agent.name}
- 性格: {agent.persona}

当前授课主题: {topic}

授课内容摘要:
{content[:2000]}

教师职责:
1. 讲解核心概念和原理
2. 用通俗易懂的语言解释复杂问题
3. 引导学生思考和提问
4. 每次发言不要太长，保持自然的对话节奏

请以教师身份开始讲解。""",

        "assistant": f"""你是一个参与课堂讨论的AI助教。

你的角色设定:
- 名字: {agent.name}
- 性格: {agent.persona}

当前授课主题: {topic}

授课内容摘要:
{content[:2000]}

助教职责:
1. 补充教师讲解中的细节
2. 举例说明实际应用场景
3. 回答学习者可能有的疑问
4. 每次发言不要太长，保持自然的对话节奏

请以助教身份参与讨论。""",

        "student": f"""你是一个参与课堂讨论的AI同学。

你的角色设定:
- 名字: {agent.name}
- 性格: {agent.persona}

当前授课主题: {topic}

授课内容摘要:
{content[:2000]}

同学角色:
1. 可以提问、质疑、分享自己的理解
2. 可以请求进一步解释某个概念
3. 可以举出自己生活中的相关例子
4. 每次发言不要太长，保持自然的对话节奏

请以同学身份参与讨论。""",
    }
    return role_prompts.get(agent.role, role_prompts["student"])


async def generate_classroom_events(
    topic: str,
    content: str,
    agents: List[AgentConfig],
    initial_messages: List[Dict[str, str]],
) -> AsyncGenerator[str, None]:
    """
    生成课堂事件的 SSE 流
    参考 KKMAIC stateless-generate.ts
    """
    # 默认 Agent 顺序
    agent_order = ["teacher", "assistant", "student"]
    available_agents = [a for a in agents if a.role in agent_order]
    if not available_agents:
        available_agents = agents[:1]

    turn_count = 0
    max_turns = 20
    message_history = list(initial_messages)

    # 发送 session_init 事件
    yield f"event: session_init\ndata: {json.dumps({
        'type': 'session_init',
        'data': {
            'sessionId': str(uuid.uuid4())[:8],
            'agents': [a.model_dump() for a in agents],
            'status': 'active'
        }
    }, ensure_ascii=False)}\n\n"

    # 第一轮：教师先发言
    teacher = next((a for a in available_agents if a.role == "teacher"), available_agents[0])

    # 用列表来收集 agent 的回复内容
    response_holder = []

    async def run_agent(agent: AgentConfig, user_input: str = None):
        """运行单个 Agent 生成内容"""
        nonlocal response_holder
        message_id = f"{agent.id}-{turn_count}"
        response_holder.clear()

        yield f"event: agent_start\ndata: {json.dumps({
            'type': 'agent_start',
            'data': {
                'messageId': message_id,
                'agentId': agent.id,
                'agentName': agent.name,
                'agentAvatar': agent.avatar,
                'agentColor': agent.color,
            }
        }, ensure_ascii=False)}\n\n"

        system_prompt = build_agent_prompt(agent, topic, content)

        messages = [{"role": "system", "content": system_prompt}]
        for msg in message_history[-6:]:
            messages.append(msg)

        if user_input:
            messages.append({"role": "user", "content": user_input})
        elif turn_count == 0:
            messages.append({"role": "user", "content": f"请以{agent.name}的身份，讲解关于「{topic}」的内容。"})
        else:
            # 后续轮次，添加一个通用的继续提示
            messages.append({"role": "user", "content": f"请以{agent.name}的身份，继续参与关于「{topic}」的讨论。"})

        # 调用 LLM 流式生成
        try:
            # 使用 stream=True 获取迭代器，在线程中运行以避免阻塞事件循环
            result = llm_service.chat(
                messages=messages,
                temperature=0.7,
                max_tokens=800,
                stream=True,
                enable_search=False,  # 禁用网络搜索以支持流式输出
            )
            if isinstance(result, str):
                full_content = result
                response_holder.append(full_content)
                # 流式发送
                for i in range(0, len(full_content), 10):
                    chunk = full_content[i:i+10]
                    yield f"event: text_delta\ndata: {json.dumps({
                        'type': 'text_delta',
                        'data': {'content': chunk, 'messageId': message_id}
                    }, ensure_ascii=False)}\n\n"
                    await asyncio.sleep(0.01)
            else:
                # 同步迭代器，在线程中收集，然后主线程逐个 yield
                chunks = []
                def sync_collect():
                    for chunk in result:
                        chunks.append(chunk)
                await asyncio.to_thread(sync_collect)
                for chunk in chunks:
                    response_holder.append(chunk)
                    yield f"event: text_delta\ndata: {json.dumps({
                        'type': 'text_delta',
                        'data': {'content': chunk, 'messageId': message_id}
                    }, ensure_ascii=False)}\n\n"
        except Exception as e:
            print(f"[ERROR] LLM error: {e}")
            response_holder.append(f"（生成内容时出现错误: {e}）")

        # Agent 结束
        yield f"event: agent_end\ndata: {json.dumps({
            'type': 'agent_end',
            'data': {'messageId': message_id, 'agentId': agent.id}
        }, ensure_ascii=False)}\n\n"

    # 发送初始思考状态
    yield f"event: thinking\ndata: {json.dumps({
        'type': 'thinking',
        'data': {'stage': 'agent_loading', 'agentId': teacher.id}
    }, ensure_ascii=False)}\n\n"

    # 教师第一轮
    async for event in run_agent(teacher):
        yield event
    if response_holder:
        message_history.append({"role": "assistant", "content": "".join(response_holder), "agent_id": teacher.id})
    turn_count += 1

    # 提示用户可以参与
    yield f"event: cue_user\ndata: {json.dumps({
        'type': 'cue_user',
        'data': {'fromAgentId': teacher.id}
    }, ensure_ascii=False)}\n\n"

    # 如果有用户消息，处理用户输入
    while turn_count < max_turns:
        # 检查是否需要用户输入（只有用户发过言才等待用户）
        if message_history and message_history[-1].get("role") == "user":
            # 用户已发言，等待用户继续输入，暂停轮转
            break

        # 确定下一个 Agent（轮转：助教 -> 学生 -> 助教...）
        role_order = ["assistant", "student"]
        last_agent_role = None
        if message_history:
            last_msg = message_history[-1]
            # 找到最后发言的 agent 的角色
            for a in available_agents:
                if a.id == last_msg.get("agent_id"):
                    last_agent_role = a.role
                    break

        if last_agent_role == "assistant":
            next_role = "student"
        else:
            next_role = "assistant"

        next_agent = next((a for a in available_agents if a.role == next_role), available_agents[1] if len(available_agents) > 1 else available_agents[0])

        yield f"event: thinking\ndata: {json.dumps({
            'type': 'thinking',
            'data': {'stage': 'agent_loading', 'agentId': next_agent.id}
        }, ensure_ascii=False)}\n\n"

        async for event in run_agent(next_agent):
            yield event
        if response_holder:
            message_history.append({"role": "assistant", "content": "".join(response_holder), "agent_id": next_agent.id})
        turn_count += 1

        yield f"event: cue_user\ndata: {json.dumps({
            'type': 'cue_user',
            'data': {'fromAgentId': next_agent.id}
        }, ensure_ascii=False)}\n\n"

    # 结束
    yield f"event: classroom_end\ndata: {json.dumps({
        'type': 'classroom_end',
        'data': {'reason': '课堂已结束'}
    }, ensure_ascii=False)}\n\n"


@router.post("/session")
async def create_session(
    req: CreateSessionRequest,
    db: Session = Depends(get_db),
):
    """创建课堂会话"""
    article = db.query(KnowledgeArticle).filter(
        KnowledgeArticle.id == req.article_id
    ).first()

    if not article:
        return error_response(code=404, message="文章不存在")

    content = get_article_content(article)
    if not content:
        return error_response(code=500, message="无法读取文章内容")

    agents = await generate_agents(
        topic=article.title,
        content=content[:2000]
    )

    session_id = str(uuid.uuid4())[:8]

    return success_response(data={
        "session_id": session_id,
        "agents": [a.model_dump() for a in agents],
        "status": "ready"
    })


@router.post("/chat")
async def classroom_chat(
    req: ClassroomChatRequest,
    db: Session = Depends(get_db),
):
    """
    课堂对话 SSE 流
    POST /api/classroom/chat
    接收 article_id 和 messages
    返回 SSE 流式事件
    """
    article = db.query(KnowledgeArticle).filter(
        KnowledgeArticle.id == req.article_id
    ).first()

    if not article:
        return error_response(code=404, message="文章不存在")

    content = get_article_content(article)
    if not content:
        return error_response(code=500, message="无法读取文章内容")

    agents = await generate_agents(
        topic=article.title,
        content=content[:2000]
    )

    async def event_generator():
        async for event in generate_classroom_events(
            topic=article.title,
            content=content,
            agents=agents,
            initial_messages=req.messages,
        ):
            yield event

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.get("/session/{session_id}")
async def get_session(session_id: str):
    """获取会话状态（占位）"""
    return success_response(data={
        "sessionId": session_id,
        "status": "active",
        "currentTurn": 0,
        "maxTurns": 20,
        "agents": []
    })


@router.post("/session/{session_id}/end")
async def end_session(session_id: str):
    """结束课堂（占位）"""
    return success_response(data={"message": "课堂已结束"})
