"""
多智能体课堂编排器
控制 AI 教师、助教、同学的轮转和协作
"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import List, Callable, Optional, Dict, Any
from dataclasses import dataclass

from app.services.agent_factory import AgentConfig
from app.services.llm_service import LLMService


@dataclass
class Message:
    """对话消息"""
    role: str  # user, assistant
    content: str
    agent_id: Optional[str] = None


class ClassroomOrchestrator:
    """
    多智能体课堂编排器

    工作流程:
    1. 教师优先进行 1-2 轮讲解
    2. 轮流切换到助教/同学发言（1-2 轮）
    3. 用户可以随时输入参与
    4. 继续轮转直到 max_turns
    """

    def __init__(
        self,
        session_id: str,
        topic: str,
        content: str,
        agents: List[AgentConfig],
        event_callback: Callable[[Dict[str, Any]], None],
    ):
        self.session_id = session_id
        self.topic = topic
        self.content = content[:8000]  # 限制内容长度
        self.agents = agents
        self.emit = event_callback

        self.llm = LLMService()
        self.messages: List[Message] = []
        self.turn_count = 0
        self.max_turns = 20
        self.is_active = True
        self._user_pending = False

    def _get_agent_by_role(self, role: str) -> Optional[AgentConfig]:
        """根据角色获取智能体"""
        for agent in self.agents:
            if agent.role == role:
                return agent
        return None

    def _get_next_agent(self) -> Optional[AgentConfig]:
        """获取下一个应该发言的智能体（轮转策略）"""
        # 教师先讲
        if self.turn_count == 0:
            return self._get_agent_by_role("teacher")

        # 之后按优先级轮转：助教 > 同学 > 助教...
        non_teachers = [a for a in self.agents if a.role != "teacher"]
        if not non_teachers:
            return None

        # 根据 turn_count 选择
        idx = (self.turn_count - 1) % len(non_teachers)
        return non_teachers[idx]

    def _build_system_prompt(self, agent: AgentConfig) -> str:
        """构建智能体的 system prompt"""
        role_prompts = {
            "teacher": f"""你是一位专业、耐心、循循善诱的AI教师。

你的角色设定:
- 名字: {agent.name}
- 性格: {agent.persona}

当前授课主题: {self.topic}

授课内容摘要:
{self.content}

授课要求:
1. 用通俗易懂的语言讲解核心概念
2. 适当举例帮助理解
3. 穿插提问引导思考
4. 控制每轮发言长度适中（200-400字）
5. 保持讲解的连贯性和逻辑性

请开始你的讲解。""",

            "assistant": f"""你是一个参与课堂讨论的AI助教。

你的角色设定:
- 名字: {agent.name}
- 性格: {agent.persona}

当前授课主题: {self.topic}

授课内容摘要:
{self.content}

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

当前授课主题: {self.topic}

授课内容摘要:
{self.content}

同学角色:
1. 可以提问、质疑、分享自己的理解
2. 可以请求进一步解释某个概念
3. 可以举出自己生活中的相关例子
4. 每次发言不要太长，保持自然的对话节奏

请以同学身份参与讨论。"""
        }

        return role_prompts.get(agent.role, role_prompts["student"])

    async def _run_agent(self, agent: AgentConfig) -> str:
        """运行单个智能体，生成回复"""
        message_id = f"{agent.id}-{self.turn_count}"
        system_prompt = self._build_system_prompt(agent)
        print(f"[ORCHESTRATOR] _run_agent: agent={agent.name}, system_prompt length={len(system_prompt)}")

        # 构建消息历史（最近6条）
        # 注意: MiniMax API 要求至少有 user 消息
        history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请以{agent.name}的身份，讲解关于「{self.topic}」的内容。"}
        ]
        for msg in self.messages[-6:]:
            history.append({
                "role": msg.role,
                "content": msg.content
            })
        print(f"[ORCHESTRATOR] history length: {len(history)}, messages in self.messages: {len(self.messages)}")

        # 发送 agent_start 事件
        print(f"[ORCHESTRATOR] EMIT agent_start for {agent.name}, message_id={message_id}")
        self.emit({
            "type": "agent_start",
            "data": {
                "messageId": message_id,
                "agentId": agent.id,
                "agentName": agent.name,
                "agentAvatar": agent.avatar,
                "agentColor": agent.color,
            }
        })
        print(f"[ORCHESTRATOR] agent_start emitted")

        # 流式生成回复（在独立线程中运行，避免阻塞事件循环）
        full_content = ""
        print(f"[ORCHESTRATOR] Starting LLM stream for {agent.name}")
        try:
            # 在线程中运行 LLM 流式调用
            chunks = []
            def sync_stream():
                for chunk in self.llm._chat_stream(
                    messages=history,
                    temperature=0.7,
                    max_tokens=800
                ):
                    chunks.append(chunk)
            await asyncio.to_thread(sync_stream)
            full_content = "".join(chunks)
            print(f"[ORCHESTRATOR] LLM stream completed, {len(chunks)} chunks, full_content length={len(full_content)}")
            # 发送每个 chunk 的 delta 事件
            for chunk in chunks:
                self.emit({
                    "type": "text_delta",
                    "data": {
                        "content": chunk,
                        "messageId": message_id
                    }
                })
        except Exception as e:
            error_msg = f"LLM stream error: {e}"
            print(f"[ERROR] {error_msg}")
            self.emit({
                "type": "error",
                "data": {"message": error_msg}
            })
            full_content = f"（生成内容时出现错误: {e}）"

        # 记录消息
        self.messages.append(Message(
            role="assistant",
            content=full_content,
            agent_id=agent.id
        ))

        # 发送 agent_end 事件
        print(f"[ORCHESTRATOR] EMIT agent_end for {agent.name}")
        self.emit({
            "type": "agent_end",
            "data": {
                "messageId": message_id,
                "agentId": agent.id
            }
        })

        return full_content

    async def start(self):
        """启动课堂 - 教师首先发言"""
        print(f"[ORCHESTRATOR] start() called, topic={self.topic}")
        # 发送课堂开始事件
        self.emit({
            "type": "thinking",
            "data": {"stage": "agent_loading", "agentId": "teacher-1"}
        })

        teacher = self._get_agent_by_role("teacher")
        print(f"[ORCHESTRATOR] teacher agent: {teacher}")
        if teacher:
            print(f"[ORCHESTRATOR] calling _run_agent for teacher")
            await self._run_agent(teacher)
            self.turn_count += 1
            print(f"[ORCHESTRATOR] _run_agent completed, turn_count={self.turn_count}")

        # 提示用户可以参与
        if self.turn_count < self.max_turns:
            self.emit({
                "type": "cue_user",
                "data": {"fromAgentId": teacher.id if teacher else None}
            })
            self._user_pending = True

    async def handle_user_message(self, content: str):
        """处理用户消息"""
        if not self.is_active:
            return

        # 添加用户消息到历史
        self.messages.append(Message(role="user", content=content))

        # 如果是暂停等待用户，触发下一个智能体
        if self._user_pending or self.turn_count < 2:
            self._user_pending = False
            await self._continue()
        else:
            # 用户打断，暂停当前流程，响应用户
            self.emit({
                "type": "cue_user",
                "data": {"fromAgentId": None}  # 不指定下一个，由用户决定
            })

    async def _continue(self):
        """继续课堂流程"""
        if not self.is_active or self.turn_count >= self.max_turns:
            await self._end_classroom()
            return

        next_agent = self._get_next_agent()
        if next_agent:
            await self._run_agent(next_agent)
            self.turn_count += 1

            if self.turn_count < self.max_turns:
                # 提示用户可以参与
                self.emit({
                    "type": "cue_user",
                    "data": {"fromAgentId": next_agent.id}
                })
                self._user_pending = True
            else:
                await self._end_classroom()
        else:
            await self._end_classroom()

    async def _end_classroom(self):
        """结束课堂"""
        self.is_active = False
        self.emit({
            "type": "classroom_end",
            "data": {"reason": "课堂已结束，感谢参与！"}
        })

    async def end(self):
        """主动结束课堂"""
        self.is_active = False
        self.emit({
            "type": "classroom_end",
            "data": {"reason": "用户主动结束课堂"}
        })
