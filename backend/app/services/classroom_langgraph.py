"""
LangGraph 多智能体编排器
基于 KKMAIC 架构设计
"""

import asyncio
from typing import Annotated, Any, TypedDict, Optional, Callable
from dataclasses import dataclass, field

from langgraph.graph import StateGraph, START, END
from langgraph.graph import add
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.services.agent_factory import AgentConfig


@dataclass
class Message:
    """对话消息"""
    role: str  # user, assistant
    content: str
    agent_id: Optional[str] = None


def create_classroom_state(agents: list[AgentConfig], max_turns: int):
    """创建课堂状态类"""
    class ClassroomState(TypedDict):
        topic: str
        content: str
        agents: list[AgentConfig]
        max_turns: int
        language_model: Any  # BaseChatModel

        current_agent_id: str | None
        turn_count: int
        messages: list[Message]
        should_end: bool

    return ClassroomState


def director_node(state: dict) -> dict:
    """导演节点 - 决定哪个 Agent 发言"""
    turn_count = state["turn_count"]
    max_turns = state["max_turns"]
    agents = state["agents"]

    # 达到最大轮次，结束
    if turn_count >= max_turns:
        return {"should_end": True}

    # 单 Agent 或第一轮 - 教师优先
    if len(agents) == 0:
        return {"should_end": True}

    teacher = next((a for a in agents if a.role == "teacher"), agents[0])

    if turn_count == 0:
        return {"current_agent_id": teacher.id, "should_end": False}

    # 轮流机制：教师 -> 助教 -> 学生 -> 教师...
    role_order = ["teacher", "assistant", "student"]
    current_idx = 0
    if state.get("current_agent_id"):
        for i, a in enumerate(agents):
            if a.id == state["current_agent_id"]:
                current_idx = i
                break

    next_idx = (current_idx + 1) % len(agents)
    next_agent = agents[next_idx]

    return {"current_agent_id": next_agent.id, "should_end": False}


def director_condition(state: dict) -> str:
    """导演节点条件判断"""
    if state["should_end"]:
        return END
    return "agent_generate"


async def agent_generate_node(state: dict) -> dict:
    """Agent 生成节点 - 让 Agent 生成内容"""
    import app.services.llm_service as llm_service

    current_agent_id = state["current_agent_id"]
    agent = next((a for a in state["agents"] if a.id == current_agent_id), None)

    if not agent:
        return {"should_end": True}

    message_id = f"{agent.id}-{state['turn_count']}"

    # 通过回调发送事件（这里只能返回状态，事件由调用方处理）
    # 注：LangGraph 的 StateGraph 不支持直接流式输出，需要用 Checkpointable 版本

    # 构建 prompt
    system_prompt = build_agent_prompt(agent, state["topic"], state["content"])

    # 消息历史
    history = state.get("messages", [])
    history_messages = [SystemMessage(content=system_prompt)]
    for msg in history:
        if msg.role == "user":
            history_messages.append(HumanMessage(content=msg.content))
        else:
            history_messages.append(AIMessage(content=msg.content))

    # 如果没有消息，加一个开场白
    if not history:
        history_messages.append(HumanMessage(content=f"请以{agent.name}的身份，讲解关于「{state['topic']}」的内容。"))

    # 调用 LLM（同步调用，LangGraph 会处理）
    lm = llm_service.llm_service.chat
    response = lm(
        messages=[{"role": m.type if hasattr(m, 'type') else m.role, "content": m.content} for m in history_messages],
        temperature=0.7,
        max_tokens=800,
    )

    full_content = response if isinstance(response, str) else ""

    # 更新消息历史
    new_messages = history + [Message(role="assistant", content=full_content, agent_id=agent.id)]

    return {
        "turn_count": state["turn_count"] + 1,
        "messages": new_messages,
        "current_agent_id": None,
    }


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


def create_classroom_graph():
    """创建课堂状态图"""
    graph = StateGraph(dict)  # 使用 dict 作为状态类型

    graph.add_node("director", director_node)
    graph.add_node("agent_generate", agent_generate_node)

    graph.add_edge(START, "director")
    graph.add_conditional_edges(
        "director",
        director_condition,
        {
            "agent_generate": "agent_generate",
            END: END,
        }
    )
    graph.add_edge("agent_generate", "director")

    return graph.compile()


class ClassroomOrchestratorV2:
    """课堂编排器 V2 - 基于 LangGraph"""

    def __init__(self, topic: str, content: str, agents: list[AgentConfig],
                 event_callback: Callable, max_turns: int = 20):
        self.topic = topic
        self.content = content
        self.agents = agents
        self.event_callback = event_callback
        self.max_turns = max_turns
        self.graph = create_classroom_graph()

    async def run(self):
        """运行课堂图"""
        initial_state = {
            "topic": self.topic,
            "content": self.content,
            "agents": self.agents,
            "max_turns": self.max_turns,
            "language_model": None,
            "current_agent_id": None,
            "turn_count": 0,
            "messages": [],
            "should_end": False,
        }

        # 通过 LangGraph 的 stream 模式运行
        # 使用 streamMode="values" 获取每个步骤的状态
        last_state = initial_state

        async for state in self.graph.astream(initial_state, stream_mode="values"):
            last_state = state

            # 根据状态变化发送事件
            if "current_agent_id" in state and state["current_agent_id"]:
                agent = next((a for a in self.agents if a.id == state["current_agent_id"]), None)
                if agent:
                    self.event_callback({
                        "type": "agent_start",
                        "data": {
                            "messageId": f"{agent.id}-{state.get('turn_count', 0)}",
                            "agentId": agent.id,
                            "agentName": agent.name,
                            "agentAvatar": agent.avatar,
                            "agentColor": agent.color,
                        }
                    })

            # 检查是否结束
            if state.get("should_end"):
                self.event_callback({
                    "type": "classroom_end",
                    "data": {"reason": "课堂已结束"}
                })
                break

        return last_state
