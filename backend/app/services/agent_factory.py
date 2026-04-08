"""
智能体工厂模块
根据知识文章生成 AI 教师/助教/同学配置
"""

import json
import uuid
from typing import List
from pydantic import BaseModel
from app.services.llm_service import LLMService


class AgentConfig(BaseModel):
    """智能体配置"""
    id: str
    name: str
    role: str  # teacher, assistant, student
    persona: str
    avatar: str
    color: str
    priority: int  # 发言优先级


# 可用的头像和颜色
AVAILABLE_AVATARS = [
    "👨‍🏫",  # teacher
    "👩‍🏫",  # teacher
    "📚",   # assistant
    "🤖",   # assistant
    "👨‍🎓",  # student
    "👩‍🎓",  # student
]

COLOR_PALETTE = [
    "#4F46E5",  # indigo
    "#0891B2",  # cyan
    "#059669",  # emerald
    "#D97706",  # amber
    "#DC2626",  # red
    "#7C3AED",  # violet
]

# 中文名字库
TEACHER_NAMES = ["李老师", "王老师", "张老师", "陈老师", "刘老师"]
ASSISTANT_NAMES = ["小助", "小助理", "学助教", "答疑师"]
STUDENT_NAMES = ["小明", "小红", "小华", "小强", "小丽", "阿杰", "阿伟"]


def generate_default_agents() -> List[AgentConfig]:
    """生成默认的智能体配置（不调用 LLM）"""
    return [
        AgentConfig(
            id="teacher-1",
            name="李老师",
            role="teacher",
            persona="专业、耐心、循循善诱，擅长用通俗易懂的语言讲解复杂概念",
            avatar="👨‍🏫",
            color=COLOR_PALETTE[0],
            priority=10
        ),
        AgentConfig(
            id="assistant-1",
            name="小助",
            role="assistant",
            persona="热情、细致，随时补充细节和实际应用案例",
            avatar="📚",
            color=COLOR_PALETTE[1],
            priority=7
        ),
        AgentConfig(
            id="student-1",
            name="小明",
            role="student",
            persona="好奇、活跃、爱提问，代表学习者视角",
            avatar="👨‍🎓",
            color=COLOR_PALETTE[2],
            priority=5
        ),
    ]


async def generate_agents(
    topic: str,
    content: str,
    language: str = "zh-CN"
) -> List[AgentConfig]:
    """
    使用 LLM 生成智能体配置

    Args:
        topic: 课程主题
        content: 课程内容摘要
        language: 语言

    Returns:
        智能体配置列表
    """
    llm = LLMService()

    prompt = f"""为以下课程主题生成3个智能体角色配置:

课程主题: {topic}

要求:
- 1个教师(teacher): 负责主讲，讲解核心概念
- 1个助教(assistant): 辅助讲解，补充细节和应用
- 1个同学(student): 代表学习者视角提问和讨论

每个角色需要生成:
- name: 中文名字，2-3个字
- role: teacher/assistant/student
- persona: 2-3句话描述角色性格和教学风格

请直接返回 JSON 数组，格式如下（不要有其他内容）:
[
  {{"name": "名字", "role": "teacher", "persona": "性格描述"}},
  {{"name": "名字", "role": "assistant", "persona": "性格描述"}},
  {{"name": "名字", "role": "student", "persona": "性格描述"}}
]"""

    try:
        result = llm.chat(
            messages=[
                {"role": "system", "content": "你是一个课程设计助手，擅长生成AI教学角色的配置。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )

        # 解析 JSON
        agents_data = json.loads(result)

        # 构建完整的 AgentConfig
        agents = []
        for i, agent_data in enumerate(agents_data):
            role = agent_data.get("role", "student")
            agent = AgentConfig(
                id=f"agent-{i+1}",
                name=agent_data.get("name", STUDENT_NAMES[i] if role == "student" else ASSISTANT_NAMES[i] if role == "assistant" else TEACHER_NAMES[i]),
                role=role,
                persona=agent_data.get("persona", ""),
                avatar=AVAILABLE_AVATARS[i % len(AVAILABLE_AVATARS)],
                color=COLOR_PALETTE[i % len(COLOR_PALETTE)],
                priority={"teacher": 10, "assistant": 7, "student": 5}.get(role, 5)
            )
            agents.append(agent)

        return agents

    except Exception as e:
        # 如果 LLM 调用失败，返回默认配置
        print(f"[WARN] Failed to generate agents with LLM: {e}, using defaults")
        return generate_default_agents()
