"""
Agent 算法执行服务
支持 Agent 相关的实验算法
"""

import json
import re
from typing import Dict, Any, List, Callable
from app.services.llm_service import llm_service


def _estimate_tokens(text: str) -> int:
    """估算 token 数量（中文约 2 字符 = 1 token）"""
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    other_chars = len(text) - chinese_chars
    return chinese_chars // 2 + other_chars // 4


class MockTool:
    """模拟工具库"""

    @staticmethod
    def calculator(expr: str) -> str:
        """计算器工具"""
        try:
            # 安全评估（只允许基本运算）
            if re.match(r'^[\d\s\+\-\*\/\.\(\)]+$', expr):
                result = eval(expr)
                return f"计算结果: {result}"
            return "表达式包含不允许的字符"
        except Exception as e:
            return f"计算错误: {str(e)}"

    @staticmethod
    def search(query: str) -> str:
        """搜索工具（模拟）"""
        return f"关于 '{query}' 的搜索结果：\n1. 相关概念A - 简要说明\n2. 相关概念B - 简要说明\n3. 相关概念C - 简要说明"

    @staticmethod
    def weather(city: str) -> str:
        """天气查询工具（模拟）"""
        return f"{city}的天气：晴朗，温度25°C，湿度50%"

    @staticmethod
    def wiki(query: str) -> str:
        """百科查询工具（模拟）"""
        return f"关于 '{query}' 的百科信息：\n这是一个关于该主题的简要介绍...（模拟数据）"


TOOLS = {
    "calculator": MockTool.calculator,
    "search": MockTool.search,
    "weather": MockTool.weather,
    "wiki": MockTool.wiki,
}


def run_react(config: dict) -> dict:
    """ReAct 模式执行"""
    task = config.get("task", "")
    tools = config.get("tools", ["calculator"])
    max_steps = config.get("max_steps", 5)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 800)

    # 获取可用工具
    available_tools = {k: v for k, v in TOOLS.items() if k in tools}
    tools_desc = "\n".join([f"- {name}: {desc.__doc__ or ''}" for name, desc in available_tools.items()])

    # 构建 ReAct 提示
    react_prompt = f"""你是一个 ReAct Agent，可以通过工具来完成任务。

任务: {task}

你可以通过以下工具来完成任务：
{tools_desc}

请按照以下格式推理：
Thought: 你现在的思考
Action: 工具名称
Action Input: 工具输入
Observation: 工具输出
... (重复直到你认为任务完成)
Final Answer: 最终答案"""

    messages = [{"role": "user", "content": react_prompt}]

    # 流式调用 LLM
    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 解析 ReAct 输出
    steps = _parse_react_output(response)
    final_answer = _extract_final_answer(response)

    return {
        "metrics": {
            "total_steps": len(steps),
            "task_completed": bool(final_answer),
            "num_tools_used": len(set(s.get("action") for s in steps if s.get("action"))),
        },
        "visualization": {
            "type": "agent_trace",
            "data": {
                "task": task,
                "steps": steps,
                "final_answer": final_answer,
                "tools_used": list(set(s.get("action") for s in steps if s.get("action"))),
            }
        },
        "model_info": {
            "model": model,
            "framework": "ReAct",
            "tools": list(available_tools.keys()),
            "max_steps": max_steps,
        },
        "task": task,
        "response": response,
        "steps": steps,
        "final_answer": final_answer,
    }


def run_tool_use(config: dict) -> dict:
    """基础工具调用"""
    task = config.get("task", "")
    tools = config.get("tools", ["calculator"])
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.3)
    max_tokens = config.get("max_tokens", 500)

    available_tools = {k: v for k, v in TOOLS.items() if k in tools}
    tools_desc = "\n".join([f"- {name}: {desc.__doc__ or ''}" for name, desc in available_tools.items()])

    # 构建提示
    prompt = f"""请使用以下工具完成任务。

任务: {task}

可用工具：
{tools_desc}

请直接调用合适的工具来完成任务。"""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 解析工具调用
    tool_calls = _parse_tool_calls(response)

    return {
        "metrics": {
            "num_tool_calls": len(tool_calls),
            "task_completed": len(tool_calls) > 0,
        },
        "visualization": {
            "type": "tool_calls",
            "data": {
                "task": task,
                "tool_calls": tool_calls,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Tool Use",
            "tools": list(available_tools.keys()),
        },
        "task": task,
        "response": response,
        "tool_calls": tool_calls,
    }


def run_memory(config: dict) -> dict:
    """对话记忆"""
    system_prompt = config.get("system_prompt", "你是一个友善的助手。")
    history = config.get("history", [])
    history_turns = config.get("history_turns", 5)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 500)

    messages = [{"role": "system", "content": system_prompt}]

    # 添加历史消息
    for h in history[-history_turns * 2:]:
        messages.append(h)

    # 询问关于记忆的问题
    prompt = "请基于之前的对话，总结我们讨论的主要内容。"
    messages.append({"role": "user", "content": prompt})

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    return {
        "metrics": {
            "history_turns": len(history),
            "included_turns": min(len(history), history_turns),
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": messages + [{"role": "assistant", "content": response}],
                "summary": response,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Conversation Memory",
        },
        "response": response,
        "history_summary": response,
    }


def run_task_decomposition(config: dict) -> dict:
    """任务分解"""
    task = config.get("task", "")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 800)

    prompt = f"""请将以下任务分解为2-5个简单步骤。

任务: {task}

请按以下格式输出：
Step 1: [第一步要做的事情]
Step 2: [第二步要做的事情]
...
（总共2-5步）

每个步骤应该：
1. 清晰明确
2. 可以独立执行
3. 按合理顺序排列"""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 解析步骤
    steps = _parse_decomposition_steps(response)

    return {
        "metrics": {
            "num_steps": len(steps),
            "task_length": len(task),
        },
        "visualization": {
            "type": "task_tree",
            "data": {
                "task": task,
                "steps": steps,
                "full_response": response,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Task Decomposition",
        },
        "task": task,
        "response": response,
        "steps": steps,
    }


def run_tot(config: dict) -> dict:
    """思维树 (Tree of Thought)"""
    task = config.get("task", "")
    num_thoughts = config.get("num_thoughts", 3)
    max_depth = config.get("max_depth", 3)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 1000)

    prompt = f"""请用思维树的方式解决以下问题，探索 {num_thoughts} 种不同的推理路径。

问题: {task}

请按以下格式输出，展示多种可能的推理方向：

Thought Path 1:
- 思考1.1
- 思考1.2
- 结论1

Thought Path 2:
- 思考2.1
- 思考2.2
- 结论2

Thought Path 3:
- 思考3.1
- 思考3.2
- 结论3

最后给出最佳路径的推荐。"""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 解析思维路径
    paths = _parse_tot_response(response, num_thoughts)

    return {
        "metrics": {
            "num_paths": len(paths),
            "max_depth": max_depth,
        },
        "visualization": {
            "type": "thought_tree",
            "data": {
                "task": task,
                "paths": paths,
                "full_response": response,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Tree of Thought",
            "num_thoughts": num_thoughts,
            "max_depth": max_depth,
        },
        "task": task,
        "response": response,
        "paths": paths,
    }


def run_multi_tool(config: dict) -> dict:
    """多工具组合"""
    task = config.get("task", "")
    tools = config.get("tools", ["calculator", "search"])
    max_steps = config.get("max_steps", 8)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.5)
    max_tokens = config.get("max_tokens", 800)

    available_tools = {k: v for k, v in TOOLS.items() if k in tools}
    tools_desc = "\n".join([f"- {name}: {desc.__doc__ or ''}" for name, desc in available_tools.items()])

    prompt = f"""你是一个多工具 Agent，可以组合使用多个工具来完成复杂任务。

任务: {task}

可用工具：
{tools_desc}

请规划并执行工具调用链来完成这个任务。最多使用 {max_steps} 步。

格式：
1. [工具名] -> [输入] -> [输出]
2. [工具名] -> [输入] -> [输出]
...
最终结果: [总结]"""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 解析工具链
    tool_chain = _parse_tool_chain(response)

    return {
        "metrics": {
            "chain_length": len(tool_chain),
            "tools_used": len(set(tc.get("tool") for tc in tool_chain if tc.get("tool"))),
        },
        "visualization": {
            "type": "tool_chain",
            "data": {
                "task": task,
                "tool_chain": tool_chain,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Multi-Tool Chaining",
            "tools": list(available_tools.keys()),
        },
        "task": task,
        "response": response,
        "tool_chain": tool_chain,
    }


def run_reflexion(config: dict) -> dict:
    """反思与改进"""
    task = config.get("task", "")
    max_retries = config.get("max_retries", 2)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 800)

    # 第一轮：执行任务
    prompt1 = f"""请完成以下任务：

任务: {task}

请直接给出你的回答或解决方案。"""

    response1 = llm_service.chat(
        messages=[{"role": "user", "content": prompt1}],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    # 第二轮：反思
    prompt2 = f"""请反思你刚才的回答：

初始回答: {response1}

请检查：
1. 回答中是否有错误或遗漏？
2. 是否有可以改进的地方？
3. 如果有更好的方法会是什么？

然后给出一个改进后的版本。"""

    response2 = llm_service.chat(
        messages=[
            {"role": "user", "content": prompt1},
            {"role": "assistant", "content": response1},
            {"role": "user", "content": prompt2},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    return {
        "metrics": {
            "max_retries": max_retries,
            "improvement_steps": 2,
        },
        "visualization": {
            "type": "reflexion",
            "data": {
                "task": task,
                "initial_response": response1,
                "reflected_response": response2,
                "improvements": "见改进后的回答",
            }
        },
        "model_info": {
            "model": model,
            "framework": "Reflexion",
        },
        "task": task,
        "initial_response": response1,
        "reflected_response": response2,
    }


def run_long_term_memory(config: dict) -> dict:
    """长期记忆（模拟）"""
    task = config.get("task", "")
    memory_type = config.get("memory_type", "vector")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 500)

    # 模拟长期记忆检索
    prompt = f"""你正在从一个长期记忆系统中检索信息。

检索查询: {task}

系统返回了以下相关记忆片段：
1. [记忆片段1] - 相关度: 0.95
2. [记忆片段2] - 相关度: 0.87
3. [记忆片段3] - 相关度: 0.72

请基于这些记忆片段，回答检索查询。

回答："""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    return {
        "metrics": {
            "memory_type": memory_type,
            "retrieved_memories": 3,
        },
        "visualization": {
            "type": "memory_retrieval",
            "data": {
                "query": task,
                "retrieved_memories": [
                    {"content": "[记忆片段1]", "relevance": 0.95},
                    {"content": "[记忆片段2]", "relevance": 0.87},
                    {"content": "[记忆片段3]", "relevance": 0.72},
                ],
                "response": response,
            }
        },
        "model_info": {
            "model": model,
            "framework": "Long-Term Memory",
            "memory_type": memory_type,
        },
        "task": task,
        "response": response,
    }


# ── 辅助函数 ──────────────────────────────────────────────────────────────────

def _parse_react_output(response: str) -> List[Dict[str, str]]:
    """解析 ReAct 输出为步骤列表"""
    steps = []
    # 匹配 Thought/Action/Action Input/Observation
    pattern = r'(Thought|Action|Action Input|Observation):\s*(.+?)(?=\n(?:Thought|Action|Action Input|Observation|Final Answer):|$)'
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)

    current_step = {}
    current_key = None

    for key, value in matches:
        key = key.strip().lower()
        value = value.strip()

        if key == "thought":
            if current_key == "observation" and current_step:
                steps.append(current_step)
                current_step = {}
            current_step["thought"] = value
            current_key = key
        elif key == "action":
            current_step["action"] = value
            current_key = key
        elif key == "action input":
            current_step["action_input"] = value
            current_key = key
        elif key == "observation":
            current_step["observation"] = value
            current_key = key

    if current_step:
        steps.append(current_step)

    return steps


def _extract_final_answer(response: str) -> str:
    """提取最终答案"""
    match = re.search(r'Final Answer:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_tool_calls(response: str) -> List[Dict[str, str]]:
    """解析工具调用"""
    tool_calls = []
    # 简单的工具调用解析
    pattern = r'调用工具[：:]\s*(\w+)|使用工具[：:]\s*(\w+)'
    matches = re.findall(pattern, response)
    for m in matches:
        tool_name = m[0] or m[1]
        if tool_name in TOOLS:
            tool_calls.append({"tool": tool_name, "status": "executed"})
    return tool_calls


def _parse_decomposition_steps(response: str) -> List[str]:
    """解析分解步骤"""
    steps = []
    pattern = r'Step \d+[:：]\s*(.+?)(?=Step \d+|$)'
    matches = re.findall(pattern, response, re.DOTALL)
    for m in matches:
        step = m.strip()
        if step:
            steps.append(step)
    return steps


def _parse_tot_response(response: str, num_paths: int) -> List[Dict[str, Any]]:
    """解析思维树响应"""
    paths = []
    for i in range(1, num_paths + 1):
        path_pattern = f'Thought Path {i}:(.+?)(?:Thought Path {i+1}:|$)'
        match = re.search(path_pattern, response, re.DOTALL)
        if match:
            content = match.group(1).strip()
            # 提取子步骤
            step_pattern = r'[-*]\s*(.+)'
            steps = re.findall(step_pattern, content)
            conclusion_match = re.search(r'结论\d*[:：]\s*(.+)', content, re.IGNORECASE)
            paths.append({
                "path_id": i,
                "steps": [s.strip() for s in steps if s.strip()],
                "conclusion": conclusion_match.group(1).strip() if conclusion_match else "",
            })
    return paths


def _parse_tool_chain(response: str) -> List[Dict[str, str]]:
    """解析工具链"""
    chain = []
    pattern = r'(\d+)\.\s*\[?(\w+)\]?\s*->\s*(.+?)\s*->\s*(.+?)(?:\n|$)'
    matches = re.findall(pattern, response)
    for step_num, tool, tool_input, tool_output in matches:
        chain.append({
            "step": int(step_num),
            "tool": tool,
            "input": tool_input.strip(),
            "output": tool_output.strip(),
        })
    return chain


# 算法映射
ALGORITHM_MAP = {
    "react": run_react,
    "tool_use": run_tool_use,
    "memory": run_memory,
    "task_decomposition": run_task_decomposition,
    "tot": run_tot,
    "multi_tool": run_multi_tool,
    "reflexion": run_reflexion,
    "long_term_memory": run_long_term_memory,
}
