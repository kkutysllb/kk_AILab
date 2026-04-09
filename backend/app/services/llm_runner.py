"""
LLM 实验算法执行服务
支持 LLM 相关的实验算法
"""

import json
import re
from typing import Dict, Any, List
from app.services.llm_service import llm_service


def _estimate_tokens(text: str) -> int:
    """估算 token 数量（中文约 2 字符 = 1 token）"""
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    other_chars = len(text) - chinese_chars
    return chinese_chars // 2 + other_chars // 4


def run_fewshot_chat(config: dict) -> dict:
    """少样本学习对话"""
    examples = config.get("examples", [])
    task_prompt = config.get("task_prompt", "")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 500)

    # 构建少样本提示
    fewshot_prompt = "请学习以下示例的模式：\n\n"
    for i, ex in enumerate(examples):
        fewshot_prompt += f"示例 {i+1}:\n"
        fewshot_prompt += f"  输入: {ex.get('input', '')}\n"
        fewshot_prompt += f"  输出: {ex.get('output', '')}\n\n"
    fewshot_prompt += f"现在请完成以下任务：\n{task_prompt}"

    messages = [{"role": "user", "content": fewshot_prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(fewshot_prompt)
    output_tokens = _estimate_tokens(response)

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "num_examples": len(examples),
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": [
                    {"role": "user", "content": fewshot_prompt, "token_count": input_tokens},
                    {"role": "assistant", "content": response, "token_count": output_tokens}
                ]
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Few-shot Learning",
            "task_type": "completion",
        },
        "examples": examples,
        "task_prompt": task_prompt,
        "response": response,
    }


def run_cot_chat(config: dict) -> dict:
    """思维链推理"""
    task = config.get("task", "")
    enable_cot = config.get("enable_cot", True)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 800)

    if enable_cot:
        prompt = f"""请逐步推理后给出答案。

问题：{task}

请按以下格式回答：
Step 1: [第一步推理]
Step 2: [第二步推理]
...
最终答案: [总结]

"""
    else:
        prompt = f"请直接回答以下问题：\n{task}\n\n答案："

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(prompt)
    output_tokens = _estimate_tokens(response)

    # 解析思维链步骤
    steps = []
    step_pattern = r'Step \d+:\s*(.+?)(?=Step \d+|最终答案:|$)'
    step_matches = re.findall(step_pattern, response, re.DOTALL)
    for s in step_matches:
        if s.strip():
            steps.append(s.strip())

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "num_steps": len(steps),
            "enable_cot": enable_cot,
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": [
                    {"role": "user", "content": prompt, "token_count": input_tokens},
                    {"role": "assistant", "content": response, "token_count": output_tokens, "steps": steps}
                ]
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Chain-of-Thought",
            "enable_cot": enable_cot,
        },
        "task": task,
        "response": response,
        "steps": steps,
    }


def run_structured_output(config: dict) -> dict:
    """结构化输出"""
    task = config.get("task", "")
    output_format = config.get("output_format", "json")
    schema = config.get("schema", {})
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.3)
    max_tokens = config.get("max_tokens", 500)

    # 构建提示
    schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
    if output_format == "json":
        prompt = f"""请根据以下信息，生成符合指定格式的JSON输出。

任务：{task}

要求的JSON格式（包含字段及说明）：
{schema_str}

请直接输出JSON，不要包含其他文字："""
    else:
        prompt = f"""请根据以下信息，生成指定格式的输出。

任务：{task}

要求的格式：
{schema_str}

请直接输出，不要包含其他文字："""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(prompt)
    output_tokens = _estimate_tokens(response)

    # 尝试解析 JSON
    parsed_output = None
    parse_error = None
    if output_format == "json":
        try:
            # 尝试提取 JSON
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                parsed_output = json.loads(json_match.group())
        except json.JSONDecodeError as e:
            parse_error = str(e)

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "output_format": output_format,
            "parsed_successfully": parsed_output is not None,
        },
        "visualization": {
            "type": "structured_output",
            "data": {
                "format": output_format,
                "raw_response": response,
                "parsed_output": parsed_output,
                "schema": schema,
                "parse_error": parse_error,
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Structured Output",
        },
        "task": task,
        "response": response,
        "parsed_output": parsed_output,
        "parse_error": parse_error,
    }


def run_basic_chat(config: dict) -> dict:
    """基础对话"""
    system_prompt = config.get("system_prompt", "你是一个友善的AI助手。")
    user_message = config.get("user_message", "你好！")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 500)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(system_prompt + user_message)
    output_tokens = _estimate_tokens(response)

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message, "token_count": _estimate_tokens(user_message)},
                    {"role": "assistant", "content": response, "token_count": output_tokens}
                ]
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Basic Chat",
        },
        "response": response,
    }


def run_contextual_chat(config: dict) -> dict:
    """上下文对话"""
    system_prompt = config.get("system_prompt", "你是一个友善的AI助手，请记住之前的对话内容。")
    history = config.get("history", [])
    current_message = config.get("current_message", "")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 500)
    history_turns = config.get("history_turns", 3)

    messages = [{"role": "system", "content": system_prompt}]

    # 添加历史消息（限制轮次）
    for h in history[-history_turns * 2:]:
        messages.append(h)

    messages.append({"role": "user", "content": current_message})

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = sum(_estimate_tokens(m.get("content", "")) for m in messages)
    output_tokens = _estimate_tokens(response)

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "history_turns": len(history),
            "included_turns": min(len(history), history_turns),
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": messages + [{"role": "assistant", "content": response, "token_count": output_tokens}]
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Contextual Chat",
        },
        "response": response,
    }


def run_prompt_optimization(config: dict) -> dict:
    """Prompt 优化"""
    original_prompt = config.get("original_prompt", "")
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.7)
    max_tokens = config.get("max_tokens", 800)

    optimization_prompt = f"""请分析并优化以下 Prompt，使其更加清晰、有效。

原始 Prompt：
{original_prompt}

请从以下角度进行优化：
1. 清晰度 - 是否表述清楚任务
2. 完整性 - 是否包含必要的约束和上下文
3. 可执行性 - 模型是否能准确理解并执行
4. 格式 - 是否便于模型解析

请按以下格式输出优化结果：

【优化后的 Prompt】
[优化后的完整 Prompt]

【优化说明】
[简要说明做了哪些优化，为什么]

【测试建议】
[建议如何测试优化后的 Prompt 效果]
"""

    messages = [{"role": "user", "content": optimization_prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(optimization_prompt)
    output_tokens = _estimate_tokens(response)

    # 提取优化后的 Prompt
    optimized_prompt = ""
    match = re.search(r'【优化后的 Prompt】\s*(【优化说明】.*)?', response, re.DOTALL)
    if match:
        optimized_prompt = response.split('【优化后的 Prompt】')[1].split('【优化说明】')[0].strip()

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "visualization": {
            "type": "prompt_comparison",
            "data": {
                "original": original_prompt,
                "optimized": optimized_prompt or response,
                "full_response": response,
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Prompt Optimization",
        },
        "original_prompt": original_prompt,
        "optimized_prompt": optimized_prompt,
        "response": response,
    }


def run_text_classification(config: dict) -> dict:
    """文本分类"""
    task = config.get("task", "")
    categories = config.get("categories", ["正面", "负面", "中性"])
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.3)
    max_tokens = config.get("max_tokens", 100)

    categories_str = "、".join(categories)

    prompt = f"""请对以下文本进行分类。

文本：{task}

可选类别：{categories_str}

请直接输出分类结果，不需要其他说明。
分类："""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(prompt)
    output_tokens = _estimate_tokens(response)

    # 解析分类结果
    predicted_category = None
    for cat in categories:
        if cat in response:
            predicted_category = cat
            break

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "num_categories": len(categories),
            "predicted_category": predicted_category,
        },
        "visualization": {
            "type": "classification_result",
            "data": {
                "task": task,
                "predicted": predicted_category or response,
                "categories": categories,
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Text Classification",
        },
        "task": task,
        "response": response,
        "predicted_category": predicted_category,
    }


def run_summarization(config: dict) -> dict:
    """文本摘要"""
    task = config.get("task", "")
    max_source_length = config.get("max_source_length", 2000)
    model = config.get("model", "MiniMax-M2.7-highspeed")
    temperature = config.get("temperature", 0.3)
    max_tokens = config.get("max_tokens", 300)

    # 截断过长的输入
    truncated_task = task[:max_source_length] if len(task) > max_source_length else task
    if len(task) > max_source_length:
        truncated_task += f"\n...[原文共 {len(task)} 字符，已截断]"

    prompt = f"""请对以下文本进行摘要：

{truncated_task}

摘要要求：
1. 提取关键信息
2. 简洁明了
3. 不超过 {max_tokens} 字符

摘要："""

    messages = [{"role": "user", "content": prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        enable_search=False
    )

    input_tokens = _estimate_tokens(prompt)
    output_tokens = _estimate_tokens(response)

    return {
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": "output_tokens",
            "total_tokens": input_tokens + output_tokens,
            "compression_ratio": round(len(response) / max(len(task), 1), 2),
            "source_truncated": len(task) > max_source_length,
        },
        "visualization": {
            "type": "summarization_result",
            "data": {
                "original_length": len(task),
                "summary": response,
                "compression_ratio": round(len(response) / max(len(task), 1), 2),
            }
        },
        "model_info": {
            "model": model,
            "temperature": temperature,
            "framework": "Summarization",
        },
        "task": task,
        "summary": response,
    }


# 算法映射
ALGORITHM_MAP = {
    "fewshot_chat": run_fewshot_chat,
    "cot_chat": run_cot_chat,
    "structured_output": run_structured_output,
    "basic_chat": run_basic_chat,
    "contextual_chat": run_contextual_chat,
    "prompt_optimization": run_prompt_optimization,
    "text_classification": run_text_classification,
    "summarization": run_summarization,
}
