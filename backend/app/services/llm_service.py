"""
LLM 服务模块
提供大模型调用能力，包括：
- 普通对话
- 网络搜索（通过 Tool Calling）
- 知识文档生成
"""

import json
import re
from typing import Iterator, Optional
from openai import OpenAI

from app.core.config import settings


class LLMService:
    """大模型服务类"""
    
    # MiniMax 网络搜索工具定义
    WEB_SEARCH_TOOL = {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "搜索网络获取最新信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "搜索关键词列表"
                    }
                },
                "required": ["query_list"]
            }
        }
    }
    
    def __init__(self):
        """初始化 LLM 客户端"""
        self.client = OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL
        )
        self.model = settings.LLM_MODEL
        self.enable_web_search = settings.LLM_ENABLE_WEB_SEARCH
    
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
        enable_search: Optional[bool] = None
    ) -> str | Iterator[str]:
        """
        普通对话
        
        Args:
            messages: 消息列表，格式 [{"role": "user", "content": "..."}, ...]
            temperature: 温度参数
            max_tokens: 最大生成 token 数
            stream: 是否流式输出
            enable_search: 是否启用网络搜索（None 则使用全局配置）
        
        Returns:
            如果 stream=False，返回完整响应字符串
            如果 stream=True，返回字符串迭代器
        """
        use_search = enable_search if enable_search is not None else self.enable_web_search
        
        # 如果启用搜索，使用 tool calling
        if use_search:
            return self._chat_with_search(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )
        
        # 普通对话
        if stream:
            return self._chat_stream(messages, temperature, max_tokens)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False
        )
        return response.choices[0].message.content
    
    def _chat_stream(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int
    ) -> Iterator[str]:
        """流式对话"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def _chat_with_search(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        stream: bool
    ) -> str | Iterator[str]:
        """
        带网络搜索的对话
        使用 Tool Calling 实现
        """
        # 第一步：请求模型，提供搜索工具
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=[self.WEB_SEARCH_TOOL],
            tool_choice="auto",
            stream=False
        )
        
        message = response.choices[0].message
        
        # 检查是否需要调用工具
        if message.tool_calls:
            # 执行工具调用（网络搜索）
            tool_messages = self._execute_tool_calls(message.tool_calls)
            
            # 将工具结果追加到对话
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in message.tool_calls
                ]
            })
            messages.extend(tool_messages)
            
            # 第二步：再次请求模型，获取最终回答
            if stream:
                return self._chat_stream(messages, temperature, max_tokens)
            
            final_response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )
            return final_response.choices[0].message.content
        
        # 不需要工具调用，直接返回内容
        return message.content
    
    def _execute_tool_calls(self, tool_calls) -> list[dict]:
        """执行工具调用"""
        tool_messages = []
        
        for tool_call in tool_calls:
            if tool_call.function.name == "search_web":
                # 解析参数
                args = json.loads(tool_call.function.arguments)
                queries = args.get("query_list", [])
                
                # 执行搜索（这里使用模拟实现，后续可以接入真实搜索 API）
                search_results = self._perform_web_search(queries)
                
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(search_results, ensure_ascii=False)
                })
        
        return tool_messages
    
    def _perform_web_search(self, queries: list[str]) -> dict:
        """
        执行网络搜索
        
        注意：这里使用模拟实现
        实际使用时，可以接入：
        - SerpAPI
        - Bing Search API
        - Google Custom Search
        - 或其他搜索服务
        """
        # TODO: 接入真实搜索 API
        return {
            "queries": queries,
            "results": [
                {
                    "title": "搜索功能待接入",
                    "content": f"搜索关键词: {', '.join(queries)}。请接入真实搜索 API 以获取结果。"
                }
            ],
            "note": "当前为模拟搜索结果，请配置真实搜索 API"
        }
    
    def generate_knowledge_doc(
        self,
        topic: str,
        content: str,
        language: str = "zh"
    ) -> str:
        """
        生成知识文档
        
        用于将知识点或实验总结转换为结构化的知识库文档
        
        Args:
            topic: 主题/标题
            content: 原始内容
            language: 输出语言
        
        Returns:
            生成的 Markdown 格式文档
        """
        system_prompt = f"""你是一位专业的技术文档撰写专家。
请将用户提供的内容整理成结构清晰、内容完整的知识文档。

要求：
1. 使用 Markdown 格式输出
2. 包含标题、概述、详细内容、总结等部分
3. 语言：{'中文' if language == 'zh' else 'English'}
4. 适当使用列表、代码块、表格等格式增强可读性
5. 保持技术准确性，必要时补充背景知识
"""
        
        user_prompt = f"""主题：{topic}

原始内容：
{content}

请生成完整的知识文档："""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return self.chat(messages, temperature=0.5, enable_search=True)
    
    def summarize_content(
        self,
        content: str,
        max_length: int = 500
    ) -> str:
        """
        总结内容
        
        Args:
            content: 需要总结的文本
            max_length: 总结的最大长度（字符数）
        
        Returns:
            总结后的文本
        """
        prompt = f"""请将以下内容总结为 {max_length} 字以内的摘要：

{content}

摘要："""
        
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, temperature=0.3, enable_search=False)
    
    def answer_question(
        self,
        question: str,
        context: Optional[str] = None,
        enable_search: bool = True
    ) -> str:
        """
        回答问题
        
        Args:
            question: 问题
            context: 上下文信息（可选）
            enable_search: 是否启用网络搜索
        
        Returns:
            回答内容
        """
        if context:
            prompt = f"""基于以下上下文回答问题：

上下文：
{context}

问题：{question}
"""
        else:
            prompt = question
        
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, temperature=0.7, enable_search=enable_search)


# 全局 LLM 服务实例
llm_service = LLMService()
