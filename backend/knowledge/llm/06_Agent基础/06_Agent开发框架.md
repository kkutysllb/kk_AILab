# Agent开发框架

## 1. 技术概述

### 1.1 技术定义和核心思想

AI Agent（人工智能代理）是一种能够自主感知环境、进行决策并执行动作的智能系统。与传统的静态AI模型不同，Agent具备**自主性（Autonomy）**、**反应性（Reactivity）**、**社交能力（Social Ability）**和**主动性（Pro-activity）**四大核心特性。Agent开发框架则是构建、部署和管理这些AI Agent的综合性软件工程平台，提供了从底层模型调用到上层应用编排的完整技术栈。

现代Agent开发框架的核心思想可以概括为"**Chain-Prompt-RAG-Tool**"四位一体架构：Chain（链式调用）负责控制执行流程，Prompt（提示工程）管理人机交互方式，RAG（检索增强生成）扩展知识边界，Tool（工具调用）拓展物理世界交互能力。这种架构使AI系统从被动的"问答机器"进化为主动的"执行者"。

### 1.2 发展历史和里程碑

**2022年11月 - 概念萌芽期**：OpenAI发布ChatGPT，引发业界对大语言模型应用的热潮。早期开发者开始探索通过API调用构建对话式应用。

**2023年3月 - 框架雏形期**：LangChain发布首个版本，首次系统性地提出LCEL（LangChain Expression Language）链式调用范式，开创了Agent框架的先河。

**2023年8月 - 工具调用突破**：OpenAI引入Function Calling能力，使LLM能够结构化地调用外部工具，标志着Agent"工具使用"能力的成熟。

**2023年10月 - 多Agent协作兴起**：AutoGen（微软）发布，引入多Agent对话协作范式；CrewAI、ChatDev等框架相继问世。

**2024年 - 工业级框架成熟**：Semantic Kernel、LangGraph等框架发布，引入状态机、图执行等高级抽象；Phi-3、Claude 3.5等模型原生支持Agent能力。

**2024年下半年至今 - Agent基础设施完善**：MCP（Model Context Protocol）协议标准化，Agent运行时环境成熟，安全与监控机制完善。

### 1.3 应用场景

| 场景类别 | 具体应用 | 核心能力需求 |
|---------|---------|-------------|
| **智能客服** | 企业级问答系统、售后支持 | 多轮对话、意图识别、情感分析 |
| **自动化办公** | 日程管理、邮件处理、文档生成 | 工具调用、API集成、任务编排 |
| **代码开发** | AI编程助手、代码审查、自动化测试 | 代码理解、工具执行、多Agent协作 |
| **数据分析** | 商业智能、自然语言查询、报表生成 | SQL生成、可视化、推理分析 |
| **科研辅助** | 文献检索、实验设计、论文写作 | 知识检索、内容生成、逻辑推理 |
| **智能体系统** | 具身AI、游戏NPC、自动驾驶决策 | 长期记忆、规划推理、多模态感知 |

---

## 2. 技术原理

### 2.1 核心机制

#### 2.1.1 ReAct范式（Reasoning + Acting）

ReAct是目前最广泛采用的Agent执行范式，其核心思想是让Agent在"思考"（Reasoning）和"行动"（Acting）之间交替进行，直至完成任务。

$$Agent_{state_{t+1}} = f(Agent_{state_t}, Observation_t, Reasoning_t)$$

其中，推理过程可形式化为：

$$r_t = Prompt(LLM, [r_{t-1}, obs_t, action_space])$$

行动选择过程为：

$$a_t = Select(Tools, r_t)$$

执行反馈更新状态：

$$obs_{t+1} = Execute(a_t) \rightarrow Agent_{state_{t+1}}$$

**ReAct的工作流程**：

1. **Thought（思考）**：分析当前状态，决定下一步行动
2. **Action（行动）**：选择并执行工具或生成响应
3. **Observation（观察）**：获取行动结果
4. **循环**：重复直至达到终止条件

```python
# ReAct核心伪代码
def react_loop(task, agent):
    history = []
    max_iterations = 10
    
    for i in range(max_iterations):
        # 思考阶段
        thought = agent.think(task, history)
        
        # 决策阶段
        if thought.is_final_answer:
            return thought.answer
        
        # 行动阶段
        action = agent.decide_action(thought, available_tools)
        result = action.execute()
        
        # 更新历史
        history.append((thought, action, result))
```

#### 2.1.2 规划与子目标分解

Agent的核心能力之一是将复杂任务分解为可执行的子目标序列。这通常通过以下数学模型描述：

给定任务 $T$，定义子目标集合 $G = \{g_1, g_2, ..., g_n\}$，满足：

$$\bigcup_{i=1}^{n} g_i = T, \quad g_i \prec g_{i+1}$$

其中 $\prec$ 表示偏序关系，即子目标之间存在执行先后依赖。现代框架通常采用"树状分解"或"链状分解"策略：

**树状分解（Tree Decomposition）**：适用于复杂并行任务

$$\text{HierarchicalPlanning}(T) \rightarrow \text{Tree}(G, E)$$

**链状分解（Chain Decomposition）**：适用于线性依赖任务

$$\text{SequentialPlanning}(T) \rightarrow [g_1 \rightarrow g_2 \rightarrow ... \rightarrow g_n]$$

#### 2.1.3 记忆机制

Agent的记忆系统是维持长期一致性的关键，通常包含三层架构：

| 记忆层级 | 容量 | 保留时间 | 典型实现 |
|---------|-----|---------|---------|
| **感官记忆** | 极小 | 即时 | 最近N轮对话 |
| **工作记忆** | 中等 | 会话级 | 向量数据库 |
| **长期记忆** | 无限 | 持久化 | 外部知识库 |

记忆检索的数学表示：

$$M_{retrieved} = \text{Top}_k( \text{Embed}(q) \cdot \text{Embed}(M_{all})^T )$$

其中 $q$ 为当前查询，$M_{all}$ 为记忆池，$k$ 为检索条数。

### 2.2 关键技术点

#### 2.2.1 工具调用（Tool Calling）

工具调用是Agent与外部世界交互的桥梁。现代LLM（如GPT-4、Claude 3.5）原生支持结构化工具调用：

```json
{
  "tool_calls": [{
    "id": "call_abc123",
    "type": "function",
    "function": {
      "name": "search_database",
      "arguments": "{\"query\": \"销售额统计\", \"date_range\": \"2024Q4\"}"
    }
  }]
}
```

工具调用的关键挑战包括：
- **函数签名设计**：如何设计清晰、无歧义的函数接口
- **参数验证**：如何确保LLM生成有效的参数
- **错误处理**：如何优雅地处理工具执行失败

#### 2.2.2 检索增强生成（RAG）

RAG通过外部知识库扩展LLM的知识边界，其Pipeline为：

$$Answer = LLM(Prompt \oplus Retrieve(KnowledgeBase, Query))$$

典型RAG流程：

1. **向量化**：$d_i = \text{Embed}(chunk_i)$
2. **索引**：构建向量索引结构（如FAISS）
3. **检索**：$Context = \text{Top}_k(\text{Embed}(query) \cdot D^T)$
4. **生成**：$\text{Answer} = LLM([Query, Context])$

#### 2.2.3 多Agent协作

多Agent系统通过Agent间的协作解决复杂问题，主要模式包括：

**协作模式（Collaboration）**：

$$\text{Result} = \text{Aggregate}(Agent_1(task_1), Agent_2(task_2), ..., Agent_n(task_n))$$

**层级模式（Hierarchy）**： Supervisor分配任务给下属Agent

**辩论模式（Debate）**： 多个Agent对方案进行论证，最终达成共识

#### 2.2.4 状态管理

在复杂对话和任务执行中，状态管理至关重要。主流框架采用以下方案：

```python
# 状态机模式
class AgentState(TypedDict):
    messages: List[BaseMessage]
    current_task: str
    task_history: List[TaskResult]
    context: Dict[str, Any]
    next_action: Optional[str]
```

### 2.3 优缺点分析

| 维度 | 优势 | 劣势 |
|-----|-----|-----|
| **开发效率** | 快速原型开发，丰富的组件库 | 学习曲线陡峭，文档质量参差不齐 |
| **灵活性** | 高度可定制，支持自定义组件 | 配置复杂，调试困难 |
| **可扩展性** | 支持插件化开发，多模态扩展 | 版本迭代快，升级成本高 |
| **可靠性** | 企业级特性（监控、日志） | LLM输出不可控，边界情况处理复杂 |
| **性能** | 支持异步、流式输出 | Token消耗大，响应延迟不稳定 |
| **生态** | 活跃的社区，大量预置集成 | 框架间迁移成本高，锁定效应 |

---

## 3. 代码实现

### 3.1 基础Agent框架实现

以下是一个完整的Python Agent实现，涵盖ReAct范式、工具调用和记忆机制：

```python
from __future__ import annotations
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TypedDict
from openai import OpenAI
import numpy as np

# ============== 类型定义 ==============

class AgentAction(TypedDict):
    """Agent执行的动作"""
    tool: Optional[str]
    tool_input: Optional[Dict[str, Any]]
    log: str

@dataclass
class AgentState:
    """Agent内部状态"""
    messages: List[Dict[str, str]] = field(default_factory=list)
    memory: List[Dict[str, Any]] = field(default_factory=list)
    task_history: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

# ============== 工具系统 ==============

class BaseTool(ABC):
    """工具基类"""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称"""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """工具描述"""
        pass
    
    @property
    @abstractmethod
    def parameters(self) -> dict:
        """工具参数schema（JSON Schema格式）"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> str:
        """执行工具逻辑"""
        pass

class ToolRegistry:
    """工具注册中心"""
    
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool) -> None:
        """注册工具"""
        self._tools[tool.name] = tool
    
    def get(self, name: str) -> Optional[BaseTool]:
        """获取工具"""
        return self._tools.get(name)
    
    def get_all_schemas(self) -> List[Dict[str, Any]]:
        """获取所有工具的schema"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            }
            for tool in self._tools.values()
        ]
    
    def call(self, name: str, **kwargs) -> str:
        """调用工具"""
        tool = self.get(name)
        if not tool:
            return f"Error: Tool '{name}' not found"
        try:
            return tool.execute(**kwargs)
        except Exception as e:
            return f"Error executing tool '{name}': {str(e)}"

# ============== 预置工具实现 ==============

class CalculatorTool(BaseTool):
    """计算器工具"""
    
    @property
    def name(self) -> str:
        return "calculator"
    
    @property
    def description(self) -> str:
        return "执行数学计算，支持基本运算和科学计算"
    
    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4'"
                }
            },
            "required": ["expression"]
        }
    
    def execute(self, expression: str) -> str:
        # 安全评估数学表达式
        allowed_chars = set("0123456789+-*/().e ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression"
        try:
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"

class SearchTool(BaseTool):
    """搜索工具（模拟）"""
    
    def __init__(self):
        self._knowledge_base = {
            "python": "Python是一种高级编程语言，由Guido van Rossum创建。",
            "机器学习": "机器学习是人工智能的一个分支，研究如何让计算机从数据中学习。",
            "深度学习": "深度学习是机器学习的一个子领域，使用多层神经网络。"
        }
    
    @property
    def name(self) -> str:
        return "search"
    
    @property
    def description(self) -> str:
        return "在知识库中搜索相关信息"
    
    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索查询关键词"
                }
            },
            "required": ["query"]
        }
    
    def execute(self, query: str) -> str:
        results = []
        query_lower = query.lower()
        for key, value in self._knowledge_base.items():
            if query_lower in key or query_lower in value:
                results.append(f"- {key}: {value}")
        return "\n".join(results) if results else "未找到相关信息"

# ============== ReAct Agent实现 ==============

class ReactAgent:
    """基于ReAct范式的Agent实现"""
    
    SYSTEM_PROMPT = """你是一个智能助手，能够通过思考和调用工具来解决问题。

你具备以下能力：
1. 数学计算 - 使用calculator工具
2. 知识搜索 - 使用search工具

当用户提出问题时，你应按照以下格式思考：

Thought: 思考用户的问题，确定是否需要使用工具
Action: 选择要使用的工具（如果需要）
Action Input: 工具的输入参数
Observation: 工具的执行结果
...（重复Thought/Action/Observation直到得到答案）
Final Answer: 最终回答

注意：
- 只有在需要精确计算或查询知识时才使用工具
- 简单问题可以直接回答
- 始终使用中文回复"""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        temperature: float = 0.7,
        max_iterations: int = 10
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.tool_registry = ToolRegistry()
        self.state = AgentState()
        self._setup_default_tools()
    
    def _setup_default_tools(self):
        """注册默认工具"""
        self.tool_registry.register(CalculatorTool())
        self.tool_registry.register(SearchTool())
    
    def register_tool(self, tool: BaseTool):
        """注册自定义工具"""
        self.tool_registry.register(tool)
    
    def _build_messages(self, user_input: str) -> List[Dict[str, str]]:
        """构建消息列表"""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        
        # 添加对话历史
        for msg in self.state.messages:
            messages.append(msg)
        
        # 添加记忆上下文
        if self.state.memory:
            memory_context = "相关记忆：\n"
            for m in self.state.memory[-5:]:
                memory_context += f"- {m.get('content', '')}\n"
            messages.append({
                "role": "system",
                "content": f"[记忆上下文]\n{memory_context}"
            })
        
        messages.append({"role": "user", "content": user_input})
        return messages
    
    def _parse_response(self, response_content: str) -> tuple[Optional[str], Optional[str], Optional[dict]]:
        """解析LLM响应，提取动作和参数"""
        lines = response_content.strip().split('\n')
        
        action = None
        action_input = None
        
        for line in lines:
            line = line.strip()
            if line.startswith("Action:"):
                action = line[7:].strip()
            elif line.startswith("Action Input:"):
                try:
                    action_input = json.loads(line[13:].strip())
                except json.JSONDecodeError:
                    action_input = {"input": line[13:].strip()}
        
        return None, action, action_input
    
    def _create_tool_response(self, tool: str, tool_input: dict) -> str:
        """创建工具调用响应"""
        result = self.tool_registry.call(tool, **tool_input)
        return f"\nObservation: {result}\n"
    
    def run(self, user_input: str, verbose: bool = False) -> str:
        """运行Agent处理用户请求"""
        messages = self._build_messages(user_input)
        
        iteration = 0
        final_answer = None
        
        while iteration < self.max_iterations:
            iteration += 1
            
            # 调用LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                tools=self.tool_registry.get_all_schemas() if self.tool_registry._tools else None,
                tool_choice="auto"
            )
            
            response_message = response.choices[0].message
            
            # 检查是否有工具调用
            if response_message.tool_calls:
                tool_call = response_message.tool_calls[0]
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                
                if verbose:
                    print(f"[Iteration {iteration}] Tool Call: {tool_name}({tool_args})")
                
                # 执行工具
                tool_result = self.tool_registry.call(tool_name, **tool_args)
                
                # 添加助手消息和工具结果
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call]
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result
                })
                
            else:
                # 直接回答
                content = response_message.content or ""
                
                # 检查是否是最终答案
                if "Final Answer:" in content:
                    final_answer = content.split("Final Answer:")[-1].strip()
                else:
                    final_answer = content
                
                # 保存对话
                self.state.messages.append({"role": "user", "content": user_input})
                self.state.messages.append({"role": "assistant", "content": final_answer})
                
                # 提取并保存关键信息到记忆
                if len(self.state.messages) % 4 == 0:
                    self.state.memory.append({
                        "content": f"用户询问：{user_input[:50]}... | 回答：{final_answer[:50]}...",
                        "timestamp": str(uuid.uuid4())
                    })
                
                break
        
        if final_answer is None:
            final_answer = "抱歉，我无法在规定次数内完成任务。"
        
        return final_answer

# ============== 多Agent协作实现 ==============

class MultiAgentOrchestrator:
    """多Agent编排器"""
    
    def __init__(self):
        self.agents: Dict[str, ReactAgent] = {}
        self.agent_roles: Dict[str, str] = {}
    
    def register_agent(self, name: str, agent: ReactAgent, role: str):
        """注册Agent及其角色"""
        self.agents[name] = agent
        self.agent_roles[name] = role
    
    def run_hierarchy(self, task: str, supervisor: str = "supervisor") -> str:
        """
        层级协作模式：Supervisor分配任务给下属Agent
        """
        # 简化实现：按角色顺序执行
        results = {}
        
        # 分析师Agent分析任务
        if "analyzer" in self.agents:
            analysis = self.agents["analyzer"].run(f"分析任务：{task}")
            results["analysis"] = analysis
        
        # 执行者Agent执行具体操作
        if "executor" in self.agents:
            execution = self.agents["executor"].run(f"基于以下分析执行：{results.get('analysis', task)}")
            results["execution"] = execution
        
        # 总结者Agent总结结果
        if "summarizer" in self.agents:
            summary = self.agents["summarizer"].run(
                f"总结以下工作结果：\n分析：{results.get('analysis', 'N/A')}\n执行：{results.get('execution', 'N/A')}"
            )
            return summary
        
        return results.get("execution", "任务完成")

# ============== 使用示例 ==============

if __name__ == "__main__":
    # 初始化Agent
    agent = ReactAgent(
        model="gpt-4o-mini",
        temperature=0.7,
        max_iterations=5
    )
    
    # 测试用例
    test_queries = [
        "Python是什么？",
        "请计算 (15 + 25) * 3 / 2 的值",
        "请搜索机器学习相关知识，然后计算2的10次方"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"Answer: {agent.run(query, verbose=True)}")
```

### 3.2 LangChain风格Chain实现

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain import hub

# 使用LangChain Expression Language构建Chain
class LangChainAgentPipeline:
    """基于LangChain的Agent Pipeline"""
    
    def __init__(self, api_key: str):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=api_key,
            temperature=0.7
        )
        self._setup_chain()
    
    def _setup_chain(self):
        # 1. 提示模板
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的AI助手。请根据用户的问题，
            提供准确、有条理的回答。如果需要使用工具，请明确说明。"""),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        # 2. 构建Chain
        self.chain = self.prompt | self.llm | StrOutputParser()
    
    def invoke(self, input_text: str, chat_history: list = None):
        """执行Chain"""
        return self.chain.invoke({
            "input": input_text,
            "chat_history": chat_history or []
        })

# 定义Tools
def get_weather(city: str) -> str:
    """获取城市天气（模拟）"""
    weather_data = {
        "北京": "晴，25°C",
        "上海": "多云，28°C",
        "广州": "雷阵雨，30°C"
    }
    return weather_data.get(city, "未找到该城市天气信息")

def calculate(expression: str) -> str:
    """计算表达式"""
    try:
        return str(eval(expression))
    except:
        return "计算错误"

# 创建LangChain Tools
tools = [
    Tool(
        name="Weather",
        func=lambda x: get_weather(x),
        description="获取指定城市的天气信息，输入为城市名称"
    ),
    Tool(
        name="Calculator",
        func=lambda x: calculate(x),
        description="执行数学计算，输入为数学表达式"
    )
]

# 创建ReAct Agent
def create_langchain_react_agent(api_key: str):
    """创建LangChain ReAct Agent"""
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        temperature=0
    )
    
    # 使用预置的ReAct提示
    prompt = hub.pull("hwchase17/react")
    
    agent = create_react_agent(llm, tools, prompt)
    executor = AgentExecutor.from_agent_and_tools(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10
    )
    
    return executor
```

---

## 4. 实践指南

### 4.1 框架选型指南

| 框架 | 适用场景 | 上手难度 | 企业级支持 | 推荐指数 |
|-----|---------|---------|-----------|---------|
| **LangChain** | 通用应用、快速原型 | ⭐⭐⭐ | 优秀 | ⭐⭐⭐⭐⭐ |
| **LangGraph** | 复杂状态管理、图执行 | ⭐⭐⭐⭐ | 良好 | ⭐⭐⭐⭐ |
| **AutoGen** | 多Agent协作、研究 | ⭐⭐⭐ | 良好 | ⭐⭐⭐⭐ |
| **CrewAI** | 多Agent自动化任务 | ⭐⭐ | 一般 | ⭐⭐⭐⭐ |
| **Semantic Kernel** | 企业应用、微软生态 | ⭐⭐⭐ | 优秀 | ⭐⭐⭐⭐ |

### 4.2 核心配置参数详解

#### 4.2.1 LLM配置

```python
# OpenAI模型配置
llm_config = {
    "model": "gpt-4o",                    # 模型选择
    "temperature": 0.7,                   # 创造性控制 (0-1)
    "max_tokens": 4096,                   # 最大输出token
    "top_p": 0.9,                         # 核采样概率
    "frequency_penalty": 0.0,            # 频率惩罚 (-2 ~ 2)
    "presence_penalty": 0.0,             # 存在惩罚 (-2 ~ 2)
    "response_format": {"type": "json_object"}  # 输出格式
}

# Anthropic模型配置
claude_config = {
    "model": "claude-3-5-sonnet-20241022",
    "max_tokens": 8192,
    "temperature": 0.7,
    "top_p": 0.9,
    "thinking": {                         # Claude 3.5扩展思考能力
        "type": "enabled",
        "budget_tokens": 10000
    }
}
```

#### 4.2.2 Agent行为配置

```python
# Agent执行配置
agent_config = {
    # 执行控制
    "max_iterations": 15,                 # 最大迭代次数
    "max_execution_time": 120,            # 最大执行时间（秒）
    "early_stopping": True,               # 是否允许提前停止
    
    # 错误处理
    "handle_parsing_errors": "stay_on_track",  # 解析错误处理策略
    "max_retry_attempts": 3,              # 最大重试次数
    "tool_error_threshold": 0.5,          # 工具错误容忍率
    
    # 内存配置
    "memory_window_size": 10,             # 工作记忆窗口大小
    "memory_type": "buffer",              # 记忆类型：buffer/summary
    
    # 输出控制
    "return_intermediate_steps": True,    # 返回中间步骤
    "verbose": True,                      # 详细输出
}
```

### 4.3 最佳实践

#### 实践1：设计健壮的Tool Schema

```python
# 推荐：详细的参数描述和约束
good_tool_schema = {
    "name": "search_products",
    "description": "在商品数据库中搜索符合条件的产品",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": ["electronics", "clothing", "food", "books"],
                "description": "商品类别，必须为指定枚举值之一"
            },
            "price_range": {
                "type": "object",
                "properties": {
                    "min": {"type": "number", "description": "最低价格"},
                    "max": {"type": "number", "description": "最高价格"}
                },
                "required": ["min", "max"]
            },
            "limit": {
                "type": "integer",
                "default": 10,
                "minimum": 1,
                "maximum": 100,
                "description": "返回结果数量限制"
            }
        },
        "required": ["category"]
    }
}
```

#### 实践2：实现容错机制

```python
class ResilientAgent:
    """具备容错能力的Agent"""
    
    def __init__(self, base_agent):
        self.agent = base_agent
        self.fallback_responses = [
            "抱歉，我暂时无法处理这个请求，请稍后再试。",
            "这个问题比较复杂，我需要更多信息来帮助您。",
            "让我换个方式回答这个问题..."
        ]
    
    def run_with_fallback(self, input_text: str) -> str:
        """带降级处理的执行"""
        try:
            return self.agent.run(input_text)
        except ToolExecutionError as e:
            # 工具执行失败，尝试简化请求
            simplified = self.simplify_request(input_text)
            return self.agent.run(simplified)
        except RateLimitError:
            # 限流，等待后重试
            time.sleep(60)
            return self.agent.run(input_text)
        except Exception:
            # 未知错误，返回友好提示
            return random.choice(self.fallback_responses)
    
    def simplify_request(self, request: str) -> str:
        """简化请求以绕过失败的工具调用"""
        return f"请简要回答：{request}"
```

#### 实践3：实现记忆分层

```python
from langchain_core.messages import HumanMessage, AIMessage
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS

class LayeredMemory:
    """分层记忆系统"""
    
    def __init__(self, api_key: str):
        self.sensory_memory: List[str] = []  # 最近10轮
        self.working_memory: List[Dict] = []  # 会话级记忆
        self.embeddings = OpenAIEmbeddings(api_key=api_key)
        self.long_term_store = FAISS.from_texts(
            ["初始化"], 
            self.embeddings
        )
        self._init_memory_system()
    
    def _init_memory_system(self, window_size: int = 10):
        """初始化记忆系统"""
        self.sensory_window = window_size
    
    def add_interaction(self, human_msg: str, ai_msg: str):
        """添加交互记录"""
        # 感官记忆：最近N轮
        self.sensory_memory.append({
            "human": human_msg,
            "ai": ai_msg
        })
        if len(self.sensory_memory) > self.sensory_window:
            self.sensory_memory.pop(0)
        
        # 长期记忆：关键信息向量化
        if self.is_key_information(human_msg):
            self.long_term_store.add_texts([human_msg, ai_msg])
    
    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """检索相关记忆"""
        docs = self.long_term_store.similarity_search(query, k=top_k)
        return [doc.page_content for doc in docs]
    
    def is_key_information(self, text: str) -> bool:
        """判断是否为关键信息"""
        key_patterns = [
            r"\d{3,}",      # 数字
            r"[A-Z]{2,}",   # 大写缩写
            r"@.*\.com",    # 邮箱
            r"\d{4}[-/]\d{2}[-/]\d{2}"  # 日期
        ]
        return any(re.search(p, text) for p in key_patterns)
    
    def get_context(self, current_query: str) -> str:
        """获取完整上下文"""
        context_parts = []
        
        # 感官记忆
        if self.sensory_memory:
            context_parts.append("【近期对话】")
            for mem in self.sensory_memory[-3:]:
                context_parts.append(f"用户：{mem['human']}")
                context_parts.append(f"助手：{mem['ai']}")
        
        # 长期记忆检索
        relevant_memories = self.retrieve(current_query, top_k=3)
        if relevant_memories:
            context_parts.append("\n【相关记忆】")
            context_parts.extend(relevant_memories)
        
        return "\n".join(context_parts)
```

---

## 5. 应用案例

### 5.1 案例一：智能客服Agent系统

**项目背景**：某电商平台需要构建智能客服系统，处理用户咨询、订单查询、售后服务等业务。

**技术方案**：
- **框架**：LangChain + LangGraph
- **模型**：GPT-4o + Function Calling
- **架构**：多Agent协作（路由Agent + 业务Agent + 总结Agent）

```python
# 电商客服Agent系统核心实现

from langgraph.graph import StateGraph, END
from typing import TypedDict, Literal

class CustomerServiceState(TypedDict):
    user_input: str
    intent: str
    extracted_info: dict
    response: str
    escalation_needed: bool
    conversation_history: list

class EcommerceCustomerService:
    """电商客服系统"""
    
    def __init__(self, api_key: str):
        self.llm = ChatOpenAI(model="gpt-4o", api_key=api_key, temperature=0.3)
        self.graph = self._build_graph()
        
        # 意图识别提示
        self.intent_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个电商客服意图识别专家。根据用户输入，识别用户意图。
            可能意图：order_inquiry（订单查询）、refund（退款申请）、
            product_info（商品咨询）、complaint（投诉建议）、general（其他）
            
            只输出意图名称，不要解释。"""),
            ("human", "{input}")
        ])
        self.intent_chain = self.intent_prompt | self.llm | StrOutputParser()
    
    def _build_graph(self) -> StateGraph:
        """构建客服状态图"""
        workflow = StateGraph(CustomerServiceState)
        
        # 添加节点
        workflow.add_node("router", self.route_intent)
        workflow.add_node("order_agent", self.handle_order)
        workflow.add_node("refund_agent", self.handle_refund)
        workflow.add_node("product_agent", self.handle_product)
        workflow.add_node("general_agent", self.handle_general)
        workflow.add_node("escalation", self.escalate_to_human)
        workflow.add_node("summarizer", self.summarize_response)
        
        # 设置入口
        workflow.set_entry_point("router")
        
        # 条件路由
        workflow.add_conditional_edges(
            "router",
            self.decide_route,
            {
                "order": "order_agent",
                "refund": "refund_agent",
                "product": "product_agent",
                "general": "general_agent",
                "escalate": "escalation"
            }
        )
        
        # 普通节点通往总结
        for node in ["order_agent", "refund_agent", "product_agent", "general_agent"]:
            workflow.add_edge(node, "summarizer")
        
        workflow.add_edge("summarizer", END)
        workflow.add_edge("escalation", END)
        
        return workflow.compile()
    
    def route_intent(self, state: CustomerServiceState) -> dict:
        """路由意图"""
        intent = self.intent_chain.invoke({"input": state["user_input"]})
        return {"intent": intent.strip()}
    
    def decide_route(self, state: CustomerServiceState) -> str:
        """决定路由路径"""
        intent = state["intent"]
        if "order" in intent:
            return "order"
        elif "refund" in intent:
            return "refund"
        elif "product" in intent:
            return "product"
        elif "escalate" in intent.lower():
            return "escalate"
        return "general"
    
    def handle_order(self, state: CustomerServiceState) -> dict:
        """处理订单查询"""
        # 订单查询逻辑
        return {
            "response": "已为您查询订单，当前状态：配送中，预计2天后送达。",
            "escalation_needed": False
        }
    
    def handle_refund(self, state: CustomerServiceState) -> dict:
        """处理退款申请"""
        # 退款流程逻辑
        return {
            "response": "已为您提交退款申请，预计1-3个工作日到账。