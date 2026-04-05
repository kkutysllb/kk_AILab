# ReAct推理框架

## 1. 技术概述

### 1.1 技术定义和核心思想

**ReAct**（**Re**asoning + **Act**ing）是由Yao等研究者在2023年提出的一个新型推理框架，其核心思想是让大型语言模型（LLM）能够在解决复杂任务时，将**推理过程（Reasoning）**与**外部行动（Acting）**进行协同整合。这一框架的创新之处在于，它打破了传统链式思考（Chain-of-Thought）方法仅进行内部推理的局限，首次将语言模型与外部工具（如搜索引擎、API调用、数据库查询等）进行深度集成，使模型能够主动与环境交互、获取实时信息、验证假设，从而显著提升推理的准确性和可靠性。

ReAct的核心理念可以概括为：**"思考你的行动，执行你的思考"**。在传统的Chain-of-Thought方法中，模型仅进行纯文本推理，形成一条连续的"思维链"；而在ReAct框架中，每个推理步骤都可能触发一个外部行动，该行动产生的结果又会被反馈给模型，作为下一轮推理的输入。这种"推理-行动-观察"的循环模式，使模型具备了类似人类的"手脑并用"能力。

从形式化角度来看，ReAct可以建模为一个**部分可观测的马尔可夫决策过程（POMDP）**。设环境状态空间为 $\mathcal{S}$，动作空间为 $\mathcal{A}$（包含外部工具调用），观测空间为 $\mathcal{O}$，ReAct的目标是学习一个策略 $\pi(a_t | s_t, q)$，其中 $s_t$ 表示当前推理状态，$q$ 表示任务查询。在每个时间步 $t$，模型生成一个推理片段 $r_t$ 和一个动作 $a_t$，执行后获得观测 $o_{t+1}$，最终整合所有推理和观测生成响应。

### 1.2 发展历史和里程碑

ReAct的发展历程与大型语言模型能力的演进密切相关，其主要里程碑事件如下：

**2022年末**：OpenAI发布GPT-3.5和ChatGPT，展示了LLM在零样本推理方面的潜力，但模型仍然存在幻觉、知识陈旧等固有问题。这一时期，Chain-of-Thought提示技术被提出，为后续研究奠定了基础。

**2023年初**：Google Research和DeepMind的研究团队发表论文"ReAct: Synergizing Reasoning and Acting in Language Models"，正式提出ReAct框架。该论文在HotpotQA和Fever等知识密集型推理任务上取得了显著性能提升，首次证明了推理与行动协同的重要性。

**2023年中期**：ReAct的思想被广泛扩展和应用。Microsoft将ReAct思想融入Toolformer框架，OpenAI在ChatGPT插件系统中实现了类似机制。这一时期出现了多种ReAct变体，如ReAct + Self-Consistency、ReAct + Tree of Thoughts等。

**2023年末至2024年**：ReAct思想成为AI Agent架构的核心组件。AutoGPT、BabyAGI等自主Agent项目将ReAct作为默认推理模式。学术界开始探索将ReAct与强化学习、持续学习等技术结合，进一步提升Agent的长期规划能力。

### 1.3 应用场景

ReAct框架的应用场景极为广泛，主要包括以下几个领域：

**知识密集型问答**：在需要外部知识支撑的问答任务中（如HotpotQA、Natural Questions），ReAct通过调用搜索引擎实时获取信息，避免了模型知识过时的问题。与纯推理方法相比，ReAct能够有效减少"幻觉"错误。

**复杂问题分解与求解**：对于需要多步骤推理的数学问题或逻辑推理任务（如GSM8K、CLUTRR），ReAct能够将问题分解为可执行的子步骤，每步可调用计算器或外部求解器，提高解题准确率。

**自主式AI Agent**：在软件工程、文件管理、数据分析等任务中，ReAct作为Agent的核心推理引擎，使其能够自主规划行动序列、与操作系统或Web环境交互、完成复杂的多步骤任务。

**多工具协作场景**：当任务需要协调多种工具（如日历、邮件、地图API）时，ReAct能够根据中间结果动态选择和调用合适的工具，实现复杂的工作流程自动化。

## 2. 技术原理

### 2.1 核心机制

#### 2.1.1 推理-行动循环

ReAct的核心机制是一个迭代的"推理-行动-观察"循环，其工作流程可以用以下数学形式描述：

给定一个查询 $q$ 和上下文 $c_0$，ReAct在每个时间步 $t$ 执行以下操作：

1. **推理（Reasoning）**：模型基于当前状态 $s_t = (q, c_t)$ 生成推理片段 $r_t$
   $$r_t = \pi_{\text{reason}}(s_t)$$

2. **行动（Acting）**：基于推理结果，选择并执行一个动作 $a_t$
   $$a_t = \pi_{\text{act}}(r_t, s_t) \in \mathcal{A}$$
   
   其中 $\mathcal{A}$ 包括：搜索、查询、计算、API调用等外部动作，以及"生成答案"等终止动作。

3. **观察（Observation）**：执行动作后获得观测 $o_{t+1}$
   $$o_{t+1} = \text{Env}(a_t, s_t)$$

4. **状态更新**：更新上下文
   $$c_{t+1} = c_t \oplus r_t \oplus a_t \oplus o_{t+1}$$

这一循环持续进行，直到模型生成终止信号或达到最大迭代次数。整个过程可以形式化为一个有限状态机：

$$\tau = (q, \text{Thought}_1, \text{Action}_1, \text{Obs}_1, \text{Thought}_2, \text{Action}_2, \text{Obs}_2, \ldots, \text{Thought}_n, \text{Action}_n, \text{Response})$$

#### 2.1.2 提示模板结构

ReAct通过精心设计的提示模板引导模型生成结构化的推理和行动序列。一个典型的ReAct提示包含以下组成部分：

```
Task: {task_description}
Action Space: {available_actions_with_descriptions}
Memory: {previous_observations}
Current Step: {step_number}

请按照以下格式回答：
Thought: {你对这个问题的分析推理}
Action: {你选择执行的动作}
Observation: {动作执行后得到的结果}
```

模型按照这一格式生成响应，系统解析其中的Action字段并执行相应操作，将Observation填入模板后反馈给模型继续推理。

#### 2.1.3 动作空间定义

动作空间 $\mathcal{A}$ 的设计是ReAct系统的关键。常见的动作类型包括：

| 动作类型 | 功能描述 | 数学表示 |
|---------|---------|----------|
| `search(query)` | 搜索引擎查询 | $o = \text{Search}(a_{\text{query}})$ |
| `lookup(keyword)` | 在文档中查找关键词 | $o = \text{Lookup}(a_{\text{keyword}})$ |
| `calculate(expression)` | 数学表达式计算 | $o = \text{Calculate}(a_{\text{expr}})$ |
| `retrieve(id)` | 从知识库检索条目 | $o = \text{Retrieve}(a_{\text{id}})$ |
| `finish(answer)` | 终止并输出答案 | $\text{STOP}$ |

#### 2.1.4 决策边界与策略

ReAct中的决策策略可以建模为一个基于置信度的选择机制。设模型对当前答案的置信度为 $p_t$，则有：

$$
a_t = \begin{cases}
\text{select\_tool}(r_t) & \text{if } p_t < \theta_{\text{threshold}} \\
\text{finish}(r_t) & \text{if } p_t \geq \theta_{\text{threshold}} \text{ and } t \geq t_{\text{min}}
\end{cases}
$$

其中 $\theta_{\text{threshold}}$ 是预设的置信度阈值，$t_{\text{min}}$ 是最小推理步数，用于防止模型过早给出答案。

### 2.2 关键技术点

#### 2.2.1 少样本示例工程

ReAct对少样本（Few-shot）示例的质量高度敏感。优质的示例需要满足以下标准：

- **多样性**：示例应覆盖不同类型的推理路径和工具调用组合
- **可执行性**：示例中的Thought-Action-Observation序列必须逻辑连贯
- **长度平衡**：示例不宜过长或过短，通常3-5个示例效果最佳
- **领域相关性**：示例应与目标任务领域相关

#### 2.2.2 外部工具集成

ReAct需要与外部工具系统进行集成，典型的工具调用流程如下：

1. **工具描述生成**：将工具的API接口转换为自然语言描述
2. **参数提取**：从模型的Action中解析出工具调用参数
3. **安全校验**：对参数进行类型检查和危险操作拦截
4. **执行与结果格式化**：执行工具调用，将结果转换为模型可理解的格式

#### 2.2.3 错误恢复机制

由于模型可能在推理过程中产生错误，ReAct系统需要实现错误恢复机制：

- **超时处理**：为每个工具调用设置超时限制
- **重试策略**：对于可重试的操作（如网络请求）实现指数退避重试
- **回退机制**：当工具调用失败时，引导模型尝试替代方案
- **状态回溯**：在复杂任务中维护检查点，支持部分回退

#### 2.2.4 推理步数控制

为了防止无限循环或过度推理，需要控制最大推理步数：

$$T_{\text{max}} = \alpha \cdot \text{max\_steps} + \beta \cdot \text{task\_complexity}(q)$$

其中 $\alpha$ 和 $\beta$ 是超参数，$\text{task\_complexity}$ 可以通过查询长度、实体数量等特征估算。

### 2.3 优缺点分析

#### 优点

1. **减少幻觉错误**：通过实时调用外部知识源，模型不再依赖可能过时或不准确的内含知识，显著降低了"一本正经地胡说八道"的概率。

2. **增强可解释性**：ReAct生成的推理轨迹清晰展示了"思考过程"，用户可以追踪每个决策的依据，提高了系统的透明度和可信度。

3. **灵活的工具集成**：框架设计具有良好的扩展性，可以方便地接入各类外部工具和API，适应不同的应用需求。

4. **任务适应性**：与纯推理方法相比，ReAct能够根据中间结果动态调整策略，更好地处理需要信息收集和验证的复杂任务。

5. **支持自主决策**：使LLM从被动响应者转变为主动的问题解决者，具备了一定程度的自主规划能力。

#### 缺点

1. **响应延迟增加**：每次外部工具调用都会引入额外的延迟，对于简单问题可能造成不必要的开销。

2. **工具质量依赖**：ReAct的表现高度依赖外部工具的准确性和响应质量，工具的任何缺陷都会直接影响系统性能。

3. **提示工程复杂**：设计有效的少样本示例和提示模板需要领域知识和大量调参实验。

4. **token消耗**：较长的推理轨迹会消耗大量token，在大规模部署时可能带来显著的成本压力。

5. **错误累积风险**：在长序列推理中，早期的错误可能被后续推理放大，导致最终结果偏离正确方向。

6. **并发限制**：外部工具（特别是搜索引擎或数据库）可能存在并发限制，在高并发场景下成为瓶颈。

## 3. 代码实现

以下是一个完整的Python实现，展示了ReAct推理框架的核心组件：

```python
"""
ReAct推理框架完整实现
作者: AI Assistant
版本: 1.0.0
"""

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Type
from collections import deque
import math

# ============================================================
# 核心数据结构和类型定义
# ============================================================

class ActionType(Enum):
    """可用的动作类型枚举"""
    SEARCH = "search"
    LOOKUP = "lookup"
    CALCULATE = "calculate"
    RETRIEVE = "retrieve"
    FINISH = "finish"
    UNKNOWN = "unknown"


@dataclass
class Action:
    """表示一个外部动作"""
    action_type: ActionType
    parameters: Dict[str, Any]
    raw_text: str = ""


@dataclass
class Thought:
    """表示一个推理思维"""
    content: str
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class Observation:
    """表示动作执行后的观测结果"""
    content: str
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReActStep:
    """表示ReAct循环中的一个完整步骤"""
    step_number: int
    thought: Thought
    action: Optional[Action] = None
    observation: Optional[Observation] = None


@dataclass
class ReActTrajectory:
    """完整的ReAct推理轨迹"""
    query: str
    steps: List[ReActStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    total_tokens: int = 0
    execution_time: float = 0.0

    def add_step(self, step: ReActStep):
        self.steps.append(step)

    def to_string(self) -> str:
        """将轨迹转换为可读的字符串格式"""
        lines = [f"Query: {self.query}\n"]
        for step in self.steps:
            lines.append(f"Step {step.step_number}:")
            lines.append(f"  Thought: {step.thought.content}")
            if step.action:
                lines.append(f"  Action: {step.action.action_type.value}({step.action.parameters})")
            if step.observation:
                status = "Success" if step.observation.success else f"Error: {step.observation.error}"
                lines.append(f"  Observation [{status}]: {step.observation.content}")
            lines.append("")
        if self.final_answer:
            lines.append(f"Final Answer: {self.final_answer}")
        return "\n".join(lines)


# ============================================================
# 工具接口定义
# ============================================================

class Tool(ABC):
    """外部工具基类"""
    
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
    def parameter_schema(self) -> Dict[str, Any]:
        """参数模式定义"""
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> Observation:
        """执行工具"""
        pass
    
    def to_prompt_description(self) -> str:
        """生成用于提示的描述"""
        return f"{self.name}: {self.description}. Parameters: {json.dumps(self.parameter_schema)}"


class MockSearchTool(Tool):
    """模拟搜索引擎工具（实际项目中替换为真实API）"""
    
    def __init__(self):
        self._knowledge_base = {
            "太阳系最大的行星": "木星是太阳系中最大的行星，直径约139,820公里",
            "人工智能的定义": "人工智能是计算机科学的一个分支，致力于开发能够完成通常需要人类智能的任务的系统",
            "Python创始 人": "Python由Guido van Rossum于1991年创建",
        }
    
    @property
    def name(self) -> str:
        return "search"
    
    @property
    def description(self) -> str:
        return "搜索互联网获取相关信息，返回最相关的答案"
    
    @property
    def parameter_schema(self) -> Dict[str, Any]:
        return {
            "query": {"type": "string", "description": "搜索查询字符串", "required": True}
        }
    
    def execute(self, **kwargs) -> Observation:
        query = kwargs.get("query", "")
        # 模拟搜索延迟
        time.sleep(0.1)
        
        # 简单匹配搜索
        for key, value in self._knowledge_base.items():
            if key in query or query in key:
                return Observation(content=value, success=True)
        
        return Observation(
            content=f"未找到与'{query}'直接相关的信息，但这是关于该主题的一般性信息。",
            success=True
        )


class CalculatorTool(Tool):
    """数学计算器工具"""
    
    @property
    def name(self) -> str:
        return "calculate"
    
    @property
    def description(self) -> str:
        return "执行数学表达式计算，支持加减乘除、幂运算和数学函数"
    
    @property
    def parameter_schema(self) -> Dict[str, Any]:
        return {
            "expression": {"type": "string", "description": "数学表达式", "required": True}
        }
    
    def execute(self, **kwargs) -> Observation:
        expression = kwargs.get("expression", "")
        
        # 安全检查：只允许安全的数学运算
        allowed_chars = set("0123456789+-*/.() sqrt pow sin cos tan exp log PI E ")
        if not all(c.lower() in allowed_chars or c.isspace() for c in expression):
            return Observation(
                content="",
                success=False,
                error="表达式包含不允许的字符"
            )
        
        try:
            # 安全地评估表达式
            safe_dict = {
                "sqrt": math.sqrt,
                "pow": pow,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "exp": math.exp,
                "log": math.log,
                "PI": math.pi,
                "E": math.e,
                "__builtins__": {}
            }
            result = eval(expression, safe_dict)
            return Observation(content=str(result), success=True)
        except Exception as e:
            return Observation(content="", success=False, error=str(e))


# ============================================================
# LLM接口和解析器
# ============================================================

class LLMInterface(ABC):
    """LLM接口抽象类"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """生成响应"""
        pass
    
    @abstractmethod
    def get_token_count(self, text: str) -> int:
        """计算token数量"""
        pass


class MockLLM(LLMInterface):
    """模拟LLM（实际项目中替换为OpenAI/Anthropic等API调用）"""
    
    def __init__(self, model_name: str = "mock-gpt-4"):
        self.model_name = model_name
        self._responses_cache = {}
    
    def generate(self, prompt: str, **kwargs) -> str:
        """模拟LLM生成响应"""
        # 在实际实现中，这里会调用真实的LLM API
        # 以下是模拟的响应逻辑
        if "Thought:" in prompt and "Action:" in prompt:
            return self._generate_react_response(prompt)
        return "这是模拟的LLM响应。"
    
    def _generate_react_response(self, prompt: str) -> str:
        """模拟生成ReAct格式的响应"""
        # 简化模拟：基于提示内容生成合理的响应
        if "FINISH" in prompt:
            return "finish(final_answer)"
        
        # 检查是否需要搜索
        if any(keyword in prompt for keyword in ["哪个", "什么", "多少", "如何", "为什么"]):
            return f"""Thought: 我需要搜索相关信息来回答这个问题。
Action: search({{"query": "相关信息查询"}})
Observation: 这是搜索返回的参考信息。"""
        
        return f"""Thought: 让我继续推理解决这个问题。
Action: calculate({{"expression": "2 + 2"}})
Observation: 4"""
    
    def get_token_count(self, text: str) -> int:
        """粗略估算token数量（实际使用 tiktoken 等库）"""
        return len(text) // 4


class ReActParser:
    """ReAct输出解析器"""
    
    THOUGHT_PATTERN = r"Thought:\s*(.+?)(?=\nAction:|$)"
    ACTION_PATTERN = r"Action:\s*(\w+)\s*\((.*?)\)"
    OBSERVATION_PATTERN = r"Observation:\s*(.+?)(?=\n(?:Thought:|Step|$)|$)"
    FINISH_PATTERN = r"finish\s*\((.*?)\)"
    
    @classmethod
    def parse_thought(cls, text: str) -> Optional[Thought]:
        """解析推理思维"""
        match = re.search(cls.THOUGHT_PATTERN, text, re.DOTALL)
        if match:
            return Thought(content=match.group(1).strip())
        return None
    
    @classmethod
    def parse_action(cls, text: str) -> Optional[Action]:
        """解析动作"""
        match = re.search(cls.ACTION_PATTERN, text, re.DOTALL)
        if match:
            action_name = match.group(1).strip()
            params_str = match.group(2).strip()
            
            try:
                parameters = json.loads(f"{{{params_str}}}") if params_str else {}
            except json.JSONDecodeError:
                parameters = {}
            
            # 确定动作类型
            action_type = ActionType.UNKNOWN
            for at in ActionType:
                if at.value == action_name.lower():
                    action_type = at
                    break
            
            return Action(
                action_type=action_type,
                parameters=parameters,
                raw_text=match.group(0)
            )
        return None
    
    @classmethod
    def parse_observation(cls, text: str) -> Optional[Observation]:
        """解析观测结果"""
        match = re.search(cls.OBSERVATION_PATTERN, text, re.DOTALL)
        if match:
            return Observation(content=match.group(1).strip())
        return None
    
    @classmethod
    def parse_finish(cls, text: str) -> Optional[str]:
        """解析最终答案"""
        match = re.search(cls.FINISH_PATTERN, text, re.DOTALL)
        if match:
            return match.group(1).strip().strip('"').strip("'")
        return None
    
    @classmethod
    def parse_response(cls, response: str) -> tuple[Optional[Thought], Optional[Action], Optional[str]]:
        """
        解析完整的LLM响应
        返回: (thought, action, finish_answer)
        """
        thought = cls.parse_thought(response)
        action = cls.parse_action(response)
        finish_answer = cls.parse_finish(response)
        return thought, action, finish_answer


# ============================================================
# ReAct Agent核心实现
# ============================================================

class ToolRegistry:
    """工具注册表"""
    
    def __init__(self):
        self._tools: Dict[str, Tool] = {}
    
    def register(self, tool: Tool):
        self._tools[tool.name] = tool
    
    def unregister(self, name: str):
        if name in self._tools:
            del self._tools[name]
    
    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)
    
    def get_all(self) -> List[Tool]:
        return list(self._tools.values())
    
    def get_prompt_section(self) -> str:
        """生成用于提示的工具描述部分"""
        descriptions = ["可用的工具："]
        for tool in self._tools.values():
            descriptions.append(f"  - {tool.to_prompt_description()}")
        descriptions.append("使用'finish'动作并提供答案来结束任务。")
        return "\n".join(descriptions)


@dataclass
class ReActConfig:
    """ReAct配置类"""
    max_steps: int = 10
    max_tokens_per_step: int = 500
    temperature: float = 0.7
    confidence_threshold: float = 0.9
    min_steps_before_finish: int = 1
    timeout_per_action: float = 30.0
    enable_self_consistency: bool = False
    self_consistency_samples: int = 5
    verbose: bool = True


class ReActAgent:
    """ReAct推理Agent核心类"""
    
    def __init__(
        self,
        llm: LLMInterface,
        tools: Optional[List[Tool]] = None,
        config: Optional[ReActConfig] = None,
        system_prompt: Optional[str] = None
    ):
        self.llm = llm
        self.config = config or ReActConfig()
        self.tool_registry = ToolRegistry()
        
        # 注册工具
        if tools:
            for tool in tools:
                self.tool_registry.register(tool)
        
        # 默认系统提示
        self.default_system_prompt = system_prompt or self._default_system_prompt()
    
    def _default_system_prompt(self) -> str:
        """生成默认系统提示"""
        return """你是一个智能助手，擅长通过推理和行动来解决复杂问题。
在回答问题时，你会先进行思考(Thought)，然后决定是否需要采取行动(Action)。
如果需要外部信息或计算，你会使用适当的工具来获取。
你必须严格按照以下格式回答：
Thought: [你的推理和分析]
Action: [工具名称]({{"参数名": "参数值"}})
Observation: [行动的结果]

或者使用finish动作结束：
Thought: 我已经得到足够的信息来回答问题
Action: finish({{"final_answer": "你的答案"}})

记住：
1. 只有在确定最终答案时才使用finish动作
2. 确保你的推理逻辑清晰、有理有据
3. 如果某次行动失败，尝试其他方法"""
    
    def _build_prompt(
        self,
        query: str,
        trajectory: ReActTrajectory,
        system_override: Optional[str] = None
    ) -> str:
        """构建完整的提示"""
        parts = []
        
        # 系统提示
        system = system_override or self.default_system_prompt
        parts.append(f"System: {system}\n")
        
        # 工具描述
        parts.append(f"\n{self.tool_registry.get_prompt_section()}\n")
        
        # 历史轨迹
        if trajectory.steps:
            parts.append("\n历史推理轨迹：")
            for step in trajectory.steps:
                parts.append(f"\n--- Step {step.step_number} ---")
                parts.append(f"Thought: {step.thought.content}")
                if step.action:
                    params_str = json.dumps(step.action.parameters, ensure_ascii=False)
                    parts.append(f"Action: {step.action.action_type.value}({params_str})")
                if step.observation:
                    parts.append(f"Observation: {step.observation.content}")
        
        # 当前查询
        parts.append(f"\n当前问题: {query}")
        parts.append("\n请继续推理并决定下一步行动：")
        
        return "\n".join(parts)
    
    def _execute_action(self, action: Action) -> Observation:
        """执行一个动作"""
        tool = self.tool_registry.get(action.action_type.value)
        
        if tool is None:
            return Observation(
                content="",
                success=False,
                error=f"未知工具: {action.action_type.value}"
            )
        
        try:
            return tool.execute(**action.parameters)
        except Exception as e:
            return Observation(
                content="",
                success=False,
                error=str(e)
            )
    
    def solve(self, query: str, verbose: Optional[bool] = None) -> ReActTrajectory:
        """
        解决给定查询的入口方法
        
        Args:
            query: 用户查询
            verbose: 是否打印详细过程
            
        Returns:
            ReActTrajectory: 完整的推理轨迹
        """
        verbose = verbose if verbose is not None else self.config.verbose
        trajectory = ReActTrajectory(query=query)
        start_time = time.time()
        
        for step_num in range(1, self.config.max_steps + 1):
            if verbose:
                print(f"\n{'='*60}")
                print(f"Step {step_num}/{self.config.max_steps}")
                print('='*60)
            
            # 构建提示
            prompt = self._build_prompt(query, trajectory)
            
            # 生成LLM响应
            llm_response = self.llm.generate(prompt)
            
            # 解析响应
            thought, action, finish_answer = ReActParser.parse_response(llm_response)
            
            if verbose:
                print(f"\n[LLM Response]:\n{llm_response}")
            
            # 创建步骤
            step = ReActStep(
                step_number=step_num,
                thought=thought or Thought(content="继续推理")
            )
            
            # 检查是否应该结束
            if finish_answer:
                step.action = action
                trajectory.add_step(step)
                trajectory.final_answer = finish_answer
                break
            
            if action and action.action_type != ActionType.UNKNOWN:
                step.action = action
                
                # 执行动作
                observation = self._execute_action(action)
                step.observation = observation
                
                if verbose:
                    status = "✓" if observation.success else "✗"
                    print(f"\n[{status} Observation]: {observation.content}")
                    if observation.error:
                        print(f"  [Error]: {observation.error}")
            else:
                # 没有有效动作，可能是结束信号
                step.observation = Observation(content="未识别到有效动作")
            
            trajectory.add_step(step)
            
            # 更新token计数（估算）
            trajectory.total_tokens += self.llm.get_token_count(llm_response)
        
        trajectory.execution_time = time.time() - start_time
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"完成！总步数: {len(trajectory.steps)}, "
                  f"耗时: {trajectory.execution_time:.2f}s, "
                  f"Tokens: {trajectory.total_tokens}")
            print(f"最终答案: {trajectory.final_answer or '未找到答案'}")
            print('='*60)
        
        return trajectory


# ============================================================
# 便捷函数和工厂方法
# ============================================================

def create_react_agent(
    llm_type: str = "mock",
    tools: Optional[List[Tool]] = None,
    **config_kwargs
) -> ReActAgent:
    """
    创建ReAct Agent的便捷工厂函数
    
    Args:
        llm_type: LLM类型 ("mock", "openai", "anthropic")
        tools: 工具列表
        **config_kwargs: 配置参数
        
    Returns:
        配置好的ReActAgent实例
    """
    config = ReActConfig(**config_kwargs)
    
    if llm_type == "mock":
        llm = MockLLM()
    else:
        raise ValueError(f"不支持的LLM类型: {llm_type}")
    
    return ReActAgent(llm=llm, tools=tools, config=config)


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("ReAct推理框架演示")
    print("=" * 60)
    
    # 创建工具
    search_tool = MockSearchTool()
    calc_tool = CalculatorTool()
    
    # 创建Agent
    agent = create_react_agent(
        llm_type="mock",
        tools=[search_tool, calc_tool],
        max_steps=5,
        verbose=True
    )
    
    # 解决问题
    print("\n\n>>> 问题1: 太阳系最大的行星是什么？")
    trajectory1 = agent.solve("太阳系最大的行星是什么？")
    print(f"答案: {trajectory1.final_answer}")
    
    print("\n\n>>> 问题2: 计算 (15 + 25) * 2 的结果")
    trajectory2 = agent.solve("计算 (15 + 25) * 2 的结果")
    print(f"答案: {trajectory2.final_answer}")
    
    # 打印完整轨迹
    print("\n\n完整推理轨迹：")
    print(trajectory1.to_string())
```

### 代码架构说明

上述实现遵循模块化设计原则，核心组件包括：

**数据类型层**：使用`@dataclass`定义的核心数据结构确保类型安全，包括`Action`、`Thought`、`Observation`、`ReActStep`和`ReActTrajectory`。

**工具接口层**：`Tool`抽象基类定义了统一的工具接口，`ToolRegistry`负责工具的注册和管理。这种设计允许在运行时动态添加、移除或替换工具。

**LLM接口层**：`LLMInterface`抽象类解耦了与具体LLM实现的依赖，`MockLLM`提供了本地测试能力，实际部署时可替换为OpenAI、Anthropic或其他LLM API。

**解析器**：`ReActParser`使用正则表达式从LLM输出中提取`Thought`、`Action`和`Observation`字段，确保系统对LLM格式变化的鲁棒性。

**Agent核心**：`ReActAgent`类整合所有组件，实现完整的"推理-行动-观察"循环。

## 4. 实践指南

### 4.1 环境配置

#### 4.1.1 依赖安装

```bash
# 创建虚拟环境
python -m venv react-env
source react-env/bin/activate  # Linux/Mac
# react-env\Scripts\activate   # Windows

# 安装核心依赖
pip install openai>=1.0.0      # OpenAI API客户端
pip install anthropic>=0.5.0   # Anthropic API客户端
pip install tiktoken>=0.5.0    # Token计数工具
pip install requests>=2.31.0   # HTTP请求库
pip install python-dotenv>=1.0.0  # 环境变量管理
```

#### 4.1.2 环境变量配置

```bash
# .env 文件
OPENAI_API_KEY=your-api-key-here
ANTHROPIC_API_KEY=your-api-key-here
SEARCH_API_KEY=your-search-api-key
SEARCH_ENGINE_ID=your-search-engine-id
```

### 4.2 提示工程最佳实践

#### 4.2.1 系统提示设计

有效的ReAct系统提示应包含以下要素：

```python
SYSTEM_PROMPT_TEMPLATE = """
你是一个专业的[领域]助手，能够通过系统性的推理来解决复杂问题。

## 工作流程
1. **理解问题**：仔细分析用户问题，明确目标和约束
2. **推理分析**：使用"Thought"部分展示你的推理过程
3. **采取行动**：必要时使用工具获取信息或执行计算
4. **验证答案**：确保答案准确、有据可依

## 输出格式
严格按照以下格式输出每一轮响应：
Thought: [详细的推理分析]
Action: [工具名]({{"参数名": "参数值"}})
Observation: [行动结果]

当问题已解决时：
Thought: [总结推理过程]
Action: finish({{"final_answer": "简洁准确的答案"}})

## 注意事项
- 推理要清晰、有逻辑性，每一步都要有理有据
- 优先使用工具获取实时、准确的信息
- 计算类任务务必使用计算器工具，避免心算错误
- 不确定时，搜索验证比猜测更可靠
"""
```

#### 4.2.2 少样本示例设计

少样本示例对ReAct性能影响显著。以下是设计原则和示例：

**示例1：知识问答类型**
```
示例问题：谁发明了灯泡？

Thought: 用户询问灯泡的发明者。这是一个事实性问题，我需要通过搜索获取准确答案。
Action: search({"query": "灯泡是谁发明的"})
Observation: 灯泡是托马斯·阿尔瓦·爱迪生在1879年发明的。

Thought: 搜索结果明确指出了发明者和时间，我可以给出答案了。
Action: finish({"final_answer": "灯泡是由托马斯·阿尔瓦·爱迪生于1879年发明的。"})
```

**示例2：计算推理类型**
```
示例问题：如果一个矩形的长是15厘米，宽是8厘米，它的面积是多少？

Thought: 这是一个几何计算问题。矩形面积 = 长 × 宽。我应该使用计算器来确保准确。
Action: calculate({"expression": "15 * 8"})
Observation: 120

Thought: 计算结果显示面积为120平方厘米。这是正确的答案。
Action: finish({"final_answer": "这个矩形的面积是120平方厘米。"})
```

### 4.3 配置参数详解

| 参数名 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `max_steps` | int | 10 | 最大推理步数，防止无限循环 |
| `max_tokens_per_step` | int | 500 | 单步最大token数，控制输出长度 |
| `temperature` | float | 0.7 | LLM生成温度，影响创造性 |
| `confidence_threshold` | float | 0.9 | 置信度阈值，高于此值可考虑结束 |
| `min_steps_before_finish` | int | 1 | 最小推理步数，防止过早回答 |
| `timeout_per_action` | float | 30.0 | 单个动作超时限制（秒） |
| `enable_self_consistency` | bool | False | 是否启用自洽性增强 |
| `self_consistency_samples` | int | 5 | 自洽性采样数量 |

### 4.4 工具集成指南

#### 4.4.1 自定义工具开发

要集成自定义工具，只需继承`Tool`基类并实现相应方法：

```python
class WikipediaSearchTool(Tool):
    """维基百科搜索工具示例"""
    
    @property
    def name(self) -> str:
        return "wikipedia_search"
    
    @property
    def description(self) -> str:
        return "搜索维基百科获取权威的百科知识"
    
    @property
    def parameter_schema(self) -> Dict[str, Any]:
        return {
            "query": {
                "type": "string",
                "description": "搜索查询",
                "required": True
            },
            "language": {
                "type": "string",
                "description": "语言代码（zh/en/ja等）",
                "required":