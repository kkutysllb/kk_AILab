# LLM & Agent 交互实验设计方案

**日期**: 2026-04-09
**状态**: 待实现
**模式**: 集成实验 + 自定义实验（参考 ML/DL/RL 模式）

---

## 1. 设计原则

1. **不修改已有模块** - ML/DL/RL 的前端样式和布局保持不变
2. **复用现有模式** - 参考 DL/RL 的 TemplateGallery + CustomExperimentWizard 模式
3. **API 兼容** - 与现有 API 规范一致
4. **渐进式实现** - 先集成实验，再自定义实验

---

## 2. LLM 模块实验设计

### 2.1 集成实验（模板实验）

LLM 模块的集成实验主要围绕 **Prompt 工程** 和 **LLM 调用** 展开。

#### 实验模板分类

| 类别 | 模板 | 说明 |
|------|------|------|
| **Prompt 工程** | 少样本学习 | Few-shot Learning 示例构建 |
| | 思维链推理 | Chain-of-Thought prompting |
| | 结构化输出 | JSON/Markdown 输出格式控制 |
| **LLM 调用** | 基础对话 | 简单对话调用 |
| | 上下文对话 | 带历史上下文的对话 |
| | 函数调用 | Tool Use / Function Calling |

#### 模板配置结构

```json
{
  "id": "llm-01",
  "name": "少样本学习 (Few-shot Learning)",
  "category": "prompt",
  "algorithm": "fewshot_chat",
  "purpose": "通过在提示中提供少量示例，让模型学习任务模式",
  "defaultParams": {
    "model": "MiniMax-M2.7-highspeed",
    "temperature": 0.7,
    "max_tokens": 500,
    "examples": [
      {"input": "北京", "output": "中国的首都"},
      {"input": "东京", "output": "日本的首都"}
    ],
    "task": "回答首都问题"
  },
  "difficulty": "入门"
}
```

#### 后端实现

```python
# backend/app/services/llm_runner.py

def run_fewshot_chat(config: dict) -> dict:
    """少样本学习对话"""
    examples = config.get("examples", [])
    task = config.get("task", "")

    # 构建少样本提示
    fewshot_prompt = "学习以下示例：\n"
    for ex in examples:
        fewshot_prompt += f"输入: {ex['input']}\n输出: {ex['output']}\n"
    fewshot_prompt += f"\n现在请完成: {task}"

    messages = [{"role": "user", "content": fewshot_prompt}]

    response = llm_service.chat(
        messages=messages,
        temperature=config.get("temperature", 0.7),
        max_tokens=config.get("max_tokens", 500),
    )

    return {
        "metrics": {
            "input_tokens": len(fewshot_prompt) // 4,  # 估算
            "output_tokens": len(response) // 4,
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": [
                    {"role": "user", "content": fewshot_prompt},
                    {"role": "assistant", "content": response}
                ]
            }
        },
        "model_info": {
            "model": config.get("model"),
            "temperature": config.get("temperature"),
        }
    }

def run_cot_chat(config: dict) -> dict:
    """思维链推理"""
    question = config.get("question", "")
    enable_cot = config.get("enable_cot", True)

    if enable_cot:
        prompt = f"请逐步推理后回答：\n{question}"
    else:
        prompt = question

    response = llm_service.chat(messages=[{"role": "user", "content": prompt}])

    return {
        "metrics": {
            "response_length": len(response),
        },
        "visualization": {
            "type": "chat_history",
            "data": {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
            }
        },
    }
```

### 2.2 自定义实验

LLM 自定义实验允许用户编写 Prompt 模板并执行。

```typescript
// frontend/src/components/llm/LLMCustomExperimentWizard.tsx

interface LLMCustomExperimentProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

// 步骤:
// 1. 基本信息 (名称、描述)
// 2. Prompt 模板 (Monaco Editor)
// 3. 参数配置 (temperature, max_tokens)
// 4. 测试输入 (单轮测试)
// 5. 确认运行

const DEFAULT_PROMPT = `# Prompt 模板
# 使用 {{input}} 作为输入变量

请回答以下问题：{{input}}

要求：
1. 简洁明了
2. 有条理
`
```

---

## 3. Agent 模块实验设计

### 3.1 集成实验（模板实验）

Agent 模块的集成实验围绕 **Agent 核心能力** 展开。

#### 实验模板分类

| 类别 | 模板 | 说明 |
|------|------|------|
| **推理框架** | ReAct | 推理 + 动作模式 |
| | CoT → ToT | 思维链 → 思维树 |
| **工具使用** | 基础工具调用 | Calculator, Search |
| | 多工具组合 | 链式工具调用 |
| **记忆系统** | 对话记忆 | 短期会话记忆 |
| | 长期记忆 | 向量存储检索 |
| **规划能力** | 任务分解 | Hinson / LADYLAN |
| | 反思改进 | ReAct + 反思 |

#### 模板配置结构

```json
{
  "id": "agent-01",
  "name": "ReAct 推理框架",
  "category": "reasoning",
  "algorithm": "react",
  "purpose": "理解 ReAct (Reasoning + Acting) 模式，结合推理和动作执行",
  "environment": {
    "tools": ["calculator", "search"],
    "max_steps": 5
  },
  "defaultParams": {
    "task": "计算 25 * 34 + 17 的平方根",
    "model": "MiniMax-M2.7-highspeed",
    "temperature": 0.7,
    "tools": ["calculator"]
  },
  "difficulty": "入门"
}
```

#### 后端实现

Agent 实验的后端实现需要模拟一个简单的 Agent 环境：

```python
# backend/app/services/agent_runner.py

class MockTool:
    """模拟工具"""
    def calculator(self, expr: str) -> str:
        """计算器工具"""
        try:
            result = eval(expr)
            return str(result)
        except:
            return "计算错误"

    def search(self, query: str) -> str:
        """搜索工具（模拟）"""
        return f"关于 '{query}' 的搜索结果..."

TOOLS = {
    "calculator": MockTool().calculator,
    "search": MockTool().search,
}

def run_react(config: dict) -> dict:
    """ReAct 模式执行"""
    task = config.get("task", "")
    tools = config.get("tools", ["calculator"])
    max_steps = config.get("max_steps", 5)

    tool_map = {k: v for k, v in TOOLS.items() if k in tools}

    # 构建 ReAct 提示
    react_prompt = f"""你是一个 ReAct Agent。
任务: {task}

你可以通过以下工具来完成任务：
{', '.join(tool_map.keys())}

请按照以下格式推理：
Thought: 你现在的思考
Action: 工具名称
Action Input: 工具输入
Observation: 工具输出
... (重复直到完成)
Final Answer: 最终答案"""

    messages = [{"role": "user", "content": react_prompt}]
    response = llm_service.chat(messages=messages, temperature=0.7)

    # 解析 ReAct 输出
    steps = parse_react_output(response)

    return {
        "metrics": {
            "total_steps": len(steps),
            "task_completed": "Final Answer:" in response,
        },
        "visualization": {
            "type": "agent_trace",
            "data": {
                "task": task,
                "steps": steps,
                "final_answer": extract_final_answer(response),
            }
        },
        "model_info": {
            "model": config.get("model"),
            "framework": "ReAct",
            "tools": tools,
        }
    }

def parse_react_output(response: str) -> list:
    """解析 ReAct 输出为步骤列表"""
    steps = []
    pattern = r"(Thought|Action|Action Input|Observation):\s*(.*?)(?=\n(?:Thought|Action|Action Input|Observation|Final Answer):|$)"
    matches = re.findall(pattern, response, re.DOTALL)
    current_step = {}
    for key, value in matches:
        key = key.strip().lower()
        if key == "thought":
            if current_step:
                steps.append(current_step)
            current_step = {"thought": value.strip()}
        elif key == "action":
            current_step["action"] = value.strip()
        elif key == "action input":
            current_step["action_input"] = value.strip()
        elif key == "observation":
            current_step["observation"] = value.strip()
    if current_step:
        steps.append(current_step)
    return steps
```

### 3.2 自定义实验

Agent 自定义实验允许用户定义工具和任务流程：

```typescript
// frontend/src/components/agent/AgentCustomExperimentWizard.tsx

interface AgentCustomExperimentProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

// 步骤:
// 1. 基本信息 (名称、描述)
// 2. Agent 类型 (ReAct / Plan-and-Execute)
// 3. 工具配置 (选择可用工具)
// 4. 任务描述 (要解决的问题)
// 5. 确认运行

const AGENT_TYPES = [
  { value: "react", label: "ReAct (推理+动作)" },
  { value: "plan_execute", label: "Plan-and-Execute" },
  { value: "reflexion", label: "Reflexion (反思)" },
]

const AVAILABLE_TOOLS = [
  { id: "calculator", name: "计算器", description: "执行数学计算" },
  { id: "search", name: "搜索", description: "网络搜索" },
  { id: "wiki", name: "百科", description: "查询百科知识" },
]
```

---

## 4. API 设计

### 4.1 LLM API 扩展

```python
# backend/app/api/llm.py

@router.get("/templates")
async def get_templates():
    """获取所有 LLM 实验模板"""
    templates_data = load_llm_templates()
    return success_response(templates_data["templates"])

@router.post("/run-template/{template_id}")
async def run_template(
    template_id: str,
    params: dict = None,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """运行 LLM 模板实验"""
    # 创建实验记录
    # 调用 llm_runner 执行
    # 返回结果
    pass

@router.post("/custom-experiments")
async def create_custom_experiment(
    config: dict,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """创建自定义 LLM 实验"""
    pass
```

### 4.2 Agent API

```python
# backend/app/api/agent.py (新文件)

MODULE = "agent"
router = APIRouter(prefix="/api/agent", tags=["Agent"])

@router.get("/templates")
async def get_templates():
    """获取所有 Agent 实验模板"""
    templates_data = load_agent_templates()
    return success_response(templates_data["templates"])

@router.post("/run-template/{template_id}")
async def run_template(template_id: str, params: dict = None, ...):
    """运行 Agent 模板实验"""
    pass

@router.get("/experiments")
async def list_experiments(...):
    """获取 Agent 实验列表"""
    pass

@router.get("/experiments/{exp_id}/results")
async def get_results(exp_id: int, ...):
    """获取实验结果"""
    pass
```

---

## 5. 前端组件

### 5.1 LLM 模块组件

```
frontend/src/components/llm/
├── LLMTemplateGallery.tsx      # LLM 模板画廊
├── LLMExperimentCard.tsx        # 实验卡片
└── LLMCustomExperimentWizard.tsx # 自定义实验向导
```

### 5.2 Agent 模块组件

```
frontend/src/components/agent/
├── AgentTemplateGallery.tsx     # Agent 模板画廊
├── AgentExperimentCard.tsx      # 实验卡片
└── AgentCustomExperimentWizard.tsx # 自定义实验向导
```

### 5.3 组件复用策略

为避免修改已有模块样式，新建组件**不依赖**现有 ML/DL/RL 组件：

- **不继承** MLTemplateGallery/DLTemplateGallery
- **不修改** ModulePage.tsx 布局
- **独立样式文件** - 每个模块有自己的 CSS
- **统一 API 调用** - 通过 `moduleApi` 统一接口

---

## 6. 文件结构

```
backend/
├── app/
│   ├── api/
│   │   ├── llm.py              # 扩展 LLM API
│   │   └── agent.py           # 新增 Agent API
│   ├── services/
│   │   ├── llm_runner.py      # 扩展，添加 LLM 实验函数
│   │   └── agent_runner.py    # 新增 Agent 执行器
│   └── config/
│       ├── llm_templates.json  # 新增 LLM 模板配置
│       └── agent_templates.json # 新增 Agent 模板配置
└── requirements.txt

frontend/src/
├── components/
│   ├── llm/                    # 新增
│   │   ├── LLMTemplateGallery.tsx
│   │   ├── LLMExperimentCard.tsx
│   │   └── LLMCustomExperimentWizard.tsx
│   └── agent/                   # 新增
│       ├── AgentTemplateGallery.tsx
│       ├── AgentExperimentCard.tsx
│       └── AgentCustomExperimentWizard.tsx
└── pages/
    └── agent/                   # 新增 (可选)
        └── index.tsx
```

---

## 7. 实现优先级

### Phase 1: LLM 集成实验 (P0)
1. 添加 `llm_templates.json` 配置
2. 扩展 `llm_runner.py` 添加实验函数
3. 扩展 `llm.py` API 添加 `/templates` 和 `/run-template`
4. 创建 `LLMTemplateGallery.tsx`

### Phase 2: LLM 自定义实验 (P1)
1. 创建 `LLMCustomExperimentWizard.tsx`
2. 添加 Prompt 模板编辑器（Monaco）
3. 添加测试运行功能

### Phase 3: Agent 集成实验 (P0)
1. 创建 `agent_runner.py` Agent 执行器
2. 创建 `agent_templates.json` 配置
3. 创建 `agent.py` API 路由
4. 创建 `AgentTemplateGallery.tsx`

### Phase 4: Agent 自定义实验 (P1)
1. 创建 `AgentCustomExperimentWizard.tsx`
2. 工具配置界面
3. Agent 类型选择

---

## 8. 可视化设计

### LLM 实验可视化

| type | 说明 |
|------|------|
| `chat_history` | 对话历史展示 |
| `token_usage` | Token 使用统计 |

### Agent 实验可视化

| type | 说明 |
|------|------|
| `agent_trace` | Agent 执行步骤追踪 |
| `tool_calls` | 工具调用时序图 |
| `reasoning_chain` | 推理链可视化 |

---

## 9. 注意事项

1. **不修改已有组件** - ML/DL/RL 的 TemplateGallery 和 ExperimentCard 保持原样
2. **独立路由** - Agent 使用 `/api/agent` 前缀，不影响 LLM
3. **兼容现有 API** - 返回格式与 ML/DL/RL 保持一致
4. **工具模拟** - Agent 实验中的工具暂时使用模拟实现
