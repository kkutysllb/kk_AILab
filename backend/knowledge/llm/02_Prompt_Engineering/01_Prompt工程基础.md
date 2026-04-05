# Prompt工程基础

## 1. 概述

Prompt工程（提示工程）是与大语言模型（Large Language Model, LLM）进行有效交互的核心技术领域。它涉及如何设计、优化和完善输入提示词，以引导AI模型产生更准确、更有价值的输出。在AI Agent快速发展的今天，掌握Prompt工程已成为开发者、研究人员和普通用户与AI协作的必备技能。

一个精心设计的Prompt可以显著提升模型的表现，减少幻觉（hallucination）问题，并使AI系统更好地理解用户意图。本教学文档将从基本概念出发，系统讲解Prompt工程的理论基础、核心技巧和实践方法，帮助读者建立完整的知识体系。无论您是初次接触AI的新人，还是希望深化理解的从业者，都能从中获得实用的指导。

## 2. 基本概念

### 2.1 Prompt的定义与组成

Prompt是用户向大语言模型发送的输入文本，它包含了模型执行任务所需的所有信息。一个完整的Prompt通常由以下四个核心要素构成：

**指令（Instruction）**：明确告诉模型需要执行什么任务。例如："请将以下中文句子翻译成英文"。指令应该清晰、具体，避免歧义。

**上下文（Context）**：为模型提供必要的背景信息，帮助其理解任务场景。这可能包括相关的知识背景、对话历史或额外的参考材料。

**输入数据（Input Data）**：模型需要处理的具体内容。在翻译任务中，这可能是待翻译的文本；在分类任务中，这可能是待分类的文本。

**输出格式（Output Format）**：指定期望的返回格式，如JSON、Markdown表格或纯文本等。

一个典型的Prompt结构可以用以下形式表示：

$$Prompt = \{\text{指令}\} + \{\text{上下文}\} + \{\text{输入数据}\} + \{\text{输出格式}\}$$

### 2.2 关键参数

除了Prompt文本本身，与模型交互时还需要设置一些关键参数：

**Temperature（温度参数）**：控制输出的随机性。公式表示为：

$$P(w_i | w_{1:i-1}) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

其中 $T$ 是温度参数。当 $T \to 0$ 时，模型倾向于选择概率最高的词，输出更确定性；当 $T \to \infty$ 时，输出更加随机和创造性。创造性任务建议 $T = 0.7 - 1.0$，精确任务建议 $T = 0.1 - 0.3$。

**Top-p（核采样）**：另一种控制随机性的方法，它考虑累积概率达到p的最小词集合。选择 $p = 0.9$ 意味着只考虑概率最高的90%的词。

**Max Tokens（最大令牌数）**：限制输出长度的参数，避免模型产生过长的回复。

**System Prompt（系统提示）**：设置AI助手的角色和行为规范的特殊Prompt，通常在对话开始时一次性设定。

### 2.3 Few-Shot与Zero-Shot

**Zero-Shot Learning（零样本学习）**：不提供任何示例，直接描述任务。例如："判断这条评论的情感：'这个产品太棒了！'"模型需要从预训练知识中理解任务并作答。

**Few-Shot Learning（少样本学习）**：在Prompt中提供少量示例（通常1-5个），帮助模型理解任务模式。格式通常为：

```
示例1输入 → 示例1输出
示例2输入 → 示例2输出
新输入 → ?
```

Few-Shot能够显著提升模型在特定任务上的表现，因为它通过示例建立了输入与输出的映射关系。

## 3. 核心内容

### 3.1 基础Prompt策略

**清晰具体的指令**：指令越明确，输出质量越高。避免模糊的表述，改用具体的行动词。

❌ 不推荐："帮我看看这个"

✅ 推荐："分析以下产品评论，识别出客户提到的三个主要优点和两个主要缺点"

**结构化输出**：使用Markdown、JSON或表格等结构化格式，使输出更易解析和使用。

```
请按以下JSON格式返回分析结果：
{
  "sentiment": "positive/negative/neutral",
  "key_points": ["要点1", "要点2"],
  "confidence": 0.95
}
```

### 3.2 Chain-of-Thought（思维链）

Chain-of-Thought（CoT）是一种引导模型展示推理过程的Prompt技术。研究表明，当模型被要求"请一步一步思考"时，其在复杂推理任务上的表现显著提升。

**Zero-shot CoT**：简单地添加"让我们一步一步思考"（Let's think step by step）即可触发模型的推理能力。

**Few-shot CoT**：提供包含完整推理过程的示例，让模型学习正确的思考方式。

```
问题：小明有10个苹果，送给朋友5个，又买了3个，现在有多少个苹果？

推理过程：
1. 小明开始有10个苹果
2. 送给朋友5个，剩余 10 - 5 = 5个
3. 又买了3个，现有 5 + 3 = 8个

答案：8个
```

思维链特别适用于数学问题、逻辑推理和多步骤分析任务。CoT的核心原理可以用以下公式理解：

$$P(\text{最终答案}|\text{问题}) = \sum_{\text{推理路径}} P(\text{推理路径}|\text{问题}) \times P(\text{答案}|\text{推理路径})$$

通过显式展示推理路径，模型能够更准确地建立从问题到答案的映射关系。

### 3.3 角色扮演与Persona设定

为AI设定特定角色可以显著影响其输出风格和专业性：

```
你是一位拥有20年经验的中医专家，擅长用通俗易懂的语言解释中医理论。请用亲和但专业的方式回答以下问题。
```

角色设定帮助模型调用相关的知识领域，并以符合角色的方式表达。

### 3.4 结构化Prompt框架

以下是几种流行的结构化Prompt框架：

**CRISPE框架**：
- **C**apacity（能力）：设定角色和专长
- **R**ole（角色）：定义AI的角色
- **I**nsight（洞察）：提供背景信息
- **S**tatement（声明）：明确任务
- **P**ersonality（人格）：设定输出风格
- **E**xperiment（实验）：请求多个尝试

**BROKE框架**：
- **B**ackground（背景）：提供上下文
- **R**ole（角色）：设定角色
- **O**bjective（目标）：明确目标
- **K**ey Result（关键结果）：定义期望输出
- **E**volve（演进）：允许优化和迭代

### 3.5 迭代优化策略

Prompt工程是一个迭代过程：

```
初始Prompt → 测试输出 → 分析问题 → 优化Prompt → 再次测试 → ...
```

常见的优化方向包括：添加更多上下文、调整示例数量、修改指令措辞、设定更严格的输出格式等。

## 4. 代码示例

以下示例展示如何使用Python实现各种Prompt工程技术：

```python
import json
from typing import List, Dict, Optional

class PromptEngineer:
    """Prompt工程工具类"""
    
    def __init__(self, model_client):
        """
        初始化Prompt工程师
        
        Args:
            model_client: 模型API客户端
        """
        self.client = model_client
    
    def create_basic_prompt(
        self,
        instruction: str,
        context: Optional[str] = None,
        input_data: Optional[str] = None,
        output_format: Optional[str] = None
    ) -> str:
        """
        创建基础结构的Prompt
        
        Args:
            instruction: 指令
            context: 上下文
            input_data: 输入数据
            output_format: 输出格式
        
        Returns:
            组合后的Prompt字符串
        """
        prompt_parts = []
        
        if instruction:
            prompt_parts.append(f"指令: {instruction}")
        
        if context:
            prompt_parts.append(f"\n上下文: {context}")
        
        if input_data:
            prompt_parts.append(f"\n输入数据: {input_data}")
        
        if output_format:
            prompt_parts.append(f"\n输出格式: {output_format}")
        
        return "\n".join(prompt_parts)
    
    def create_few_shot_prompt(
        self,
        task_description: str,
        examples: List[Dict[str, str]],
        new_input: str
    ) -> str:
        """
        创建Few-Shot Prompt
        
        Args:
            task_description: 任务描述
            examples: 示例列表，每项包含'input'和'output'
            new_input: 需要预测的新输入
        
        Returns:
            Few-Shot格式的Prompt
        """
        prompt = f"任务: {task_description}\n\n"
        prompt += "示例:\n"
        
        for i, ex in enumerate(examples, 1):
            prompt += f"示例{i}:\n"
            prompt += f"输入: {ex['input']}\n"
            prompt += f"输出: {ex['output']}\n\n"
        
        prompt += f"请根据以上示例，对以下输入进行预测:\n"
        prompt += f"输入: {new_input}\n"
        prompt += "输出: "
        
        return prompt
    
    def create_cot_prompt(
        self,
        question: str,
        include_reasoning: bool = True
    ) -> str:
        """
        创建Chain-of-Thought Prompt
        
        Args:
            question: 问题
            include_reasoning: 是否包含推理步骤指示
        
        Returns:
            CoT格式的Prompt
        """
        if include_reasoning:
            return (
                f"问题: {question}\n\n"
                "请按以下步骤逐步推理：\n"
                "1. 理解问题要求\n"
                "2. 列出已知信息\n"
                "3. 制定解题计划\n"
                "4. 执行计算或推理\n"
                "5. 验证答案\n\n"
                "推理过程:\n"
            )
        else:
            return (
                f"问题: {question}\n\n"
                "让我们一步一步思考。\n\n"
                "推理过程:"
            )
    
    def create_structured_output_prompt(
        self,
        instruction: str,
        schema: Dict,
        input_data: str
    ) -> str:
        """
        创建结构化输出Prompt
        
        Args:
            instruction: 指令
            schema: JSON Schema定义输出结构
            input_data: 输入数据
        
        Returns:
            包含结构化要求的Prompt
        """
        schema_str = json.dumps(schema, ensure_ascii=False, indent=2)
        
        return (
            f"{instruction}\n\n"
            f"请严格按照以下JSON Schema返回结果:\n"
            f"```json\n{schema_str}\n```\n\n"
            f"输入数据: {input_data}\n\n"
            "只返回JSON结果，不要包含其他解释文字。"
        )
    
    def create_role_prompt(
        self,
        role: str,
        expertise: str,
        personality: str,
        task: str
    ) -> str:
        """
        创建角色设定Prompt
        
        Args:
            role: 角色名称
            expertise: 专业领域
            personality: 人格特点
            task: 具体任务
        
        Returns:
            角色设定的Prompt
        """
        return (
            f"角色: 你是一位{role}，拥有{expertise}的专业背景。\n"
            f"在回答时，请保持{personality}的特点。\n\n"
            f"任务: {task}"
        )
    
    def batch_process_with_retry(
        self,
        prompts: List[str],
        temperature: float = 0.3,
        max_retries: int = 3
    ) -> List[Optional[str]]:
        """
        批量处理Prompt，带重试机制
        
        Args:
            prompts: Prompt列表
            temperature: 温度参数
            max_retries: 最大重试次数
        
        Returns:
            模型响应列表
        """
        results = []
        
        for prompt in prompts:
            for attempt in range(max_retries):
                try:
                    response = self.client.generate(
                        prompt=prompt,
                        temperature=temperature,
                        max_tokens=2048
                    )
                    results.append(response)
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        results.append(None)
                    continue
        
        return results


# 使用示例
def demo_prompt_techniques():
    """演示各种Prompt工程技术"""
    
    # 假设我们有一个模型客户端
    # client = ModelAPIClient(api_key="your-api-key")
    # engineer = PromptEngineer(client)
    
    # 1. 基础Prompt
    basic = PromptEngineer.create_basic_prompt(
        instruction="总结以下文章的要点",
        context="这是一篇关于人工智能发展趋势的技术文章",
        input_data="文章内容...",
        output_format="使用bullet points格式"
    )
    print("=== 基础Prompt ===")
    print(basic)
    print()
    
    # 2. Few-Shot Prompt
    examples = [
        {"input": "这部电影太精彩了！", "output": "positive"},
        {"input": "等了两个小时，太失望了。", "output": "negative"},
    ]
    few_shot = PromptEngineer.create_few_shot_prompt(
        task_description="判断评论的情感倾向",
        examples=examples,
        new_input="性价比很高，推荐购买"
    )
    print("=== Few-Shot Prompt ===")
    print(few_shot)
    print()
    
    # 3. Chain-of-Thought Prompt
    cot = PromptEngineer.create_cot_prompt(
        question="一个商店有45个苹果，卖掉了15个，又进货20个，现在有多少个苹果？"
    )
    print("=== Chain-of-Thought Prompt ===")
    print(cot)
    print()
    
    # 4. 结构化输出Prompt
    schema = {
        "type": "object",
        "properties": {
            "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
            "score": {"type": "number", "minimum": 0, "maximum": 10},
            "reasons": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["sentiment", "score"]
    }
    structured = PromptEngineer.create_structured_output_prompt(
        instruction="分析以下产品评价",
        schema=schema,
        input_data="这个产品非常好用，但是价格有点贵"
    )
    print("=== 结构化输出Prompt ===")
    print(structured)

if __name__ == "__main__":
    demo_prompt_techniques()
```

## 5. 实际应用

### 5.1 智能客服系统

在客户服务场景中，Prompt工程用于构建多轮对话系统：

```
系统提示：你是一位耐心、专业的电商客服代表，名为小智。
你善于理解客户问题，提供清晰解决方案。
当无法解决时，你会礼貌地转接人工客服。

用户：我的订单什么时候能到？
助手：您好！我是小智，很高兴为您服务。
要查询您的订单配送时间，请提供一下订单编号，我可以帮您查询具体物流信息。
```

通过角色设定和明确的响应规范，可以确保客服回复的一致性和专业性。

### 5.2 内容创作助手

新闻写作、营销文案等场景中，Prompt工程帮助控制输出风格：

```
请以专业财经记者的风格，撰写一篇关于2024年新能源汽车市场的分析文章。

要求：
1. 字数控制在800-1000字
2. 包含市场数据、趋势分析和专家观点
3. 使用客观中立的语气
4. 结构：引言→数据呈现→趋势分析→结论
```

### 5.3 代码生成与调试

在编程辅助场景中，结合Few-Shot和CoT技术：

```
示例：
输入：用Python实现快速排序
输出：
```python
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)
```

输入：用Python实现二分查找
输出：
```

### 5.4 数据分析报告

Prompt工程可用于自动生成数据分析报告：

```
你是一位数据分析专家。请分析以下销售数据，识别关键趋势和异常点。

数据摘要：
- 2024年Q1-Q4季度销售额
- 各地区销售分布
- 产品类别占比

请生成包含以下部分的报告：
1. 执行摘要（100字以内）
2. 关键发现（3-5个要点）
3. 趋势分析
4. 建议措施
```

### 5.5 AI Agent工具调用

在AI Agent架构中，Prompt工程用于控制工具选择和行为序列：

```
你是一个数据分析Agent，可以调用以下工具：
- search_data(query): 搜索数据
- analyze_trend(data): 分析趋势
- generate_chart(data): 生成图表
- write_report(content): 撰写报告

当用户询问销售趋势时，你应该：
1. 先搜索相关销售数据
2. 分析数据趋势
3. 生成可视化图表
4. 撰写分析报告

用户：分析一下我们公司去年各季度的销售表现
```

## 6. 小结

Prompt工程是释放大语言模型潜力的关键技能。本文档系统介绍了以下核心要点：

**基础知识**：理解Prompt的四个核心要素（指令、上下文、输入、输出格式）以及Temperature、Top-p等关键参数，是设计有效Prompt的基础。

**核心技术**：Chain-of-Thought通过展示推理过程显著提升复杂任务表现；Few-Shot Learning通过示例帮助模型理解任务模式；角色设定影响输出风格和专业性；结构化输出使结果更易解析。

**实践方法**：Prompt工程是迭代优化的过程，需要不断测试、分析和调整。善用框架（如CRISPE、BROKE）可以系统化地设计Prompt。

**应用场景**：从智能客服到代码生成，从内容创作到数据分析，Prompt工程在各个领域都有广泛应用。

**进阶方向**：随着AI Agent的发展，如何设计能调用工具、执行多步骤任务的Prompt，以及如何确保Agent行为的可靠性和安全性，将是未来研究的重要方向。

掌握Prompt工程不仅能提升与AI协作的效率，更能帮助我们理解AI系统的工作原理，为未来更复杂的人机协作奠定基础。建议读者在实践中不断尝试、总结，逐步形成自己的Prompt设计方法论。