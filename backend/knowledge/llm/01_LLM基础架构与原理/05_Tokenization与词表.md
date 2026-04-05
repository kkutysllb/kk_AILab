# Tokenization与词表

## 1. 概述

**Tokenization（分词/词元化）**是自然语言处理（NLP）和大语言模型（LLM）领域中最基础却至关重要的预处理步骤。它是将原始文本转换为模型能够处理的数值序列的过程。在ChatGPT、Claude、Llama等现代大语言模型中，文本首先被切分成一个个称为"token"的最小语义单元，然后通过词表（vocabulary）映射为数字索引，供神经网络进行运算。

**词表（Vocabulary）**则是这些token的集合，定义了模型能够识别和处理的所有符号。一个精心设计的词表能够平衡模型的表达能力、计算效率和泛化能力。据OpenAI的研究显示，GPT-4使用了约10万个token的词表，而Google的PaLM模型则采用了多达25.6万个token的超大词表。

理解Tokenization与词表的原理，对于AI Agent的开发者而言具有重要意义：它直接影响模型的推理速度、内存占用、生成质量，甚至决定了模型能否正确处理多语言、代码、特殊符号等复杂内容。本文档将从基本概念出发，深入讲解主流分词算法、词表构建方法，并通过代码示例帮助读者掌握这一核心知识点。

## 2. 基本概念

### 2.1 Token（词元）的定义

**Token**是文本处理的最小单元。根据粒度不同，可以分为以下几种类型：

| Token类型 | 说明 | 示例 |
|-----------|------|------|
| 词（Word） | 以空格或标点分隔的自然词 | "Hello" |
| 子词（Subword） | 词的组成部分 | "un" + "happ" + "y" |
| 字符（Character） | 最细粒度单元 | "H" "e" "l" "l" "o" |
| 字节（Byte） | 字节级别的表示 | UTF-8编码的字节序列 |

**核心指标——压缩比（Compression Ratio）**定义为：

$$\text{压缩比} = \frac{\text{原始字符数}}{\text{token数}}$$

较高的压缩比意味着每个token携带更多信息，能够用更少的token表示相同内容，从而降低计算成本。例如，使用子词分词的英文文本压缩比通常在0.5-0.75之间。

### 2.2 词表（Vocabulary）

**词表**是一个有限集合 $V = \{t_1, t_2, t_3, ..., t_n\}$，包含模型所有认识的token。词表大小 $|V|$ 是一个关键超参数：

$$|V| \in \mathbb{N}^+$$

词表设计需要权衡以下因素：

- **表达能力**：词表越大，能够表示的独立token越多，减少未知词（OOV）问题
- **计算效率**：词表越大，嵌入矩阵越大，内存和计算成本增加
- **泛化能力**：合理的子词分词策略能使模型处理未见过的词

### 2.3 常见分词算法

#### 2.3.1 BPE（Byte Pair Encoding）

BPE是一种基于数据压缩算法的子词分词方法。其核心思想是**迭代合并最频繁相邻的字符对**。

**算法步骤**：

1. 将文本切分为字符序列
2. 统计所有相邻字符对的频率
3. 合并频率最高的字符对，生成新token
4. 重复步骤2-3，直至达到预设词表大小

数学上，若字符对 $(c_1, c_2)$ 的频率为 $f(c_1, c_2)$，则合并条件为：

$$\max_{c_1,c_2} f(c_1, c_2)$$

#### 2.3.2 WordPiece

WordPiece是Google为BERT模型开发的分词算法，与BPE类似但**合并准则不同**。它基于**语言模型似然**评估合并收益：

$$\text{收益} = \frac{f(\text{合并后})}{f(\text{合并前})} = \frac{\text{合并后的频率}}{\text{合并前的频率}}$$

只有当合并后的语言模型困惑度（Perplexity）降低时才执行合并。

#### 2.3.3 Unigram Language Model

与BPE/WordPiece的"从底向上"不同，Unigram采用"从上往下"的方式：

$$L = \sum_{i=1}^{N} \log P(x_i | x_{i-1}, x_{i-2}, ...)$$

它从大词表开始，通过EM算法迭代删除对总体损失贡献最小的token，直至达到目标大小。

#### 2.3.4 SentencePiece

SentencePiece是一个开源的分词库，由Google开发，具有以下特点：

- **无监督**：不需要预分词，直接在原始文本上训练
- **统一接口**：同时支持BPE和Unigram算法
- **语言无关**：适用于任何语言的文本处理

## 3. 核心内容

### 3.1 分词流程详解

一个完整的分词流程包含以下步骤：

```
原始文本 → 预处理 → 基础分词 → 分词算法 → token序列 → 数值映射 → 模型输入
```

**第一步：预处理（Preprocessing）**
- Unicode规范化（NFKC）
- 去除控制字符
- 统一换行符

**第二步：基础分词（Basic Tokenization）**
- 按空格分割
- 按标点符号分割

**第三步：子词切分（Subword Segmentation）**
- 应用训练好的分词模型
- 使用最大匹配或概率最优路径

### 3.2 特殊Token的意义

词表中包含多个特殊token，具有重要功能：

| Token | 表示 | 用途 |
|-------|------|------|
| `<pad>` | 填充 | 批量处理时对齐序列长度 |
| `<unk>` | 未知词 | 处理OOV词 |
| `<bos>` | 序列起始 | 标识句子开始 |
| `<eos>` | 序列结束 | 标识句子结束 |
| `<sep>` | 分隔符 | 分隔不同句子/段落 |
| `<mask>` | 掩码 | 掩码语言模型的遮盖 |

### 3.3 词表大小的影响

词表大小 $|V|$ 与模型性能存在复杂关系：

**内存占用**：嵌入矩阵参数量为 $d_{model} \times |V|$，其中 $d_{model}$ 是嵌入维度。

$$P_{embedding} = d_{model} \times |V| \times 4 \text{ bytes（float32）}$$

例如，GPT-3的嵌入维度为12288，词表大小约50000，则仅嵌入层就需要约2.4GB内存。

**计算复杂度**：softmax输出层的复杂度为 $O(|V|)$，成为推理时的主要瓶颈。

### 3.4 多语言分词策略

处理多语言文本时，分词策略的选择至关重要：

**策略一：统一词表**
- 使用单一大型词表覆盖所有语言
- 优点：简化处理流程
- 缺点：词表利用率低，计算成本高

**策略二：语言特定分词**
- 为每种语言训练独立的分词器
- 优点：针对性强，效率高
- 缺点：跨语言迁移困难

**策略三：Unicode-based分词**
- 基于UTF-8字节序列进行分词（如SentencePiece的byte fallback）
- 优点：天然支持所有语言，无OOV问题
- 缺点：序列长度显著增加

## 4. 代码示例

以下示例展示如何使用主流分词库进行实际操作：

### 4.1 使用Hugging Face Transformers

```python
from transformers import AutoTokenizer

# 加载GPT-2分词器
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 查看词表大小
print(f"词表大小: {tokenizer.vocab_size}")
print(f"总词表大小(含特殊token): {tokenizer.vocab_size + tokenizer.added_tokens_encoder}")

# 基础分词
text = "Tokenization is fundamental to LLMs!"
tokens = tokenizer.tokenize(text)
print(f"Tokens: {tokens}")

# 转换为token IDs
token_ids = tokenizer.encode(text)
print(f"Token IDs: {token_ids}")

# 解码回文本
decoded = tokenizer.decode(token_ids)
print(f"解码结果: {decoded}")

# 批量处理
batch = ["Hello, world!", "AI is transforming everything."]
batch_result = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")
print(f"批量结果: {batch_result}")
```

### 4.2 使用SentencePiece进行自定义分词

```python
import sentencepiece as spm
import os

# 训练SentencePiece模型
# 参数说明：
#   --input: 输入文本文件
#   --model_prefix: 输出模型前缀
#   --vocab_size: 词表大小
#   --model_type: bpe或unigram

# 首先创建训练语料
corpus = """Natural language processing is a subfield of linguistics.
Deep learning has revolutionized AI in recent years.
Tokenization is essential for text understanding."""

with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write(corpus)

# 训练分词模型
spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="my_tokenizer",
    vocab_size=100,
    model_type="bpe",
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3
)

# 加载训练好的模型
sp = spm.SentencePieceProcessor()
sp.load("my_tokenizer.model")

# 分词
text = "Deep learning models require good tokenization."
tokens = sp.encode(text, out_type=str)
print(f"Tokens: {tokens}")

# 获取token IDs
token_ids = sp.encode(text)
print(f"Token IDs: {token_ids}")

# 解码
decoded = sp.decode(tokens)
print(f"解码: {decoded}")

# 清理临时文件
os.remove("corpus.txt")
os.remove("my_tokenizer.model")
```

### 4.3 分析分词效果

```python
def analyze_tokenization(tokenizer, texts):
    """分析文本分词效果"""
    results = []
    
    for text in texts:
        tokens = tokenizer.tokenize(text)
        token_ids = tokenizer.encode(text)
        
        compression_ratio = len(text) / len(tokens) if tokens else 0
        unknown_ratio = sum(1 for tid in token_ids if tid == tokenizer.unk_token_id) / len(token_ids) if token_ids else 0
        
        results.append({
            "text": text,
            "num_chars": len(text),
            "num_tokens": len(tokens),
            "compression_ratio": compression_ratio,
            "unknown_ratio": unknown_ratio,
            "tokens": tokens
        })
    
    return results

# 使用示例
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
texts = [
    "The quick brown fox jumps over the lazy dog.",
    "AI大语言模型正在改变世界。",
    "print('Hello, World!')"
]

for r in analyze_tokenization(tokenizer, texts):
    print(f"文本: {r['text']}")
    print(f"  字符数: {r['num_chars']}, Token数: {r['num_tokens']}")
    print(f"  压缩比: {r['compression_ratio']:.2f}")
    print(f"  未知词比例: {r['unknown_ratio']:.2%}")
    print(f"  Tokens: {r['tokens']}")
    print()
```

## 5. 实际应用

### 5.1 ChatGPT/GPT-4的分词策略

OpenAI在其API中内置了分词功能，允许开发者精确计算token数量。GPT系列模型使用基于Tiktoken的BPE分词器，该分词器：

- 针对英文文本优化，压缩比约为0.55
- 支持UTF-8字节级别的fallback机制
- 能够处理代码、数学公式、特殊符号

**计费场景**：API按token计费，因此准确估算token数对于成本控制至关重要。

### 5.2 代码模型的分词处理

CodeLlama、StarCoder等代码模型需要特殊处理：

- **字节级BPE**：直接基于字节而非Unicode字符训练
- **空格保留**：代码中空格有语义意义，需要保留
- **特殊token**：引入代码特有的分隔符（如`\n`、`\t`）

```python
# 展示代码分词的特点
code_tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoderbase")

code = """
def quick_sort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quick_sort(left) + middle + quick_sort(right)
"""

tokens = code_tokenizer.tokenize(code)
print(f"代码Token数: {len(tokens)}")
print(f"前20个Tokens: {tokens[:20]}")
```

### 5.3 多语言模型的词表设计

LLaMA 2采用了基于SentencePiece的统一词表：

- 词表大小：32,000
- 训练语料：涵盖20种语言
- 特殊处理：为非英语语言增加了额外的control tokens

**ChatGPT-4的更新**：据OpenAI官方博客透露，GPT-4引入了更智能的tokenization，能够更好地处理表情符号、特殊符号和混合语言文本。

### 5.4 AI Agent中的Token管理

在构建AI Agent时，token管理是关键考虑因素：

```python
class TokenManager:
    """管理对话的token使用"""
    
    def __init__(self, tokenizer, max_tokens=4096):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.conversation_history = []
    
    def add_message(self, role, content):
        """添加消息并自动管理上下文"""
        message = {"role": role, "content": content}
        self.conversation_history.append(message)
        
        # 估算总token数
        total_text = self._format_conversation()
        total_tokens = len(self.tokenizer.encode(total_text))
        
        # 如果超出限制，进行截断
        while total_tokens > self.max_tokens and len(self.conversation_history) > 1:
            self.conversation_history.pop(0)  # 移除最旧的消息
            total_text = self._format_conversation()
            total_tokens = len(self.tokenizer.encode(total_text))
        
        return total_tokens
    
    def _format_conversation(self):
        """格式化对话为单个字符串"""
        formatted = []
        for msg in self.conversation_history:
            formatted.append(f"{msg['role']}: {msg['content']}")
        return "\n".join(formatted)
    
    def get_context(self):
        """获取当前上下文"""
        return self._format_conversation()

# 使用示例
tokenizer = AutoTokenizer.from_pretrained("gpt2")
manager = TokenManager(tokenizer, max_tokens=100)

manager.add_message("user", "请介绍一下人工智能的历史")
manager.add_message("assistant", "人工智能起源于1956年的达特茅斯会议...")
manager.add_message("user", "它有哪些主要的应用领域？")

print(f"当前上下文token数: {len(tokenizer.encode(manager.get_context()))}")
```

## 6. 小结

本文档系统介绍了**Tokenization与词表**的核心概念和实践要点：

**核心要点回顾**：

1. **Token是文本处理的最小单元**：包括词、子词、字符等不同粒度。子词分词通过平衡表达能力和效率，成为现代LLM的主流选择。

2. **词表大小是关键超参数**：词表越大，OOV问题越少，但内存和计算成本越高。需要根据具体任务和语言特性进行权衡。

3. **BPE、WordPiece、Unigram是三大主流算法**：BPE简单高效，WordPiece优化语义连贯性，Unigram提供概率最优解。SentencePiece提供了统一实现。

4. **特殊Token承载重要功能**：`<unk>`处理未知词，`<pad>`对齐序列，`<bos>/<eos>`标记边界，这些是模型正确运作的基础。

5. **实际应用中需考虑多因素**：代码分词需要保留空格结构，多语言模型需要合理的词表设计，AI Agent需要动态的token管理策略。

**前沿趋势**：

- 更大词表（如GPT-4的100k+词表）逐渐成为趋势
- Unicode-based分词为多语言统一处理提供了新思路
- 动态词表和自适应分词正在成为研究热点

掌握Tokenization与词表的原理，对于理解大语言模型的工作机制、设计高效的AI Agent系统都具有重要意义。建议读者通过本文的代码示例进行实践，加深对这一基础却关键技术的理解。