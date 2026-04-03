# GPT 因果语言模型

---

## 1. 概述

GPT（Generative Pre-trained Transformer）系列是由 OpenAI 开发的大型语言模型家族，其中 GPT-1 于 2018 年提出，GPT-2 于 2019 年发布，GPT-3 于 2020 年问世。与 BERT 的双向编码器不同，GPT 采用仅包含解码器的 Transformer 架构，专注于**因果语言建模**（Causal Language Modeling）。

GPT 的核心思想是通过大规模无监督预训练学习语言表示，然后通过有监督微调适应各种下游任务。这一"预训练-微调"范式深刻影响了后续大型语言模型的发展方向。

---

## 2. GPT 架构

### 2.1 仅解码器（Decoder-only）架构

GPT 使用 Transformer 的解码器部分，完全移除编码器-解码器的交叉注意力层。这种设计使得：

- **因果掩码**：每个位置只能关注之前的位置
- **单向信息流**：从左到右的序列建模
- **适合生成**：天然支持文本生成任务

```
BERT (双向编码器):                    GPT (单向解码器):
[CLS] The cat sat [SEP]              The cat sat on the
     ↕ 双向注意力                        ↔ 因果注意力
[SEP] on the mat [SEP]               无法看到 "mat"
```

### 2.2 模型配置

| 配置 | GPT-1 | GPT-2 | GPT-3 |
|------|-------|-------|-------|
| **层数** | 12 | 48 | 96 |
| **隐藏维度** | 768 | 1600 | 12288 |
| **注意力头数** | 12 | 25 | 96 |
| **前馈维度** | 3072 | 6400 | 49152 |
| **上下文长度** | 512 | 1024 | 2048 |
| **参数量** | 117M | 1.5B | 175B |

### 2.3 输入表示

GPT 的输入是词元序列，通过词嵌入和位置嵌入之和得到：

$$
\mathbf{x} = \mathbf{E}_{\text{token}} + \mathbf{E}_{\text{position}}
$$

与 BERT 不同，GPT 不使用句子段嵌入（Segment Embeddings）。

---

## 3. 因果语言建模

### 3.1 因果掩码机制

GPT 使用**因果掩码**（Causal Mask）确保在预测第 $t$ 个词时，只能使用第 $1$ 到 $t-1$ 个词的信息：

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{M}\right) \mathbf{V}
$$

其中掩码矩阵 $\mathbf{M}$：

$$
\mathbf{M}_{ij} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}
$$

### 3.2 预训练目标：因果语言模型损失

GPT 的预训练目标是标准的语言模型目标——最大化似然概率：

$$
\mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{T} \log P(x_t | x_{<t}; \theta)
$$

展开写为：

$$
\mathcal{L} = -\sum_{t=1}^{T} \log \frac{\exp(\mathbf{h}_t^{(L)} \mathbf{W}_E^T)}{\sum_{j} \exp(\mathbf{h}_t^{(L)} \mathbf{W}_E^j)}}
$$

其中：
- $x_t$ 是第 $t$ 个词元
- $x_{<t} = (x_1, x_2, \ldots, x_{t-1})$ 是前缀
- $\mathbf{h}_t^{(L)}$ 是第 $L$ 层在位置 $t$ 的隐藏状态
- $\mathbf{W}_E$ 是词嵌入矩阵

### 3.3 与 MLM 的对比

| 特性 | 因果语言模型 (GPT) | 掩码语言模型 (BERT) |
|------|-------------------|---------------------|
| **注意力方向** | 单向（因果） | 双向 |
| **训练目标** | 预测下一个词 | 预测被遮盖的词 |
| **适用任务** | 文本生成 | 理解任务 |
| **模型架构** | Transformer 解码器 | Transformer 编码器 |
| **参数效率** | 较低（单次前向） | 较高（双向上下文） |

---

## 4. GPT 的预训练与微调

### 4.1 预训练

GPT-1 使用 BooksCorpus 数据集（约 5GB）进行预训练，这是一个未公开的书籍文本数据集，包含长连续文本，适合学习长距离依赖。

```python
# 因果语言模型的 PyTorch 实现
class CausalLanguageModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(2048, d_model)
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, n_heads),
            num_layers=n_layers
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        # input_ids: (batch_size, seq_len)
        batch_size, seq_len = input_ids.shape

        # 词嵌入和位置嵌入
        token_embeds = self.embedding(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device)
        position_embeds = self.position_embedding(position_ids)
        hidden = token_embeds + position_embeds

        # 因果掩码（如果未在 transformer 中自动生成）
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len)

        # Transformer 解码器前向
        output = self.transformer(hidden, hidden, tgt_mask=causal_mask)

        # 预测下一个词
        logits = self.lm_head(output)  # (batch_size, seq_len, vocab_size)
        return logits

    def compute_loss(self, input_ids, labels):
        logits = self.forward(input_ids)
        # 移位：预测第 t+1 个词时使用第 t 个位置的 logits
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        loss = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1)
        )
        return loss
```

### 4.2 有监督微调

预训练完成后，GPT 通过有监督微调适应下游任务：

```python
class GPTForClassification(nn.Module):
    def __init__(self, gpt_model, num_labels):
        super().__init__()
        self.gpt = gpt_model
        self.classifier = nn.Linear(gpt_model.d_model, num_labels)

    def forward(self, input_ids, labels=None):
        hidden = self.gpt.transformer(input_ids)
        # 取最后一个位置的隐藏状态
        last_hidden = hidden[:, -1, :]
        logits = self.classifier(last_hidden)

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return loss, logits
        return logits
```

### 4.3 GPT-1 的微调策略

GPT-1 的微调采用联合训练方式：

$$
\mathcal{L}_{\text{fine-tune}} = \mathcal{L}_{\text{CLM}} + \lambda \mathcal{L}_{\text{task}}
$$

其中 $\mathcal{L}_{\text{task}}$ 是任务分类损失。这种联合训练方式在保持语言建模能力的同时学习任务特定输出。

---

## 5. GPT 系列演进

### 5.1 GPT-1 (2018)

- **参数量**：1.17 亿
- **创新点**：提出"预训练-微调"范式
- **下游任务**：自然语言推理、问答、常识推理、文本分类

### 5.2 GPT-2 (2019)

GPT-2 提出了**涌现能力**（Emergent Abilities）的概念：

- **参数量**：15 亿（增加 12.8 倍）
- **核心创新**：去除了特定任务微调，专注于零样本学习
- **训练数据**：WebText（约 40GB 网页文本）
- **关键发现**：模型规模增大后，无需任务特定训练也能完成多种任务

### 5.3 GPT-3 (2020)

GPT-3 将规模推向新的高度：

- **参数量**：1750 亿
- **核心创新**：**语境学习**（In-Context Learning）
- **训练数据**：CommonCrawl、WebText、Wikipedia、Books（约 45TB 文本）
- **关键能力**：few-shot 和 zero-shot 学习

### 5.4 GPT-3 的语境学习

GPT-3 展示了**语境学习**（In-Context Learning）能力——模型可以在不更新参数的情况下，通过输入中的示例学习新任务：

```
输入提示:
把中文翻译成英文:
狗 → dog
猫 → cat
鸟 →

模型输出: bird
```

---

## 6. GPT 的应用场景

### 6.1 文本生成

GPT 最直接的应用是文本生成，包括：
- 文章写作、故事创作
- 代码生成
- 对话系统
- 文本补全

### 6.2 零样本/少样本学习

通过精心设计的提示（Prompt），GPT 可以在不微调的情况下完成各种任务：

| 任务类型 | 示例 |
|----------|------|
| **文本分类** | "这段评论是积极的还是消极的？[文本] → " |
| **问答** | "基于以下上下文回答问题：[上下文] [问题] → " |
| **摘要** | "用一句话概括以下文章：[文章] → " |
| **翻译** | "把以下中文翻译成英文：今天天气真好 → " |

### 6.3 代码相关任务

GPT 在代码领域展现了强大能力：
- 代码补全
- 代码审查
- Bug 检测
- 代码解释

---

## 7. GPT 的局限性

### 7.1 幻觉问题

GPT 可能生成看似合理但实际错误的内容（"幻觉"），这是大型语言模型的共同挑战。

### 7.2 知识截止日期

GPT 的知识来自预训练数据，存在知识截止日期的问题，无法获取最新信息。

### 7.3 资源消耗

GPT-3 训练需要约 3640 PetaFLOP/s-day 的计算量，成本极高。

---

## 8. 小结

GPT 系列是大型语言模型发展的重要里程碑。GPT 采用仅解码器的 Transformer 架构，通过因果语言建模目标进行预训练，专注于从左到右的文本生成。GPT-1 奠定了预训练-微调范式，GPT-2 展示了涌现能力，GPT-3 则证明了语境学习的强大潜力。

GPT 的因果语言模型损失函数 $\mathcal{L} = -\sum_t \log P(x_t | x_{<t})$ 简洁而有效，它通过最大化下一个词的条件概率，使模型学会流畅的文本生成能力。这一思想深刻影响了后续大型语言模型的设计，包括 ChatGPT 和 GPT-4。
