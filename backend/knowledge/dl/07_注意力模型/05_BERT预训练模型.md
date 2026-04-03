# BERT 预训练模型

---

## 1. 概述

BERT（Bidirectional Encoder Representations from Transformers）是由 Google 研究团队在 2018 年提出的预训练语言模型，其论文《BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding》标志着自然语言处理进入了一个新的时代。

BERT 的核心创新在于**双向 Transformer 编码器**架构和**掩码语言模型（Masked Language Model）**的预训练目标，使得模型能够同时理解上下文信息。BERT 在 11 项自然语言处理任务中刷新了记录，引发了预训练语言模型的研究热潮。

---

## 2. BERT 架构

### 2.1 双向 Transformer 编码器

与 GPT（使用 Transformer 解码器）不同，BERT 仅使用 Transformer 的编码器部分，通过双向自注意力机制同时考虑上下文信息。

```
BERT 架构:
输入 → [Token Embeddings + Position Embeddings + Segment Embeddings]
         ↓
      Transformer 编码器堆叠 (12/24 层)
         ↓
      输出

GPT 架构 (对比):
输入 → [Token Embeddings + Position Embeddings]
         ↓
      Transformer 解码器堆叠 (12/24 层) + 因果掩码
         ↓
      输出
```

### 2.2 模型规模

| 配置 | 层数 | 隐藏维度 | 注意力头数 | 参数量 |
|------|------|----------|-----------|--------|
| **BERT-base** | 12 | 768 | 12 | 110M |
| **BERT-large** | 24 | 1024 | 16 | 340M |

### 2.3 输入表示

BERT 的输入表示融合了三种嵌入：

$$
\mathbf{E} = \mathbf{E}_{\text{token}} + \mathbf{E}_{\text{position}} + \mathbf{E}_{\text{segment}}
$$

- **Token Embeddings**：词表嵌入
- **Position Embeddings**：位置嵌入（可学习）
- **Segment Embeddings**：句子段嵌入（用于区分句子对任务）

---

## 3. 预训练任务

### 3.1 掩码语言模型（Masked Language Model）

MLM 是 BERT 的核心预训练任务，灵感来自"完形填空"（Cloze）任务。

**任务描述**：随机遮盖输入序列中约 15% 的词元（WordPiece），然后训练模型预测被遮盖的词元。

**遮盖策略**：
- 80% 的概率替换为 `[MASK]` 标记
- 10% 的概率替换为随机词元
- 10% 的概率保持不变

这种策略的优势：
- 避免了预训练与微调阶段 `[MASK]` 标记不一致的问题
- 增加了模型对"未遮盖"词元的上下文理解能力

**数学表达**：

给定上下文 $\mathbf{x}_{\setminus i}$，预测被遮盖的位置 $i$：

$$
P(x_i | \mathbf{x}_{\setminus i}) = \text{softmax}(\mathbf{h}_i \mathbf{W}_v)
$$

其中 $\mathbf{h}_i$ 是位置 $i$ 的 BERT 输出表示。

### 3.2 下一句预测（Next Sentence Prediction）

NSP 任务训练模型理解句子之间的关系。

**任务描述**：给定句子对 (A, B)，预测 B 是否是 A 的下一句。

```
正样本: [CLS] The man went to [MASK] store [SEP] He bought a gallon of milk [SEP]
负样本: [CLS] The man went to [MASK] store [SEP] Penguins are [MASK] free [SEP]
```

**训练目标**：
$$
P(\text{NSP} | \text{sentence}_A, \text{sentence}_B) = \text{softmax}(\mathbf{C} \mathbf{W}_{\text{NSP}})
$$

其中 $\mathbf{C}$ 是 `[CLS]` 标记对应的输出向量。

### 3.3 联合预训练

BERT 的总体预训练损失为：

$$
\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}
$$

---

## 4. BERT 的预训练过程

### 4.1 预训练数据

BERT 使用 BooksCorpus（8亿词）和 English Wikipedia（25亿词）进行预训练，总计约 33 亿词。

### 4.2 训练配置

```python
# BERT 预训练配置 (BERT-base)
config = {
    'vocab_size': 30522,        # WordPiece 词表大小
    'hidden_size': 768,         # 隐藏层维度
    'num_hidden_layers': 12,    # Transformer 层数
    'num_attention_heads': 12,  # 注意力头数
    'intermediate_size': 3072,  # 前馈网络中间层维度
    'hidden_dropout_prob': 0.1, # Dropout 概率
    'attention_probs_dropout_prob': 0.1,
    'max_position_embeddings': 512,  # 最大序列长度
    'type_vocab_size': 2,       # 句子段类型数量
    'masked_lm_prob': 0.15,     # MLM 遮盖概率
    'max_predictions_per_seq': 20,  # 每句最大预测数量
}
```

### 4.3 PyTorch 实现框架

```python
class BERTPretraining(nn.Module):
    def __init__(self, bert_model, vocab_size):
        super(BERTPretraining, self).__init__()
        self.bert = bert_model
        self.cls = BertOnlyMLMHead(config)  # MLM 头
        self.cls_seq = BertOnlyNSPHead(config)  # NSP 头

    def forward(self, input_ids, segment_ids, attention_mask, masked_lm_labels):
        # BERT 编码
        sequence_output, pooled_output = self.bert(
            input_ids=input_ids,
            token_type_ids=segment_ids,
            attention_mask=attention_mask
        )

        # MLM 预测
        mlm_logits = self.cls(sequence_output)

        # NSP 预测
        nsp_logits = self.cls_seq(pooled_output)

        return mlm_logits, nsp_logits
```

---

## 5. 微调方法

### 5.1 任务适配

BERT 的微调非常简洁——在预训练的 BERT 模型上添加一个任务特定层，然后使用下游任务的标注数据进行微调。

```
微调流程:
1. 加载预训练的 BERT 模型参数
2. 在顶部添加任务特定层（如分类器）
3. 使用任务标注数据联合微调所有参数
4. 保存微调后的模型
```

### 5.2 不同任务的微调策略

| 任务 | 输入格式 | 输出层 |
|------|----------|--------|
| **文本分类** | `[CLS]` 句子 ` [SEP]` | `[CLS]` → 分类器 |
| **句子对分类** | `[CLS]` 句子A `[SEP]` 句子B `[SEP]` | `[CLS]` → 分类器 |
| **问答任务** | `[CLS]` 段落 `[SEP]` 问题 `[SEP]` | 跨度和分类头 |
| **序列标注** | 句子 | 每个词元 → 分类器 |

### 5.3 微调超参数

```python
# BERT 微调常用超参数
finetune_config = {
    'batch_size': 16 or 32,
    'learning_rate': 2e-5 or 5e-5,  # 较小学习率
    'num_epochs': 2 to 4,
    'warmup_ratio': 0.1,  # 学习率预热比例
    'weight_decay': 0.01,  # L2 正则化
}
```

---

## 6. BERT 的影响与变体

### 6.1 RoBERTa

RoBERTa（Robustly Optimized BERT Approach）对 BERT 进行了优化：

- 使用更大的训练数据（16GB → 160GB）
- 去除 NSP 任务（实验表明对性能无帮助）
- 更长的训练时间和更大的 batch size
- 动态遮盖策略

RoBERTa 在多项任务上超越了 BERT。

### 6.2 DistilBERT

DistilBERT 通过知识蒸馏技术压缩模型：

- 参数量减少 40%（110M → 66M）
- 速度提升 60%
- 保留 97% 的性能

```python
# DistilBERT 特点
- 6 层 Transformer（原始 12 层）
- 移除 token-type embeddings
- 使用蒸馏损失进行训练
```

### 6.3 ALBERT

ALBERT（ALite BERT）通过两项参数共享技术大幅减少参数量：

- 跨层共享注意力参数
- 跨层共享前馈网络参数

参数量从 110M 降至 12M，同时保持接近 BERT 的性能。

### 6.4 其他变体

| 模型 | 创新点 | 参数量 |
|------|--------|--------|
| **BERT** | 双向 Transformer + MLM | 110M/340M |
| **RoBERTa** | 优化预训练 | 125M/355M |
| **DistilBERT** | 知识蒸馏 | 66M |
| **ALBERT** | 参数共享 | 12M/235M |
| **ELECTRA** | 替代词元检测 | 110M/335M |
| **SpanBERT** | 跨度预测 | 110M/340M |

---

## 7. BERT 的局限性

### 7.1 预训练-微调不一致

BERT 在预训练时使用 `[MASK]` 标记，但在微调时（某些任务中）没有这个标记，导致预训练与微调行为不一致。RoBERTa 等模型通过移除 `[MASK]` 或使用动态遮盖来缓解这一问题。

### 7.2 生成能力有限

由于 BERT 采用编码器架构且使用双向注意力，它不能直接用于文本生成任务。BERT 主要适用于判别式任务（如分类、序列标注）。

### 7.3 位置编码的局限

原始 BERT 使用可学习的绝对位置编码，对长序列的外推能力有限。

---

## 8. 小结

BERT 通过双向 Transformer 编码器和掩码语言模型预训练任务，实现了深度双向语言表示的学习。其创新点包括：MLM 任务设计使模型能够融合左右上下文、统一的预训练-微调框架、NSP 任务帮助理解句子关系。

BERT 的成功启发了大量预训练模型的研究，包括 RoBERTa、ELECTRA、ALBERT 等改进版本，它们在预训练数据、训练策略、模型结构等方面进行了优化。理解 BERT 的设计原理对于学习和研究预训练语言模型具有重要意义。
