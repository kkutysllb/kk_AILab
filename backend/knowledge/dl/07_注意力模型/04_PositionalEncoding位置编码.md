# Positional Encoding 位置编码

---

## 1. 概述

位置编码（Positional Encoding）是 Transformer 架构中不可或缺的组成部分。由于自注意力机制本身是位置无关的——对输入序列进行任意排列，输出都保持不变——因此必须显式地向模型注入序列中元素的位置信息。

位置编码的核心思想是：为序列中的每个位置生成一个独特的"位置向量"，将其与词的语义表示相加，使模型能够区分不同位置的词。

---

## 2. 为什么需要位置编码

### 2.1 自注意力的位置不变性

自注意力的计算可以表示为：

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \softmax\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}
$$

在这个公式中，如果交换输入序列中两个词的位置，注意力矩阵只是相应地交换了行和列，但最终的输出保持不变。这意味着自注意力无法区分词的顺序。

### 2.2 词序的重要性

在自然语言中，词的顺序往往决定了句子的含义：

- "狗咬人" vs "人咬狗"——完全相反的意思
- "我爱你" vs "你爱我"——不同的主客体关系
- "吃完饭" vs "饭吃完"——不同的语法结构

因此，让模型理解词的位置信息对于语言处理至关重要。

### 2.3 位置编码的设计原则

好的位置编码应该满足以下条件：

1. **唯一性**：每个位置有唯一的编码
2. **相对距离**：模型容易学习两个位置之间的相对距离
3. **泛化能力**：能够处理训练时未见过的序列长度
4. **线性变换友好**：位置编码的线性组合能够表示相对位置

---

## 3. 正弦/余弦位置编码

### 3.1 公式定义

论文《Attention Is All You Need》使用正弦和余弦函数生成位置编码：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

其中：
- $pos$ 是位置（0-indexed）
- $i$ 是维度索引（$0 \leq i < d_{model}/2$）
- $d_{model}$ 是模型的隐藏维度

### 3.2 直观理解

位置编码的每个维度对应不同频率的正弦/余弦曲线：

```
维度 0 (i=0): sin(pos / 1)        - 周期约 6.28（高频）
维度 1 (i=0): cos(pos / 1)        - 同频率的余弦
维度 2 (i=1): sin(pos / 10000^(2/512))  - 较低频
...
维度 255 (i=127): cos(pos / 10000^(254/512)) - 最低频
```

低频维度编码粗粒度的位置信息（大致在哪一段），高频维度编码细粒度的位置信息（具体在哪一点）。

### 3.3 PyTorch 实现

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # position: (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: 不同频率的缩放因子
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )

        # 偶数维度使用 sin，奇数维度使用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 添加 batch 维度: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # 注册为 buffer（不参与梯度计算，但会保存到模型）
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        # 将位置编码添加到输入
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
```

### 3.4 位置编码的可视化

```
位置编码矩阵热力图（行=位置，列=维度）:

维度 0,2,4... (sin)          维度 1,3,5... (cos)
┌────────────────────┐       ┌────────────────────┐
│ ████░░░░░░░░░░░░░░ │       │ █░░░████░░░░░░░░░░ │
│ ████░░░░░░░░░░░░░░░ │       │ █░░░░░████░░░░░░░ │
│ ████░░░░░░░░░░░░░░░ │       │ █░░░░░░░░████░░░░ │
│ ████░░░░░░░░░░░░░░░ │       │ █░░░░░░░░░░░░████ │
│ ...                 │       │ ...                 │
└────────────────────┘       └────────────────────┘
```

---

## 4. 学习到的位置编码

### 4.1 原理

与固定的位置编码不同，可学习的位置编码将位置向量作为可训练的参数：

```python
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(LearnPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 可学习的位置嵌入矩阵
        self.position_embeddings = nn.Embedding(max_len, d_model)

        # 初始化位置 IDs
        self.register_buffer(
            'position_ids',
            torch.arange(max_len).expand((1, -1))
        )

    def forward(self, x):
        """
        x: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape

        # 获取位置索引
        position_ids = self.position_ids[:, :seq_len]

        # 获取位置嵌入
        position_embeddings = self.position_embeddings(position_ids)

        # 添加到输入
        x = x + position_embeddings
        return self.dropout(x)
```

### 4.2 对比分析

| 特性 | 正弦/余弦位置编码 | 可学习位置编码 |
|------|------------------|----------------|
| **参数** | 无（固定公式） | 有（可训练） |
| **灵活性** | 固定 | 可根据任务调整 |
| **外推能力** | 较好（公式可泛化） | 有限（受 max_len 限制） |
| **理论依据** | 有（周期性表示） | 无明确理论 |
| **计算效率** | 高（无需存储） | 需要存储和更新 |

### 4.3 实践选择

- **原始 Transformer 论文**：使用正弦/余弦位置编码
- **BERT**：使用可学习位置编码
- **GPT 系列**：使用可学习位置编码
- **T5**：使用相对位置编码（RoPE）

---

## 5. 相对位置编码

### 5.1 相对位置的重要性

在某些任务中，词之间的相对距离比绝对位置更重要。例如：

- "我昨天去了商店"中"昨天"与"去"的相对距离为 1
- "我上周去了商店"中"上周"与"去"的相对距离为 1

两者在语法结构上是相似的。相对位置编码直接编码词之间的相对距离。

### 5.2 RoPE（Rotary Position Embedding）

RoPE 是 LLaMA 等模型采用的位置编码方法，通过旋转操作将位置信息融入自注意力的计算中。

对于二维子空间，RoPE 通过旋转矩阵实现：

$$
\mathbf{R}_{\theta,m} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}
$$

其核心思想是：给 query 和 key 乘以旋转矩阵，使得它们的内积只与相对位置有关。

### 5.3 ALiBi（Attention with Linear Biases）

ALiBi 通过在注意力分数上添加线性偏置来表示相对位置：

$$
\text{score}(q_i, k_j) = \frac{q_i k_j}{\sqrt{d}} - |i - j| \cdot m
$$

其中 $m$ 是一个预先设定的斜率。

---

## 6. 位置编码对注意力模式的影响

### 6.1 绝对位置与相对位置的融合

使用位置编码后，注意力权重的计算变为：

$$
\text{Attention}((\mathbf{Q} + \mathbf{PE}_Q), (\mathbf{K} + \mathbf{PE}_K), \mathbf{V})
$$

展开后包含以下几项：
- $\mathbf{Q}\mathbf{K}^T$：词-词注意力
- $\mathbf{Q}\mathbf{PE}_K^T$：词-位置注意力
- $\mathbf{PE}_Q\mathbf{K}^T$：位置-词注意力
- $\mathbf{PE}_Q\mathbf{PE}_K^T$：位置-位置注意力

### 6.2 位置编码的 inductive bias

正弦位置编码具有一定的归纳偏置：
- 低频维度编码大尺度位置关系
- 相邻位置的编码在多个维度上都相似

这使得模型能够更容易地泛化到未见过的位置。

---

## 7. 位置编码的改进与变体

### 7.1 主流变体对比

| 方法 | 核心思想 | 代表模型 |
|------|----------|----------|
| **Sinusoidal** | 固定正弦/余弦函数 | 原版 Transformer |
| **Learned** | 可学习的绝对位置嵌入 | BERT, GPT |
| **RoPE** | 旋转矩阵融合相对位置 | LLaMA, GLM |
| **ALiBi** | 注意力分数加线性偏置 | Bloom |
| **Kernal** | 卷积核编码位置 | Shorthand |

### 7.2 位置编码的发展趋势

1. **从绝对到相对**：现代模型越来越倾向于使用相对位置编码
2. **从外推到高效**：支持更长序列的 position encoding 方案
3. **从离散到连续**：尝试用连续函数替代离散嵌入

---

## 8. 小结

位置编码是 Transformer 架构中解决位置无关性的关键组件。正弦/余弦位置编码通过不同频率的正弦/余弦函数为每个位置生成唯一的编码，具有良好的泛化能力。可学习位置编码将位置作为可训练参数，更加灵活但外推能力有限。

随着研究的深入，相对位置编码（如 RoPE、ALiBi）逐渐成为主流，它们直接编码词之间的相对距离，更好地捕捉语言的局部结构。理解位置编码的设计原理对于理解和改进 Transformer 架构具有重要意义。
