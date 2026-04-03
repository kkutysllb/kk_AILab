# Self-Attention 自注意力机制

---

## 1. 概述

自注意力机制（Self-Attention，也称内部注意力，Intra-Attention）是注意力机制的一种变体，它允许序列中的每个位置都与序列中的所有其他位置进行交互，以计算该位置的表示。与传统的循环神经网络不同，自注意力机制可以并行处理序列中的所有位置，极大地提高了计算效率。

自注意力于 2017 年在论文《Attention Is All You Need》中被提出，是 Transformer 架构的核心组件。这一创新使得自然语言处理模型能够在处理长序列时更好地捕获依赖关系，同时保持可并行化的计算特性。

---

## 2. Query、Key、Value 解释

### 2.1 核心概念

自注意力的核心是三个向量：**查询（Query）、键（Key）、值（Value）**。这三个概念源自信息检索系统：

- **Query（查询）**：当前位置的特征表示，表示"我需要查找什么信息"
- **Key（键）**：序列中每个位置的特征表示，表示"我包含什么信息"
- **Value（值）**：序列中每个位置的实际内容表示，用于计算加权求和

对于输入序列的每个位置 $x_i$，我们通过三个不同的线性变换得到：

$$
\mathbf{q}_i = \mathbf{W}_Q \mathbf{x}_i, \quad \mathbf{k}_i = \mathbf{W}_K \mathbf{x}_i, \quad \mathbf{v}_i = \mathbf{W}_V \mathbf{x}_i
$$

### 2.2 信息检索类比

可以将自注意力理解为一种"软性搜索"：

```
用户 Query → 匹配 Keys → 获取对应的 Values
```

不同于传统的硬匹配（精确匹配），自注意力使用软匹配（加权匹配），使得模型能够以不同强度关注多个位置。

---

## 3. 缩放点积注意力

### 3.1 计算公式

缩放点积注意力（Scaled Dot-Product Attention）是自注意力的核心计算单元：

$$
\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \softmax\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right) \mathbf{V}
$$

其中：
- $\mathbf{Q} \in \mathbb{R}^{n \times d_k}$：查询矩阵
- $\mathbf{K} \in \mathbb{R}^{n \times d_k}$：键矩阵
- $\mathbf{V} \in \mathbb{R}^{n \times d_v}$：值矩阵
- $d_k$ 是键向量的维度

### 3.2 计算流程

```
输入: Q, K, V

Step 1: 计算注意力分数
    scores = Q × K^T / √d_k
    scores 的形状: (n, n)

Step 2: Softmax 归一化
    attention_weights = softmax(scores, dim=-1)
    attention_weights 的形状: (n, n)

Step 3: 加权求和
    output = attention_weights × V
    output 的形状: (n, d_v)
```

### 3.3 为什么需要缩放？

**缩放因子 $\sqrt{d_k}$ 的作用是防止点积值过大导致 softmax 函数进入饱和区。**

当 $d_k$ 较大时，点积 $\mathbf{q} \cdot \mathbf{k}$ 的值往往较大，使得 softmax 函数的梯度变得很小（类似 sigmoid 函数的饱和问题）。通过除以 $\sqrt{d_k}$，可以将点积的方差缩放到合理的范围内。

数学推导：

假设 $\mathbf{q}$ 和 $\mathbf{k}$ 的各分量是均值为 0、方差为 1 的独立随机变量，则：

$$
\text{Var}(\mathbf{q} \cdot \mathbf{k}) = \text{Var}\left(\sum_{i=1}^{d_k} q_i k_i\right) = d_k
$$

因此，$\mathbf{q} \cdot \mathbf{k}$ 的标准差是 $\sqrt{d_k}$，除以 $\sqrt{d_k}$ 后可以得到标准差为 1 的值。

### 3.4 PyTorch 实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力

    Args:
        Q: (batch_size, num_heads, seq_len, d_k)
        K: (batch_size, num_heads, seq_len, d_k)
        V: (batch_size, num_heads, seq_len, d_v)
        mask: (batch_size, 1, seq_len, seq_len) 或 (batch_size, 1, 1, seq_len)

    Returns:
        output: (batch_size, num_heads, seq_len, d_v)
        attention_weights: (batch_size, num_heads, seq_len, seq_len)
    """
    d_k = Q.size(-1)

    # Step 1: 计算点积并缩放
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Step 2: 应用 mask（如果有）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 3: Softmax 归一化
    attention_weights = F.softmax(scores, dim=-1)

    # Step 4: 加权求和
    output = torch.matmul(attention_weights, V)

    return output, attention_weights
```

---

## 4. 多头注意力

### 4.1 原理

多头注意力（Multi-Head Attention）将自注意力机制扩展到多个"头"，每个头独立学习不同的注意力模式。这种设计允许模型同时关注来自不同表示子空间的信息。

$$
\text{MultiHead}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \mathbf{W}^O
$$

其中每个头的计算为：

$$
\text{head}_i = \text{Attention}(\mathbf{Q}\mathbf{W}_i^Q, \mathbf{K}\mathbf{W}_i^K, \mathbf{V}\mathbf{W}_i^V)
$$

### 4.2 多头的意义

不同的注意力头可以捕获不同类型的关系：

- **某些头可能关注语法依存关系**
- **某些头可能关注语义相似性**
- **某些头可能关注位置相近的词**
- **某些头可能关注指代关系**

通过多头注意力，模型能够在不同子空间中学习多种类型的关系。

### 4.3 PyTorch 实现

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 线性变换矩阵
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def split_heads(self, x, batch_size):
        """将最后一个维度分割成 num_heads 个头"""
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.permute(0, 2, 1, 3)  # (batch, heads, seq, d_k)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # 线性变换
        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        # 分割成多头
        Q = self.split_heads(Q, batch_size)
        K = self.split_heads(K, batch_size)
        V = self.split_heads(V, batch_size)

        # 计算缩放点积注意力
        if mask is not None:
            if mask.dim() == 2:  # (seq_len, seq_len)
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:  # (batch, seq_len, seq_len)
                mask = mask.unsqueeze(1)

        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # 合并多头
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # 最终线性变换
        output = self.W_O(attn_output)

        return output, attn_weights
```

---

## 5. 掩码自注意力（Masked Self-Attention）

### 5.1 为什么需要掩码

在解码器中使用自注意力时，必须防止当前位置看到后续位置的信息（因果性约束）。否则模型在训练时会"作弊"——直接看到目标答案。

### 5.2 掩码机制

掩码自注意力通过将注意力分数中对应未来位置的值设为 $-\infty$ 来实现：

$$
\text{MaskedAttention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{M}\right) \mathbf{V}
$$

其中掩码矩阵 $\mathbf{M}$：

$$
\mathbf{M}_{ij} = \begin{cases} 0 & \text{if } j \leq i \text{（可以关注）} \\ -\infty & \text{if } j > i \text{（不可关注）} \end{cases}
$$

### 5.3 PyTorch 实现

```python
def create_causal_mask(seq_len, device):
    """创建因果掩码"""
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask.masked_fill(mask == 1, float('-inf'))

class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MaskedMultiHeadAttention, self).__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)

    def forward(self, x, mask=None):
        seq_len = x.size(1)

        # 创建因果掩码
        causal_mask = create_causal_mask(seq_len, x.device)

        # 合并输入掩码和因果掩码
        if mask is not None:
            combined_mask = mask + causal_mask
        else:
            combined_mask = causal_mask

        return self.attention(x, x, x, mask=combined_mask)
```

---

## 6. 自注意力的计算特性

### 6.1 与 RNN 的对比

| 特性 | RNN/LSTM | Self-Attention |
|------|----------|----------------|
| **时间复杂度** | $O(n)$ | $O(n^2)$ |
| **空间复杂度** | $O(1)$ 路径长度 | $O(n^2)$ 路径长度 |
| **并行化** | 难以并行 | 完全并行 |
| **长距离依赖** | 路径长度 $O(n)$，梯度消失 | 路径长度 $O(1)$ |
| **位置信息** | 天然包含 | 需要额外编码 |

### 6.2 计算效率分析

对于序列长度为 $n$、隐藏维度为 $d$ 的情况：

- **RNN**：每步计算 $O(d)$，总共 $O(nd)$
- **Self-Attention**：计算注意力矩阵 $O(n^2 d)$

虽然 self-attention 的理论复杂度更高，但由于可以完全并行化，在实际硬件（GPU/TPU）上的运行速度往往更快，尤其是处理长序列时。

---

## 7. 小结

自注意力机制通过 Query-Key-Value 的设计，允许序列中任意位置直接交互，极大地增强了模型捕获长距离依赖的能力。缩放点积注意力是计算核心，通过除以 $\sqrt{d_k}$ 防止梯度消失。多头注意力通过多个并行注意力头增强模型的表达能力。掩码机制确保解码器满足因果性约束。

自注意力是 Transformer 架构的基石，它与残差连接、层归一化、前馈网络等组件共同构成了现代深度学习最重要的模型架构之一。
