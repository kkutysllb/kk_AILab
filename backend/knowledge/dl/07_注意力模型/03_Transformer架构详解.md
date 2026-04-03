# Transformer 架构详解

---

## 1. 概述

Transformer 是由 Vaswani 等人在 2017 年论文《Attention Is All You Need》中提出的革命性架构，它完全基于注意力机制，摒弃了传统的循环神经网络结构。Transformer 的提出标志着自然语言处理进入了一个新的时代，其影响已经扩展到计算机视觉、语音处理、多模态学习等众多领域。

Transformer 的核心创新包括：
- **多头自注意力机制**：并行捕获多种依赖关系
- **位置编码**：注入序列位置信息
- **残差连接与层归一化**：稳定训练、加速收敛
- **编码器-解码器结构**：适用于多种任务

---

## 2. 整体架构

### 2.1 编码器-解码器结构

Transformer 采用经典的编码器-解码器架构：

```
输入序列: "The cat sat on the mat"
    │
    ▼
[编码器] ─→ 编码器输出
    │           │
    │      [解码器] ─→ 输出序列: "Le chat s'est assis sur le tapis"
    │
[解码器] ← 掩码注意力 + 交叉注意力
```

**编码器（Encoder）**：
- 由 $N$ 个相同的层堆叠而成（论文中 $N=6$）
- 每层包含两个子层：
  1. 多头自注意力层
  2. 前馈神经网络层
- 每个子层都有残差连接和层归一化

**解码器（Decoder）**：
- 由 $N$ 个相同的层堆叠而成
- 每层包含三个子层：
  1. 掩码多头自注意力层（确保因果性）
  2. 编码器-解码器交叉注意力层
  3. 前馈神经网络层

### 2.2 架构图示

```
                Transformer
┌─────────────────────────────────────────────┐
│                   编码器                      │
│  ┌─────────────────────────────────────┐    │
│  │         Layer 6 (×N)                │    │
│  │  ┌───────────┐  ┌───────────────┐  │    │
│  │  │ Multi-Head │  │    Feed       │  │    │
│  │  │ Self-Attn │  │    Forward    │  │    │
│  │  └───────────┘  └───────────────┘  │    │
│  └─────────────────────────────────────┘    │
└─────────────────────────────────────────────┘
                      ↓
                编码器输出
                      ↓
┌─────────────────────────────────────────────┐
│                   解码器                      │
│  ┌─────────────────────────────────────┐    │
│  │         Layer 6 (×N)                │    │
│  │  ┌───────────┐ ┌───────────┐       │    │
│  │  │  Masked   │ │  Cross    │       │    │
│  │  │ Self-Attn │ │ Attention │       │    │
│  │  └───────────┘ └───────────┘       │    │
│  │           ┌───────────────┐        │    │
│  │           │    Feed       │        │    │
│  │           │    Forward    │        │    │
│  │           └───────────────┘        │    │
│  └─────────────────────────────────────┘    │
└─────────────────────────────────────────────┘
                      ↓
                  线性层 + Softmax
                      ↓
                  输出概率
```

---

## 3. 编码器结构

### 3.1 多头自注意力层

编码器中的自注意力层允许输入序列中的每个位置关注序列中的所有其他位置：

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 自注意力子层 + 残差连接
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # 前馈网络子层 + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x
```

### 3.2 前馈神经网络层

每个位置独立应用相同的前馈网络：

$$
\text{FFN}(x) = \max(0, x \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2
$$

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))
```

---

## 4. 解码器结构

### 4.1 掩码自注意力

解码器的第一个子层使用掩码自注意力，确保生成第 $i$ 个位置时只能看到第 $1$ 到 $i-1$ 个位置的信息。

### 4.2 交叉注意力

解码器的第二个子层是交叉注意力（Cross Attention），其中：
- **Query**：来自解码器前一层的输出
- **Key 和 Value**：来自编码器的输出

这使得解码器可以在生成时"查看"整个输入序列。

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = MaskedMultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # 掩码自注意力
        self_attn_output, _ = self.self_attn(x, tgt_mask)
        x = self.norm1(x + self.dropout(self_attn_output))

        # 交叉注意力
        cross_attn_output, _ = self.cross_attn(x, encoder_output, encoder_output, src_mask)
        x = self.norm2(x + self.dropout(cross_attn_output))

        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x
```

---

## 5. 残差连接与层归一化

### 5.1 残差连接

残差连接（Residual Connection）又称跳跃连接，通过将输入直接加到输出上来缓解梯度消失问题：

$$
\mathbf{y} = \mathbf{x} + \text{SubLayer}(\mathbf{x})
$$

残差连接使得梯度可以通过shortcut直接传播到前面的层，大大加深了网络深度。

### 5.2 层归一化

层归一化（Layer Normalization）对每一层的输出进行归一化：

$$
\mathbf{y} = \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

其中 $\mu$ 和 $\sigma$ 是该层输入的均值和标准差，$\gamma$ 和 $\beta$ 是可学习的缩放和偏移参数。

### 5.3 与 Batch Norm 的对比

| 特性 | Layer Normalization | Batch Normalization |
|------|---------------------|---------------------|
| **归一化维度** | 特征维度 | Batch 维度 |
| **序列模型** | 适用 | 不适用（依赖 batch） |
| **RNN/Transformer** | 常用 | 不推荐 |
| **训练/推理行为** | 一致 | 不同 |

---

## 6. 位置编码

### 6.1 为什么需要位置编码

自注意力机制是位置无关的——对输入序列进行任意排列，输出都不会改变。这与序列数据的语义紧密相关（词的顺序影响意义），因此必须显式地向模型注入位置信息。

### 6.2 正弦/余弦位置编码

论文《Attention Is All You Need》使用正弦和余弦函数生成位置编码：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

其中 $pos$ 是位置，$i$ 是维度索引。

### 6.3 PyTorch 实现

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
```

---

## 7. 完整 Transformer 实现

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512,
                 num_heads=8, num_layers=6, d_ff=2048, dropout=0.1):
        super(Transformer, self).__init__()

        self.d_model = d_model
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        # 词嵌入
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # 编码器和解码器堆叠
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src, src_mask=None):
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        return self.fc_out(x)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        return decoder_output
```

---

## 8. Transformer 的优势与局限性

### 8.1 优势

1. **并行计算**：自注意力机制允许完全并行处理，训练效率高
2. **长距离依赖**：路径长度为 $O(1)$，有效捕获长距离依赖
3. **可解释性**：注意力权重可以可视化分析
4. **通用性**：适用于各种序列到序列任务

### 8.2 局限性

1. **计算复杂度**：自注意力的复杂度为 $O(n^2)$，对长序列计算量大
2. **位置信息**：相对位置表示不如绝对位置直接
3. **全局视图**：缺乏局部性偏置（可通过卷积增强）

---

## 9. 小结

Transformer 架构通过完全基于注意力机制的设计，实现了高效并行处理和长距离依赖捕获。编码器-解码器结构、多头注意力、残差连接、层归一化和位置编码等组件共同构成了这一革命性架构。

Transformer 的提出不仅改变了自然语言处理领域，还催生了 BERT、GPT、T5 等一系列强大模型，深刻影响了现代人工智能的发展方向。
