# Seq2Seq编码器解码器

---

## 1. 概述

Seq2Seq（Sequence-to-Sequence，序列到序列）模型是一类将一个序列映射到另一个序列的神经网络架构。Seq2Seq 模型在机器翻译、文本摘要、对话系统、语音识别等任务中取得了巨大成功。

Seq2Seq 模型的核心思想是**编码器-解码器**（Encoder-Decoder）架构：
- **编码器**（Encoder）：将输入序列压缩成一个固定维度的**上下文向量**（Context Vector）
- **解码器**（Decoder）：根据上下文向量逐步生成输出序列

这种架构突破了传统 seq2seq 模型对输入输出序列长度必须相等的限制，能够处理任意长度的序列转换任务。

---

## 2. 编码器-解码器架构

### 2.1 整体结构

```
Seq2Seq 架构示意图：

输入序列:  "你好"  →  编码器  →  上下文向量  →  解码器  →  输出序列:  "hello"
             ↓                                  ↑
         x_1, x_2                           y_1, y_2, y_3
             ↓                                  ↑
    ┌────────────────────────────────────────────┐
    │                                            │
    │  编码器               上下文向量          解码器
    │  ┌─────┐            ┌─────────┐          ┌─────┐
    │  │ h_1 │ ──→ h_2 ──→│   c    │───→ h'_1 ──→ h'_2 ──→ h'_3
    │  │ RNN │            │ (向量)  │          │ RNN │
    │  └─────┘            └─────────┘          └─────┘
    │    ↑                  ↑                    ↑
    │    x_1                c                    y_0(<bos>)
    └────────────────────────────────────────────┘
```

### 2.2 编码器

编码器的主要功能是将输入序列的所有信息压缩到一个固定长度的上下文向量 $c$ 中：

$$
c = h_T
$$

其中 $h_T$ 是编码器最后一个时间步的隐藏状态，包含了整个输入序列的信息。

```python
class Encoder(nn.Module):
    """Seq2Seq 编码器"""
    def __init__(self, input_dim, embed_dim, hidden_dim, num_layers=1, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len) - 输入序列的 token IDs
        Returns:
            outputs: (batch, seq_len, hidden_dim) - 所有时间步的隐藏状态
            hidden: (num_layers, batch, hidden_dim) - 最后时间步的隐藏状态
            cell: (num_layers, batch, hidden_dim) - 最后时间步的细胞状态
        """
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        embedded = self.dropout(embedded)

        outputs, (hidden, cell) = self.rnn(embedded)

        return outputs, hidden, cell
```

### 2.3 解码器

解码器根据编码器的上下文向量 $c$ 和已生成的输出逐步生成目标序列。每个时间步的输入是上一个时间步的输出（训练时通常是真实标签）。

```python
class Decoder(nn.Module):
    """Seq2Seq 解码器"""
    def __init__(self, output_dim, embed_dim, hidden_dim, num_layers=1, dropout=0.2):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell):
        """
        Args:
            x: (batch, 1) - 当前时间步的输入（一个 token）
            hidden: (num_layers, batch, hidden_dim) - 来自编码器的隐藏状态
            cell: (num_layers, batch, hidden_dim) - 来自编码器的细胞状态
        Returns:
            output: (batch, output_dim) - 预测的 logits
            hidden: 更新后的隐藏状态
            cell: 更新后的细胞状态
        """
        # x 的形状是 (batch, 1)，需要增加一个维度变成 (batch, 1, 1)
        x = x.unsqueeze(1) if x.dim() == 2 else x

        embedded = self.embedding(x)  # (batch, 1, embed_dim)
        embedded = self.dropout(embedded)

        # 使用编码器的 final hidden 和 cell 状态初始化解码器
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        # output: (batch, 1, hidden_dim)

        output = output.squeeze(1)  # (batch, hidden_dim)
        prediction = self.fc(output)  # (batch, output_dim)

        return prediction, hidden, cell
```

---

## 3. 完整 Seq2Seq 模型

### 3.1 编码器-解码器组合

```python
class Seq2Seq(nn.Module):
    """完整的 Seq2Seq 模型"""
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        Args:
            src: (batch, src_seq_len) - 源序列
            trg: (batch, trg_seq_len) - 目标序列
            teacher_forcing_ratio: 使用真实标签作为输入的概率
        Returns:
            outputs: (batch, trg_seq_len, output_dim) - 预测序列
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        output_dim = self.decoder.output_dim

        # 存储所有时间步的输出
        outputs = torch.zeros(batch_size, trg_len, output_dim).to(self.device)

        # 编码
        _, hidden, cell = self.encoder(src)

        # 解码器的第一个输入是 <sos> (start of sequence) token
        decoder_input = trg[:, 0]  # 通常是 <sos> token

        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs[:, t] = output

            # Teacher Forcing: 以一定概率使用真实标签作为下一步输入
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)  # 当前预测

            decoder_input = trg[:, t] if teacher_force else top1

        return outputs

# 使用示例
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = Encoder(input_dim=10000, embed_dim=256, hidden_dim=512, num_layers=2)
decoder = Decoder(output_dim=10000, embed_dim=256, hidden_dim=512, num_layers=2)

model = Seq2Seq(encoder, decoder, device).to(device)

# 训练
src = torch.randint(0, 10000, (32, 30)).to(device)  # (batch, src_len)
trg = torch.randint(0, 10000, (32, 40)).to(device)  # (batch, trg_len)

outputs = model(src, trg, teacher_forcing_ratio=0.5)
print(f"输出形状: {outputs.shape}")  # torch.Size([32, 40, 10000])
```

---

## 4. Teacher Forcing

### 4.1 什么是 Teacher Forcing

Teacher Forcing 是一种训练策略，在训练时以一定概率使用真实的标签（Ground Truth）作为解码器的输入，而不是使用模型自己的预测。

**不使用 Teacher Forcing（自回归）：**
```
预测: "the" → "weather" → "is" → "good" → ...
真实: "the" → "weather" → "was" → "bad" → ...
问题: 一旦"weather"预测错误，后面的词都会基于错误的信息生成，导致误差累积
```

**使用 Teacher Forcing：**
```
真实: "the" → "weather" → "is" → "good" → ...
      ↓        ↓          ↓       ↓
输入: <sos> → "the"    → "weather" → "is" → ...
问题: 训练时和解码时输入分布不一致（Exposure Bias）
```

### 4.2 Teacher Forcing 代码实现

```python
def train_epoch(model, dataloader, optimizer, criterion, device, teacher_forcing_ratio=0.5):
    model.train()
    total_loss = 0

    for src, trg in dataloader:
        src, trg = src.to(device), trg.to(device)

        optimizer.zero_grad()

        # Seq2Seq 前向传播
        output = model(src, trg, teacher_forcing_ratio)

        # 计算损失（忽略 padding）
        # output: (batch, trg_len, output_dim) -> (batch * (trg_len-1), output_dim)
        # trg: (batch, trg_len) -> (batch * (trg_len-1),)
        output_dim = output.shape[-1]
        output = output[:, 1:, :].contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)

        loss = criterion(output, trg)
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(dataloader)

# 动态调整 Teacher Forcing 比率
def get_teacher_forcing_ratio(epoch, total_epochs, initial_ratio=1.0, final_ratio=0.0):
    """随着训练进行，逐渐降低 teacher forcing 比率"""
    return initial_ratio - (initial_ratio - final_ratio) * (epoch / total_epochs)
```

### 4.3 Teacher Forcing 的优缺点

| 优点 | 缺点 |
|------|------|
| 训练收敛更快 | 训练和解码时输入分布不一致（Exposure Bias） |
| 梯度流更稳定 | 模型在推理时可能表现不佳 |
| 可以训练深层网络 | 依赖标注数据 |

---

## 5. Beam Search 解码

### 5.1 Greedy Decoding 的问题

Greedy Decoding 在每个时间步选择概率最高的词：

```python
def greedy_decode(model, src, max_len, start_token, end_token, device):
    """贪心解码"""
    model.eval()
    with torch.no_grad():
        # 编码
        _, hidden, cell = model.encoder(src)

        # 第一个输入是 start token
        decoder_input = torch.tensor([start_token]).to(device)
        output_seq = [start_token]

        for _ in range(max_len):
            output, hidden, cell = model.decoder(decoder_input, hidden, cell)
            pred_token = output.argmax(1).item()

            if pred_token == end_token:
                break

            output_seq.append(pred_token)
            decoder_input = torch.tensor([pred_token]).to(device)

        return output_seq
```

Greedy Decoding 的问题是可能会陷入**局部最优**。例如：
- 第一个词选择 "good" (p=0.6)
- 但 "great" (p=0.4) + "awesome" (p=0.8) = 0.32 > 0.6 × 0.3 = 0.18

### 5.2 Beam Search 算法

Beam Search 在每个时间步保留 $k$ 个最可能的候选序列（$k$ 是 beam width）：

```
Beam Search 示例 (k=2)：

时间步 1：
  "the" (p=0.6)      ✓ 保留
  "a" (p=0.3)        ✓ 保留
  "this" (p=0.1)     ✗ 丢弃

时间步 2：
  "the weather" (p=0.6×0.5=0.30)
  "the day" (p=0.6×0.3=0.18)
  "a day" (p=0.3×0.4=0.12)    ✓ 保留（第二个最佳）
  "a man" (p=0.3×0.3=0.09)

时间步 3：
  "the weather is" (p=0.30×0.7=0.21)   ✓ 最终序列 1
  "the weather in" (p=0.30×0.2=0.06)
  "a day when" (p=0.12×0.5=0.06)       ✓ 最终序列 2
  ...
```

### 5.3 Beam Search 代码实现

```python
def beam_search_decode(model, src, max_len, start_token, end_token, device, beam_width=3):
    """Beam Search 解码"""
    model.eval()

    with torch.no_grad():
        # 编码
        _, hidden, cell = model.encoder(src)

        # 初始化：所有 beam 以 start_token 开始
        # beams: [(序列, 累积对数概率, hidden, cell)]
        beams = [(torch.tensor([start_token]).to(device), 0.0, hidden, cell)]

        completed_sequences = []

        for _ in range(max_len):
            all_candidates = []

            for seq, score, hidden, cell in beams:
                if seq[-1].item() == end_token:
                    # 序列已完成
                    completed_sequences.append((seq, score))
                    continue

                # 解码一步
                decoder_input = seq[-1].unsqueeze(0)
                output, new_hidden, new_cell = model.decoder(decoder_input, hidden, cell)

                # 获取 top-k 候选
                log_probs = torch.log_softmax(output, dim=-1)
                topk_probs, topk_ids = log_probs.topk(beam_width)

                for i in range(beam_width):
                    new_seq = torch.cat([seq, topk_ids[0, i:i+1].unsqueeze(0)], dim=0)
                    new_score = score + topk_probs[0, i].item()
                    all_candidates.append((new_seq, new_score, new_hidden, new_cell))

            # 选择 top-k
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beams = all_candidates[:beam_width]

            # 如果所有 beam 都完成，停止
            if not beams:
                break

        # 合并完成的序列和未完成的序列
        all_sequences = completed_sequences + [(seq, score) for seq, score, _, _ in beams]
        all_sequences.sort(key=lambda x: x[1], reverse=True)

        return all_sequences[0][0]

# 使用示例
src = torch.randint(0, 10000, (1, 30)).to(device)
best_seq = beam_search_decode(model, src, max_len=50, start_token=0, end_token=1,
                              device=device, beam_width=5)
print(f"解码结果: {best_seq}")
```

---

## 6. 注意力机制概述

Seq2Seq 模型的一个主要瓶颈是**上下文向量固定长度**的问题。当输入序列很长时，单一的上下文向量难以存储所有信息。

注意力机制（Attention Mechanism）允许解码器在每个时间步"关注"输入序列的不同部分，极大地提升了长序列处理能力：

```
带注意力的 Seq2Seq：

时间步 1:                      时间步 2:
解码器看向 "你好"               解码器看向 "天气"
   ↓                              ↓
[0.9, 0.1] 注意力权重          [0.1, 0.9] 注意力权重
   ↓                              ↓
上下文 = 0.9×enc_1 + 0.1×enc_2   上下文 = 0.1×enc_1 + 0.9×enc_2

注意力权重由解码器当前状态和编码器所有状态共同决定
```

注意力机制的详细内容将在后续章节详细介绍。

---

## 7. 小结

Seq2Seq 模型通过编码器-解码器架构实现了任意长度序列到序列的转换，是现代NLP领域的基础架构之一。

核心组件：
- **编码器**：将输入序列压缩为上下文向量 $c = h_T$
- **解码器**：基于 $c$ 逐步生成输出序列
- **Teacher Forcing**：加速训练但存在 Exposure Bias 问题
- **Beam Search**：在推理时寻找全局更优的解码路径

Seq2Seq 模型的主要局限是固定长度的上下文向量，这通过注意力机制得到了有效解决。
