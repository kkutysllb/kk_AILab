# GRU门控循环单元

---

## 1. 概述

门控循环单元（Gated Recurrent Unit，GRU）是由 Cho 等人于 2014 年提出的，是 LSTM 的一个变体。GRU 将 LSTM 的三个门（遗忘门、输入门、输出门）简化为两个门（重置门、更新门），同时将细胞状态和隐藏状态合并。

GRU 的主要优势是**结构更简单、参数更少**，但仍能有效捕捉序列中的长期依赖关系。由于参数量较少，GRU 在训练时通常更快，且在某些任务上表现与 LSTM 相当甚至更好。

---

## 2. GRU 结构与公式

### 2.1 两个门控机制

GRU 使用两个门来控制信息流：

| 门 | 公式 | 作用 |
|----|------|------|
| **更新门** (Update Gate) | $z_t = \sigma(W_z h_{t-1} + U_z x_t)$ | 控制前一时刻的隐藏状态需要保留多少到当前时刻 |
| **重置门** (Reset Gate) | $r_t = \sigma(W_r h_{t-1} + U_r x_t)$ | 控制前一时刻的隐藏状态对当前候选隐藏状态的影响程度 |

### 2.2 完整的前向传播公式

**步骤 1：计算门控值**

$$
z_t = \sigma(W_z h_{t-1} + U_z x_t) \quad \text{（更新门）}
$$

$$
r_t = \sigma(W_r h_{t-1} + U_r x_t) \quad \text{（重置门）}
$$

**步骤 2：计算候选隐藏状态**

$$
\tilde{h}_t = \tanh(W_h (r_t \odot h_{t-1}) + U_h x_t)
$$

重置门 $r_t$ 决定了有多少上一时刻的隐藏状态需要被"遗忘"。当 $r_t$ 接近 0 时，模型会忽略之前的隐藏状态，只关注当前输入。

**步骤 3：计算当前隐藏状态**

$$
h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

这是 GRU 的核心公式。更新门 $z_t$ 控制了：
- $(1 - z_t) \odot h_{t-1}$：保留多少前一时刻的隐藏状态
- $z_t \odot \tilde{h}_t$：添加多少新的候选隐藏状态

当 $z_t$ 接近 1 时，模型几乎完全保留旧状态；当 $z_t$ 接近 0 时，模型几乎完全使用新状态。

### 2.3 数据流图解

```
GRU 数据流：

                    ┌───────────────────────────────────────┐
                    │                                       │
    h_{t-1} ───●──▶│                           h_t         │
           │        │                                       │
           │        │    ┌─────────────────────┐            │
           │        │    │                     │            │
           │        └───▶│   (1-z_t)·h_{t-1}   │            │
           │             │          +          │            │
           │        ┌─▶│   z_t·h̃_t            │────────────┼──▶ 输出
           │        │   │                     │            │
           │        │   └─────────────────────┘            │
           │        │                                       │
           │        │  z_t = σ(W_z·h_{t-1} + U_z·x_t)      │
           │        │  r_t = σ(W_r·h_{t-1} + U_r·x_t)      │
           │        │  h̃_t = tanh(W_h·(r_t⊙h_{t-1}) + U_h·x_t)
           │        │                                       │
    x_t ────────────┴───────────────────────────────────────┘
```

---

## 3. GRU 与 LSTM 的对比

### 3.1 结构差异

| 特性 | LSTM | GRU |
|------|------|-----|
| 门控数量 | 3 个（遗忘门、输入门、输出门） | 2 个（更新门、重置门） |
| 细胞状态 | 有独立的细胞状态 $C_t$ | 无独立细胞状态 |
| 隐藏状态 | 有独立的隐藏状态 $h_t$ | 隐藏状态即输出 |
| 参数数量 | 较多（3 组权重矩阵） | 较少（2 组权重矩阵） |
| 计算复杂度 | 较高 | 较低 |

### 3.2 公式对比

**LSTM 的细胞状态更新：**

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

**GRU 的隐藏状态更新：**

$$
h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
$$

两种公式本质上是相似的，都采用了**加性更新**机制来缓解梯度消失问题。

### 3.3 优缺点分析

**LSTM 的优势：**
- 更灵活的门控设计，可以独立控制输入、遗忘和输出
- 分离的细胞状态可以在不产生输出的情况下传递信息

**GRU 的优势：**
- 参数更少，训练更快，不容易过拟合
- 在某些任务上泛化性能更好
- 结构更简单，更容易理解和实现

**实际选择建议：**
- 数据量较小时，推荐使用 GRU（不易过拟合）
- 数据量较大时，两者皆可，LSTM 可能略优
- 需要细粒度控制时，选择 LSTM

---

## 4. PyTorch GRU 实现

### 4.1 基础 GRU 使用

```python
import torch
import torch.nn as nn

# 定义 GRU 模型
class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # GRU 层
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        # 输出层
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size)

        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)

        # GRU 前向传播
        output, hn = self.gru(x, h0)

        # output: (batch, seq_len, hidden_size)
        # hn: (num_layers, batch, hidden_size)

        # 使用最后一个时间步的输出
        last_output = output[:, -1, :]
        prediction = self.fc(last_output)

        return prediction

# 使用示例
model = GRUModel(input_size=300, hidden_size=256, num_layers=2, output_size=10)
x = torch.randn(32, 50, 300)  # batch=32, 序列长度=50, 词向量维度=300
output = model(x)
print(f"输入形状: {x.shape}")    # torch.Size([32, 50, 300])
print(f"输出形状: {output.shape}")  # torch.Size([32, 10])
```

### 4.2 双向 GRU

```python
# 双向 GRU
bi_gru = nn.GRU(
    input_size=128,
    hidden_size=256,
    num_layers=2,
    batch_first=True,
    bidirectional=True
)

x = torch.randn(32, 20, 128)
output, hn = bi_gru(x)

print(f"输出形状: {output.shape}")   # torch.Size([32, 20, 512])
print(f"hn 形状: {hn.shape}")        # torch.Size([4, 32, 256])  # num_layers * 2
```

### 4.3 序列到序列的 GRU

```python
class Seq2SeqGRU(nn.Module):
    """用于序列到序列任务的 GRU 模型"""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 编码器
        self.encoder_gru = nn.GRU(input_dim, hidden_dim, batch_first=True)

        # 解码器
        self.decoder_gru = nn.GRU(output_dim, hidden_dim, batch_first=True)
        self.decoder_fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, encoder_input, decoder_input, target_length):
        """
        Args:
            encoder_input: (batch, encoder_seq_len, input_dim)
            decoder_input: (batch, decoder_seq_len, output_dim) - 初始解码输入
            target_length: 目标序列长度
        """
        # 编码
        _, encoder_hidden = self.encoder_gru(encoder_input)

        # 解码
        decoder_outputs = []
        decoder_hidden = encoder_hidden

        # 使用上一次的真实输出作为下一步输入（Teacher Forcing）
        for t in range(target_length):
            decoder_output, decoder_hidden = self.decoder_gru(decoder_input[:, t:t+1, :], decoder_hidden)
            decoder_output = self.decoder_fc(decoder_output)
            decoder_outputs.append(decoder_output)

        return torch.cat(decoder_outputs, dim=1)

# 使用示例
encoder_input = torch.randn(16, 30, 128)  # 输入序列
decoder_input = torch.randn(16, 20, 100)  # 解码器初始输入
model = Seq2SeqGRU(input_dim=128, hidden_dim=256, output_dim=100)
output = model(encoder_input, decoder_input, target_length=20)
print(f"输出形状: {output.shape}")  # torch.Size([16, 20, 100])
```

---

## 5. GRU 的工作原理直观理解

### 5.1 更新门的作用

更新门 $z_t$ 决定了前一时刻的隐藏状态对当前时刻的影响程度：

- **$z_t$ 较大**（接近 1）：更多保留旧状态，少量更新。适用于**稳定依赖**任务，如观察缓慢变化的信号。
- **$z_t$ 较小**（接近 0）：更多使用新状态，遗忘旧信息。适用于**快速变化**任务，如检测序列中的突变点。

```python
# 展示更新门的行为
import torch
import torch.nn.functional as F

def simulate_update_gate():
    """模拟更新门的行为"""
    hidden_size = 4

    # 假设的更新门值
    z_small = torch.tensor([[0.1, 0.1, 0.1, 0.1]])  # 几乎不使用旧状态
    z_large = torch.tensor([[0.9, 0.9, 0.9, 0.9]])  # 保留大部分旧状态

    h_prev = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    h_new = torch.tensor([[5.0, 6.0, 7.0, 8.0]])

    # z 较小时：几乎完全使用新状态
    h_small = (1 - z_small) * h_prev + z_small * h_new
    print(f"z=0.1 时: {h_small}")  # 接近 [5, 6, 7, 8]

    # z 较大时：保留大部分旧状态
    h_large = (1 - z_large) * h_prev + z_large * h_new
    print(f"z=0.9 时: {h_large}")  # 接近 [1.4, 2.4, 3.4, 4.4]

simulate_update_gate()
```

### 5.2 重置门的作用

重置门 $r_t$ 决定了候选隐藏状态 $\tilde{h}_t$ 中包含多少前一时刻的信息：

- **$r_t$ 较大**（接近 1）：充分考虑前一时刻的信息。适用于**强依赖**任务，如理解需要上下文连贯的句子。
- **$r_t$ 较小**（接近 0）：忽略前一时刻的信息，只关注当前输入。适用于**弱依赖**任务，如分离独立的句子片段。

```python
def simulate_reset_gate():
    """模拟重置门的行为"""
    hidden_size = 4

    # 假设的重置门值
    r_small = torch.tensor([[0.0, 0.0, 0.0, 0.0]])  # 忽略旧状态
    r_large = torch.tensor([[1.0, 1.0, 1.0, 1.0]])  # 使用全部旧状态

    h_prev = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    x_t = torch.tensor([[5.0, 6.0, 7.0, 8.0]])

    # 简化的候选状态计算：h̃ = tanh(W·(r⊙h_{t-1}) + U·x_t)
    # r = 0 时：候选状态只依赖当前输入
    # r = 1 时：候选状态依赖旧状态和当前输入

    print(f"r=0 时：候选状态只依赖 x_t = {x_t}")
    print(f"r=1 时：候选状态依赖 r⊙h_prev + x_t = {h_prev + x_t}")

simulate_reset_gate()
```

---

## 6. 完整训练示例

```python
import torch.optim as optim
from torch.utils.data import DataLoader

class GRUClassifier(nn.Module):
    """基于 GRU 的序列分类器"""
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.gru = nn.GRU(
            embed_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # *2 因为双向
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_size)
        embedded = self.dropout(embedded)

        # GRU
        output, hn = self.gru(embedded)
        # output: (batch, seq_len, hidden_size * 2)

        # 拼接双向最后一个隐藏状态
        hn_forward = hn[-2]      # 最后一层正向
        hn_backward = hn[-1]     # 最后一层反向
        hn_combined = torch.cat([hn_forward, hn_backward], dim=1)

        out = self.dropout(self.fc(hn_combined))
        return out

# 训练设置
model = GRUClassifier(
    vocab_size=10000, embed_size=128, hidden_size=128,
    num_layers=2, num_classes=3
)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
model.train()
for epoch in range(20):
    total_loss = 0
    correct = 0
    total = 0

    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()

        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()

    accuracy = 100 * correct / total
    print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={accuracy:.2f}%")
```

---

## 7. 小结

GRU 通过简化 LSTM 的门控设计，用更新门和重置门两个门来控制信息流，实现了与 LSTM 相似的序列建模能力，但参数量更少。

核心公式：
- **更新门**：$z_t = \sigma(W_z h_{t-1} + U_z x_t)$
- **重置门**：$r_t = \sigma(W_r h_{t-1} + U_r x_t)$
- **隐藏状态更新**：$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tanh(W_h (r_t \odot h_{t-1}) + U_h x_t)$

GRU 与 LSTM 的选择取决于具体任务和数据规模。在下一章中，我们将介绍 Seq2Seq（序列到序列）模型，它是一种基于 RNN/LSTM/GRU 的编码器-解码器架构，广泛应用于机器翻译、对话系统等任务。
