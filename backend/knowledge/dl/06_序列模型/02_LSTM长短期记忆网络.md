# LSTM长短期记忆网络

---

## 1. 概述

长短期记忆网络（Long Short-Term Memory，LSTM）是由 Hochreiter 和 Schmidhuber 于 1997 年提出的，旨在解决标准 RNN 的**长期依赖问题**和**梯度消失问题**。

LSTM 通过引入**门控机制**（Gating Mechanism）来控制信息的流动，使得网络能够选择性地记住或遗忘历史信息。这一设计让 LSTM 成为了序列建模领域最成功的架构之一，广泛应用于机器翻译、语音识别、文本生成等任务。

---

## 2. LSTM 核心组件

### 2.1 细胞状态与隐藏状态

LSTM 的核心是**细胞状态**（Cell State，记作 $C_t$）和**隐藏状态**（Hidden State，记作 $h_t$）：

- **细胞状态** $C_t$：相当于信息传输的"高速公路"，在整个序列处理过程中传递相关信息
- **隐藏状态** $h_t$：用于输出和预测，是当前时间步的"记忆"

```
LSTM 细胞结构示意：

                 ┌─────────────────────────────────────────┐
                 │                                         │
                 ▼                                         │
┌───────┐   ┌─────────────────────────────────────────┐   │
│  h_{t-1} │   │           细胞状态 C_{t-1}             │───┼──▶ C_t
└───────┘   └─────────────────────────────────────────┘   │
    │                                                         │
    │      ┌─────────────────────────────────────────┐       │
    │      │                                         │       │
    │      │  forget gate ──▶ 决定遗忘哪些信息        │       │
    │      │  input gate  ──▶ 决定添加哪些新信息      │       │
    │      │  output gate ──▶ 决定输出什么信息       │       │
    │      │                                         │       │
    │      └─────────────────────────────────────────┘       │
    │                                                         │
    ▼                                                         ▼
   x_t ──────────────────────────────────────────────────▶ h_t
```

### 2.2 三个门控机制

LSTM 通过三个门来控制信息流：

| 门 | 公式 | 作用 |
|----|------|------|
| **遗忘门** (Forget Gate) | $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$ | 决定从细胞状态中丢弃什么信息 |
| **输入门** (Input Gate) | $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$ | 决定更新什么新信息 |
| **输出门** (Output Gate) | $o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$ | 决定输出什么信息 |

其中 $\sigma$ 是 sigmoid 函数，$[h_{t-1}, x_t]$ 表示向量拼接。

---

## 3. LSTM 数学公式

### 3.1 完整的前向传播公式

LSTM 的前向传播包括以下步骤：

**步骤 1：决定遗忘什么（遗忘门）**

$$
f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)
$$

遗忘门输出 $f_t$ 的每个元素都在 $[0, 1]$ 范围内，值为 0 表示完全遗忘，值为 1 表示完全保留。

**步骤 2：决定添加什么新信息**

$$
i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{（输入门）}
$$

$$
\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) \quad \text{（候选细胞状态）}
$$

**步骤 3：更新细胞状态**

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

这是 LSTM 的核心公式。细胞状态通过两种方式更新：
- 遗忘门 $f_t$ 与旧细胞状态 $C_{t-1}$ 的逐元素乘积（选择性地遗忘）
- 输入门 $i_t$ 与候选细胞状态 $\tilde{C}_t$ 的逐元素乘积（选择性地添加）

**步骤 4：决定输出什么（输出门）**

$$
o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{（输出门）}
$$

$$
h_t = o_t \odot \tanh(C_t)
$$

### 3.2 公式图解

```
LSTM 完整数据流：

f_t = σ(W_f·[h_{t-1}, x_t] + b_f)     ←── 遗忘门
i_t = σ(W_i·[h_{t-1}, x_t] + b_i)     ←── 输入门
C~_t = tanh(W_C·[h_{t-1}, x_t] + b_C) ←── 候选记忆

C_t = f_t ⊙ C_{t-1} + i_t ⊙ C~_t     ←── 细胞状态更新
          (遗忘)        (添加)

o_t = σ(W_o·[h_{t-1}, x_t] + b_o)     ←── 输出门
h_t = o_t ⊙ tanh(C_t)                 ←── 隐藏状态输出
```

---

## 4. 为什么 LSTM 能解决长期依赖问题

### 4.1 梯度流对比

在标准 RNN 中，梯度需要通过连续的矩阵乘法传播：

$$
\frac{\partial h_t}{\partial h_{t-1}} = W^T \cdot \text{diag}(f'(h_{t-1}))
$$

当 $|W|$ 的特征值小于 1 时，梯度会指数级衰减（梯度消失）。

在 LSTM 中，细胞状态的更新公式为：

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

这种**加性更新**（Additive Update）机制使得梯度可以几乎不受阻碍地流过细胞状态，有效缓解了梯度消失问题。

### 4.2 门控的自适应能力

LSTM 的门控机制具有**自适应学习能力**：

- 当序列中存在重要信息时，输入门会学习让更多信息进入
- 当历史信息不再重要时，遗忘门会学习丢弃这些信息
- 这种选择性使得 LSTM 能够有效管理长期和短期信息的平衡

```python
# LSTM 门控机制可视化示例
import torch
import torch.nn as nn

class LSTMGateVisualization(nn.Module):
    """展示 LSTM 门控如何工作"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward(self, x):
        # 获取 LSTM 的所有参数
        W_if = self.lstm.weight_ih_l0[:hidden_size, :]   # 输入门的权重 (forget part)
        W_ff = self.lstm.weight_ih_l0[hidden_size:2*hidden_size, :]
        W_io = self.lstm.weight_ih_l0[2*hidden_size:3*hidden_size, :]

        # 手动计算门控值（仅示意）
        batch_size, seq_len, _ = x.shape
        h = torch.zeros(batch_size, self.lstm.hidden_size)

        for t in range(seq_len):
            gates = torch.mm(h, W_if.T) + torch.mm(x[:, t, :], W_if.T)  # 简化的门控计算
            # sigmoid 将值压缩到 (0, 1)
            gates = torch.sigmoid(gates)
            h = torch.tanh(gates) * h  # 实际的 LSTM 复杂得多

        return h

# LSTM 的关键在于：门控值由 sigmoid 控制，输出由 tanh 控制
# 这种设计让 LSTM 能够学习到何时记住、何时遗忘的决策边界
```

---

## 5. PyTorch LSTM 实现

### 5.1 基础 LSTM 使用

```python
import torch
import torch.nn as nn

# 定义 LSTM 模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM 层
        self.lstm = nn.LSTM(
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

        # 初始化隐藏状态和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)

        # LSTM 前向传播
        output, (hn, cn) = self.lstm(x, (h0, c0))

        # output: (batch, seq_len, hidden_size) - 所有时间步的输出
        # hn: (num_layers, batch, hidden_size) - 最后一层的隐藏状态
        # cn: (num_layers, batch, hidden_size) - 最后一层的细胞状态

        # 使用最后一个时间步的输出进行预测
        last_output = output[:, -1, :]  # (batch, hidden_size)
        prediction = self.fc(last_output)  # (batch, output_size)

        return prediction

# 使用示例
model = LSTMModel(input_size=300, hidden_size=256, num_layers=2, output_size=10)
x = torch.randn(32, 50, 300)  # batch=32, 序列长度=50, 词向量维度=300
output = model(x)
print(f"输入形状: {x.shape}")    # torch.Size([32, 50, 300])
print(f"输出形状: {output.shape}")  # torch.Size([32, 10])
```

### 5.2 双向 LSTM

```python
# 双向 LSTM
bi_lstm = nn.LSTM(
    input_size=128,
    hidden_size=256,
    num_layers=2,
    batch_first=True,
    bidirectional=True
)

x = torch.randn(32, 20, 128)
output, (hn, cn) = bi_lstm(x)

# 双向 LSTM 的输出 hidden_size 会翻倍
print(f"输出形状: {output.shape}")   # torch.Size([32, 20, 512])
print(f"hn 形状: {hn.shape}")        # torch.Size([4, 32, 256])  # num_layers * 2
```

### 5.3 完整训练示例

```python
import torch.optim as optim

class SequenceClassificationLSTM(nn.Module):
    """用于序列分类的 LSTM 模型"""
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(
            embed_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True
        )
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)  # *2 因为双向
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, embed_size)

        # LSTM
        lstm_out, (hn, cn) = self.lstm(embedded)
        # lstm_out: (batch, seq_len, hidden_size * 2)

        # 拼接正向和反向最后一个隐藏状态
        hn_forward = hn[-2]      # 最后一层正向的隐藏状态
        hn_backward = hn[-1]     # 最后一层反向的隐藏状态
        hn_combined = torch.cat([hn_forward, hn_backward], dim=1)  # (batch, hidden_size * 2)

        # 全连接层
        out = self.dropout(self.relu(self.fc1(hn_combined)))
        out = self.fc2(out)
        return out

# 训练循环
model = SequenceClassificationLSTM(
    vocab_size=10000, embed_size=128, hidden_size=128,
    num_layers=2, num_classes=3
)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()
for epoch in range(10):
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

    print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Acc={100*correct/total:.2f}%")
```

---

## 6. LSTM 的变体与改进

### 6.1 窥孔连接（Peephole Connections）

原始 LSTM 添加了从细胞状态到门控的连接，让门控可以直接看到细胞状态：

$$
f_t = \sigma(W_f \cdot [C_{t-1}, h_{t-1}, x_t] + b_f)
$$

### 6.2 门控循环单元（GRU）

GRU 是 LSTM 的简化版本，将遗忘门和输入门合并为更新门，结构更简单但效果相当。详细说明将在下一章介绍。

---

## 7. LSTM 的应用场景

| 应用领域 | 任务示例 | 输入/输出 |
|----------|----------|-----------|
| 自然语言处理 | 情感分类、文本生成 | 文本序列 / 类别、文本 |
| 语音识别 | 语音转文字 | 音频特征序列 / 文字序列 |
| 时间序列 | 股票预测、天气预测 | 历史数据序列 / 预测值 |
| 视频分析 | 动作识别、视频描述 | 帧序列 / 动作类别、描述 |

---

## 8. 小结

LSTM 通过引入细胞状态和三个门控机制（遗忘门、输入门、输出门），有效解决了标准 RNN 的梯度消失问题，能够学习序列中的长期依赖关系。

核心公式：
- **细胞状态更新**：$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$
- **隐藏状态输出**：$h_t = o_t \odot \tanh(C_t)$

LSTM 的门控机制使其能够自适应地决定何时记住、何时遗忘信息，这一特性使其成为处理序列数据的强大工具。在下一章中，我们将介绍 LSTM 的简化版本——GRU（门控循环单元）。
