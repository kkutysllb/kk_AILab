# RNN循环神经网络

---

## 1. 概述

循环神经网络（Recurrent Neural Network，RNN）是一类专门用于处理**序列数据**的神经网络。与前馈神经网络不同，RNN 具有循环连接，能够保持一个**隐藏状态**，使得信息可以在序列的不同位置之间传递。

RNN 广泛应用于自然语言处理、语音识别、时间序列预测等领域。本章将详细介绍 RNN 的结构、工作原理、训练方法以及面临的主要挑战。

---

## 2. RNN 结构与时间展开

### 2.1 RNN 基本结构

RNN 的核心思想是**隐藏状态**（Hidden State），它携带了关于序列过去所有信息的信息。在每个时间步 $t$，RNN 接收两个输入：

- 当前时刻的输入 $x_t$
- 上一时刻的隐藏状态 $h_{t-1}$

RNN 的隐藏状态更新公式为：

$$
h_t = f(W h_{t-1} + U x_t + b)
$$

其中：
- $W$ 是隐藏状态到隐藏状态的权重矩阵
- $U$ 是输入到隐藏状态的权重矩阵
- $b$ 是偏置项
- $f$ 是非线性激活函数（通常为 $\tanh$ 或 $\text{ReLU}$）

### 2.2 RNN 时间展开图

RNN 的"循环"特性可以通过**时间展开图**（Unfolded Graph）来直观理解：

```
时间步 t=1        时间步 t=2        时间步 t=3        时间步 t=4
    x1              x2              x3              x4
    │               │               │               │
    ▼               ▼               ▼               ▼
┌───────┐       ┌───────┐       ┌───────┐       ┌───────┐
│   h1  │──────▶│   h2  │──────▶│   h3  │──────▶│   h4  │   隐藏状态传递
│  tanh │       │  tanh │       │  tanh │       │  tanh │
└───────┘       └───────┘       └───────┘       └───────┘
    │               │               │               │
    ▼               ▼               ▼               ▼
    y1              y2              y3              y4    输出
```

在时间展开图中，每个时间步共享相同的权重矩阵 $W$、$U$、$b$。这种权重共享机制使得 RNN 能够处理任意长度的序列，并且参数量与序列长度无关。

### 2.3 PyTorch 实现

```python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    """简单的 RNN 模型"""
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size

        # 输入到隐藏状态的变换
        self.U = nn.Linear(input_size, hidden_size)
        # 隐藏状态到隐藏状态的变换
        self.W = nn.Linear(hidden_size, hidden_size)
        # 隐藏状态到输出的变换
        self.V = nn.Linear(hidden_size, output_size)
        self.tanh = nn.Tanh()

    def forward(self, x, h_prev=None):
        """
        Args:
            x: 输入张量 (batch, input_size) 或 (batch, seq_len, input_size)
            h_prev: 初始隐藏状态 (batch, hidden_size)
        Returns:
            output: 输出 (batch, output_size)
            h: 最终隐藏状态 (batch, hidden_size)
        """
        if h_prev is None:
            h_prev = torch.zeros(x.size(0), self.hidden_size)

        # 手动实现 RNN 一步前向传播
        h_curr = self.tanh(self.U(x) + self.W(h_prev))
        output = self.V(h_curr)

        return output, h_curr

# 使用 PyTorch 内置 RNN
rnn = nn.RNN(input_size=128, hidden_size=256, num_layers=1, batch_first=True)

# 输入: (batch, sequence_length, input_size)
x = torch.randn(32, 10, 128)  # batch=32, 序列长度=10, 特征维度=128

# 输出: (batch, sequence_length, hidden_size)
# 隐藏状态: (num_layers, batch, hidden_size)
output, h = rnn(x)

print(f"输入形状: {x.shape}")           # torch.Size([32, 10, 128])
print(f"输出形状: {output.shape}")       # torch.Size([32, 10, 256])
print(f"隐藏状态形状: {h.shape}")        # torch.Size([1, 32, 256])
```

---

## 3. 不同类型的 RNN 输出

根据任务需求，RNN 可以有不同的输出模式：

### 3.1 同步序列到序列映射（Many-to-Many）

每个时间步都有对应的输出，适用于词性标注、语音识别等任务：

```python
# 同步序列输出示例
rnn = nn.RNN(input_size=100, hidden_size=256, num_layers=1, batch_first=True)

# 输入: (batch, seq_len, input_size)
x = torch.randn(16, 20, 100)
output, _ = rnn(x)

# 输出: (batch, seq_len, hidden_size)
# 可以接全连接层得到每个时间步的预测
fc = nn.Linear(256, 10)  # 10 类分类
predictions = fc(output)  # (batch, seq_len, 10)
```

### 3.2 序列到单一输出（Many-to-One）

整个序列输出一个值，适用于情感分类、序列分类等任务：

```python
# 序列分类示例
class SequenceClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        _, h = self.rnn(x)  # 只取最后一个隐藏状态
        # h: (1, batch, hidden_size)
        h = h.squeeze(0)   # (batch, hidden_size)
        return self.fc(h)

# 情感分类
classifier = SequenceClassifier(input_size=300, hidden_size=128, num_classes=3)
x = torch.randn(64, 50, 300)  # batch=64, 序列长度=50, 词向量维度=300
output = classifier(x)  # (batch, 3)
```

### 3.3 单一输入到序列输出（One-to-Many）

单一输入生成序列输出，适用于图像描述等任务：

```python
# 图像描述生成示例（简化版）
class ImageCaptioner(nn.Module):
    def __init__(self, image_features, hidden_size, vocab_size):
        super().__init__()
        self.rnn = nn.RNN(image_features, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, image_features, max_length=20):
        """
        Args:
            image_features: (batch, image_features_dim)
            max_length: 生成序列的最大长度
        """
        outputs = []
        h = None

        # 初始输入为图像特征
        x = image_features.unsqueeze(1)  # (batch, 1, features)

        for _ in range(max_length):
            output, h = self.rnn(x, h)
            pred = self.fc(output.squeeze(1))  # (batch, vocab_size)
            outputs.append(pred)
            # 使用预测作为下一步输入（通常用 softmax 后的采样）
            x = F.softmax(pred, dim=-1).unsqueeze(1) @ torch.eye(pred.size(-1)).unsqueeze(0)

        return torch.stack(outputs, dim=1)  # (batch, max_length, vocab_size)
```

---

## 4. BPTT（Backpropagation Through Time）

RNN 的训练使用**时间反向传播**（Backpropagation Through Time，BPTT）算法。其核心思想是将展开后的 RNN 视为一个很深的前馈神经网络，然后使用标准反向传播进行训练。

### 4.1 BPTT 算法步骤

1. **前向传播**：沿着时间步依次计算每个时间步的隐藏状态和输出
2. **计算损失**：根据任务计算在所有时间步的累积损失
3. **反向传播**：从最后一个时间步开始，沿着时间展开图反向传播梯度

```
BPTT 反向传播示意：

损失 L
    ▲
    │
┌───────┐  ∂L/∂h4   ┌───────┐  ∂L/∂h3   ┌───────┐  ∂L/∂h2   ┌───────┐
│   h4  │◀─────────│   h3  │◀─────────│   h2  │◀─────────│   h1  │
│  tanh │           │  tanh │           │  tanh │           │  tanh │
└───────┘           └───────┘           └───────┘           └───────┘
```

### 4.2 BPTT 代码示例

```python
import torch
import torch.nn.functional as F

def bptt_loss(model, x, y, criterion):
    """
    手动实现 BPTT 损失计算
    Args:
        model: RNN 模型
        x: 输入序列 (batch, seq_len, input_size)
        y: 目标序列 (batch, seq_len, output_size)
        criterion: 损失函数
    """
    seq_len = x.size(1)
    h = None
    total_loss = 0

    # 前向传播：收集所有时间步的输出
    outputs = []
    for t in range(seq_len):
        output, h = model(x[:, t, :], h)
        outputs.append(output)

    # 计算每个时间步的损失
    outputs = torch.stack(outputs, dim=1)  # (batch, seq_len, output_size)
    total_loss = criterion(outputs.view(-1, outputs.size(-1)), y.view(-1, y.size(-1)))

    # 反向传播（PyTorch 自动计算）
    total_loss.backward()

    return total_loss

# 使用示例
model = SimpleRNN(input_size=100, hidden_size=128, output_size=50)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

x = torch.randn(16, 10, 100)  # batch=16, seq_len=10
y = torch.randint(0, 50, (16, 10))  # 目标类别

loss = bptt_loss(model, x, y, criterion)
print(f"损失值: {loss.item():.4f}")
```

---

## 5. 梯度消失与梯度爆炸

RNN 训练面临的主要问题是**梯度消失**（Vanishing Gradient）和**梯度爆炸**（Exploding Gradient）。

### 5.1 问题成因

在 BPTT 中，梯度需要从最后一个时间步传播回第一个时间步。考虑 $h_1$ 对损失 $L$ 的梯度：

$$
\frac{\partial L}{\partial h_1} = \frac{\partial L}{\partial h_T} \cdot \frac{\partial h_T}{\partial h_{T-1}} \cdot \frac{\partial h_{T-1}}{\partial h_{T-2}} \cdots \frac{\partial h_2}{\partial h_1}
$$

而 $\frac{\partial h_{t+1}}{\partial h_t} = W^T \cdot \text{diag}(f'(h_t))$，其中 $f'$ 是激活函数的导数。

当 $|W|$ 的特征值小于 1 时，多个雅可比矩阵的乘积会导致梯度指数级衰减；当 $|W|$ 的特征值大于 1 时，梯度会指数级增长。

### 5.2 梯度裁剪

梯度裁剪是处理梯度爆炸的常用方法：

```python
# 梯度裁剪示例
max_norm = 5.0

loss.backward()

# 裁剪梯度范数
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

optimizer.step()
```

### 5.3 长期依赖问题

梯度消失导致 RNN 难以学习序列中的**长期依赖关系**。例如，在句子"The author who wrote the book that..."中，正确预测最后一个词需要记住很久之前的信息。

```
长期依赖问题示意：

短依赖：      今天 天气 很 [好]           ✓ RNN 可以学习
长依赖：今天...一年前...天气 很 [好]      ✗ 梯度消失导致无法学习
```

---

## 6. PyTorch RNN API

### 6.1 nn.RNN 参数详解

```python
torch.nn.RNN(
    input_size: int,      # 输入特征的维度
    hidden_size: int,      # 隐藏状态的维度
    num_layers: int = 1,   # RNN 层数
    nonlinearity: str = 'tanh',  # 激活函数: 'tanh' 或 'relu'
    bias: bool = True,     # 是否使用偏置
    batch_first: bool = False,  # 是否 batch 维度在前
    dropout: float = 0,   # dropout 比率
    bidirectional: bool = False  # 是否双向
)
```

### 6.2 双向 RNN

双向 RNN 同时从左到右和从右到左处理序列，能够利用完整的上下文信息：

```python
# 双向 RNN 示例
bi_rnn = nn.RNN(input_size=128, hidden_size=256, num_layers=2,
                batch_first=True, bidirectional=True)

x = torch.randn(32, 10, 128)

output, h = bi_rnn(x)

# output 包含正向和反向的隐藏状态拼接
# (batch, seq_len, hidden_size * 2)
print(f"输出形状: {output.shape}")   # torch.Size([32, 10, 512])
print(f"隐藏状态形状: {h.shape}")    # torch.Size([4, 32, 256])  # num_layers * 2
```

### 6.3 完整训练循环

```python
import torch.optim as optim

# 超参数
INPUT_SIZE = 100
HIDDEN_SIZE = 256
NUM_LAYERS = 2
OUTPUT_SIZE = 50
LEARNING_RATE = 0.001

# 模型
model = nn.RNN(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True)
fc = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
optimizer = optim.Adam(list(model.parameters()) + list(fc.parameters()), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

# 训练
model.train()
for epoch in range(100):
    total_loss = 0

    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()

        # 前向传播
        output, _ = model(batch_x)
        output = fc(output)

        # 计算损失
        loss = criterion(output.view(-1, OUTPUT_SIZE), batch_y.view(-1))

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")
```

---

## 7. 小结

循环神经网络通过隐藏状态实现了对序列数据的处理能力，其权重共享机制使得模型能够处理任意长度的序列。然而，标准 RNN 存在梯度消失和梯度爆炸问题，难以学习长期依赖关系。

RNN 的主要变体（LSTM、GRU）通过引入门控机制解决了这些问题，能够更好地捕捉序列中的长距离依赖。在下一章中，我们将详细介绍 LSTM 的结构和原理。
