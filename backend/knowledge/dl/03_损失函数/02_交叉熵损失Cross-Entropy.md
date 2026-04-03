# 交叉熵损失 Cross-Entropy Loss

---

## 1. 概述

交叉熵损失（Cross-Entropy Loss）是分类问题中最广泛使用的损失函数，特别是在多分类任务中。交叉熵损失源于信息论，其物理含义是：使用预测分布 $\hat{y}$ 来表达真实分布 $y$ 所需的平均信息量。

**数学定义**（离散分布）：

$$
L_{CE} = -\sum_{i=1}^{n} y_i \log(\hat{y}_i)
$$

其中：
- $y_i$ 是真实标签的概率分布（通常为 one-hot 编码）
- $\hat{y}_i$ 是模型预测的概率分布

---

## 2. 信息论基础

### 2.1 信息量与自信息

一个事件发生的信息量（自信息）与其概率的对数有关：

$$
I(x) = -\log P(x)
$$

**直觉理解**：
- 小概率事件发生 = 意外 = 高信息量
- 大概率事件发生 = 预期内 = 低信息量

例如：
- "太阳从东边升起"：$P \approx 1$，信息量 $\approx 0$
- "明天地震"：$P \approx 0.001$，信息量 $\approx 6.9$

### 2.2 熵（Entropy）

熵是随机变量不确定性的度量，是所有可能事件信息量的期望：

$$
H(Y) = -\sum_{i} P(y_i) \log P(y_i) = \mathbb{E}[-\log P(Y)]
$$

**熵的几何意义**：
- 熵越大，不确定性越大
- 当所有事件概率相等时（均匀分布），熵最大
- 当某一事件概率为1时（确定事件），熵为0

```
    熵
     │
最大 ├────────* 均匀分布
     │       /│\
     │      / │ \
     │     /  │  \
     │    /   │   \
     │   /    │    \
     │  /     │     \
最小 ├───*────*──────*────→ 分布的确定性
     均匀分布    确定分布
```

### 2.3 交叉熵（Cross-Entropy）

交叉熵衡量使用错误分布 $\hat{y}$ 来近似真实分布 $y$ 所需的信息量：

$$
H(y, \hat{y}) = -\sum_{i} y_i \log(\hat{y}_i)
$$

**关系图**：

```
         H(y, ŷ) 交叉熵
        ┌───────────┐
        │           │
        │   H(y)    │  真实分布的熵（最小值）
        │  ┌─────┐  │
        │  │     │  │  KL(y||ŷ) KL散度
        │  └─────┘  │
        │           │
        └───────────┘

     H(y, ŷ) = H(y) + KL(y||ŷ)
```

### 2.4 KL 散度（KL Divergence）

KL 散度衡量两个概率分布的差异：

$$
D_{KL}(y \| \hat{y}) = \sum_{i} y_i \log \frac{y_i}{\hat{y}_i}
$$

**重要性质**：
- $D_{KL}(y \| \hat{y}) \geq 0$（吉布斯不等式）
- 当且仅当 $y = \hat{y}$ 时，$D_{KL} = 0$
- $D_{KL}(y \| \hat{y}) \neq D_{KL}(\hat{y} \| y)$（不对称）

**与交叉熵的关系**：

$$
H(y, \hat{y}) = H(y) + D_{KL}(y \| \hat{y})
$$

由于真实分布 $y$ 的熵 $H(y)$ 是常数，最小化交叉熵等价于最小化 KL 散度。

---

## 3. 交叉熵损失详解

### 3.1 分类问题中的形式

在多分类问题中（通常使用 Softmax），交叉熵损失为：

$$
L_{CE} = -\sum_{k=1}^{K} y_k \log(\hat{y}_k)
$$

其中 $K$ 是类别数，$\hat{y}_k$ 是第 $k$ 类的预测概率。

**对于 one-hot 编码的真实标签**（如 $[0, 0, 1, 0]$），损失简化为：

$$
L_{CE} = -\log(\hat{y}_{correct})
$$

即只考虑正确类别的预测概率。

### 3.2 与负对数似然的关系

交叉熵损失与负对数似然（Negative Log-Likelihood，NLL）有着深刻的联系。

**似然函数**：
假设模型预测正确类别的概率为 $\hat{y}_{correct}$，则似然为：

$$
\mathcal{L} = \hat{y}_{correct}
$$

**对数似然**：

$$
\log \mathcal{L} = \log(\hat{y}_{correct})
$$

**负对数似然**：

$$
-NLL = -\log(\hat{y}_{correct})
$$

这正是交叉熵损失在 one-hot 标签下的形式！

**统一的视角**：

$$
L_{CE} = -\sum_{i} y_i \log(\hat{y}_i) = -\log \prod_i \hat{y}_i^{y_i} = - \text{对数似然}
$$

### 3.3 梯度特性

交叉熵损失与 Sigmoid/Softmax 输出层结合时，梯度形式特别简洁。

**Sigmoid + 交叉熵的梯度**（以二分类为例）：

设 $\hat{y} = \sigma(z)$，则：

$$
\frac{\partial L}{\partial z} = \hat{y} - y
$$

这个简洁的梯度形式避免了 Sigmoid 原本的梯度消失问题！

**推导**：

$$
L = -(y \log \hat{y} + (1-y)\log(1-\hat{y}))
$$

$$
\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}} = \frac{\hat{y} - y}{\hat{y}(1-\hat{y})}
$$

$$
\frac{\partial \hat{y}}{\partial z} = \sigma(z)(1-\sigma(z)) = \hat{y}(1-\hat{y})
$$

$$
\frac{\partial L}{\partial z} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} = \hat{y} - y
$$

---

## 4. 使用场景

### 4.1 多分类问题

交叉熵是多分类问题的标准损失函数。

**典型应用**：
- 图像分类（ImageNet、CIFAR-10 等）
- 文本分类（情感分析、主题分类）
- 文档分类

### 4.2 与其他损失函数的对比

| 损失函数 | 适用场景 | 特点 |
|----------|---------|------|
| MSE | 回归 | 梯度小，训练慢 |
| 交叉熵 | 分类 | 梯度大，收敛快 |
| BCE | 二分类 | 逐像素预测 |

---

## 5. PyTorch 实现

### 5.1 nn.CrossEntropyLoss

PyTorch 中的 `nn.CrossEntropyLoss` 组合了 Log-Softmax 和 NLLLoss，使用时**不需要**在网络输出层添加 Softmax。

```python
import torch
import torch.nn as nn

# 创建交叉熵损失
criterion = nn.CrossEntropyLoss()

# 示例：多分类问题
# 网络原始输出（logits），未经 softmax
logits = torch.tensor([[2.0, 1.0, 0.1],   # 样本1：预测类别0
                       [0.5, 3.0, 0.2],    # 样本2：预测类别1
                       [0.1, 0.2, 3.0]])   # 样本3：预测类别2

# 真实标签（类别索引，不是 one-hot）
targets = torch.tensor([0, 1, 2])

# 计算损失
loss = criterion(logits, targets)
print(f"交叉熵损失: {loss.item():.4f}")

# 手动验证
probs = torch.softmax(logits, dim=1)
print(f"Softmax 概率:\n{probs}")
# tensor([[0.659, 0.242, 0.099],
#         [0.091, 0.815, 0.094],
#         [0.056, 0.064, 0.880]])

# 负对数似然
nll = -torch.log(probs[range(3), targets])
print(f"负对数似然: {nll}")
# tensor([0.417, 0.204, 0.128])

manual_loss = nll.mean()
print(f"手动计算损失: {manual_loss.item():.4f}")
```

### 5.2 nn.NLLLoss

NLLLoss（Negative Log Likelihood Loss）接受对数概率作为输入。

```python
# 使用 NLLLoss 需要先取 log_softmax
log_probs = torch.log_softmax(logits, dim=1)
nll_loss = nn.NLLLoss()
loss = nll_loss(log_probs, targets)
print(f"NLLLoss: {loss.item():.4f}")
```

### 5.3 在分类网络中的应用

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 定义多分类网络
class ClassificationNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
            # 注意：不需要 Softmax，CrossEntropyLoss 会自动处理
        )

    def forward(self, x):
        return self.layers(x)

# 初始化
num_classes = 10
model = ClassificationNet(input_size=784, num_classes=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
for epoch in range(5):
    model.train()
    total_loss = 0

    # 模拟数据
    x = torch.randn(64, 784)  # 64个样本，784维特征
    y = torch.randint(0, num_classes, (64,))  # 64个标签

    # 前向传播
    outputs = model(x)
    loss = criterion(outputs, y)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

    print(f"Epoch [{epoch+1}/5], Loss: {total_loss:.4f}")
```

### 5.4 标签平滑（Label Smoothing）

标签平滑是一种正则化技术，可以提高模型的泛化能力。

```python
# PyTorch 1.10+ 支持 label_smoothing 参数
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

logits = torch.tensor([[2.0, 1.0, 0.1]])
target = torch.tensor([0])

loss = criterion(logits, target)
print(f"带标签平滑的损失: {loss.item():.4f}")
# 使用 0.1 的标签平滑：目标从 [1, 0, 0] 变成 [0.9, 0.05, 0.05]
```

---

## 6. 数值稳定性

### 6.1 log(0) 问题

数学上，$\log(0) = -\infty$。在计算交叉熵时，如果某个 $\hat{y}_i = 0$ 且对应的 $y_i > 0$，损失会变成无穷大。

### 6.2 PyTorch 的处理方式

PyTorch 的 `CrossEntropyLoss` 在内部使用 Log-Softmax，它比先 Softmax 再 Log 更数值稳定：

$$
\log \text{Softmax}(z_i) = z_i - \log \sum_j e^{z_j}
$$

通过减去 $\max(z_j)$ 避免指数溢出。

```python
# 对比两种实现
logits = torch.tensor([100.0, 101.0, 102.0])  # 大数值

# 方法1：先 softmax 再 log（不推荐，可能溢出）
probs = torch.softmax(logits, dim=0)
log_probs_bad = torch.log(probs)
print(f"Safe: {log_probs_bad}")  # 可能显示 inf

# 方法2：log_softmax（推荐，数值稳定）
log_probs_good = torch.log_softmax(logits, dim=0)
print(f"Log Softmax: {log_probs_good}")
# tensor([-2.0000, -1.0000,  0.0000])
```

---

## 7. 小结

交叉熵损失是分类问题的核心损失函数：

1. **信息论基础**：衡量使用预测分布表示真实分布所需的信息量
2. **与似然关系**：等价于负对数似然
3. **梯度优势**：与 Sigmoid/Softmax 结合时梯度简洁，不易饱和
4. **实际应用**：多分类问题的标准选择

理解交叉熵损失的数学本质，有助于：
- 选择合适的损失函数
- 调试模型训练问题
- 理解其他高级损失函数的设计原理
