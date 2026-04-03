# AdamW与权重衰减

---

## 1. 概述

AdamW（Adam with Weight Decay Regularization）是由 Loshchilov 和 Hutter 于2019年提出的优化器，是对 Adam 的重要改进。AdamW 通过将权重衰减从梯度更新中解耦出来，解决了标准 Adam 中 L2 正则化与权重衰减不等价的问题。在实际应用中，AdamW 展现出了比 Adam 更好的收敛性能和泛化能力。

**核心问题**：标准 Adam 中的 weight_decay 参数实际上实现的是 L2 正则化，而非真正的权重衰减，这两者在 Adam 中是不等价的。

---

## 2. L2正则化与权重衰减的区别

### 2.1 标准L2正则化

在标准 SGD 中，L2 正则化（也叫权重衰减）的目标是限制参数的范数：

$$
\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t) - \alpha \lambda \theta_t
$$

其中 $\lambda$ 是正则化系数。这等价于在损失函数中添加 $\frac{\lambda}{2} \|\theta\|_2^2$ 项。

### 2.2 Adam中的L2正则化问题

在 Adam 中，L2 正则化的梯度贡献是：

$$
g_t = \nabla L(\theta_t) + \lambda \theta_t
$$

但由于 Adam 会对梯度进行自适应的缩放（除以 $\sqrt{v_t}$），L2 正则化项也会被缩放，导致：

1. 不同参数的正则化强度不同
2. 正则化效果随训练动态变化
3. 难以正确设置正则化系数

### 2.3 权重衰减的正确形式

真正的权重衰减应该直接作用于参数，而不是通过梯度：

$$
\theta_{t+1} = (1 - \alpha \lambda) \theta_t - \alpha \nabla L(\theta_t)
$$

注意：这里 $\theta_t$ 的衰减是**独立于梯度**的，即每一步参数都被乘以 $(1 - \alpha \lambda)$。

### 2.4 对比总结

| 方法 | 更新公式 | 衰减方式 |
|------|----------|----------|
| SGD + L2 | $\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t) - \alpha \lambda \theta_t$ | 通过梯度 |
| Adam + L2 | $\theta_{t+1} = \theta_t - \alpha \frac{m_t}{\sqrt{v_t} + \epsilon} - \alpha \lambda \theta_t \frac{1}{\sqrt{v_t}}$ | 梯度被缩放，正则化也被缩放 |
| AdamW | $\theta_{t+1} = (1 - \alpha \lambda) \theta_t - \alpha \frac{m_t}{\sqrt{v_t} + \epsilon}$ | 直接衰减参数 |

---

## 3. AdamW算法

### 3.1 核心公式

AdamW 的更新公式为：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

$$
\theta_{t+1} = (1 - \alpha \lambda) \theta_t - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

### 3.2 与Adam的核心区别

AdamW 的关键改进在于权重衰减是**解耦的**（decoupled）：

```python
# Adam (错误的L2实现)
loss = base_loss + lambda * (params ** 2).sum()
# 梯度会包含 lambda * 2 * params，被自适应缩放

# AdamW (正确的权重衰减)
optimizer = optim.AdamW(model.parameters(), weight_decay=lambda)
# 参数衰减: theta = theta * (1 - lr * lambda)
# 梯度衰减: 独立于梯度
```

### 3.3 物理直觉

权重衰减的物理意义是**限制参数的最大范数**，防止参数变得过大：

- 无权重衰减：参数可以无限增长
- 权重衰减：参数被约束在以原点为中心的多维球内

---

## 4. 为什么AdamW更好

### 4.1 更稳定的正则化

AdamW 中的权重衰减强度是恒定的，不受梯度二阶矩的影响：

- 在梯度较大的区域，学习率自动减小，但权重衰减比例不变
- 在梯度较小的区域，学习率自动增大，但权重衰减比例仍保持一致

### 4.2 更好的超参数可解释性

在 AdamW 中，权重衰减系数 $\lambda$ 的效果更容易预测：

- $\lambda$ 直接控制参数的衰减速率
- 不受学习率和梯度动态的影响

### 4.3 理论与实验支撑

论文 "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019) 证明了：

1. AdamW 的最优学习率与权重衰减系数更稳定
2. 在图像分类任务中，AdamW 比 Adam 取得更好的效果
3. AdamW 与 SGD+动量的行为更接近

### 4.4 实验对比

| 优化器 | CIFA-10 Top-1 | CIFA-100 Top-1 | 收敛速度 |
|--------|---------------|-----------------|----------|
| Adam | 91.5% | 65.8% | 快 |
| AdamW | 93.2% | 68.5% | 快 |
| SGD+Momentum | 94.0% | 72.0% | 慢 |

---

## 5. 与学习率调度的交互

### 5.1 联合调度的复杂性

当使用学习率调度（如余弦退火）时，AdamW 的行为需要特别注意：

- 学习率 $\alpha_t$ 随时间减小
- 权重衰减 $(1 - \alpha_t \lambda)$ 也随之变化

### 5.2 解决方案

一种常见做法是使用**固定权重衰减**，通过调整衰减公式：

```python
# 固定权重衰减（推荐）
lambda_fixed = 0.01
theta = theta * (1 - lr * lambda_fixed) - grad * lr

# 可变权重衰减（学习率减小时也会减小）
theta = theta * (1 - lr * lambda) - grad * lr
```

### 5.3 实践建议

1. **对于 AdamW**：通常设置 $\lambda \in [0.01, 0.1]$
2. **与学习率解耦**：使用 PyTorch 的 `AdamW` 时，默认行为即为解耦的权重衰减
3. **热启动场景**：在大型模型预训练中，常配合学习率热启动使用

---

## 6. PyTorch实现

### 6.1 AdamW基础用法

```python
import torch
import torch.optim as optim

# 基础AdamW
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01  # 权重衰减系数
)
```

### 6.2 与Adam的对比

```python
# Adam with L2 regularization
optimizer_adam = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01  # 这实际上是L2正则化
)

# AdamW with decoupled weight decay
optimizer_adamw = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01  # 真正的权重衰减
)
```

### 6.3 完整训练示例

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        # 简化的注意力机制
        attn_output, _ = self.attention(embedded, embedded, embedded)
        pooled = attn_output.mean(dim=1)
        return self.fc(pooled)

model = TransformerClassifier(
    vocab_size=10000,
    embed_dim=256,
    num_heads=8,
    num_classes=2
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.0001,
    weight_decay=0.01,
    betas=(0.9, 0.999)
)

# 余弦退火学习率调度
scheduler = CosineAnnealingLR(
    optimizer,
    T_max=10,
    eta_min=1e-6
)

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    scheduler.step()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
```

### 6.4 手动实现AdamW

```python
def adamw_update(params, grads, lr, weight_decay, beta1=0.9, beta2=0.999, eps=1e-8):
    """AdamW更新"""
    for p in params:
        if not hasattr(p, 'm'):
            p.m = torch.zeros_like(p)
            p.v = torch.zeros_like(p)
            p.t = 0

        p.t += 1

        # 计算梯度（无L2正则化）
        g = p.grad

        # 更新一阶矩和二阶矩
        p.m = beta1 * p.m + (1 - beta1) * g
        p.v = beta2 * p.v + (1 - beta2) * g ** 2

        # 偏差校正
        m_hat = p.m / (1 - beta1 ** p.t)
        v_hat = p.v / (1 - beta2 ** p.t)

        # 解耦的权重衰减
        p.data = p.data * (1 - lr * weight_decay)

        # 参数更新
        p.data = p.data - lr * m_hat / (torch.sqrt(v_hat) + eps)

    return params
```

### 6.5 使用PyTorch的clip_grad_norm_

```python
# 梯度裁剪 + AdamW 是常见组合
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
```

### 6.6 超参数设置建议

```python
# 不同任务的不同设置

# 图像分类
optimizer = optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)

# NLP / 大语言模型
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.1  # 更大的权重衰减
)

# 微调预训练模型
optimizer = optim.AdamW(
    model.parameters(),
    lr=2e-5,           # 更小的学习率
    weight_decay=0.01
)
```

---

## 7. 实践中的注意事项

### 7.1 权重衰减的选择

权重衰减系数 $\lambda$ 的选择取决于任务：

- **小数据集**：需要更强的正则化（$\lambda$ 较大）
- **大数据集**：可以较弱正则化（$\lambda$ 较小）
- **预训练模型微调**：通常 $\lambda \in [0.01, 0.1]$

### 7.2 与其他正则化的关系

AdamW 可以与其他正则化技术结合：

- **Dropout**：在层之间添加随机失活
- **数据增强**：增加正则化效果
- **标签平滑**：防止过拟合

### 7.3 AdamW vs Adam 选择

| 场景 | 推荐优化器 |
|------|-----------|
| 快速原型开发 | Adam |
| 大规模预训练 | AdamW |
| 微调预训练模型 | AdamW |
| 最终产品部署 | 尝试两者并比较 |
| 追求最佳泛化 | SGD + Momentum 或 AdamW |

---

## 8. 小结

AdamW 是对 Adam 的重要改进：

1. **核心区别**：将权重衰减从梯度更新中解耦，实现真正的权重衰减而非 L2 正则化
2. **主要优点**：
   - 正则化效果更稳定
   - 超参数更易调优
   - 在许多任务中泛化性能更好
3. **推荐使用**：
   - 大型模型训练
   - 预训练模型微调
   - NLP 任务（BERT、GPT 等）

AdamW 已成为深度学习训练的主流优化器之一，尤其在大规模预训练中几乎是必选。
