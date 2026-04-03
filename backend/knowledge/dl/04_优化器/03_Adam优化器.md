# Adam优化器

---

## 1. 概述

Adam（Adaptive Moment Estimation，自适应矩估计）是由 Diederik Kingma 和 Jimmy Ba 于2014年提出的优化算法。Adam 结合了动量法和RMSProp的优点，通过计算梯度的一阶矩（均值）和二阶矩（方差）来实现自适应的学习率调整。Adam 已成为深度学习中最广泛使用的优化器之一。

**核心特点**：
- 为每个参数自适应计算学习率
- 结合了动量法的历史梯度累积思想
- 对梯度的二阶矩进行自适应估计
- 适合解决稀疏梯度和噪声问题

---

## 2. 算法推导

### 2.1 动机

在标准SGD中，所有参数使用相同的学习率。这在以下场景中存在不足：

1. **不同参数需要不同学习率**：如词嵌入向量和输出层权重
2. **梯度稀疏时**：频繁更新的参数可能过度调整，稀疏参数得不到充分训练
3. **噪声环境**：需要更稳定的梯度估计

Adam 通过维护两个状态变量来解决这些问题。

### 2.2 一阶矩估计（动量）

一阶矩（First Moment）是对梯度均值的估计，类似于带动量的SGD：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

其中 $g_t = \nabla L(\theta_t)$ 是第 $t$ 步的梯度。

### 2.3 二阶矩估计（方差）

二阶矩（Second Moment）是对梯度（未中心化）方差的估计：

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

这里 $g_t^2$ 表示逐元素平方。

### 2.4 偏差校正

由于 $m_0$ 和 $v_0$ 初始化为零，在训练初期会产生偏差。需要进行校正：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}
$$

$$
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

偏差校正的效果：
- 初期（$t$ 小时）：校正幅度大
- 后期（$t$ 大时）：校正趋于1，几乎无影响

### 2.5 参数更新

最终参数更新公式为：

$$
\theta_{t+1} = \theta_t - \frac{\alpha \cdot \hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

其中 $\epsilon$（通常为 $10^{-8}$）是防止除零的常数。

### 2.6 完整算法流程

```
输入：学习率 α，矩估计指数 β1, β2，数值稳定性常数 ε
初始化：θ0, m0 = 0, v0 = 0, t = 0

while 未收敛 do
    t ← t + 1

    # 计算梯度
    g_t ← ∇L(θ_{t-1})

    # 更新一阶矩（动量）
    m_t ← β1 · m_{t-1} + (1-β1) · g_t

    # 更新二阶矩（RMSProp思想）
    v_t ← β2 · v_{t-1} + (1-β2) · g_t²

    # 偏差校正
    m̂_t ← m_t / (1 - β1^t)
    v̂_t ← v_t / (1 - β2^t)

    # 参数更新
    θ_t ← θ_{t-1} - α · m̂_t / (√v̂_t + ε)
end while
```

---

## 3. 关键参数分析

### 3.1 默认超参数

论文推荐的默认超参数：

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| $\alpha$ | 0.001 | 学习率，需根据任务调整 |
| $\beta_1$ | 0.9 | 一阶矩估计指数 |
| $\beta_2$ | 0.999 | 二阶矩估计指数 |
| $\epsilon$ | $10^{-8}$ | 数值稳定性常数 |

### 3.2 参数影响

**$\beta_1$ 的影响**：
- 控制动量项的记忆长度
- 较大值（0.99）：长期记忆，平滑更新
- 较小值（0.5）：短期记忆，快速响应

**$\beta_2$ 的影响**：
- 控制二阶矩的记忆长度
- 较大值（0.999）：对梯度方差估计更稳定
- 较小值（0.9）：更关注近期梯度变化

**学习率 $\alpha$ 的影响**：
- 通常比SGD使用更大的学习率
- 常用范围：0.0001 ~ 0.01

---

## 4. 为什么Adam有效

### 4.1 自适应学习率

Adam 为每个参数计算自适应学习率：

- 对于梯度较大的参数：$\sqrt{\hat{v}_t}$ 大，学习率自动减小
- 对于梯度较小的参数：$\sqrt{\hat{v}_t}$ 小，学习率相对较大

这解决了不同参数需要不同学习率的问题。

### 4.2 动量与自适应学习的结合

Adam 同时具备两种优化思想：

1. **动量思想（一阶矩）**：累积历史梯度方向，避免振荡，加速收敛
2. **RMSProp思想（二阶矩）**：根据梯度幅度自适应调整学习率

### 4.3 对稀疏梯度的处理

在处理稀疏梯度时（如NLP中的词嵌入），Adam 表现优异：

- 稀疏参数：梯度多为零，二阶矩估计较小
- 稀疏参数的有效学习率相对较大
- 避免稀疏特征被"淹没"

### 4.4 偏差校正的重要性

```
无偏差校正的 v_t：
  v_1 = (1-β2) · g_1² ≈ g_1²/1000 （当β2=0.999）

有偏差校正的 v̂_1：
  v̂_1 = v_1 / (1 - 0.999) = v_1 / 0.001 ≈ g_1²

校正后梯度估计更准确，尤其是训练初期。
```

---

## 5. Adam的收敛性

### 5.1 理论收敛

Adam 在在线学习设置下有 $O(\frac{1}{\sqrt{T}})$ 的 regret bound。对于凸函数，能够保证收敛。

### 5.2 实际表现

在实际应用中：
- 通常比SGD收敛更快
- 最终性能可能略逊于精心调参的SGD
- 对超参数不那么敏感，易于使用

### 5.3 与SGD的比较

| 特性 | SGD | Adam |
|------|-----|------|
| 收敛速度 | 慢 | 快 |
| 最终性能 | 可能更好 | 通常稍差 |
| 调参难度 | 难 | 简单 |
| 泛化能力 | 通常更好 | 有时过拟合 |
| 对学习率敏感度 | 高 | 低 |

---

## 6. PyTorch实现

### 6.1 基础用法

```python
import torch
import torch.optim as optim

# 创建Adam优化器
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,           # 学习率
    betas=(0.9, 0.999), # (β1, β2)
    eps=1e-8,           # 数值稳定性常数
    weight_decay=0      # 权重衰减
)
```

### 6.2 完整训练示例

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 定义模型
class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

model = ImageClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
for epoch in range(num_epochs):
    model.train()
    for batch_x, batch_y in train_loader:
        # 前向传播
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
```

### 6.3 带权重衰减的Adam

```python
# L2正则化（慎用，Adam中推荐使用AdamW）
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4  # L2正则化系数
)

# 注意：Adam的weight_decay实现与标准L2正则化略有不同
# Adam实际使用的是“decoupled weight decay”
```

### 6.4 学习率调度

```python
# 方法1：使用PyTorch调度器
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5
)

for epoch in range(num_epochs):
    train_loss = train_epoch(model, train_loader)
    scheduler.step(train_loss)

# 方法2：余弦退火
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=50,
    eta_min=1e-6
)

for epoch in range(num_epochs):
    scheduler.step()
    print(f"Current LR: {scheduler.get_last_lr()[0]:.6f}")
```

### 6.5 手动实现Adam

```python
def adam_update(params, grads, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    """手动实现Adam更新"""
    for p in params:
        if not hasattr(p, 'm'):
            p.m = torch.zeros_like(p)  # 一阶矩
            p.v = torch.zeros_like(p)  # 二阶矩
            p.t = 0

        p.t += 1

        # 更新一阶矩和二阶矩
        p.m = beta1 * p.m + (1 - beta1) * p.grad
        p.v = beta2 * p.v + (1 - beta2) * p.grad ** 2

        # 偏差校正
        m_hat = p.m / (1 - beta1 ** p.t)
        v_hat = p.v / (1 - beta2 ** p.t)

        # 参数更新
        p.data = p.data - lr * m_hat / (torch.sqrt(v_hat) + eps)

    return params
```

### 6.6 不同优化器对比实验

```python
# 尝试不同的优化器
optimizers = {
    'SGD': optim.SGD(model.parameters(), lr=0.01, momentum=0.9),
    'Adam': optim.Adam(model.parameters(), lr=0.001),
    'AdamW': optim.AdamW(model.parameters(), lr=0.001),
    'RMSprop': optim.RMSprop(model.parameters(), lr=0.001)
}

for name, optimizer in optimizers.items():
    model = ImageClassifier()  # 重新初始化
    train_with_optimizer(model, optimizer, train_loader, num_epochs=10)
    accuracy = evaluate(model, test_loader)
    print(f"{name}: Test Accuracy = {accuracy:.4f}")
```

---

## 7. Adam的变体与改进

### 7.1 AMSGrad

AMSGrad 通过使用 $\max(\hat{v}_t, \hat{v}_{t-1})$ 来确保学习率单调递减，解决了一些理论问题。

### 7.2 AdaBound

AdaBound 尝试结合 Adam 的快速收敛和 SGD 的良好泛化。

### 7.3 RAdam

RAdam（Rectified Adam）通过引入学习率校正因子来改善自适应学习率的方差问题。

---

## 8. 小结

Adam 是深度学习中最重要的优化算法之一：

1. **核心思想**：结合动量法和RMSProp，通过一阶矩和二阶矩自适应调整学习率
2. **主要优点**：
   - 自适应学习率，无需手动调节每个参数的学习率
   - 对超参数不敏感，易于使用
   - 适合稀疏梯度场景
   - 收敛速度快
3. **注意事项**：
   - 最终泛化性能可能不如SGD
   - 训练后期可能不稳定
   - 实际应用中可尝试切换到SGD微调

Adam 是默认优化器的良好选择，尤其对于新项目和快速原型开发。
