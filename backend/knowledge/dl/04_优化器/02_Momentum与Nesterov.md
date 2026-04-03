# Momentum与Nesterov

---

## 1. 概述

标准梯度下降在遇到陡峭方向和平缓方向交织的损失函数时，效率较低。Momentum（动量）方法和Nesterov加速梯度（NAG）是两种重要的改进，它们通过利用历史梯度信息来加速收敛并改善收敛路径。

**核心思想**：将物理中的"动量"概念引入参数更新——参数更新不仅取决于当前梯度，还取决于历史更新的累积效果。

---

## 2. 标准动量法

### 2.1 数学公式

标准动量法（Classical Momentum，CM）更新公式为：

$$
v_t = \beta v_{t-1} + (1 - \beta) \nabla L(\theta_t)
$$

$$
\theta_{t+1} = \theta_t - \alpha v_t
$$

其中：
- $v_t$ 是第 $t$ 次迭代的速度（velocity）
- $\beta \in [0, 1)$ 是动量系数，通常取 0.9
- $\alpha$ 是学习率
- $\nabla L(\theta_t)$ 是当前梯度

### 2.2 物理直觉

可以将参数更新类比为小球在损失函数曲面上滚动：

- 当梯度方向一致时，速度累积，小球加速
- 当梯度方向改变时（如经过局部最优点），速度不会立即改变，而是逐渐转向
- 这种"惯性"效应帮助算法越过局部最小值和鞍点

```
动量更新示意图：

梯度方向 ──────→
           ╲
            ╲  ← 累积速度方向
             ╲
              ╲____  参数更新方向

```

### 2.3 为什么动量有效

1. **加速收敛**：在一致梯度方向上，速度持续增加
2. **减少振荡**：在梯度方向变化的地方，惯性平滑了更新轨迹
3. **逃离局部最优**：惯性帮助越过局部最小值和鞍点
4. **梯度估计更稳定**：累积的历史梯度提供了更好的方向估计

### 2.4 等效形式

动量更新可以写成等效形式：

$$
\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t) + \beta(\theta_t - \theta_{t-1})
$$

这表明参数更新 = 当前梯度更新 + 动量项（历史更新方向的延续）。

---

## 3. Nesterov加速梯度

### 3.1 核心思想

Nesterov Accelerated Gradient（NAG）由 Yurii Nesterov 于1983年提出，是一种一阶优化方法的加速技巧。NAG的关键思想是"先look-ahead再计算梯度"。

### 3.2 数学公式

$$
v_t = \beta v_{t-1} + (1 - \beta) \nabla L(\theta_t - \alpha \beta v_{t-1})
$$

$$
\theta_{t+1} = \theta_t - \alpha v_t
$$

注意：计算梯度时，参数位置从 $\theta_t - \alpha \beta v_{t-1}$ 而非 $\theta_t$ 开始。这是"look-ahead"的思想。

### 3.3 对比分析

| 特性 | 标准动量 | Nesterov |
|------|---------|----------|
| 梯度计算位置 | 当前 $\theta_t$ | 预测的未来位置 $\theta_t - \alpha \beta v_{t-1}$ |
| 更新方向 | 历史方向惯性大 | 更直接地指向最优点 |
| 收敛速度 | 较快 | 更快 |
| 理论性质 | - | 有明确的收敛率证明 |

```
标准动量：
  θ_t ──────→ θ_{t+1} (在θ_t处计算梯度)

Nesterov：
  θ_t ──→ θ_t - αβv_{t-1} ──→ θ_{t+1}
         ↑                    ↑
      先look-ahead        然后更新
      计算梯度
```

### 3.4 收敛性证明

对于凸函数，NAG具有更好的收敛率：

- 标准梯度下降：$O(1/t)$
- 标准动量：$O(1/t)$
- **Nesterov**：$O(1/t^2)$

这意味着NAG在理论上能够更快地接近最优解。

---

## 4. 动量系数的选择

### 4.1 物理意义

动量系数 $\beta$ 控制历史梯度信息在当前更新中的权重：

- $\beta = 0$：退化为普通SGD，无动量
- $\beta = 0.9$：常用默认值，10个历史梯度的指数加权平均
- $\beta = 0.99$：更长的历史记忆，用于特别平滑的场景

### 4.2 有效记忆长度

动量的"有效记忆"约为 $1/(1-\beta)$ 个时间步：

| $\beta$ | 有效记忆长度 |
|---------|-------------|
| 0.9 | 10步 |
| 0.95 | 20步 |
| 0.99 | 100步 |

### 4.3 与梯度消失的关系

在高曲率区域，普通SGD可能会"陷入"而无法快速移动。动量通过累积速度来跨越这些区域：

```
普通SGD在高曲率区域：
  →→→→→→  (步长小，进展缓慢)

带动量的SGD：
  ─────────→ (惯性推动，快速跨越)
```

---

## 5. PyTorch实现

### 5.1 标准动量SGD

```python
import torch.optim as optim

# 标准动量SGD
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9        # 动量系数
)
```

### 5.2 Nesterov动量SGD

```python
# Nesterov Accelerated Gradient
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True      # 启用Nesterov动量
)
```

### 5.3 手动实现对比

```python
def sgd_momentum_update(params, grads, lr, momentum=0.9):
    """标准动量更新"""
    velocities = []
    for p, g in zip(params, grads):
        if not hasattr(p, 'velocity'):
            p.velocity = torch.zeros_like(p)

        # v_t = βv_{t-1} + (1-β)g_t
        p.velocity = momentum * p.velocity + (1 - momentum) * g
        # θ_{t+1} = θ_t - αv_t
        p.data = p.data - lr * p.velocity
        velocities.append(p.velocity)
    return velocities

def sgd_nesterov_update(params, grads, lr, momentum=0.9):
    """Nesterov动量更新"""
    velocities = []
    for p, g in zip(params, grads):
        if not hasattr(p, 'velocity'):
            p.velocity = torch.zeros_like(p)

        # 先用动量预测位置
        lookahead = p.data - momentum * p.velocity
        # 在预测位置计算梯度（需要手动求导）
        # 注意：实际使用时这里需要重新计算梯度
        # v_t = βv_{t-1} + (1-β)g(θ_t - αβv_{t-1})
        p.velocity = momentum * p.velocity + g
        p.data = p.data - lr * p.velocity
        velocities.append(p.velocity)
    return velocities
```

### 5.4 PyTorch自动微分中的Nesterov

```python
# PyTorch自动处理Nesterov的梯度计算
model = YourModel()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True
)

# 当nesterov=True时，优化器使用如下更新：
# v_{t+1} = μ * v_t + g_{t+1}
# θ_{t+1} = θ_t - lr * (g_{t+1} + μ * v_{t+1})
# 其中g_{t+1}是当前梯度
```

### 5.5 学习率与动量的关系

```python
# 动量较大时，可以适当增大学习率
optimizer = optim.SGD(
    model.parameters(),
    lr=0.1,       # 较大的学习率
    momentum=0.9
)

# 动量较小时，需要较小的学习率
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,      # 较小的学习率
    momentum=0.5
)
```

### 5.6 完整训练示例

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 定义模型
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 10)
)

criterion = nn.CrossEntropyLoss()

# 使用Nesterov动量优化器
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True,
    weight_decay=1e-4
)

# 学习率调度
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5
)

# 训练循环
for epoch in range(num_epochs):
    model.train()
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

    # 验证
    model.eval()
    val_loss = validate(model, val_loader)
    scheduler.step(val_loss)
    print(f"Epoch {epoch}, Val Loss: {val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")
```

---

## 6. 实际应用中的注意事项

### 6.1 何时使用动量

- 训练深度网络时（几乎总是使用）
- 目标函数呈长峡谷形（elongated valleys）时
- 遇到 plateau 或鞍点时
- 需要更快的收敛速度时

### 6.2 调参建议

1. **默认推荐**：$\beta = 0.9$，这是最常用的选择
2. **快速训练**：$\beta = 0.95$ 或更高，配合大学习率
3. **稳定收敛**：$\beta = 0.99$ 用于特别不稳定的情况
4. **Nesterov**：当追求更快的收敛速度时使用

### 6.3 与其他优化器的比较

| 优化器 | 更新方向 | 收敛速度 | 调参难度 |
|--------|----------|----------|----------|
| SGD | 当前梯度 | 慢 | 难 |
| SGD + Momentum | 历史累积 | 中等 | 中等 |
| SGD + Nesterov | 预测+校正 | 快 | 中等 |
| Adam | 自适应 | 快 | 简单 |

---

## 7. 小结

动量方法和Nesterov加速梯度是对标准SGD的重要改进：

1. **标准动量**：通过累积历史梯度"惯性"加速收敛，减少振荡
2. **Nesterov**：通过"look-ahead"策略更直接地指向最优解，收敛更快
3. **核心思想**：利用历史更新信息来改善当前更新方向

动量法是现代深度学习优化器的基础，几乎所有自适应优化器（如Adam）都包含了动量的思想。理解动量对于理解更复杂的优化算法至关重要。
