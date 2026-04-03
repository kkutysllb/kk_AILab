# 梯度下降与SGD

---

## 1. 概述

梯度下降（Gradient Descent）是深度学习中最基本的优化算法，其核心思想是沿着损失函数梯度的负方向逐步更新参数，以期达到损失函数的最小值。梯度下降法是几乎所有深度学习优化算法的基础。

**核心更新公式**：

$$
\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t)
$$

其中：
- $\theta_t$ 是第 $t$ 次迭代的参数
- $\alpha$ 是学习率（learning rate）
- $\nabla L(\theta_t)$ 是损失函数在 $\theta_t$ 处的梯度

---

## 2. 批量梯度下降

### 2.1 原理

批量梯度下降（Batch Gradient Descent，BGD）是最原始的梯度下降形式。在每次迭代中，BGD使用整个训练集计算梯度，然后更新参数。

**算法流程**：

```
for t in range(num_epochs):
    # 计算整个数据集的梯度
    gradient = 0
    for i in range(n_samples):
        gradient += grad_loss(w, x[i], y[i])
    gradient /= n_samples

    # 更新参数
    w = w - learning_rate * gradient
```

### 2.2 优缺点

| 优点 | 缺点 |
|------|------|
| 收敛稳定，方向准确 | 每次迭代计算所有样本，速度慢 |
| 一定能收敛到全局最优（凸函数） | 无法处理大规模数据集 |
| 梯度估计精确 | 无法在线更新模型 |

### 2.3 收敛分析

对于凸函数，批量梯度下降的收敛率为 $O(1/t)$：

$$
L(w_t) - L(w^*) \leq \frac{\|w_0 - w^*\|^2}{2\alpha t}
$$

这意味着要达到 $\epsilon$ 精度，需要 $O(1/\epsilon)$ 次迭代。

---

## 3. 随机梯度下降

### 3.1 原理

随机梯度下降（Stochastic Gradient Descent，SGD）每次只使用一个样本计算梯度，然后立即更新参数。这使得参数更新更加频繁，能够更快地在参数空间中移动。

**核心更新公式**：

$$
\theta_{t+1} = \theta_t - \alpha \nabla L_i(\theta_t)
$$

其中 $\nabla L_i(\theta_t)$ 是第 $i$ 个样本的损失函数梯度。

### 3.2 随机性的作用

SGD的"随机性"来源于每次选取的样本不同。这种随机性有以下几个重要作用：

1. **逃离局部最优**：噪声可以帮助算法跳出局部最小值
2. **加速收敛**：在高维非凸空间中，噪声探索有助于找到更好的局部最优
3. **近似估计**：用单个样本的梯度近似整个数据集的梯度，大大降低计算成本

### 3.3 批大小与噪声

批大小（batch size）对SGD的行为有显著影响：

| 批大小 | 梯度估计方差 | 更新频率 | 收敛稳定性 |
|--------|-------------|----------|-----------|
| 1 | 高 | 非常高 | 低（噪声大） |
| 32-128 | 中等 | 高 | 中等 |
| 全数据集 | 零 | 低 | 高（稳定） |

```
损失值
  │
  │╲
  │  ╲        ← 小batch: 震荡但可能跳出局部最优
  │    ╲
  │     ╲___          ← 大batch: 平滑但可能陷入局部最优
  │         ╲____
  │              ╲____
  └────────────────────────→ 迭代次数
```

---

## 4. 小批量梯度下降

### 4.1 原理

小批量梯度下降（Mini-batch Gradient Descent）是BGD和SGD的折中方案。每次迭代使用一小批（通常32-256个）样本来计算梯度。

**数学表达**：

设第 $t$ 次迭代选择的mini-batch为 $\mathcal{B}_t$，则：

$$
\theta_{t+1} = \theta_t - \alpha \frac{1}{|\mathcal{B}_t|}\sum_{i \in \mathcal{B}_t} \nabla L_i(\theta_t)
$$

### 4.2 工程实践

在实际深度学习框架中，mini-batch SGD是默认选择：

- **GPU利用率**：现代GPU擅长并行计算，mini-batch能充分利用GPU并行能力
- **内存效率**：不需要将整个数据集加载到内存
- **梯度稳定性**：比单样本SGD有更稳定的梯度估计

### 4.3 批大小选择

批大小的选择需要权衡多个因素：

| 场景 | 推荐批大小 | 原因 |
|------|-----------|------|
| 小数据集 | 16-32 | 数据量小，GPU并行优势不明显 |
| 通用场景 | 32-128 | 平衡梯度稳定性和GPU利用率 |
| 大数据集 | 128-512 | 提高GPU利用率，加速训练 |
| 超大规模 | 4096+ | 使用梯度累积技术 |

---

## 5. 学习率的影响

### 5.1 学习率与收敛

学习率是SGD最重要的超参数之一：

- **学习率过大**：参数更新步长太大，可能越过最优点，导致振荡或发散
- **学习率过小**：收敛速度慢，容易陷入局部最优

```
学习率过大的收敛曲线：
损失 │
  值  │     ╱╲     ╱╲     ╱╲
      │    ╱  ╲   ╱  ╲   ╱  ╲
      │   ╱    ╲ ╱    ╲ ╱    ╲
      │  ╱     ╲╱     ╲╱     ╲
      └────────────────────────→ 迭代
```

### 5.2 学习率衰减策略

常用的学习率衰减策略：

1. **步衰减（Step Decay）**：每隔若干epoch降低学习率
2. **指数衰减**：$\alpha_t = \alpha_0 \cdot \gamma^t$
3. **余弦退火**：$\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min})(1 + \cos(\frac{t\pi}{T}))$

---

## 6. 收敛行为分析

### 6.1 SGD的收敛速度

对于凸函数，SGD的理论收敛率为 $O(1/\sqrt{t})$，劣于BGD的 $O(1/t)$。然而在实际中，SGD通常更快，因为：

1. 每次迭代计算成本更低
2. 随机性帮助逃离局部最优
3. 在非凸问题中，精确收敛到全局最优是不可能的

### 6.2 停止准则

常用的训练停止准则：

- 验证集损失不再下降（early stopping）
- 梯度范数小于阈值
- 达到最大迭代次数
- 损失值低于目标阈值

---

## 7. PyTorch实现

### 7.1 基础SGD用法

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 定义模型
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)

# 创建SGD优化器
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,           # 学习率
    momentum=0,        # 动量项（默认为0）
    weight_decay=0     # L2正则化
)

# 训练循环
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        # 前向传播
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 参数更新
        optimizer.step()
```

### 7.2 SGD关键参数

```python
# 基础参数
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 带动量的SGD
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# 带Nesterov动量的SGD
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    nesterov=True
)

# 带权重衰减的SGD（L2正则化）
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-4
)
```

### 7.3 学习率调度

```python
# 创建SGD优化器
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

# 定义学习率调度器
scheduler = optim.lr_scheduler.StepLR(
    optimizer,
    step_size=30,    # 每30个epoch降低学习率
    gamma=0.1        # 学习率乘以0.1
)

# 训练循环
for epoch in range(num_epochs):
    train(model, train_loader)
    validate(model, val_loader)
    scheduler.step()  # 更新学习率
```

### 7.4 手动实现SGD

```python
def sgd_update(params, grads, lr, momentum=0):
    """手动实现SGD更新"""
    updates = []
    for p, g in zip(params, grads):
        if momentum > 0:
            # 带有动量的更新
            if not hasattr(p, 'velocity'):
                p.velocity = torch.zeros_like(p)
            p.velocity = momentum * p.velocity - lr * g
            updates.append(p + p.velocity)
        else:
            updates.append(p - lr * g)
    return updates
```

---

## 8. 小结

批量梯度下降、随机梯度下降和小批量梯度下降是梯度下降法的三种基本形式：

1. **BGD**：稳定但慢，适合小数据集
2. **SGD**：快但噪声大，需要仔细调学习率
3. **Mini-batch SGD**：实际应用中的最佳选择，平衡了速度和稳定性

在实际应用中，几乎所有深度学习训练都使用mini-batch SGD，其关键在于选择合适的批大小和学习率。理解SGD的行为对于调试模型和优化性能至关重要。
