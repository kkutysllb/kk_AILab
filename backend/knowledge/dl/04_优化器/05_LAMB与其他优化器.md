# LAMB与其他优化器

---

## 1. 概述

除了 Adam 和 SGD 变体外，还有多种针对特定场景设计的优化器。LAMB（Layer-wise Adaptive Moments for Batch optimization）和 LARS 是为大批量训练设计的优化器，而 AdaGrad 和 AdaDelta/RMSprop 则为自适应学习率方法。本文档将介绍这些优化器的原理、特点和使用场景。

---

## 2. LAMB优化器

### 2.1 背景与动机

LAMB（Layer-wise Adaptive Moments for Batch optimization）由 You 等人于2019年提出，专门针对大批量训练场景设计。LAMB 的核心创新是逐层自适应学习率，使得即使使用很大的批次（如4096或更大）也能保持良好的收敛性。

**关键问题**：大批量训练面临的问题：
- 泛化性能下降
- 收敛不稳定
- 需要仔细调节学习率

### 2.2 核心思想

LAMB 在 Adam 基础上引入了逐层学习率缩放：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
$$

$$
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}
$$

**关键创新：逐层缩放因子**

$$
\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{v_t} + \epsilon} \cdot \frac{\phi(\| \theta_t \|)}{\| \theta_t \|} \theta_t - \frac{\alpha}{\sqrt{v_t} + \epsilon} \cdot \hat{m}_t
$$

其中 $\phi(x)$ 是逐层缩放函数，通常取 $\phi(x) = x$。

### 2.3 与Adam的关键区别

| 特性 | Adam | LAMB |
|------|------|------|
| 学习率 | 全局相同 | 逐层自适应 |
| 批大小限制 | 通常 < 1024 | 可达 4096+ |
| 缩放机制 | 无 | $\| \theta_t \|$ 归一化 |
| 使用场景 | 通用 | 大批量训练 |

### 2.4 PyTorch实现

```python
# LAMB优化器的PyTorch实现
import torch
import torch.optim as optim

class Lamb(optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999),
                 eps=1e-6, weight_decay=0, clamp_value=10.0):
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, clamp_value=clamp_value)
        super(Lamb, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # 状态初始化
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                state['step'] += 1

                # 偏差校正
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                # 权重衰减
                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                # 更新一阶和二阶矩
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # 偏差校正后的矩估计
                m_hat = exp_avg / bias_correction1
                v_hat = exp_avg_sq / bias_correction2

                # 计算更新
                m_bar = m_hat / (torch.sqrt(v_hat) + group['eps'])

                # 逐层归一化
                param_norm = torch.norm(p)
                update_norm = torch.norm(m_bar)
                suggested_lr = param_norm / (update_norm + group['eps'])

                # 限制缩放因子
                clip_value = group['clamp_value']
                r = suggested_lr / group['lr']
                if r > clip_value:
                    r = clip_value
                elif r < -clip_value:
                    r = -clip_value

                p.data.add_(m_bar, alpha=-group['lr'] * r)

        return loss

# 使用示例
optimizer = Lamb(model.parameters(), lr=1e-3, weight_decay=0.01)
```

---

## 3. LARS优化器

### 3.1 原理

LARS（Layer-wise Adaptive Learning Rates）由 You 等人于2017年提出，是 LAMB 的前身。LARS 的核心思想与 LAMB 类似，为每一层计算独立的学习率缩放因子。

**每一层的更新**：

$$
\theta_{t+1}^{(l)} = \theta_t^{(l)} - \gamma \cdot \frac{\| \theta_t^{(l)} \|}{\| g_t^{(l)} \|} \cdot g_t^{(l)}
$$

其中 $\gamma$ 是全局学习率，$l$ 表示第 $l$ 层。

### 3.2 LARS与LAMB的关系

- LARS：纯粹为每层计算自适应学习率缩放
- LAMB：在 LARS 基础上结合了 Adam 的矩估计思想

### 3.3 PyTorch实现

```python
class LARS(optim.Optimizer):
    def __init__(self, params, lr, momentum=0, trust_coefficient=0.001):
        defaults = dict(lr=lr, momentum=momentum, trust_coefficient=trust_coefficient)
        super(LARS, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state['velocity'] = torch.zeros_like(p)

                velocity = state['velocity']
                momentum = group['momentum']
                trust_coeff = group['trust_coefficient']

                # LARS自适应计算局部学习率
                p_norm = torch.norm(p.data)
                g_norm = torch.norm(grad.data)

                if p_norm > 0 and g_norm > 0:
                    local_lr = trust_coeff * p_norm / g_norm
                else:
                    local_lr = group['lr']

                # 动量更新
                velocity.mul_(momentum).add_(grad)
                p.data.add_(velocity, alpha=-local_lr)

        return loss
```

---

## 4. AdaGrad

### 4.1 原理

AdaGrad（Adaptive Gradient）由 Duchi 等人于2011年提出，是一种自适应学习率方法，特别适合处理稀疏梯度和稀疏特征。

**核心思想**：对频繁更新的特征使用较小的学习率，对稀疏特征使用较大的学习率。

### 4.2 数学公式

$$
g_{t,i} = \nabla L_i(\theta_t)
$$

$$
G_{t,i} = G_{t-1,i} + g_{t,i}^2
$$

$$
\theta_{t+1,i} = \theta_{t,i} - \frac{\alpha}{\sqrt{G_{t,i} + \epsilon}} g_{t,i}
$$

其中 $G_t$ 是累积梯度平方的对角矩阵。

### 4.3 优缺点

| 优点 | 缺点 |
|------|------|
| 自适应学习率 | 学习率持续递减，最终可能过小 |
| 适合稀疏特征 | 不适合非稀疏数据 |
| 无需手动调节学习率 | 需要全局学习率 $\alpha$ |

### 4.4 PyTorch实现

```python
import torch.optim as optim

optimizer = optim.Adagrad(
    model.parameters(),
    lr=0.01,
    lr_decay=0,      # 学习率衰减
    weight_decay=0   # 权重衰减
)
```

---

## 5. AdaDelta与RMSprop

### 5.1 RMSprop

RMSprop（Root Mean Square Propagation）由 Tieleman 和 Hinton 于2012年提出，是对 AdaGrad 的改进，解决了学习率持续下降的问题。

**核心思想**：使用指数加权移动平均来计算累积梯度平方。

$$
v_t = \beta v_{t-1} + (1 - \beta) g_t^2
$$

$$
\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{v_t + \epsilon}} g_t
$$

### 5.2 AdaDelta

AdaDelta 在 RMSprop 基础上进一步改进，不需要手动设置全局学习率。

**核心思想**：维护一个梯度更新的累积量 $\Delta \Theta$：

$$
v_t = \beta v_{t-1} + (1 - \beta) g_t^2
$$

$$
\Delta \theta_t = -\frac{\sqrt{\Delta \theta_{t-1} + \epsilon}}{\sqrt{v_t + \epsilon}} g_t
$$

$$
\theta_{t+1} = \theta_t + \Delta \theta_t
$$

### 5.3 对比

| 优化器 | 特点 | 适用场景 |
|--------|------|---------|
| AdaGrad | 累积所有历史梯度平方 | 稀疏数据 |
| RMSprop | 指数加权移动平均 | 非稀疏、在线学习 |
| AdaDelta | 无需学习率参数 | 实时系统 |

### 5.4 PyTorch实现

```python
# RMSprop
optimizer = optim.RMSprop(
    model.parameters(),
    lr=0.01,
    alpha=0.99,      # 平滑常数
    eps=1e-8,        # 数值稳定性
    momentum=0,      # 动量
    centered=False   # 是否中心化梯度
)

# AdaDelta
optimizer = optim.Adadelta(
    model.parameters(),
    rho=0.9,         # 折扣因子
    eps=1e-6,        # 数值稳定性
    lr=1.0           # 学习率（通常不需调整）
)
```

---

## 6. 优化器比较

### 6.1 算法特性对比

| 优化器 | 学习率 | 动量 | 自适应学习率 | 适用场景 |
|--------|--------|------|-------------|---------|
| SGD | 全局 | 可选 | 否 | 通用 |
| SGD + Momentum | 全局 | 是 | 否 | 通用 |
| Adam | 自适应 | 是 | 是 | 通用（默认） |
| AdamW | 自适应 | 是 | 是 | 正则化重要时 |
| LAMB | 逐层自适应 | 是 | 是 | 大批量训练 |
| LARS | 逐层自适应 | 可选 | 否 | 超大批量 |
| AdaGrad | 自适应 | 否 | 是 | 稀疏特征 |
| RMSprop | 自适应 | 可选 | 是 | RNNs / 在线 |

### 6.2 收敛速度对比

```
收敛速度比较示意图：

损失值 │
       │
       │    Adam
       │   ╱
       │  ╱  LAMB
       │ ╱  ╱
       │╱  ╱
       │  ╱ SGD+M
       │ ╱
       │╱
       └────────────────────→ 迭代
```

### 6.3 泛化性能对比

| 优化器 | 泛化性能 | 稳定性 | 调参难度 |
|--------|----------|--------|----------|
| SGD + Momentum | 最好 | 中等 | 难 |
| AdamW | 好 | 好 | 中等 |
| Adam | 中等 | 好 | 简单 |
| LAMB | 好 | 取决于batch size | 中等 |

### 6.4 选择指南

```python
# 根据场景选择优化器

# 场景1：快速原型开发
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 场景2：追求最佳性能
optimizer = optim.SGD(
    model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=1e-4
)

# 场景3：大模型预训练（BERT等）
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

# 场景4：超大批量训练
from transformers import Lamb
optimizer = Lamb(model.parameters(), lr=1e-3)

# 场景5：稀疏特征（如NLP词嵌入）
optimizer = optim.Adagrad(model.parameters(), lr=0.01)
```

---

## 7. 组合策略

### 7.1 Warmup + 切换策略

```python
# 第一阶段：Adam快速收敛
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 第二阶段：切换到SGD微调
optimizer = optim.SGD(
    model.parameters(),
    lr=1e-4,
    momentum=0.9,
    weight_decay=1e-4
)
```

### 7.2 梯度累积 + 大batch

```python
# 使用梯度累积模拟大批量
effective_batch_size = batch_size * accumulation_steps

optimizer = optim.AdamW(model.parameters(), lr=1e-3 * effective_batch_size / 256)

for i, (batch_x, batch_y) in enumerate(train_loader):
    outputs = model(batch_x)
    loss = criterion(outputs, batch_y)
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
```

### 7.3 集成优化器

```python
# 尝试多种优化器并选择最佳
results = {}
for opt_name in ['Adam', 'AdamW', 'SGD', 'LAMB']:
    if opt_name == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=0.001)
    elif opt_name == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=0.001)
    elif opt_name == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    else:
        optimizer = Lamb(model.parameters(), lr=0.001)

    best_acc = train_with_optimizer(model, optimizer, train_loader)
    results[opt_name] = best_acc

best_optimizer = max(results, key=results.get)
print(f"Best optimizer: {best_optimizer} with accuracy {results[best_optimizer]:.4f}")
```

---

## 8. 小结

不同的优化器针对不同场景设计：

1. **LAMB**：为大规模批量训练设计，通过逐层学习率自适应解决泛化问题
2. **LARS**：LAMB的基础，通过逐层归一化实现层自适应学习率
3. **AdaGrad**：为稀疏特征设计，累积梯度方差实现自适应
4. **RMSprop**：AdaGrad的改进，使用指数加权移动平均
5. **AdaDelta**：无需手动设置学习率的自适应方法

选择优化器时需要考虑：
- 任务类型和数据集大小
- 模型规模和复杂度
- 对泛化性能的要求
- 计算资源和训练时间限制

没有绝对的"最佳"优化器，需要根据具体场景进行选择和调优。
