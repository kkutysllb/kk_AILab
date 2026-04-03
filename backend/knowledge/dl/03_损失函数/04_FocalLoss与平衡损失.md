# Focal Loss 与平衡损失

---

## 1. 概述

Focal Loss 是由 Lin 等人在 2017 年提出的，专门针对目标检测中类别不平衡问题设计的损失函数。Focal Loss 通过降低易分类样本的权重，使模型在训练时更关注难分类的样本。

**论文原文**：
- "Focal Loss for Dense Object Detection" (Lin et al., 2017)

---

## 2. 类别不平衡问题

### 2.1 问题描述

在目标检测任务中，存在严重的类别不平衡问题：

- **前景（正样本）**：数量少，通常只占图像的一小部分（如 1-5%）
- **背景（负样本）**：数量多，占据图像绝大部分

```
图像内容示意：
┌────────────────────────┐
│                        │
│    [检测框1]           │  ← 少数前景
│                        │
│  [检测框2] [检测框3]   │  ← 少数前景
│                        │
│ ░░░░░░░░░░░░░░░░░░░░░░ │  ← 大量背景
│ ░░░░░░░░░░░░░░░░░░░░░░ │
│ ░░░░░░░░░░░░░░░░░░░░░░ │
└────────────────────────┘
```

### 2.2 标准交叉熵的问题

使用标准交叉熵损失时，负样本（背景）的损失虽然小，但数量庞大，累计起来会主导梯度更新，导致模型过度关注负样本。

**示例**：

假设一幅图像有 1000 个候选框，其中只有 5 个是正样本：
- 每个正样本损失：0.5
- 每个负样本损失：0.1

总损失：
- 正样本贡献：$5 \times 0.5 = 2.5$
- 负样本贡献：$995 \times 0.1 = 99.5$
- 负样本占总损失的：$99.5 / 102 \approx 97.5\%$

---

## 3. Focal Loss 详解

### 3.1 数学定义

Focal Loss 在交叉熵损失的基础上添加了一个调制因子：

$$
FL(p_t) = -(1-p_t)^\gamma \log(p_t)
$$

其中：
- $p_t$ 是模型对真实类别的预测概率
- $\gamma$（gamma）是聚焦参数，$\gamma \geq 0$
- 当 $y=1$ 时，$p_t = p$；当 $y=0$ 时，$p_t = 1-p$

**更完整的公式**（包含平衡因子 $\alpha$）：

$$
FL(p_t) = -\alpha_t (1-p_t)^\gamma \log(p_t)
$$

### 3.2 直观理解

Focal Loss 的核心思想：

1. **当样本分类正确且置信度高时**（$p_t$ 接近 1）：
   - $(1-p_t)^\gamma$ 接近 0 → 损失被大幅衰减
   - 易分类样本对总损失的贡献减小

2. **当样本分类错误或置信度低时**（$p_t$ 接近 0）：
   - $(1-p_t)^\gamma$ 接近 1 → 损失几乎不变
   - 难分类样本保持较高的损失权重

```
Focal Loss 调制因子 (1-p)^γ 的曲线：

调制因子
    │
1.0 ┤───────────*──────────────── γ=0（标准CE）
    │         /│
0.8 ┤        / │ γ=1
    │       /  │
0.6 ┤      /   │
    │     /    │
0.4 ┤    /     │ γ=2
    │   /      │
0.2 ┤  /       │
    │ /        │
0.0 ┤*─────────│─────────────────→ pt
    0    0.5    1.0
```

### 3.3 γ 参数的作用

| γ 值 | 效果 |
|------|------|
| γ = 0 | 退化为标准交叉熵 |
| γ = 1 | 适度降低易分类样本权重 |
| γ = 2 | 较强聚焦，难分类样本更受关注 |
| γ > 2 | 极强聚焦，只关注极难样本 |

**实验建议**：论文推荐 $\gamma = 2$ 作为默认选择。

### 3.4 α 参数的作用

$\alpha$ 用于平衡正负样本的重要性：

$$
FL(p_t) = -\alpha_t (1-p_t)^\gamma \log(p_t)
$$

- $\alpha_t \in [0, 1]$ 是类别 $t$ 的权重
- 增大 $\alpha_t$ 可以增加正样本的相对重要性
- 论文推荐 $\alpha = 0.25$（对应正样本）

---

## 4. 公式推导

### 4.1 从交叉熵到 Focal Loss

**标准二分类交叉熵**：

$$
CE(p, y) = \begin{cases} -\log(p) & \text{if } y=1 \\ -\log(1-p) & \text{if } y=0 \end{cases}
$$

使用 $p_t$ 表示：

$$
CE(p_t) = -\log(p_t)
$$

**Focal Loss**：

$$
FL(p_t) = -(1-p_t)^\gamma \log(p_t)
$$

### 4.2 梯度分析

Focal Loss 的梯度：

$$
\frac{\partial FL}{\partial p_t} = -\gamma(1-p_t)^{\gamma-1}\log(p_t)\frac{\partial p_t}{\partial \theta} - (1-p_t)^\gamma \frac{1}{p_t}\frac{\partial p_t}{\partial \theta}
$$

当 $p_t$ 接近 1 时（易分类样本），梯度接近 0；
当 $p_t$ 接近 0 时（难分类样本），梯度保持较大值。

---

## 5. PyTorch 实现

### 5.1 基础实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: 预测概率或 logits（取决于是否使用 sigmoid）
            targets: 真实标签 (0 或 1)
        """
        # 如果输入是 logits，先应用 sigmoid
        if inputs.dim() > 1 and inputs.shape[1] > 1:
            # 多类情况
            probs = F.softmax(inputs, dim=1)
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        else:
            # 二分类情况
            probs = torch.sigmoid(inputs)
            ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            p_t = torch.where(targets == 1, probs, 1 - probs)

        focal_weight = (1 - p_t) ** self.gamma

        loss = self.alpha * focal_weight * ce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
```

### 5.2 更简洁的二分类实现

```python
def focal_loss_bce(logits, targets, gamma=2.0, alpha=0.25):
    """
    二分类 Focal Loss
    """
    # 计算 sigmoid 概率
    probs = torch.sigmoid(logits)

    # 处理数值稳定性
    probs = torch.clamp(probs, 1e-7, 1 - 1e-7)

    # 计算标准 BCE
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

    # p_t 用于选择对应类别的概率
    p_t = torch.where(targets == 1, probs, 1 - probs)

    # Focal 调制因子
    focal_weight = (1 - p_t) ** gamma

    # 平衡因子
    alpha_t = torch.where(targets == 1, alpha, 1 - alpha)

    # 最终损失
    loss = alpha_t * focal_weight * bce

    return loss.mean()

# 测试
logits = torch.tensor([2.0, -1.0, 0.5, -0.3])
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

loss = focal_loss_bce(logits, targets, gamma=2.0, alpha=0.25)
print(f"Focal Loss: {loss.item():.4f}")
```

### 5.3 在目标检测中的应用（RetinaNet）

```python
import torch
import torch.nn as nn

class RetinaNetFocalLoss(nn.Module):
    """
    RetinaNet 使用的 Focal Loss 实现
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions, targets):
        """
        Args:
            predictions: 网络输出 [batch, num_anchors, num_classes]
            targets: 真实标签 [batch, num_anchors]
        """
        num_classes = predictions.shape[-1]

        # 转为一维处理
        predictions = predictions.view(-1, num_classes)
        targets = targets.view(-1)

        # 使用 F.cross_entropy（自动处理 one-hot 编码）
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')

        # 获取目标类别的概率
        probs = F.softmax(predictions, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Focal Loss 调制
        focal_weight = (1 - p_t) ** self.gamma

        # alpha 平衡
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)

        loss = alpha_t * focal_weight * ce_loss

        return loss.mean()

# 示例
batch_size = 4
num_anchors = 100
num_classes = 80

predictions = torch.randn(batch_size, num_anchors, num_classes)
targets = torch.randint(0, num_classes, (batch_size, num_anchors))

criterion = RetinaNetFocalLoss(alpha=0.25, gamma=2.0)
loss = criterion(predictions, targets)
print(f"RetinaNet Focal Loss: {loss.item():.4f}")
```

---

## 6. 其他平衡损失函数

### 6.1 加权交叉熵

通过为不同类别设置不同权重来处理类别不平衡：

```python
# 方法1：手动设置权重
class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, pos_weight):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )

# 正样本权重为 10（假设正样本较少）
pos_weight = torch.tensor([10.0])
criterion = WeightedCrossEntropyLoss(pos_weight)
```

### 6.2 Class-Balanced Loss

Class-Balanced Loss 基于类别有效样本数的倒数来加权：

$$
w_c = \frac{1}{\text{num\_samples\_in\_class\_c} \times \text{beta} + 1}
$$

其中 $\beta$ 是超参数（论文推荐 $\beta=0.9999$）。

```python
def class_balanced_weight(num_samples, num_classes, beta=0.9999):
    """
    计算类别平衡权重
    """
    # 每类的样本数
    effective_num = 1.0 - torch.pow(beta, num_samples.float())
    weights = (1.0 - beta) / effective_num
    return weights

# 示例
num_samples = torch.tensor([100, 1000, 500, 200])  # 各类别样本数
num_classes = 4
weights = class_balanced_weight(num_samples, num_classes)
print(f"平衡权重: {weights.tolist()}")
# 类别0样本少，权重更大
```

### 6.3 难负样本挖掘损失

```python
class HardNegativeMiningLoss(nn.Module):
    """
    只对最难的负样本计算损失
    """
    def __init__(self, neg_pos_ratio=3):
        super().__init__()
        self.neg_pos_ratio = neg_pos_ratio

    def forward(self, logits, targets):
        # 计算所有样本的损失
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

        # 分离正负样本
        pos_mask = targets == 1
        neg_mask = targets == 0

        num_pos = pos_mask.sum()
        num_neg = min(neg_mask.sum(), num_pos * self.neg_pos_ratio)

        # 选择损失最大的负样本
        neg_loss = loss.clone()
        neg_loss[~neg_mask] = 0  # 只保留负样本损失
        neg_loss[pos_mask] = 0    # 排除正样本

        _, neg_indices = neg_loss.topk(int(num_neg))

        # 最终损失 = 正样本损失 + 难负样本损失
        final_loss = (loss[pos_mask].sum() + loss[neg_indices].sum()) / (num_pos + num_neg)

        return final_loss
```

---

## 7. 参数选择指南

### 7.1 Focal Loss 参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| γ (gamma) | 2.0 | 默认值，增大可更聚焦难样本 |
| α (alpha) | 0.25 | 正样本权重，与 γ 配合调整 |

### 7.2 调整策略

**场景 1：极不平衡数据（如 1:1000）**
- 增大 α（如 0.5）
- 增大 γ（如 3.0）

**场景 2：中等不平衡（如 1:100）**
- 使用默认 α=0.25, γ=2.0

**场景 3：轻不平衡（如 1:10）**
- 可使用标准交叉熵或较小的 focal 调制

---

## 8. 小结

1. **Focal Loss 核心思想**：通过 $(1-p_t)^\gamma$ 调制因子，降低易分类样本的权重，使模型更关注难分类样本。

2. **主要应用**：
   - 目标检测（RetinaNet 等）
   - 极度不平衡的分类任务
   - 多标签分类

3. **参数选择**：
   - γ=2.0, α=0.25 是良好的默认值
   - 根据数据不平衡程度调整

4. **与其他方法的关系**：
   - Focal Loss 是加权交叉熵的动态版本
   - 难负样本挖掘与 Focal Loss 有类似效果，但实现方式不同
