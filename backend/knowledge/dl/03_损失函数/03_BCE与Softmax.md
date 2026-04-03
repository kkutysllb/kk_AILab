# Binary Cross-Entropy 与 Softmax

---

## 1. 概述

Binary Cross-Entropy（BCE）损失和 Softmax 函数是二分类及多分类问题中的两个核心概念。BCE 用于衡量二分类问题的预测与真实标签之间的差异，而 Softmax 函数则是将任意实数向量转换为概率分布的标准方法。

---

## 2. Binary Cross-Entropy（BCE）损失

### 2.1 数学定义

Binary Cross-Entropy 损失适用于二分类问题，其定义为：

$$
L_{BCE} = -\frac{1}{n}\sum_{i=1}^{n}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]
$$

其中：
- $y_i \in \{0, 1\}$ 是真实标签
- $\hat{y}_i \in (0, 1)$ 是预测为正类的概率

**更简洁的单样本形式**：

$$
L_{BCE} = -[y \log(\hat{y}) + (1-y)\log(1-\hat{y})]
$$

### 2.2 与 Sigmoid 的关系

BCE 损失通常与 Sigmoid 激活函数配合使用：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Sigmoid 激活
sigmoid = nn.Sigmoid()

# BCE 损失（ logits 输入，自动应用 Sigmoid）
bce_loss = nn.BCEWithLogitsLoss()

# 网络输出（未经 Sigmoid）
logits = torch.tensor([2.0, -1.0, 0.5])

# 方式1：手动 Sigmoid + nn.BCELoss
probs = sigmoid(logits)
manual_bce = nn.BCELoss()(probs, torch.tensor([1.0, 0.0, 1.0]))

# 方式2：直接使用 nn.BCEWithLogitsLoss（更推荐，数值稳定）
target = torch.tensor([1.0, 0.0, 1.0])
loss = bce_loss(logits, target)

print(f"BCE Loss: {loss.item():.4f}")
```

### 2.3 物理意义

BCE 损失的每一项 $-y \log(\hat{y})$ 或 $-(1-y)\log(1-\hat{y})$ 实际上是对应事件的负对数似然：

- 当 $y = 1$ 时：惩罚 $\log(\hat{y})$，即预测越接近 1，损失越小
- 当 $y = 0$ 时：惩罚 $\log(1-\hat{y})$，即预测越接近 0，损失越小

**损失曲线**：

```
损失值
  │
 5 ┤            /
   │          /
 3 ┤        /
   │      /   ← y=1 时
 2 ┤    /
   │  /        ← y=0 时
 1 ┤/
   └─────────────────────→ 预测概率 ŷ
     0   0.25  0.5  0.75  1.0
```

### 2.4 PyTorch 实现

#### 2.4.1 nn.BCELoss

```python
import torch
import torch.nn as nn

# 创建 BCE 损失（需要手动应用 Sigmoid）
criterion = nn.BCELoss()

# 预测概率（必须已在 (0, 1) 范围内）
predictions = torch.tensor([0.9, 0.1, 0.8, 0.2])
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

loss = criterion(predictions, targets)
print(f"BCE Loss: {loss.item():.4f}")

# 手动验证
manual_loss = -(targets * torch.log(predictions) + (1 - targets) * torch.log(1 - predictions)).mean()
print(f"Manual BCE: {manual_loss.item():.4f}")
```

#### 2.4.2 nn.BCEWithLogitsLoss（推荐）

```python
# BCEWithLogitsLoss 组合了 Sigmoid 和 BCE，数值更稳定
criterion = nn.BCEWithLogitsLoss()

# 网络原始输出（logits）
logits = torch.tensor([2.0, -1.0, 1.5, -0.5])
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

loss = criterion(logits, targets)
print(f"BCEWithLogits Loss: {loss.item():.4f}")

# 等价于：
probs = torch.sigmoid(logits)
loss_manual = nn.BCELoss()(probs, targets)
print(f"Manual BCE: {loss_manual.item():.4f}")
```

---

## 3. Softmax 函数

### 3.1 数学定义

Softmax 函数将一个 $K$ 维实数向量转换为 $K$ 维概率分布：

$$
\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}
$$

输出满足：
- $\sum_{i} \text{Softmax}(z_i) = 1$
- $\text{Softmax}(z_i) > 0$

### 3.2 与 Sigmoid 的关系

Softmax 是 Sigmoid 在多分类问题上的推广：

- **二分类 Softmax**：
  $$
  \text{Softmax}(z_1, z_2) = \left(\frac{e^{z_1}}{e^{z_1}+e^{z_2}}, \frac{e^{z_2}}{e^{z_1}+e^{z_2}}\right) = (\sigma(z_1 - z_2), \sigma(z_2 - z_1))
  $$

- **Sigmoid**：
  $$
  \sigma(z) = \frac{e^z}{e^z + 1} = \frac{1}{1 + e^{-z}}
  $$

当 $K=2$ 时，Softmax 等价于 Sigmoid（相对某个基准）。

### 3.3 PyTorch 实现

```python
import torch
import torch.nn.functional as F

# Softmax 操作
logits = torch.tensor([2.0, 1.0, 0.1])

# dim=0：对第一个维度 softmax（通常用于分类）
probs = F.softmax(logits, dim=0)
print(f"概率: {probs.tolist()}")
print(f"概率之和: {probs.sum().item()}")  # 1.0

# 等价于手动计算
exp_logits = torch.exp(logits)
manual_probs = exp_logits / exp_logits.sum()
print(f"手动计算: {manual_probs.tolist()}")
```

---

## 4. 数值稳定性问题

### 4.1 指数溢出

Softmax 计算涉及指数运算 $e^{z_i}$，当 $z_i$ 很大时会导致数值溢出。

**问题示例**：

```python
logits = torch.tensor([1000.0, 1001.0, 1002.0])
probs = F.softmax(logits, dim=0)
print(probs)  # tensor([nan, nan, nan])
```

### 4.2 稳定化技巧

**标准技巧：减去最大值**

$$
\text{Softmax}(z_i) = \frac{e^{z_i - \max(z)}}{\sum_{j} e^{z_j - \max(z)}}
$$

```python
def stable_softmax(logits):
    # 减去最大值避免溢出
    shifted = logits - logits.max()
    exp_shifted = torch.exp(shifted)
    return exp_shifted / exp_shifted.sum()

logits = torch.tensor([1000.0, 1001.0, 1002.0])
probs = stable_softmax(logits)
print(f"稳定化 Softmax: {probs.tolist()}")
# 稳定化 Softmax: [0.0901, 0.2447, 0.6652]
```

**PyTorch 的 log_softmax**

PyTorch 提供的 `F.log_softmax` 已经内置了稳定化处理：

```python
logits = torch.tensor([1000.0, 1001.0, 1002.0])
log_probs = F.log_softmax(logits, dim=0)
print(f"Log Softmax: {log_probs.tolist()}")

# 验证：log_softmax = log(softmax)
print(f"验证: {torch.log(F.softmax(logits, dim=0)).tolist()}")
```

---

## 5. Sigmoid + BCE vs Softmax + Cross-Entropy

### 5.1 对比表

| 特性 | Sigmoid + BCE | Softmax + CE |
|------|--------------|--------------|
| 适用场景 | 二分类、多标签分类 | 多分类（互斥） |
| 输出层 | 多个 Sigmoid（独立） | 一个 Softmax（归一化） |
| 概率约束 | 各输出独立 | 所有输出和为 1 |
| 类别关系 | 可重叠 | 互斥 |

### 5.2 多标签 vs 多分类

**多分类（Softmax + Cross-Entropy）**：
- 每个样本只属于一个类别
- 概率分布和为 1
- 示例：图片分类（猫、狗、鸟）

**多标签分类（Sigmoid + BCE）**：
- 每个样本可以属于多个类别
- 各概率独立，不要求和为 1
- 示例：图片标注（包含：猫、白色、毛茸茸）

```
多分类概率（和为1）：
[0.7, 0.2, 0.1]  ← 70%是猫，20%是狗，10%是鸟

多标签概率（独立）：
[0.9, 0.3, 0.8]  ← 90%是猫，30%是狗，80%是白色
```

---

## 6. 组合使用示例

### 6.1 多标签分类网络

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiLabelClassifier(nn.Module):
    def __init__(self, input_size, num_labels):
        super().__init__()
        self.fc = nn.Linear(input_size, num_labels)
        # 不需要 Sigmoid，BCELossWithLogitsLoss 会处理

    def forward(self, x):
        return self.fc(x)

# 损失函数
criterion = nn.BCEWithLogitsLoss()

# 模型
model = MultiLabelClassifier(input_size=784, num_labels=10)

# 数据
x = torch.randn(32, 784)  # 32个样本
y = torch.randn(32, 10).clamp(0, 1)  # 多标签目标（0或1）

# 前向传播
logits = model(x)
loss = criterion(logits, y)

print(f"多标签 BCE Loss: {loss.item():.4f}")

# 预测时应用 Sigmoid
with torch.no_grad():
    probs = torch.sigmoid(logits)
    predictions = (probs > 0.5).float()
    print(f"预测结果形状: {predictions.shape}")
```

### 6.2 多分类网络

```python
import torch
import torch.nn as nn

class MultiClassClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
            # 不需要 Softmax，CrossEntropyLoss 会处理
        )

    def forward(self, x):
        return self.fc(x)

# 损失函数
criterion = nn.CrossEntropyLoss()

# 模型
model = MultiClassClassifier(input_size=784, num_classes=10)

# 数据
x = torch.randn(32, 784)
y = torch.randint(0, 10, (32,))  # 单标签目标（类别索引）

# 前向传播
logits = model(x)
loss = criterion(logits, y)

print(f"多分类 Cross-Entropy Loss: {loss.item():.4f}")

# 预测
with torch.no_grad():
    probs = F.softmax(logits, dim=1)
    predicted_classes = probs.argmax(dim=1)
    print(f"预测类别: {predicted_classes.tolist()}")
```

---

## 7. 常见问题与解决方案

### 7.1 BCE 损失中的 log(0) 问题

当预测概率恰好为 0 或 1 时，$\log(0)$ 会导致损失变为无穷大。

**解决方案**：

```python
# 方法1：clamp 限制范围
predictions = torch.clamp(predictions, min=1e-7, max=1-1e-7)

# 方法2：使用 BCEWithLogitsLoss（内置稳定化）
criterion = nn.BCEWithLogitsLoss()
# logits 不需要预先 Sigmoid，所以不会有 log(0) 问题
```

### 7.2 类别不平衡问题

```python
# 使用 pos_weight 处理类别不平衡
# 假设正样本很少（比例为 1:100）
pos_weight = torch.tensor([100.0])  # 减少负样本权重
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

### 7.3 训练不稳定

```python
# 检查输入范围
print(f"预测概率范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
# 确保在 (0, 1) 范围内

# 使用梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

---

## 8. 小结

1. **Binary Cross-Entropy**：
   - 用于二分类和多标签分类
   - 与 Sigmoid 激活配合使用
   - 使用 `BCEWithLogitsLoss` 更数值稳定

2. **Softmax 函数**：
   - 用于多分类（互斥）问题
   - 将向量转换为概率分布
   - 减去最大值是避免数值溢出的关键技巧

3. **选择指南**：
   - 单标签多分类 → Softmax + Cross-Entropy
   - 多标签分类 → Sigmoid + BCE
   - 回归 → MSE
