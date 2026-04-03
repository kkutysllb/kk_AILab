# 对比损失 Contrastive Loss

---

## 1. 概述

对比损失（Contrastive Loss）是度量学习（Metric Learning）中的核心损失函数，主要用于学习样本之间的相似性。与分类损失不同，对比损失不直接预测类别标签，而是学习样本在特征空间中的嵌入表示，使得相似样本的距离更近，不相似样本的距离更远。

对比损失广泛应用于人脸验证、图像检索、聚类等任务。

---

## 2. Siamese 网络

### 2.1 网络结构

Siamese 网络（孪生网络）是对比损失的经典应用框架，由两个共享权重的网络分支组成：

```
                ┌─────────────┐
    输入1 ──────→│  Shared     │──┐
                │  Encoder    │  │
                └─────────────┘  │    ┌────────────┐
                               ──┼───→│  Distance  │──→ Loss
                ┌─────────────┐  │    │   Layer    │
    输入2 ──────→│  Shared     │──┘    └────────────┘
                │  Encoder    │
                └─────────────┘
```

**核心思想**：两个输入通过相同的编码器提取特征，然后在特征空间比较相似性。

### 2.2 工作流程

1. **编码阶段**：两个输入分别通过相同的编码器得到特征向量 $f_1$ 和 $f_2$
2. **距离计算**：计算两个特征向量之间的距离 $d = \|f_1 - f_2\|$
3. **损失计算**：根据标签（相似/不相似）计算对比损失

### 2.3 PyTorch 实现

```python
import torch
import torch.nn as nn

class SiameseNetwork(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder  # 共享编码器

    def forward(self, x1, x2):
        # 两个输入分别编码
        f1 = self.encoder(x1)
        f2 = self.encoder(x2)

        # 计算欧氏距离
        distance = torch.norm(f1 - f2, dim=1)
        return f1, f2, distance

# 示例编码器
class SimpleEncoder(nn.Module):
    def __init__(self, input_dim=784, embedding_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)

# 创建 Siamese 网络
encoder = SimpleEncoder()
model = SiameseNetwork(encoder)

# 测试
x1 = torch.randn(32, 784)
x2 = torch.randn(32, 784)
f1, f2, distance = model(x1, x2)

print(f"特征1形状: {f1.shape}")     # [32, 128]
print(f"特征2形状: {f2.shape}")     # [32, 128]
print(f"距离形状: {distance.shape}") # [32]
```

---

## 3. 对比损失详解

### 3.1 数学定义

经典的对比损失函数定义为：

$$
L = \frac{1}{2}y \cdot d^2 + \frac{1}{2}(1-y) \cdot \max(0, margin - d)^2
$$

其中：
- $y \in \{0, 1\}$ 是标签，$y=1$ 表示相似样本，$y=0$ 表示不相似样本
- $d = \|f_1 - f_2\|$ 是两个特征向量之间的欧氏距离
- $margin$ 是间隔阈值（通常设为 1.0 或 2.0）

**损失分解**：

| 情况 | 标签 | 损失项 | 物理含义 |
|------|------|--------|----------|
| 相似样本 | $y=1$ | $\frac{1}{2}d^2$ | 推动相似样本靠近（距离越小越好） |
| 不相似样本 | $y=0$ | $\frac{1}{2}\max(0, margin-d)^2$ | 拉开不相似样本（距离大于 margin） |

### 3.2 直观理解

```
特征空间示意图：

    f1                      f2
      ●───────●             ●  ● f4
      │  d    │           ↕   ↕
      │       │           不相似（y=0）
      ●───────●           距离应 > margin
      f3

损失 = y * d²/2 + (1-y) * max(0, margin-d)²/2

- 相似对：d²/2（希望 d → 0）
- 不相似对：max(0, margin-d)²/2（希望 d > margin）
```

### 3.3 margin 的作用

- **margin 过小**：模型容易将所有样本都判断为相似，区分度低
- **margin 过大**：损失总是为 0（因为 $\max(0, margin-d)$ 始终为正），无法学习
- **典型值**：margin = 1.0 或 2.0

---

## 4. Triplet Loss（三元组损失）

### 4.1 基本思想

Triplet Loss 是对比损失的扩展，使用三元组（Anchor, Positive, Negative）进行学习：

- **Anchor (a)**：基准样本
- **Positive (p)**：与 Anchor 同一类的样本
- **Negative (n)**：与 Anchor 不同类的样本

**目标**：使 Anchor 与 Positive 的距离小于 Anchor 与 Negative 的距离。

### 4.2 数学定义

$$
L = \sum_{a,p,n}[d(a,p)^2 - d(a,n)^2 + \alpha]_{+}
$$

或写成：

$$
L = \sum_{a,p,n} \max(0,\|f_a - f_p\|^2 - \|f_a - f_n\|^2 + \alpha)
$$

其中 $\alpha$ 是 margin（间隔）。

### 4.3 PyTorch 实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: Anchor 样本特征 [batch_size, embedding_dim]
            positive: Positive 样本特征 [batch_size, embedding_dim]
            negative: Negative 样本特征 [batch_size, embedding_dim]
        """
        # 计算两两距离
        d_ap = torch.norm(anchor - positive, dim=1)
        d_an = torch.norm(anchor - negative, dim=1)

        # Triplet Loss
        loss = F.relu(d_ap.pow(2) - d_an.pow(2) + self.margin)

        return loss.mean()

# 测试
batch_size = 4
embedding_dim = 128

anchor = torch.randn(batch_size, embedding_dim)
positive = torch.randn(batch_size, embedding_dim)  # 相似样本
negative = torch.randn(batch_size, embedding_dim)  # 不相似样本

criterion = TripletLoss(margin=1.0)
loss = criterion(anchor, positive, negative)
print(f"Triplet Loss: {loss.item():.4f}")
```

### 4.4 Triplet 选择策略

| 策略 | 说明 | 优缺点 |
|------|------|--------|
| **随机选择** | 随机选择 Positive 和 Negative | 简单，但训练效率低 |
| **Hard Triplet** | 选择与 Anchor 距离最远的正样本和最近的负样本 | 效果好，但计算开销大 |
| **Semi-Hard Triplet** | 选择 $d(a,n) > d(a,p)$ 但 $d(a,n) < d(a,p) + \alpha$ 的负样本 | 平衡效率和效果 |

```python
def select_hard_triplets(embeddings, labels):
    """
    选择 Hard Triplets
    """
    batch_size = embeddings.shape[0]
    dists = torch.norm(embeddings.unsqueeze(1) - embeddings.unsqueeze(0), dim=2)

    loss = 0
    count = 0

    for i in range(batch_size):
        # 同一类的样本
        same_label = labels == labels[i]
        same_label[i] = False  # 排除自己

        # 不同类的样本
        diff_label = labels != labels[i]

        if same_label.sum() == 0 or diff_label.sum() == 0:
            continue

        # 最远的正样本
        d_ap_max, _ = dists[i, same_label].max(dim=0)

        # 最近的负样本
        d_an_min, _ = dists[i, diff_label].min(dim=0)

        # 计算 triplet loss
        triplet_loss = F.relu(d_ap_max.pow(2) - d_an_min.pow(2) + 0.5)
        loss += triplet_loss
        count += 1

    return loss / max(count, 1)
```

---

## 5. 应用场景

### 5.1 人脸验证

**FaceNet** 是最著名的人脸验证模型，使用 Triplet Loss 学习人脸嵌入：

```python
class FaceVerificationLoss(nn.Module):
    """
    用于人脸验证的对比损失
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings1, embeddings2, is_same):
        """
        Args:
            embeddings1: 人脸1的嵌入 [batch_size, embedding_dim]
            embeddings2: 人脸2的嵌入 [batch_size, embedding_dim]
            is_same: 是否同一人 [batch_size]
        """
        distances = torch.norm(embeddings1 - embeddings2, dim=1)

        # 对比损失
        losses = torch.where(
            is_same,
            0.5 * distances.pow(2),                              # 相似对
            0.5 * F.relu(self.margin - distances).pow(2)          # 不相似对
        )

        return losses.mean()

# 测试
embeddings1 = torch.randn(32, 128)
embeddings2 = torch.randn(32, 128)
is_same = torch.randint(0, 2, (32,)).float()

criterion = FaceVerificationLoss(margin=1.0)
loss = criterion(embeddings1, embeddings2, is_same)
print(f"人脸验证损失: {loss.item():.4f}")
```

### 5.2 图像检索

```python
class ImageRetrievalLoss(nn.Module):
    """
    用于图像检索的损失
    """
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, query_embeddings, positive_embeddings, negative_embeddings):
        """
        Args:
            query_embeddings: 查询图像嵌入
            positive_embeddings: 相关图像嵌入
            negative_embeddings: 不相关图像嵌入
        """
        d_qp = torch.norm(query_embeddings - positive_embeddings, dim=1)
        d_qn = torch.norm(query_embeddings - negative_embeddings, dim=1)

        # 让 d_qp < d_qn
        loss = F.relu(d_qp.pow(2) - d_qn.pow(2) + self.margin)
        return loss.mean()
```

### 5.3 度量学习完整示例

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

class EmbeddingNetwork(nn.Module):
    """用于度量学习的嵌入网络"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.features(x)

class ContrastiveLoss(nn.Module):
    """对比损失"""
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, label):
        """
        Args:
            embedding1: 样本1的嵌入
            embedding2: 样本2的嵌入
            label: 1表示相似，0表示不相似
        """
        distance = torch.norm(embedding1 - embedding2, dim=1)
        losses = label * distance.pow(2) / 2 + (1 - label) * F.relu(self.margin - distance).pow(2) / 2
        return losses.mean()

# 创建模型和损失
model = EmbeddingNetwork()
criterion = ContrastiveLoss(margin=1.0)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练（模拟）
for epoch in range(10):
    model.train()
    total_loss = 0

    # 模拟数据
    x1 = torch.randn(32, 1, 28, 28)
    x2 = torch.randn(32, 1, 28, 28)
    is_same = torch.randint(0, 2, (32,)).float()

    # 前向传播
    emb1 = model(x1)
    emb2 = model(x2)
    loss = criterion(emb1, emb2, is_same)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

    print(f"Epoch [{epoch+1}/10], Loss: {total_loss:.4f}")
```

---

## 6. 归一化与温度参数

### 6.1 特征归一化

为了获得更好的度量学习效果，通常对嵌入向量进行 L2 归一化：

```python
class NormalizedEmbedding(nn.Module):
    def __init__(self, base_encoder):
        super().__init__()
        self.encoder = base_encoder

    def forward(self, x):
        embedding = self.encoder(x)
        # L2 归一化
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding
```

### 6.2 余弦相似度版本

```python
class CosineContrastiveLoss(nn.Module):
    """
    使用余弦相似度的对比损失
    """
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin

    def forward(self, embedding1, embedding2, label):
        # 归一化
        e1 = F.normalize(embedding1, p=2, dim=1)
        e2 = F.normalize(embedding2, p=2, dim=1)

        # 余弦相似度
        cosine_sim = (e1 * e2).sum(dim=1)

        # 转换为距离
        distance = 1 - cosine_sim

        losses = label * distance.pow(2) / 2 + (1 - label) * F.relu(self.margin - distance).pow(2) / 2
        return losses.mean()
```

---

## 7. 小结

1. **对比损失核心思想**：学习特征嵌入，使得相似样本靠近，不相似样本远离。

2. **Siamese 网络**：经典的度量学习框架，使用共享编码器处理两个输入。

3. **Triplet Loss**：使用三元组 (Anchor, Positive, Negative) 进行学习，比成对对比损失更高效。

4. **主要应用**：
   - 人脸验证与识别
   - 图像检索
   - 聚类分析
   - 签名验证

5. **实践要点**：
   - 特征归一化有助于稳定训练
   - Hard Triplet 选择策略可提升效果
   - margin 参数需要根据数据调整
