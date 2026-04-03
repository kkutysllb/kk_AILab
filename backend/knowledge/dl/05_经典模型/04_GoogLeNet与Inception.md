# GoogLeNet 与 Inception

---

## 1. 概述

GoogLeNet 由 Google 团队于 2014 年提出，并在当年的 ImageNet 挑战赛中获得分类任务第一名。GoogLeNet 的核心创新是 **Inception 模块**，通过在同一层级并行使用多种尺寸的卷积核（1×1、3×3、5×5）和池化路径，高效地捕捉不同尺度的特征。

GoogLeNet 仅有 **500 万参数**，是 AlexNet 的 1/12、VGG-16 的 1/27，却在 ImageNet 上取得了更好的效果。这种效率提升主要归功于 **1×1 卷积核的维度 reduction** 技术。

---

## 2. Inception 模块设计

### 2.1 核心思想

Inception 模块的核心设计理念是**多尺度特征融合**。传统的 CNN 在同一层级只使用一种尺寸的卷积核，而 Inception 模块并行使用多种尺寸的卷积核来捕获不同尺度的特征：

```
Inception 模块输入
    ├──→ 1×1 卷积 ──────────────────→│
    ├──→ 1×1 → 3×3 卷积 ─────────────→│ → 拼接
    ├──→ 1×1 → 5×5 卷积 ─────────────→│
    └──→ 3×3 最大池化 → 1×1 卷积 ────→│
                                          ↓
                                    Inception 模块输出
```

### 2.2 朴素 Inception 模块

最原始的 Inception 模块（Naive Inception）直接在输入上并行应用不同尺寸的卷积和池化：

```python
class NaiveInception(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 1×1 卷积分支
        self.branch1x1 = nn.Conv2d(in_channels, 16, kernel_size=1)

        # 3×3 卷积分支
        self.branch3x3 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)

        # 5×5 卷积分支
        self.branch5x5 = nn.Conv2d(in_channels, 16, kernel_size=5, padding=2)

        # 池化分支
        self.branchpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branchpool = self.branchpool(x)

        # 在通道维度拼接
        outputs = torch.cat([branch1x1, branch3x3, branch5x5, branchpool], dim=1)
        return outputs
```

### 2.3 维度 reduction（瓶颈层）

朴素 Inception 存在一个严重问题：**5×5 卷积的计算量过大**。

对于输入通道数为 512、输出通道数为 256 的情况：

$$
\text{5×5 卷积计算量} = H \times W \times 512 \times 256 \times 5 \times 5
$$

GoogLeNet 引入了 **1×1 卷积作为瓶颈层** 来减少维度：

```python
class InceptionWithBottleneck(nn.Module):
    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3, ch5x5red, ch5x5, pool_proj):
        super().__init__()

        # 1×1 卷积分支
        self.branch1x1 = nn.Conv2d(in_channels, ch1x1, kernel_size=1)

        # 1×1 瓶颈 + 3×3 卷积
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, ch3x3red, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3x3red, ch3x3, kernel_size=3, padding=1),
        )

        # 1×1 瓶颈 + 5×5 卷积
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, ch5x5red, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch5x5red, ch5x5, kernel_size=5, padding=2),
        )

        # 池化 + 1×1 投影
        self.branchpool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
        )

    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branchpool = self.branchpool(x)

        outputs = torch.cat([branch1x1, branch3x3, branch5x5, branchpool], dim=1)
        return outputs
```

### 2.4 瓶颈层计算量分析

以 5×5 分支为例，对比有无瓶颈的计算量：

```python
# 假设输入: 28×28×192，输出: 28×28×32

# 无瓶颈直接 5×5:
# 计算量 = 28 × 28 × 192 × 32 × 5 × 5 = 120M

# 有瓶颈 (192 -> 16 -> 32):
# 1×1: 28 × 28 × 192 × 16 = 24M
# 5×5: 28 × 28 × 16 × 32 × 5 × 5 = 10M
# 总计: 34M (减少 72%)
```

---

## 3. GoogLeNet 架构详解

### 3.1 网络结构总览

```
输入层 (224×224×3)
    ↓
Stem Block (3×3 conv + 2×2 pool)
    ↓
Inception 模块堆叠 (9个模块)
    ↓
辅助分类器 (Auxiliary Classifiers) × 2
    ↓
全局平均池化
    ↓
Dropout
    ↓
FC (1000类分类)
    ↓
输出层 (Softmax)
```

### 3.2 完整 PyTorch 实现

```python
class GoogLeNet(nn.Module):
    """GoogLeNet (Inception v1)"""
    def __init__(self, num_classes=1000, aux_logits=True):
        super(GoogLeNet, self).__init__()
        self.aux_logits = aux_logits

        # Stem Block
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.LocalResponseNorm(5, alpha=0.0001, beta=0.75),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(5, alpha=0.0001, beta=0.75),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Inception 模块
        self.inception3a = InceptionWithBottleneck(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionWithBottleneck(256, 128, 128, 192, 32, 96, 64)

        self.inception4a = InceptionWithBottleneck(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionWithBottleneck(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionWithBottleneck(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionWithBottleneck(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionWithBottleneck(528, 256, 160, 320, 32, 128, 128)

        self.inception5a = InceptionWithBottleneck(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionWithBottleneck(832, 384, 192, 384, 48, 128, 128)

        # 辅助分类器
        self.aux1 = AuxiliaryClassifier(512, num_classes)
        self.aux2 = AuxiliaryClassifier(528, num_classes)

        # 分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Stem
        x = self.stem(x)

        # Inception 3a-3b
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(x)

        # Inception 4a-4e
        x = self.inception4a(x)

        # 辅助分类器 1
        aux1 = None
        if self.aux_logits and self.training:
            aux1 = self.aux1(x)

        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)

        # 辅助分类器 2
        aux2 = None
        if self.aux_logits and self.training:
            aux2 = self.aux2(x)

        x = self.inception4e(x)
        x = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)(x)

        # Inception 5a-5b
        x = self.inception5a(x)
        x = self.inception5b(x)

        # 分类
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)

        if self.aux_logits and self.training:
            return x, aux1, aux2
        return x
```

### 3.3 辅助分类器

GoogLeNet 引入了两个 **辅助分类器（Auxiliary Classifiers）**，位于网络的中深层：

```python
class AuxiliaryClassifier(nn.Module):
    """辅助分类器 - 缓解梯度消失"""
    def __init__(self, in_channels, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=3),
            nn.Conv2d(in_channels, 128, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.7),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

**辅助分类器的作用**：
- 提供额外的梯度信号，帮助深层网络训练
- 训练时使用，推理时移除
- 损失函数：$L = L_{main} + 0.3 \times L_{aux1} + 0.3 \times L_{aux2}$

---

## 4. Inception 模块进化

### 4.1 Inception v1 (GoogLeNet)

即上面介绍的原始设计，使用并行 1×1、3×3、5×5 卷积和池化。

### 4.2 Inception v2-v3 (2015)

**关键改进**：
- 5×5 卷积替换为两个 3×3 卷积（更高效）
- 引入 BN（Batch Normalization）
- 分解卷积（Factorized Convolutions）

```python
# Inception v2: 用两个 3x3 替代 5x5
class InceptionV2(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 5x5 -> 3x3 + 3x3
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
        )
```

### 4.3 Inception v4 (2016)

**关键改进**：
- 统一了 Stem 模块设计
- 引入残差连接（Inception-ResNet）
- 更复杂的模块组合

---

## 5. 参数效率分析

### 5.1 GoogLeNet vs AlexNet vs VGG

| 模型 | 参数量 | Top-5 错误率 |
|------|--------|-------------|
| AlexNet | 60M | 16.4% |
| VGG-16 | 138M | 7.3% |
| GoogLeNet | **5M** | **6.7%** |

GoogLeNet 用 **1/12 的参数量**取得了更好的效果。

### 5.2 计算效率对比

```python
# GoogLeNet 各模块参数量分布

# 3×3 卷积: 2.5M (50%)
# 1×1 卷积: 1.5M (30%)
# 全连接: 1M (20%)
# 5×5 卷积: 0 (已被分解)

# 对比 VGG-16:
# 3×3 卷积: 124M (90%)
# 全连接: 124M (10%)
```

---

## 6. 小结

GoogLeNet 的 Inception 模块是神经网络设计史上的重要创新：

**核心贡献**：
- **多尺度并行特征提取**：1×1、3×3、5×5 卷积并行捕获不同尺度特征
- **1×1 瓶颈层**：大幅降低维度，减少计算量
- **辅助分类器**：帮助深层网络训练
- **全局平均池化**：替代全连接层，减少参数量

**设计哲学**：
- "Bigger is not better" - 追求效率而非简单堆叠参数
- 稀疏连接替代全连接（受生物神经网络启发）
- 多尺度特征融合

**深远影响**：
- 启发了后续 Xception、MobileNet 等高效架构
- Inception 模块成为注意力机制的先驱
- 证明了精心设计的"窄"网络可以优于"宽"网络
