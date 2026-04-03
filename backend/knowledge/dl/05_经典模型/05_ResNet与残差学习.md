# ResNet 与残差学习

---

## 1. 概述

ResNet（Residual Network）由何恺明、张祥雨、任少卿、孙剑于 2015 年提出，是深度学习史上最重要的里程碑之一。ResNet 在 ImageNet 挑战赛中获得了分类、检测、定位等多项任务的冠军，其残差学习（Residual Learning）思想解决了深层网络训练的核心难题。

ResNet 的核心洞察是：**让网络学习残差映射，而非直接学习底层映射**。通过引入"捷径连接"（Skip Connection），ResNet 成功训练了超过 1000 层的深度网络，将网络深度从几十层推进到上百层。

---

## 2. 退化问题与残差学习

### 2.1 退化问题（Degradation Problem）

传统观点认为：网络越深，性能越好。但何恺明等人在实验中发现了一个反常现象：

```
20层网络  ──────────────────→ 训练误差 4.2%
56层网络  ──────────────────→ 训练误差 7.0%  ❌ 更差！
```

56 层网络在训练集上的误差反而更高，这不是过拟合，而是**退化问题**。退化说明：

- 深层网络更难优化
- 简单地堆叠层数不一定能学习到更好的表示

### 2.2 残差学习的核心思想

假设底层映射为 $H(x)$，残差学习的思想是让网络学习残差 $F(x) = H(x) - x$：

$$
H(x) = F(x) + x
$$

其中：
- $x$ 是输入（也是捷径连接的输入）
- $F(x)$ 是学到的残差映射
- $H(x)$ 是期望的底层映射

**核心洞察**：如果底层映射接近恒等映射，那么学习 $F(x) \approx 0$ 比学习 $H(x) \approx x$ 更容易。

### 2.3 残差块结构

```
输入 x
    ├──→ 捷径连接 ─────────────→┐
    ↓                           ↓
Conv3×3 + BN + ReLU             │
Conv3×3 + BN                   │
    ↓                           │
ReLU ─────────────────────────→+→ ReLU → 输出
    ↑
    F(x)
```

```python
class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = downsample
        self.shortcut = nn.Sequential()

        # 如果输入输出尺寸不一致，用 1×1 卷积调整
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                         kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity  # 捷径连接
        out = self.relu(out)

        return out
```

---

## 3. ResNet 架构详解

### 3.1 ResNet 变体

| 模型 | 深度 | 50-layer block | Top-5 错误率 |
|------|------|----------------|-------------|
| ResNet-18 | 18 | 2层 | 4.0% |
| ResNet-34 | 34 | 3层 | 3.6% |
| ResNet-50 | 50 | **瓶颈设计** | 3.1% |
| ResNet-101 | 101 | 瓶颈设计 | 3.0% |
| ResNet-152 | 152 | 瓶颈设计 | 2.9% |

### 3.2 瓶颈设计（Bottleneck）

ResNet-50 及更深网络使用**瓶颈设计**来提高效率：

```
标准残差块 (2层):
Conv3×3 → Conv3×3

瓶颈残差块 (3层):
Conv1×1(降维) → Conv3×3 → Conv1×1(升维)
```

```python
class BottleneckBlock(nn.Module):
    """瓶颈残差块"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()

        # 1×1 降维
        self.conv1 = nn.Conv2d(in_channels, out_channels//4,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels//4)

        # 3×3 特征提取
        self.conv2 = nn.Conv2d(out_channels//4, out_channels//4,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels//4)

        # 1×1 升维
        self.conv3 = nn.Conv2d(out_channels//4, out_channels,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out
```

**瓶颈设计的优势**：
- 参数量：$1×1×256×64 + 3×3×64×64 + 1×1×64×256 = 70K$（vs 标准 3×3×256×256 = 590K）
- 计算量减少约 8 倍

### 3.3 ResNet-50 完整结构

```
输入层 (224×224×3)
    ↓
Conv1 (7×7, 64, stride=2)
    ↓
MaxPool (3×3, stride=2)
    ↓
Conv2_x (3 个瓶颈块, 64 通道)
    ↓
Conv3_x (4 个瓶颈块, 128 通道)
    ↓
Conv4_x (6 个瓶颈块, 256 通道)
    ↓
Conv5_x (3 个瓶颈块, 512 通道)
    ↓
AvgPool (全局平均池化)
    ↓
FC (1000 类)
    ↓
Softmax
```

---

## 4. 残差连接的作用机制

### 4.1 梯度流分析

残差连接为梯度提供了直接的反向传播路径：

**无残差连接**：
$$
\frac{\partial L}{\partial x_n} = \frac{\partial L}{\partial x_{n+1}} \cdot \frac{\partial x_{n+1}}{\partial x_n}
$$

**有残差连接**：
$$
\frac{\partial L}{\partial x_n} = \frac{\partial L}{\partial x_{n+1}} \cdot \left(\frac{\partial F}{\partial x_n} + 1\right)
$$

"+" 号保证了即使梯度在链中衰减，恒等路径仍能传递梯度。

### 4.2 特征对比

```python
# 对比 ResNet 和普通网络的特征分布
def analyze_features(model, input_tensor):
    model.eval()

    # 普通卷积层
    x = input_tensor
    for name, layer in list(model.named_children())[:5]:
        x = layer(x)
        print(f"{name}: mean={x.mean():.4f}, std={x.std():.4f}, min={x.min():.4f}, max={x.max():.4f}")

# ResNet 的特征在深层仍保持稳定的分布
# 普通网络在深层会出现梯度消失/爆炸
```

---

## 5. ResNet PyTorch 实现

### 5.1 完整 ResNet-50 实现

```python
class ResNet50(nn.Module):
    """ResNet-50 卷积神经网络"""
    def __init__(self, num_classes=1000):
        super(ResNet50, self).__init__()

        # Stem 层
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Conv2_x: 56×56 → 56×56
        self.layer2 = self._make_layer(64, 128, 3, stride=1)

        # Conv3_x: 56×56 → 28×28
        self.layer3 = self._make_layer(128, 256, 4, stride=2)

        # Conv4_x: 28×28 → 14×14
        self.layer4 = self._make_layer(256, 512, 6, stride=2)

        # Conv5_x: 14×14 → 7×7
        self.layer5 = self._make_layer(512, 1024, 3, stride=2)

        # 分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []

        # 第一个块可能需要降维
        layers.append(BottleneckBlock(in_channels, out_channels, stride))

        # 后续块尺寸不变
        for _ in range(1, blocks):
            layers.append(BottleneckBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
```

### 5.2 使用预训练模型

```python
import torchvision.models as models

# 加载预训练 ResNet-50
resnet = models.resnet50(pretrained=True)

# 修改最后的分类层
resnet.fc = nn.Linear(512, num_classes)

# 可选：冻结前面层
for param in resnet.parameters():
    param.requires_grad = False
resnet.fc.weight.requires_grad = True
resnet.fc.bias.requires_grad = True
```

### 5.3 更深网络的配置

```python
def resnet152(num_classes=1000):
    """ResNet-152 配置"""
    return ResNet(
        [3, 8, 36, 3],  # [3, 8, 36, 3] 对应 [Conv2, Conv3, Conv4, Conv5] 块数
        num_classes
    )
```

---

## 6. ResNet 的影响与变体

### 6.1 ResNet 的核心贡献

| 贡献 | 影响 |
|------|------|
| 残差学习 | 解决了深层网络训练难题 |
| 捷径连接 | 改善梯度流 |
| 瓶颈设计 | 提高计算效率 |
| 恒等映射 | 简化网络学习目标 |

### 6.2 后续发展

**ResNeXt (2017)**：
- 引入"基数"（Cardinality）概念
- 分组卷积增强特征提取能力

**DenseNet (2017)**：
- 将残差连接扩展为密集连接
- 每层接收所有前面层的特征

**Wide ResNet (2016)**：
- 增加通道数，减少深度
- 不同的效率-性能权衡

### 6.3 迁移学习应用

```python
# ResNet 特征提取用于图像检索
class ImageRetrievalModel(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        resnet = models.resnet50(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.embedding = nn.Linear(2048, embedding_dim)
        self.l2_norm = L2Norm()

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.embedding(x)
        x = self.l2_norm(x)
        return x
```

---

## 7. 小结

ResNet 是深度学习史上的重大突破，其残差学习思想影响了几乎所有后续架构：

**核心创新**：
- **残差映射**：让网络学习 $F(x) = H(x) - x$ 而非直接学习 $H(x)$
- **捷径连接**：提供梯度的直接反向传播路径
- **恒等映射**：简化优化过程

**关键洞察**：
- 退化问题不是因为过拟合，而是因为深层网络难以优化
- 恒等连接是最容易学习的映射
- 残差连接使训练上千层网络成为可能

**深远影响**：
- 残差连接成为现代深度学习的基本组件
- 启发了 DenseNet、SENet 等众多变体
- 证明了"深度+短路"是提升网络性能的有效策略

ResNet 证明了：**更深的网络可以通过残差学习有效训练**，这标志着深度学习在计算机视觉领域的全面成熟。
