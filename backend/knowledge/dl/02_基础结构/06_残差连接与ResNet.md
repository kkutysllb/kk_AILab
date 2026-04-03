# 残差连接与 ResNet

---

## 1. 概述

残差连接（Residual Connection）和 ResNet 是深度学习领域最重要的突破之一。2015 年，何恺明等人提出了 ResNet（Residual Network），在 ImageNet 竞赛中获得了冠军，并引发了深度网络训练的一场革命。

ResNet 的核心思想是通过**跳跃连接（Skip Connection）**让网络学习残差映射，从而解决了深层网络训练困难的问题。本章将详细介绍残差学习的原理、ResNet 架构、以及跳跃连接为什么有效。

---

## 2. 跳跃连接的概念

### 2.1 什么是跳跃连接

跳跃连接（Skip Connection）是一种直接将输入信息传递到输出的连接方式，跳过了中间的某些层。

```
普通连接：                     跳跃连接：

输入 x ──→ [Layer] ──→ 输出   输入 x ──┬──→ [Layer] ──→ 输出
                                     │
                                     └────────────────↗

输出 = F(x)                          输出 = F(x) + x
```

### 2.2 跳跃连接的类型

| 类型 | 描述 | 公式 |
|------|------|------|
| **恒等跳跃连接** | 输入直接加到输出 | $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ |
| **线性投影跳跃** | 用线性变换映射输入 | $\mathbf{y} = F(\mathbf{x}) + W\mathbf{x}$ |
| **卷积跳跃** | 用卷积变换输入 | $\mathbf{y} = F(\mathbf{x}) + \text{Conv}(\mathbf{x})$ |

---

## 3. 残差学习

### 3.1 残差学习的思想

传统网络试图直接学习从输入到输出的映射 $H(\mathbf{x})$。而在残差学习中，网络学习的是残差映射 $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$，最终的输出是：

$$
\mathbf{y} = F(\mathbf{x}) + \mathbf{x}
$$

### 3.2 为什么学习残差更容易

假设理想映射是 $H(\mathbf{x})$：

- **直接学习**：网络需要学习 $H(\mathbf{x})$，这对深层网络来说很难
- **残差学习**：网络学习 $F(\mathbf{x}) = H(\mathbf{x}) - \mathbf{x}$，即学习"相对于输入的偏差"

如果恒等映射是最优的，那么让 $F(\mathbf{x}) = 0$ 比让 $F(\mathbf{x}) = H(\mathbf{x})$ 更容易。

```
类比理解：

直接学习：        想象你要从北京开车到上海，你需要规划整条路线
残差学习：        你已经从北京到了石家庄，现在只需要学习从石家庄到上海

残差学习将问题简化，让网络更容易学习
```

### 3.3 数学分析

设网络要学习的目标映射为 $H(\mathbf{x})$。如果使用残差结构：

$$
\mathbf{y} = F(\mathbf{x}) + \mathbf{x} = H(\mathbf{x}) - \mathbf{x} + \mathbf{x} = H(\mathbf{x})
$$

这意味着如果 $F(\mathbf{x}) = 0$ 是最优解（恒等映射最优），那么网络只需要将残差部分"清零"，这比学习一个完整的映射容易得多。

---

## 4. ResNet 架构演进

### 4.1 ResNet 家族

ResNet 有多种变体，区别在于堆叠的残差块数量：

| 模型 | 层数 | 残差块数 | ImageNet Top-5 错误率 |
|------|------|----------|---------------------|
| ResNet-18 | 18 | [2,2,2,2] | 3.6% |
| ResNet-34 | 34 | [3,4,6,3] | 3.1% |
| ResNet-50 | 50 | [3,4,6,3] | 2.9% |
| ResNet-101 | 101 | [3,4,23,3] | 2.8% |
| ResNet-152 | 152 | [3,8,36,3] | 2.5% |

### 4.2 ResNet-34 结构

```
输入 (224x224x3)
    ↓
Conv1 (7x7, 64, stride=2) ──→ 112x112x64
    ↓
MaxPool (3x3, stride=2) ──→ 56x56x64
    ↓
Conv2_x ──→ 56x56x64 (3 个残差块)
    ↓
Conv3_x ──→ 28x28x128 (4 个残差块)
    ↓
Conv4_x ──→ 14x14x256 (6 个残差块)
    ↓
Conv5_x ──→ 7x7x512 (3 个残差块)
    ↓
AvgPool (7x7) ──→ 1x1x512
    ↓
FC (1000) ──→ 输出类别
```

### 4.3 残差块结构

```
基本残差块 (BasicBlock)：

输入 x ──┬──→ Conv(3x3) ──→ BN ──→ ReLU ──→ Conv(3x3) ──→ BN ──┬──→ ReLU ──→ 输出
         │                                                       │
         └───────────────── Identity shortcut ─────────────────┘

ResNet-18/34 使用 BasicBlock
```

---

## 5. 瓶颈设计（Bottleneck）

### 5.1 为什么需要瓶颈

对于更深的网络（如 ResNet-50+），使用 Bottleneck 设计的残差块来减少参数数量和计算量。

```
BasicBlock (2层):
Conv1: 256 → 256
Conv2: 256 → 256
参数量: 256×256×3×3 × 2 ≈ 1.2M

Bottleneck (3层):
Conv1: 256 → 64 (降维)
Conv2: 64 → 64
Conv3: 64 → 256 (升维)
参数量: 256×64×1×1 + 64×64×3×3 + 64×256×1×1 ≈ 70K
```

### 5.2 Bottleneck 结构

```
Bottleneck：

输入 x ──┬──→ Conv(1x1, 64) ──→ BN ──→ ReLU ──→
         │                                    │
         │      Conv(3x3, 64) ──→ BN ──→ ReLU ──→ Conv(1x1, 256) ──→ BN ──┬──→ ReLU ──→ 输出
         │                                                               │
         └─────────────────── 1x1 Conv ──→ BN (如果输入输出维度不同) ────┘

ResNet-50/101/152 使用 Bottleneck
```

### 5.3 维度匹配

当输入和输出维度不同时，需要对跳跃连接进行变换：

```python
# 维度匹配的三种方式
def shortcut(x, identity):
    if identity is None:
        # 首次出现残差块，使用投影
        return F.conv2d(x, downsample.weight)

    if identity.shape != x.shape:
        # 维度不匹配，使用 1x1 卷积调整
        identity = F.conv2d(identity, downsample.weight)

    return identity + x

# 在 ResNet 中，当 feature map 尺寸减半时，使用 stride=2 的 1x1 卷积
# 同时通道数增加
```

---

## 6. 为什么跳跃连接有效

### 6.1 梯度流改善

深层网络训练困难的主要原因是**梯度消失（Vanishing Gradient）**。反向传播时，梯度需要层层传递，浅层的梯度可能变得非常小。

```
普通网络反向传播：
∂L/∂x₁ = ∂L/∂x₂ · ∂x₂/∂x₁ = ∂L/∂x₃ · ∂x₃/∂x₂ · ∂x₂/∂x₁ = ...

残差网络反向传播：
∂L/∂x₁ = ∂L/∂y · ∂y/∂x₁
       = ∂L/∂y · (∂F/∂x₁ + 1)  # 有一条直接通路！

即使 ∂F/∂x₁ 很小，+1 保证了至少有一个梯度的"高速公路"
```

### 6.2 梯度流动示意

```
残差网络中的梯度流动：

                        ∂L/∂W₁
                           │
                    ┌──────┴──────┐
                    ↓            ↑
              ┌─────┴─────┐  ┌────┴───┐
              │  Layer 1  │  │ 直接  │
              └─────┬─────┘  │ 传递  │
                    │        └───┬───┘
                    ↓            ↑
              ┌─────┴─────┐  ┌────┴───┐
              │  Layer 2  │  │ 直接  │
              └─────┬─────┘  │ 传递  │
                    │        └───┬───┘
                    ↓            ↑
                   ...          ...
                    │            │
                    ↓            ↑
              ┌─────┴─────┐  ┌────┴───┐
              │  Layer N  │  │ 直接  │
              └───────────┘  └───┬───┘
                                  │
                              输入层

梯度可以从深层直接传递到浅层，不依赖中间层的链式求导
```

### 6.3 其他解释

| 解释 | 说明 |
|------|------|
| **隐式深度监督** | 跳跃连接为每个中间层提供了直接的梯度传播路径 |
| **课程学习** | 网络可以先学习简单的恒等映射，再逐步添加细粒度调整 |
| **特征复用** | 浅层特征可以直接被深层使用，避免重复学习 |
| **模型集成** | 可以看作多个浅层网络的集成 |

---

## 7. PyTorch 实现

### 7.1 基本残差块

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """基本残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 第二个卷积层
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 跳跃连接（可能需要投影）
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 主路径
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # 跳跃连接
        out += self.shortcut(x)
        out = F.relu(out)

        return out
```

### 7.2 Bottleneck 残差块

```python
class BottleneckBlock(nn.Module):
    """Bottleneck 残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(BottleneckBlock, self).__init__()

        # 瓶颈设计：中间小，两头大
        self.conv1 = nn.Conv2d(in_channels, out_channels // 4,
                               kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels // 4)

        self.conv2 = nn.Conv2d(out_channels // 4, out_channels // 4,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels // 4)

        self.conv3 = nn.Conv2d(out_channels // 4, out_channels,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
```

### 7.3 简化的 ResNet 实现

```python
class ResNet(nn.Module):
    """简化的 ResNet"""
    def __init__(self, num_classes=1000):
        super(ResNet, self).__init__()

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 残差层
        self.layer1 = self._make_layer(64, 64, blocks=3, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=4, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=6, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=3, stride=2)

        # 全局平均池化 + 分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []

        # 第一个块可能需要调整维度
        layers.append(ResidualBlock(in_channels, out_channels, stride))

        # 后续块维度相同
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

# 使用示例
model = ResNet(num_classes=1000)
x = torch.randn(1, 3, 224, 224)
output = model(x)
print(f"输出形状: {output.shape}")  # torch.Size([1, 1000])
```

### 7.4 预训练模型使用

```python
import torchvision.models as models

# 使用预训练的 ResNet-50
resnet50 = models.resnet50(pretrained=True)

# 修改最后一层用于自己的数据集
num_features = resnet50.fc.in_features
resnet50.fc = nn.Linear(num_features, 10)  # 10 类分类

# 冻结前面的层（可选）
for param in resnet50.parameters():
    param.requires_grad = False

# 只训练最后一层
resnet50.fc.weight.requires_grad = True
resnet50.fc.bias.requires_grad = True
```

---

## 8. ResNet 的影响与衍生

### 8.1 ResNet 的历史意义

ResNet 的提出解决了深度网络训练的关键问题，使得训练数百层的网络成为可能。ResNet 的思想影响了后续众多架构：

- **DenseNet**：将跳跃连接发展为密集连接
- **ResNeXt**：引入分组卷积的残差网络
- **EfficientNet**：结合残差学习和复合缩放
- **Vision Transformer**：虽然不是直接基于 ResNet，但其成功部分建立在 ResNet 预训练的基础上

### 8.2 残差连接的通用性

残差连接不仅用于图像网络，已广泛应用于：

- 自然语言处理（BERT、GPT）
- 语音识别
- 目标检测（FPN、Mask R-CNN）
- 语义分割（DeepLab、U-Net）

---

## 9. 小结

残差连接通过跳跃连接让网络学习残差映射，是深度学习领域的里程碑式创新。ResNet 通过残差块堆叠，成功训练了超过 100 层的深度网络，在图像分类任务上取得了突破性成果。

跳跃连接之所以有效，主要是因为它提供了一条梯度传播的"高速公路"，缓解了深层网络的梯度消失问题。残差学习使得网络可以轻松学习恒等映射，保证了深层网络至少不会比浅层网络性能差。

理解残差连接对于学习现代深度学习架构至关重要，它的设计思想影响了几乎所有的现代神经网络模型。
