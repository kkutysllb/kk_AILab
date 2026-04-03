# 卷积神经网络（CNN）

---

## 1. 概述

卷积神经网络（Convolutional Neural Network，CNN）是一类专门用于处理具有网格结构数据（如图像）的神经网络。与全连接网络不同，CNN 通过**卷积操作**和**权重共享**大幅减少参数数量，同时能够有效捕捉空间层次结构。

CNN 是计算机视觉领域的核心模型，在图像分类、目标检测、语义分割等任务中取得了突破性成果。本章将详细介绍卷积操作、滤波器、步幅、填充以及通道概念。

---

## 2. 卷积操作

### 2.1 2D 离散卷积的定义

给定一个输入特征图 $\mathbf{I}$（二维数组）和一个卷积核（滤波器）$\mathbf{K}$，二维离散卷积定义为：

$$
(\mathbf{I} * \mathbf{K})_{i,j} = \sum_m \sum_n \mathbf{I}_{i+m, j+n} \mathbf{K}_{m,n}
$$

在深度学习中，卷积操作通常包含以下要素：
- **输入特征图** $\mathbf{I}$：形状为 $(H, W)$ 或 $(H, W, C_{in})$
- **卷积核** $\mathbf{K}$：形状为 $(K_H, K_W)$ 或 $(K_H, K_W, C_{in})$
- **输出特征图** $\mathbf{O}$：形状为 $(H', W')$ 或 $(H', W', C_{out})$

### 2.2 卷积的几何理解

卷积操作可以理解为"模板匹配"：卷积核在输入上滑动，计算每个位置的局部加权和。

```
卷积操作示意图：

输入 (5x5):              卷积核 (3x3):           输出 (3x3):
1 1 1 0 0               1 0 1
0 1 1 1 0               1 1 0       ──→       4 3 4
0 0 1 1 1               0 1 1               2 4 3
0 0 0 1 1                                    2 2 4
0 1 1 0 0

卷积核在输入上滑动，每个位置计算局部区域的加权和
```

### 2.3 单通道卷积示例

```python
import torch
import torch.nn.functional as F

# 单通道输入 (1, 5, 5)
input_single = torch.tensor([
    [[1, 1, 1, 0, 0],
     [0, 1, 1, 1, 0],
     [0, 0, 1, 1, 1],
     [0, 0, 0, 1, 1],
     [0, 1, 1, 0, 0]]
], dtype=torch.float32).unsqueeze(0)  # shape: (1, 1, 5, 5)

# 卷积核 (1, 1, 3, 3)
kernel = torch.tensor([
    [[1, 0, 1],
     [1, 1, 0],
     [0, 1, 1]]
], dtype=torch.float32).unsqueeze(0)  # shape: (1, 1, 3, 3)

# 执行卷积
output = F.conv2d(input_single, kernel, stride=1, padding=0)
print(f"输入形状: {input_single.shape}")    # torch.Size([1, 1, 5, 5])
print(f"输出形状: {output.shape}")          # torch.Size([1, 1, 3, 3])
print(f"输出结果:\n{output}")
```

---

## 3. 滤波器与特征提取

### 3.1 滤波器的概念

滤波器（卷积核）是 CNN 学习的关键参数。不同的滤波器可以检测不同的图像特征：

| 滤波器类型 | 作用 | 示例 |
|-----------|------|------|
| 边缘检测 | 检测图像边缘 | 竖向/横向边缘滤波器 |
| 锐化 | 增强图像细节 | 锐化滤波器 |
| 模糊 | 平滑图像 | 高斯模糊滤波器 |
| 纹理 | 提取纹理特征 | Gabor 滤波器 |

### 3.2 边缘检测滤波器示例

```python
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# 经典边缘检测滤波器（竖向 Sobel）
sobel_vertical = torch.tensor([
    [[-1, 0, 1],
     [-2, 0, 2],
     [-1, 0, 1]]
], dtype=torch.float32).unsqueeze(0)

# 应用滤波器检测边缘
def apply_filter(image, kernel):
    """对图像应用滤波器"""
    return F.conv2d(image, kernel, padding=1)

# 示例：边缘检测的效果
# 输入图像经过竖向边缘滤波器后，垂直边缘处会有大的响应值
```

### 3.3 CNN 自动学习滤波器

与传统图像处理不同，CNN 的滤波器是从数据中自动学习的：

```python
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 第一个卷积层：学习32个滤波器
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        # 第二个卷积层：学习64个滤波器
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # 提取低级特征（边缘、纹理）
        x = self.pool(F.relu(self.conv2(x)))  # 提取更高级的特征
        return x

model = SimpleCNN()
print(f"conv1 滤波器数量: {model.conv1.weight.shape}")  # torch.Size([32, 3, 3, 3])
print(f"conv2 滤波器数量: {model.conv2.weight.shape}")  # torch.Size([64, 32, 3, 3])
```

---

## 4. 步幅与填充

### 4.1 步幅（Stride）

步幅定义了卷积核在输入上滑动的步长。较大的步幅会减小输出特征图的尺寸。

- **stride=1**：卷积核每次移动 1 个像素
- **stride=2**：卷积核每次移动 2 个像素

输出尺寸与步幅的关系：

$$
H' = \left\lfloor \frac{H + 2 \times \text{padding} - K_H}{\text{stride}} \right\rfloor + 1
$$

### 4.2 填充（Padding）

填充在输入边界周围添加额外的像素值（通常为 0）。填充的作用：
- 控制输出特征图的尺寸
- 防止边缘信息在卷积中丢失

```python
# 步幅和填充的影响示例
input_5x5 = torch.randn(1, 1, 5, 5)

# 无填充，stride=1：5x5 -> 3x3
out1 = F.conv2d(input_5x5, torch.randn(1, 1, 3, 3), stride=1, padding=0)
print(f"无填充, stride=1: {out1.shape}")   # torch.Size([1, 1, 3, 3])

# 有填充，stride=1：5x5 -> 5x5
out2 = F.conv2d(input_5x5, torch.randn(1, 1, 3, 3), stride=1, padding=1)
print(f"有填充, stride=1: {out2.shape}")   # torch.Size([1, 1, 5, 5])

# 有填充，stride=2：5x5 -> 3x3
out3 = F.conv2d(input_5x5, torch.randn(1, 1, 3, 3), stride=2, padding=1)
print(f"有填充, stride=2: {out3.shape}")   # torch.Size([1, 1, 3, 3])
```

### 4.3 常用填充策略

- **Valid 卷积**：不使用填充，可能导致尺寸快速减小
- **Same 卷积**：使用填充使输出尺寸与输入尺寸相同（当 stride=1 时）
- **Same 卷积公式**：padding = (kernel_size - 1) / 2

---

## 5. 通道概念

### 5.1 多通道输入

彩色图像通常有 3 个通道（RGB：红、绿、蓝）。多通道卷积时，卷积核的深度必须与输入通道数匹配。

```
多通道输入 (RGB):
- 输入形状: (H, W, 3)
- 卷积核形状: (K_H, K_W, 3)
- 每个卷积核生成一个输出通道
```

### 5.2 多通道卷积计算

对于多通道输入，卷积操作变为：

```python
# 多通道输入示例
# 输入：3通道图像 (batch=1, channels=3, height=5, width=5)
input_rgb = torch.randn(1, 3, 5, 5)

# 卷积核：必须与输入通道数匹配 (out_channels, in_channels=3, kH, kW)
conv_layer = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)

# 输出：16个通道 (batch=1, channels=16, height=5, width=5)
output = conv_layer(input_rgb)
print(f"输入形状: {input_rgb.shape}")   # torch.Size([1, 3, 5, 5])
print(f"输出形状: {output.shape}")     # torch.Size([1, 16, 5, 5])
```

### 5.3 通道的意义

在 CNN 中，不同通道可以学习检测不同的特征：

```
浅层卷积层（低-level 特征）：
- 通道1：边缘检测
- 通道2：纹理检测
- 通道3：颜色检测
- ...

深层卷积层（高-level 特征）：
- 通道1：眼睛形状
- 通道2：鼻子形状
- 通道3：耳朵形状
- ...
```

---

## 6. PyTorch conv2d 完整示例

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    """一个简单的卷积神经网络"""
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()

        # 第1个卷积块：卷积 + 激活 + 池化
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32,
                               kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 第2个卷积块
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 第3个卷积块
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128,
                               kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # 全连接层
        self.fc = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        # Conv block 1: 32x32 -> 16x16
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))

        # Conv block 2: 16x16 -> 8x8
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        # Conv block 3: 8x8 -> 8x8
        x = F.relu(self.bn3(self.conv3(x)))

        # 全局池化 + 全连接
        x = F.adaptive_avg_pool2d(x, (1, 1))  # 全局平均池化
        x = x.view(x.size(0), -1)             # 展平
        x = self.fc(x)                        # 分类

        return x

# 使用示例
model = CNN(num_classes=10)
x = torch.randn(8, 3, 32, 32)  # batch=8, 3通道, 32x32图像
output = model(x)
print(f"输出形状: {output.shape}")  # torch.Size([8, 10])
```

---

## 7. CNN 的优势

| 特性 | 说明 |
|------|------|
| **局部连接** | 每个神经元只连接局部区域，减少参数量 |
| **权重共享** | 同一卷积核在整张图像上共享参数，进一步减少参数量 |
| **平移不变性** | 对图像的平移具有鲁棒性 |
| **层次化特征** | 从低级到高级的层次化表示学习 |

这些特性使 CNN 成为处理图像等网格数据的理想架构。

---

## 8. 小结

卷积神经网络通过卷积操作实现了对图像等网格数据的高效处理。卷积操作利用局部连接和权重共享，大幅减少了参数数量，同时能够捕捉空间层次结构。

CNN 的核心组件包括：卷积核（滤波器）、步幅、填充和多通道。理解这些概念对于设计和实现 CNN 模型至关重要。在后续章节中，我们将学习池化层，它是 CNN 中另一个重要的操作。
