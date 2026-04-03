# LeNet 与 MNIST

---

## 1. 概述

LeNet 是由 Yann LeCun 等人在 1998 年提出的卷积神经网络架构，被认为是现代深度学习的奠基之作。LeNet 最初用于手写数字识别（MNIST 数据集），展示了 CNN 在图像识别任务中的强大能力。

LeNet-5 是其最著名的版本，包含 5 层可学习参数（不含池化层），因此得名"5"。尽管结构相对简单，LeNet 确立了卷积神经网络的基本组件：**卷积层、池化层和全连接层**。

---

## 2. LeNet-5 架构详解

### 2.1 网络结构总览

LeNet-5 的整体架构如下：

```
输入层 (32x32)
    ↓
C1: 卷积层 (6个滤波器, 5x5, stride=1)
    ↓
S2: 池化层 (2x2, stride=2)
    ↓
C3: 卷积层 (16个滤波器, 5x5, stride=1)
    ↓
S4: 池化层 (2x2, stride=2)
    ↓
C5: 全连接层 (120个神经元)
    ↓
F6: 全连接层 (84个神经元)
    ↓
输出层 (10个类别)
```

### 2.2 各层详细参数

| 层 | 类型 | 输出尺寸 | 滤波器/神经元数 | 参数数量 |
|----|------|----------|-----------------|----------|
| 输入 | - | 32×32×1 | - | 0 |
| C1 | 卷积 | 28×28×6 | 6 @ 5×5 | 156 |
| S2 | 池化 | 14×14×6 | 2×2 | 0 |
| C3 | 卷积 | 10×10×16 | 16 @ 5×5 | 2,416 |
| S4 | 池化 | 5×5×16 | 2×2 | 0 |
| C5 | 全连接 | 120 | 120 | 48,120 |
| F6 | 全连接 | 84 | 84 | 10,164 |
| 输出 | 全连接 | 10 | 10 | 850 |

**总参数量**：约 60,000 个参数

### 2.3 关键设计特点

LeNet-5 的设计蕴含了卷积神经网络的核心思想：

1. **局部感受野（Local Receptive Fields）**：每个神经元只连接输入的局部区域
2. **权重共享（Weight Sharing）**：同一特征图的神经元共享卷积核权重
3. **层次化结构**：从低级到高级的特征提取

---

## 3. MNIST 数据集

### 3.1 数据集简介

MNIST（Modified National Institute of Standards and Technology）是最著名的机器学习基准数据集之一：

- **图像尺寸**：28×28 像素灰度图
- **训练集**：60,000 张图像
- **测试集**：10,000 张图像
- **类别数**：10（数字 0-9）
- **任务**：10 分类手写数字识别

### 3.2 MNIST 的历史意义

MNIST 数据集在深度学习发展中起到了关键作用：
- 提供了标准化的评测基准
- 数据规模适中，易于训练
- 让研究者能够快速验证新想法

### 3.3 数据加载示例

```python
import torch
import torchvision
import torchvision.transforms as transforms

# MNIST 数据预处理
transform = transforms.Compose([
    transforms.Resize(32),      # LeNet 输入为 32x32
    transforms.ToTensor(),       # 转换为张量
    transforms.Normalize((0.1307,), (0.3081,))  # 标准化
])

# 加载训练集和测试集
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)
```

---

## 4. LeNet-5 PyTorch 实现

### 4.1 完整模型定义

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LeNet5(nn.Module):
    """LeNet-5 卷积神经网络"""
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()

        # C1: 卷积层 (1 -> 6, 5x5)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6,
                               kernel_size=5, padding=0)
        # S2: 池化层 (2x2, stride=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # C3: 卷积层 (6 -> 16, 5x5)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16,
                               kernel_size=5, padding=0)
        # S4: 池化层 (2x2, stride=2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # C5: 全连接层 (16*5*5 -> 120)
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        # F6: 全连接层 (120 -> 84)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        # 输出层 (84 -> 10)
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        # C1 -> ReLU -> S4
        x = self.pool1(F.relu(self.conv1(x)))
        # C3 -> ReLU -> S4
        x = self.pool2(F.relu(self.conv2(x)))
        # 展平
        x = x.view(-1, 16 * 5 * 5)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = LeNet5(num_classes=10)
print(model)
```

### 4.2 训练循环

```python
import torch.optim as optim

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(train_loader), 100. * correct / total

def evaluate(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100. * correct / total
```

### 4.3 特征图可视化

```python
import matplotlib.pyplot as plt
import torchvision.utils as vutils

def visualize_filters(model):
    """可视化第一个卷积层的滤波器"""
    conv1_weights = model.conv1.weight.data.cpu()
    # 绘制 6 个 5x5 滤波器
    fig, axes = plt.subplots(1, 6, figsize=(12, 2))
    for i in range(6):
        axes[i].imshow(conv1_weights[i, 0], cmap='gray')
        axes[i].axis('off')
    plt.show()

def visualize_feature_maps(x, model, device):
    """可视化中间层的特征图"""
    model.eval()
    x = x.to(device)

    with torch.no_grad():
        # 获取第一个卷积层后的特征图
        x = model.pool1(F.relu(model.conv1(x)))
        feature_maps = x[0].cpu().numpy()

    # 绘制 6 个特征图
    fig, axes = plt.subplots(1, 6, figsize=(12, 2))
    for i in range(6):
        axes[i].imshow(feature_maps[i], cmap='gray')
        axes[i].axis('off')
    plt.show()
```

---

## 5. 历史意义与现代影响

### 5.1 LeNet 的开创性贡献

LeNet 的提出确立了 CNN 的基本架构：

1. **交替卷积和池化**：交替使用卷积层和池化层，逐步减小空间尺寸
2. **层次化特征学习**：浅层提取边缘、纹理等低级特征，深层提取形状等高级特征
3. **端到端训练**：整个网络可以通过反向传播进行训练

### 5.2 现代 CNN 的演变

从 LeNet 到现代 CNN，主要演变包括：

| 方面 | LeNet (1998) | 现代 CNN |
|------|-------------|----------|
| 网络深度 | 5 层 | 100+ 层 |
| 参数量 | ~60K | ~100M |
| 激活函数 | Sigmoid/Tanh | ReLU 及其变体 |
| 正则化 | 无 | Dropout, BatchNorm |
| GPU 加速 | 无 | 普遍使用 |
| 数据规模 | 小（60K） | 大（百万级） |

### 5.3 MNIST 的局限性

尽管 MNIST 是深度学习的"Hello World"，但它也存在局限性：
- 数据集相对简单，28×28 图像远小于现代任务中的图像尺寸
- 模型在 MNIST 上达到 99%+ 准确率后，难以为模型能力提供有意义的比较

这推动了更大、更复杂数据集（如 ImageNet）的发展。

---

## 6. 小结

LeNet 是卷积神经网络的奠基之作，确立现代 CNN 的基本架构：
- **局部连接**和**权重共享**大幅减少参数量
- **层次化特征提取**实现从低级到高级的表示学习
- **端到端训练**简化了模型设计

LeNet 与 MNIST 的组合开启了深度学习在计算机视觉领域的革命，为后续 AlexNet 等突破性模型奠定了基础。
