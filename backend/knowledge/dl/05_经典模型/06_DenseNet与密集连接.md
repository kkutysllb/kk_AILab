# DenseNet 与密集连接

---

## 1. 概述

DenseNet（Densely Connected Convolutional Network）由 Gao Huang、Zhu Liu 等人于 2017 年提出，是一种将残差连接发挥到极致的卷积神经网络架构。与 ResNet 的逐层相加不同， DenseNet 采用**密集连接**，每一层都接收所有前面层的特征图作为输入。

DenseNet 的核心设计理念是：**让每一层都与所有前面的层直接相连**。这种密集连接方式加强了特征复用，大幅减少了参数量，同时取得了优于 ResNet 的性能。

---

## 2. 密集连接原理

### 2.1 密集块结构

在 DenseNet 的密集块中，每一层 $l$ 的输入是所有前面层的输出拼接：

$$
x_l = H_l([x_0, x_1, ..., x_{l-1}])
$$

其中：
- $[x_0, x_1, ..., x_{l-1}]$ 表示所有前面层特征图的拼接
- $H_l$ 是第 $l$ 层的非线性变换（BN + ReLU + Conv）

```
密集块示意:
x0 ───────────────────────────────────→ Concatenate → x1
    ↘                                ↗
x1 ──────────────────────→ Concatenate → x2
    ↘                          ↗
x2 ────────────→ Concatenate → x3
    ↘                        ↗
x3 ──→ Concatenate → x4
```

```python
class DenseBlock(nn.Module):
    """密集块"""
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()

        for i in range(num_layers):
            # 每层的输入通道数 = 初始通道数 + 前面层的增长
            layer_in_channels = in_channels + i * growth_rate
            layer = self._make_layer(layer_in_channels, growth_rate)
            self.layers.append(layer)

    def _make_layer(self, in_channels, growth_rate):
        return nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feature = layer(torch.cat(features, dim=1))
            features.append(new_feature)
        return torch.cat(features, dim=1)
```

### 2.2 生长率（Growth Rate）

DenseNet 引入了一个关键超参数：**生长率 $k$**。每层产生的特征图数量为 $k$。

第 $l$ 层的输入通道数为：
$$
c_l = c_0 + (l-1) \times k
$$

其中 $c_0$ 是输入通道数。

```python
# 生长率对特征数量的影响
growth_rate = 32

for layer_idx in range(1, 6):
    in_channels = 64 + (layer_idx - 1) * growth_rate
    print(f"Layer {layer_idx}: 输入通道数 = {in_channels}, 输出通道数 = {in_channels + growth_rate}")
```

### 2.3 特征复用优势

DenseNet 的密集连接实现了极强的特征复用：
- 浅层特征直接被深层使用
- 减少了特征丢失
- 每一层都可以访问梯度来自所有后面层

---

## 3. DenseNet 架构详解

### 3.1 整体结构

```
输入层 (224×224×3)
    ↓
Conv1 (7×7, 64, stride=2)
    ↓
MaxPool (3×3, stride=2)
    ↓
Dense Block 1 (6层, growth_rate=32)
    ↓
Transition Layer 1 (BN + 1×1 conv + 2×2 avg pool)
    ↓
Dense Block 2 (12层, growth_rate=32)
    ↓
Transition Layer 2
    ↓
Dense Block 3 (24层, growth_rate=32)
    ↓
Transition Layer 3
    ↓
Dense Block 4 (16层, growth_rate=32)
    ↓
全局平均池化
    ↓
FC (1000类)
    ↓
Softmax
```

### 3.2 过渡层（Transition Layer）

过渡层用于连接密集块，控制特征图尺寸和通道数：

```python
class TransitionLayer(nn.Module):
    """过渡层：压缩通道数，减少尺寸"""
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.bn(x)
        x = F.relu(x)
        x = self.conv(x)
        x = self.pool(x)
        return x
```

**压缩因子（Compression Factor）$\theta$**：
- $\theta < 1$ 时减少通道数
- 常用 $\theta = 0.5$，即通道数减半
- DenseNet-BC 中的 BC 即 Bottleneck + Compression

### 3.3 DenseNet 变体

| 变体 | 描述 | 参数效率 |
|------|------|----------|
| DenseNet | 基础版本 | 中等 |
| DenseNet-B | 添加 1×1 瓶颈层 | 较好 |
| DenseNet-BC | 瓶颈 + 压缩 | 最好 |

```python
class BottleneckBlock(nn.Module):
    """DenseNet 瓶颈层: 1×1 conv 降维后再 3×3 conv"""
    def __init__(self, in_channels, growth_rate):
        super().__init__()

        # 瓶颈层: 4k 通道
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, bias=False)

        # 3×3 卷积
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return torch.cat([x, out], dim=1)
```

---

## 4. DenseNet 与 ResNet 对比

### 4.1 连接方式对比

**ResNet（加法连接）**：
$$
x_{l+1} = H_l(x_l) + x_l
$$
- 特征通过加法融合
- 需要额外投影保证维度一致

**DenseNet（拼接连接）**：
$$
x_{l+1} = H_l([x_0, x_1, ..., x_l])
$$
- 特征通过拼接融合
- 保持所有前面层的特征
- 通道数线性增长

### 4.2 参数量对比

```python
# ResNet-101 vs DenseNet-121 参数量对比

# ResNet-101: 约 44.5M 参数
# DenseNet-121: 约 8.0M 参数 (减少 82%!)

# DenseNet 参数效率高的原因:
# - 密集连接减少了特征冗余
# - 生长率 k 通常较小 (12, 24, 32)
# - 每层只增加 k 个通道
```

### 4.3 特征复用对比

| 特性 | ResNet | DenseNet |
|------|--------|----------|
| 连接方式 | 逐层相加 | 全部拼接 |
| 特征利用 | 间接复用 | 直接复用 |
| 梯度流 | 短路传递 | 多路径传递 |
| 参数量 | 较多 | 较少 |

```python
# DenseNet 的特征直接复用示例
def show_feature_reuse(dense_block, input_tensor):
    """展示密集连接的特征复用"""
    x = input_tensor
    for i, layer in enumerate(dense_block.layers):
        # 每层都能看到之前所有层的特征
        print(f"Layer {i}: 输入 {x.shape[1]} 通道")
        x = layer(x)
        print(f"       输出 {x.shape[1]} 通道 (+{x.shape[1] - (input_tensor.shape[1] + i*32)})")
```

---

## 5. DenseNet PyTorch 实现

### 5.1 完整 DenseNet-121 实现

```python
class DenseNet121(nn.Module):
    """DenseNet-121"""
    def __init__(self, num_classes=1000, growth_rate=32, block_config=(6, 12, 24, 16),
                 init_channels=64, compression=0.5, bottleneck=True):
        super().__init__()

        # Stem 层
        self.stem = nn.Sequential(
            nn.Conv2d(3, init_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # 密集块
        num_channels = init_channels
        self.dense_blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()

        for i, num_layers in enumerate(block_config):
            block = self._make_dense_block(num_channels, growth_rate, num_layers, bottleneck)
            self.dense_blocks.append(block)
            num_channels = num_channels + num_layers * growth_rate

            if i != len(block_config) - 1:
                trans = self._make_transition(num_channels, int(num_channels * compression))
                self.transitions.append(trans)
                num_channels = int(num_channels * compression)

        # 分类器
        self.bn_final = nn.BatchNorm2d(num_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(num_channels, num_classes)

    def _make_dense_block(self, in_channels, growth_rate, num_layers, bottleneck):
        layers = []
        for i in range(num_layers):
            if bottleneck:
                layers.append(BottleneckBlock(in_channels + i * growth_rate, growth_rate))
            else:
                layers.append(BasicBlock(in_channels + i * growth_rate, growth_rate))
        return nn.Sequential(*layers)

    def _make_transition(self, in_channels, out_channels):
        return TransitionLayer(in_channels, out_channels)

    def forward(self, x):
        x = self.stem(x)

        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i < len(self.transitions):
                x = self.transitions[i](x)

        x = F.relu(self.bn_final(x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
```

### 5.2 各变体配置

| 模型 | 块配置 | 生长率 | 瓶颈 | 压缩 | 参数量 |
|------|--------|--------|------|------|--------|
| DenseNet-121 | (6,12,24,16) | 32 | Yes | 0.5 | 8.0M |
| DenseNet-169 | (6,12,32,32) | 32 | Yes | 0.5 | 14M |
| DenseNet-201 | (6,12,48,32) | 32 | Yes | 0.5 | 20M |
| DenseNet-264 | (6,12,64,48) | 32 | Yes | 0.5 | 33M |

### 5.3 使用预训练模型

```python
import torchvision.models as models

# 加载预训练 DenseNet-121
densenet = models.densenet121(pretrained=True)

# 修改分类层
densenet.classifier = nn.Linear(1024, num_classes)

# 特征提取
features = densenet.features(input_tensor)
output = F.adaptive_avg_pool2d(features, (1, 1))
output = torch.flatten(output, 1)
```

---

## 6. DenseNet 的优势与局限

### 6.1 优势

| 优势 | 说明 |
|------|------|
| 参数效率 | 密集连接减少特征冗余，参数量远少于 ResNet |
| 特征复用 | 每层直接获取前面所有层特征 |
| 隐式深度监督 | 每层都有来自所有后续层的梯度 |
| 抗过拟合 | 特征复用减少了每层的学习负担 |

### 6.2 局限

| 局限 | 说明 |
|------|------|
| 显存占用 | 拼接操作占用大量显存 |
| 训练速度 | 密集连接增加计算量 |
| 调参复杂度 | 生长率和块配置需要仔细设计 |

### 6.3 显存优化

```python
# 密集连接的显存占用分析
# 输入: B × 256 × 56 × 56
# DenseBlock(6层, k=32):
# - Layer 0: B × (256+32) × 56 × 56 = B × 288 × 56 × 56
# - Layer 1: B × (288+32) × 56 × 56 = B × 320 × 56 × 56
# ...
# 最终: B × (256+6×32) × 56 × 56 = B × 448 × 56 × 56

# 优化策略：使用梯度检查点（Gradient Checkpointing）
class DenseBlockWithCheckpoint(nn.Module):
    def __init__(self, ...):
        # 使用 checkpointing 在计算和显存间权衡
```

---

## 7. 小结

DenseNet 将"密集连接"发挥到极致，是 ResNet 思想的重要扩展：

**核心创新**：
- **密集连接**：每层与所有前面层直接拼接
- **生长率**：控制每层新产生的特征图数量
- **过渡层压缩**：通过压缩因子减少通道数

**与 ResNet 的区别**：
- ResNet 使用加法融合，维度需要一致
- DenseNet 使用拼接融合，通道数线性增长
- DenseNet 的特征复用更彻底

**参数效率**：
- DenseNet-121 (8.0M) vs ResNet-101 (44.5M)
- 减少约 82% 参数，但性能相当甚至更好

**影响**：
- 启发了后续众多密集连接变体
- 证明了特征复用的重要性
- 为模型压缩和高效网络设计提供了新思路

DenseNet 证明了：**更好的特征复用比更复杂的结构更重要**，这为深度学习架构设计提供了重要启示。
