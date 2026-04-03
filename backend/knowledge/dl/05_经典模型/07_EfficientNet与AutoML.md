# EfficientNet 与 AutoML

---

## 1. 概述

EfficientNet 由 Mingxing Tan 和 Quoc V. Le 于 2019 年提出，是一种通过**复合缩放（Compound Scaling）**策略构建的高效卷积神经网络。EfficientNet 的核心洞察是：网络的**深度、宽度和分辨率**应该均衡缩放，而非单独调整某一个维度。

EfficientNet-B7 在 ImageNet 上达到了 84.4% 的 top-1 准确率，同时比同期最好的模型小 8.4 倍、快 6.1 倍。此外，本章还会介绍 **MobileNet** 系列，它们代表了另一条高效网络的设计路线——**深度可分离卷积**。

---

## 2. 复合缩放原理

### 2.1 问题背景

传统的网络缩放方式存在效率问题：

| 缩放策略 | 方法 | 问题 |
|----------|------|------|
| 深度缩放 | 增加网络层数 | 可能导致梯度消失，深层难以训练 |
| 宽度缩放 | 增加通道数 | 参数量平方增长，容易过拟合 |
| 分辨率缩放 | 增加输入分辨率 | 计算量平方增长，收益递减 |

### 2.2 复合缩放公式

EfficientNet 提出了一种均衡的复合缩放策略：

$$
\text{depth: } d = \alpha^\phi \\
\text{width: } w = \beta^\phi \\
\text{resolution: } r = \gamma^\phi
$$

约束条件：
$$
\alpha \times \beta^2 \times \gamma^2 \approx 2 \\
\alpha \geq 1, \beta \geq 1, \gamma \geq 1
$$

通常取 $\alpha = 1.2, \beta = 1.1, \gamma = 1.15$，使得：
$$
1.2 \times 1.1^2 \times 1.15^2 \approx 2
$$

### 2.3 复合缩放的优势

```python
# 缩放策略对比实验
def compare_scaling_strategies():
    """
    对比三种缩放策略的效率
    基线网络: 1.0 layer, 1.0 width, 224×224
    目标: 2.0 FLOPS
    """

    # 策略1: 只缩放深度
    # depth=2.0, width=1.0, resolution=1.0
    # 效果: 准确率 ~76.3%

    # 策略2: 只缩放宽度
    # depth=1.0, width=2.0, resolution=1.0
    # 效果: 准确率 ~77.6%

    # 策略3: 只缩放分辨率
    # depth=1.0, width=1.0, resolution=2.0 (448×448)
    # 效果: 准确率 ~77.0%

    # 策略4: 复合缩放
    # depth=1.2, width=1.1, resolution=1.15
    # 效果: 准确率 ~79.0%
    pass
```

---

## 3. EfficientNet 架构

### 3.1 基网络：EfficientNet-B0

EfficientNet-B0 使用 NAS（神经架构搜索）优化的基本结构：

```
输入层 (224×224×3)
    ↓
MBConv1 (移动倒置瓶颈, 3×3, 16通道)
    ↓
MBConv6 (扩展率6, 3×3, 24通道) × 2
    ↓
MBConv6 (扩展率6, 5×5, 40通道) × 2
    ↓
MBConv6 (扩展率6, 3×3, 80通道) × 3
    ↓
MBConv6 (扩展率6, 5×5, 112通道) × 3
    ↓
MBConv6 (扩展率6, 5×5, 192通道) × 4
    ↓
MBConv6 (扩展率6, 3×3, 320通道)
    ↓
Conv1 (1×1, 1280通道)
    ↓
全局平均池化
    ↓
FC (1000类)
```

### 3.2 移动倒置瓶颈卷积（MBConv）

MBConv 是 EfficientNet 的核心构建块，结合了残差连接和深度可分离卷积：

```python
class MBConvBlock(nn.Module):
    """移动倒置瓶颈卷积块"""
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 expansion_ratio=6, stride=1, dropout=0.1):
        super().__init__()

        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expansion_ratio = expansion_ratio
        self.dropout = dropout

        # 扩展层 (1×1 conv 扩展通道)
        expanded_channels = in_channels * expansion_ratio
        if expansion_ratio != 1:
            self.expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                nn.BatchNorm2d(expanded_channels),
            )

        # 深度卷积 (逐通道卷积)
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size,
                     stride=stride, padding=kernel_size//2, groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
        )

        # 投影层 (1×1 conv 降维)
        self.project_conv = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # 残差连接（仅在尺寸匹配时）
        self.use_residual = (stride == 1 and in_channels == out_channels)

    def forward(self, x):
        identity = x

        # 扩展 -> 深度卷积 -> 投影
        if self.expansion_ratio != 1:
            x = F.relu(self.expand_conv(x))

        x = F.relu(self.depthwise_conv(x))
        x = self.project_conv(x)

        # Dropout 和残差连接
        if self.use_residual:
            if self.training and self.dropout > 0:
                x = F.dropout(x, p=self.dropout)
            x = x + identity

        return x
```

### 3.3 EfficientNet 变体

| 模型 | 深度 $d$ | 宽度 $w$ | 分辨率 | 参数量 | Top-1 |
|------|----------|----------|--------|--------|-------|
| B0 | 1.0 | 1.0 | 224 | 5.3M | 77.1% |
| B1 | 1.1 | 1.1 | 240 | 7.8M | 79.1% |
| B2 | 1.2 | 1.1 | 260 | 9.2M | 80.1% |
| B3 | 1.4 | 1.2 | 300 | 12M | 81.6% |
| B4 | 1.8 | 1.4 | 380 | 19M | 82.8% |
| B5 | 2.2 | 1.6 | 456 | 30M | 83.6% |
| B6 | 2.6 | 1.8 | 528 | 43M | 84.0% |
| B7 | 3.1 | 2.1 | 600 | 66M | 84.4% |

---

## 4. MobileNet 系列

### 4.1 深度可分离卷积

MobileNet 的核心是**深度可分离卷积（Depthwise Separable Convolution）**，它将标准卷积分解为两个独立操作：

**标准卷积**：
$$
\text{计算量} = D_K^2 \times M \times N \times D_F^2
$$

**深度可分离卷积**：
$$
\text{深度卷积} = D_K^2 \times M \times D_F^2 \\
\text{逐点卷积} = M \times N \times D_F^2 \\
\text{总计算量} = D_K^2 \times M \times D_F^2 + M \times N \times D_F^2
$$

**计算量减少比例**：
$$
\frac{D_K^2 \times M \times D_F^2 + M \times N \times D_F^2}{D_K^2 \times M \times N \times D_F^2}
= \frac{1}{N} + \frac{1}{D_K^2}
$$

对于 $3 \times 3$ 卷积和常见 $N$，计算量减少 **8-9 倍**。

```python
class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super().__init__()

        # 深度卷积：每个通道单独卷积
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                  stride=stride, padding=kernel_size//2,
                                  groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)

        # 逐点卷积：1×1 融合通道
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.depthwise(x)))
        x = F.relu(self.bn2(self.pointwise(x)))
        return x
```

### 4.2 MobileNet v1

MobileNet v1 引入了深度可分离卷积和两个超参数：
- **宽度乘数 $\alpha$**：控制通道数
- **分辨率乘数 $\rho$**：控制输入分辨率

```python
class MobileNetV1(nn.Module):
    """MobileNet v1"""
    def __init__(self, num_classes=1000, width_multiplier=1.0, dropout=0.5):
        super().__init__()

        def make_divisible(x, divisor=8):
            return int((x + divisor/2) // divisor * divisor)

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, make_divisible(32 * width_multiplier), 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(make_divisible(32 * width_multiplier)),
            nn.ReLU6(inplace=True),
        )

        # 深度可分离卷积层
        self.layers = nn.Sequential(
            # 32 -> 64
            DepthwiseSeparableConv(make_divisible(32*width_multiplier), make_divisible(64*width_multiplier)),
            # 64 -> 128 (stride=2)
            DepthwiseSeparableConv(make_divisible(64*width_multiplier), make_divisible(128*width_multiplier), stride=2),
            DepthwiseSeparableConv(make_divisible(128*width_multiplier), make_divisible(128*width_multiplier)),
            # 128 -> 256 (stride=2)
            DepthwiseSeparableConv(make_divisible(128*width_multiplier), make_divisible(256*width_multiplier), stride=2),
            DepthwiseSeparableConv(make_divisible(256*width_multiplier), make_divisible(256*width_multiplier)),
            # 256 -> 512 (stride=2)
            DepthwiseSeparableConv(make_divisible(256*width_multiplier), make_divisible(512*width_multiplier), stride=2),
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(512*width_multiplier)),
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(512*width_multiplier)),
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(512*width_multiplier)),
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(512*width_multiplier)),
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(512*width_multiplier)),
            # 512 -> 1024 (stride=2)
            DepthwiseSeparableConv(make_divisible(512*width_multiplier), make_divisible(1024*width_multiplier), stride=2),
            DepthwiseSeparableConv(make_divisible(1024*width_multiplier), make_divisible(1024*width_multiplier)),
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(make_divisible(1024*width_multiplier), num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
```

### 4.3 MobileNet v2：倒置残差

MobileNet v2 引入了**倒置残差**（Inverted Residual）结构：

```
标准残差: 扩展 -> 压缩 -> 残差
MobileNet v2: 压缩 -> 扩展 -> 残差 (倒置)
```

```python
class InvertedResidual(nn.Module):
    """倒置残差块 (MobileNet v2)"""
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=6):
        super().__init__()

        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        hidden_dim = in_channels * expand_ratio
        self.use_residual = (stride == 1 and in_channels == out_channels)

        layers = []
        if expand_ratio != 1:
            # 逐点卷积扩展
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])

        # 深度卷积
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])

        # 投影回低维
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)
```

### 4.4 MobileNet v3：NAS + 注意力

MobileNet v3 使用 NAS 和 NetAdapt 算法搜索最优架构，并引入了 **SE（Squeeze-and-Excitation）注意力模块**：

```python
class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation 注意力"""
    def __init__(self, channels, reduction=4):
        super().__init__()

        reduced_channels = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, reduced_channels, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.fc1(scale)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale)
        return x * scale
```

---

## 5. NAS 与 AutoML

### 5.1 神经架构搜索（NAS）

NAS 是让算法自动设计神经网络架构的技术：

| 方法 | 搜索策略 | 代表工作 |
|------|----------|----------|
| 强化学习 | 控制器采样 + 奖励反馈 | NASNet, ENAS |
| 进化算法 | 选择 + 变异 + 淘汰 | AmoebaNet |
| 可微搜索 | 放松离散为连续 | DARTS |

```python
# DARTS 可微架构搜索示意
class DARTSCell(nn.Module):
    """DARTS 的单元结构"""
    def __init__(self, num_nodes, num_ops, in_channels):
        super().__init__()

        self.num_nodes = num_nodes
        self.num_ops = num_ops

        # 边权重（可学习）
        self.edge_weights = nn.Parameter(torch.randn(num_nodes, num_nodes, num_ops))

    def forward(self, inputs):
        states = list(inputs)

        for i in range(1, self.num_nodes):
            # 聚合前驱节点特征
            aggregated = 0
            for j in range(i):
                # softmax 归一化边权重
                weights = F.softmax(self.edge_weights[j, i], dim=-1)
                # 对每种操作加权求和
                for op_idx in range(self.num_ops):
                    aggregated += weights[op_idx] * self._ops[op_idx](states[j])

            states.append(aggregated)

        return torch.cat(states[-2:], dim=1)
```

### 5.2 EfficientNet 的设计哲学

EfficientNet 通过复合缩放 + NAS 搜索基线架构，实现了精度和效率的最佳平衡：

| 设计选择 | 说明 |
|----------|------|
| 复合缩放 | 深度、宽度、分辨率均衡调整 |
| 移动倒置瓶颈 | 兼顾效率和性能 |
| SE 注意力 | 通道注意力增强（v2+） |
| Swish 激活 | 更平滑的 ReLU 替代 |

---

## 6. 模型对比总结

### 6.1 准确率 vs 参数量

| 模型 | 参数量 | Top-1 准确率 | 效率 |
|------|--------|-------------|------|
| ResNet-152 | 60M | 78.3% | 低 |
| DenseNet-264 | 33M | 79.5% | 中 |
| SENet-154 | 115M | 81.3% | 低 |
| **EfficientNet-B7** | **66M** | **84.4%** | **高** |
| MobileNetV3-L | 5.4M | 75.2% | 很高 |

### 6.2 应用场景选择

| 场景 | 推荐模型 |
|------|----------|
| 服务器端高精度 | EfficientNet-B5/B7 |
| 边缘设备 | MobileNetV3-Small |
| 移动端平衡 | EfficientNet-B2 |
| 极端资源受限 | MobileNetV3 + 剪枝 |

---

## 7. 小结

EfficientNet 和 MobileNet 代表了高效深度网络设计的两条路线：

**EfficientNet（复合缩放）**：
- 深度、宽度、分辨率均衡缩放
- 通过 NAS 搜索最优基线
- 精度-效率最佳平衡

**MobileNet（深度可分离卷积）**：
- 深度可分离卷积减少计算量
- 倒置残差结构（v2）
- SE 注意力机制（v3）

**AutoML 的意义**：
- 自动化架构搜索节省人工设计成本
- 发现人类难以想到的创新结构
- 为特定任务定制最优架构

这些高效网络推动了深度学习在移动端和边缘设备上的部署，使 AI 真正走向普及。
