# DCGAN 与 WGAN

---

## 1. 概述

DCGAN（Deep Convolutional GAN）和 WGAN（Wasserstein GAN）是 GAN 发展史上两个重要的里程碑。DCGAN 首次系统性地将深度卷积架构引入 GAN，显著提升了生成图像的质量和稳定性；WGAN 则从理论角度分析了原始 GAN 的训练问题，提出了使用 Wasserstein 距离替代 Jensen-Shannon 散度的解决方案。

这两种方法分别从实践和理论两个层面推动了 GAN 的发展，至今仍是 GAN 应用中最常用的基础架构。

---

## 2. DCGAN 深度卷积生成对抗网络

### 2.1 核心设计原则

DCGAN 由 Radford 等人在 2015 年提出，是第一个真正稳定运行的深度卷积 GAN。其核心设计原则包括：

**网络架构指南：**
1. 用卷积层替代池化层，生成器使用转置卷积（Fractional Strided Convolutions）进行上采样
2. 在生成器和判别器中都使用批量归一化（Batch Normalization）
3. 移除全连接隐藏层，使用全局池化层
4. 生成器输出层使用 Tanh 激活，其他层使用 ReLU
5. 判别器所有层使用 LeakyReLU 激活

### 2.2 DCGAN 架构图

```
生成器 G:
噪声 z (100维)
    ↓
全连接层 → 重塑为 4×4×1024
    ↓
转置卷积 (stride=2) → 8×8×512 + BN + ReLU
    ↓
转置卷积 (stride=2) → 16×16×256 + BN + ReLU
    ↓
转置卷积 (stride=2) → 32×32×128 + BN + ReLU
    ↓
转置卷积 (stride=2) → 64×64×3 + Tanh
    ↓
生成图像 (64×64×3)

判别器 D:
图像 (64×64×3)
    ↓
卷积 (stride=2) → 32×32×64 + LeakyReLU
    ↓
卷积 (stride=2) → 16×16×128 + BN + LeakyReLU
    ↓
卷积 (stride=2) → 8×8×256 + BN + LeakyReLU
    ↓
卷积 (stride=2) → 4×4×512 + BN + LeakyReLU
    ↓
全局平均池化 → 512维向量
    ↓
Sigmoid → 概率值
```

### 2.3 批量归一化的作用

批量归一化在 DCGAN 中起着关键作用：

- **稳定训练**：减少内部协变量偏移，加速收敛
- **梯度流动**：缓解梯度消失问题
- **正则化效果**：轻微的正则化作用，防止过拟合

但需要注意：
- 判别器的最后一层和生成器的第一层不应使用 BN
- 避免在小批量较小时使用，可能引入不稳定性

---

## 3. Wasserstein GAN (WGAN)

### 3.1 原始 GAN 的理论基础问题

原始 GAN 使用 Jensen-Shannon 散度作为度量：

$$
JSD(p_{data} \| p_G) = \frac{1}{2} D_{KL}(p_{data} \| M) + \frac{1}{2} D_{KL}(p_G \| M)
$$

其中 $M = \frac{1}{2}(p_{data} + p_G)$ 是混合分布。

**问题：** 当两个分布不重叠或重叠可忽略时，JSD 趋于常数 $\log 2$，梯度消失，导致训练困难。

### 3.2 Earth Mover 距离

Wasserstein 距离（又称 Earth Mover Distance）定义为：

$$
W(p_{data}, p_G) = \inf_{\gamma \in \Pi(p_{data}, p_G)} \mathbb{E}_{(x,y) \sim \gamma}[\| x - y \|]
$$

其中 $\Pi(p_{data}, p_G)$ 表示所有以 $p_{data}$ 和 $p_G$ 为边缘分布的联合分布集合。

**直观理解：** 将真实分布 $p_{data}$ 的"质量"搬运到生成分布 $p_G$ 所需要的最小平均距离。

**优势：** 即使两个分布完全不重叠，Wasserstein 距离仍然能够提供有意义的梯度信号。

### 3.3 WGAN 目标函数

通过 Kantorovich-Rubinstein 对偶性，WGAN 的目标函数简化为：

**判别器（批评者）的目标：**
$$
\max_{D \in \text{1-Lipschitz}} \mathbb{E}_{x \sim p_{data}}[D(x)] - \mathbb{E}_{z \sim p_z}[D(G(z))]
$$

**生成器的目标：**
$$
\min_G \mathbb{E}_{z \sim p_z}[D(G(z))] - \mathbb{E}_{x \sim p_{data}}[D(x)]
$$

### 3.4 Lipschitz 约束

WGAN 要求判别器是 1-Lipschitz 函数，即：

$$
\| D(x_1) - D(x_2) \| \leq \| x_1 - x_2 \|
$$

原始 WGAN 使用权重裁剪（Weight Clipping）来满足这个约束，但这可能导致梯度消失或爆炸。

---

## 4. WGAN-GP 梯度惩罚

### 4.1 梯度惩罚原理

WGAN-GP（Wasserstein GAN with Gradient Penalty）由 Gulrajani 等人在 2017 年提出，使用梯度惩罚替代权重裁剪：

$$
L = \mathbb{E}_{\tilde{x} \sim p_G}[D(\tilde{x})] - \mathbb{E}_{x \sim p_{data}}[D(x)] + \lambda \mathbb{E}_{\hat{x} \sim p_{\hat{x}}}[\| \nabla_{\hat{x}} D(\hat{x}) \|_2 - 1]^2
$$

其中 $\hat{x}$ 是从真实样本和生成样本之间均匀采样的插值点：

$$
\hat{x} = \epsilon x + (1 - \epsilon) \tilde{x}, \quad \epsilon \sim U[0, 1]
$$

### 4.2 梯度惩罚 PyTorch 实现

```python
import torch
import torch.nn as nn
import torch.autograd as autograd

class Discriminator(nn.Module):
    """WGAN-GP 判别器"""
    def __init__(self, img_shape=(3, 64, 64)):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(img_shape[0], 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Conv2d(512, 1, 4, stride=1, padding=0),
        )

    def forward(self, img):
        return self.model(img).view(img.size(0), -1)


def compute_gradient_penalty(discriminator, real_images, fake_images, device):
    """计算梯度惩罚项"""
    batch_size = real_images.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1).to(device)

    # 插值样本
    interpolates = alpha * real_images + (1 - alpha) * fake_images
    interpolates = interpolates.requires_grad_(True)

    disc_interpolates = discriminator(interpolates)

    gradients = autograd.grad(
        outputs=disc_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interpolates).to(device),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    gradient_penalty = ((gradient_norm - 1) ** 2).mean()

    return gradient_penalty
```

---

## 5. DCGAN PyTorch 实现

### 5.1 完整 DCGAN 模型

```python
import torch
import torch.nn as nn

class DCGenerator(nn.Module):
    """DCGAN 生成器"""
    def __init__(self, latent_dim=100, channels=3, features_g=64):
        super(DCGenerator, self).__init__()

        self.net = nn.Sequential(
            # 输入: z -> 4x4x1024
            nn.ConvTranspose2d(latent_dim, features_g * 16, 4, 1, 0, bias=False),
            nn.BatchNorm2d(features_g * 16),
            nn.ReLU(True),
            # 4x4 -> 8x8
            nn.ConvTranspose2d(features_g * 16, features_g * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(features_g * 8, features_g * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(features_g * 4, features_g * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(features_g * 2, features_g, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_g),
            nn.ReLU(True),
            # 64x64 -> 64x64 (输出通道)
            nn.ConvTranspose2d(features_g, channels, 4, 2, 1, bias=False),
            nn.Tanh()  # 输出范围 [-1, 1]
        )

    def forward(self, z):
        z = z.view(z.size(0), z.size(1), 1, 1)
        return self.net(z)


class DCDiscriminator(nn.Module):
    """DCGAN 判别器"""
    def __init__(self, channels=3, features_d=64):
        super(DCDiscriminator, self).__init__()

        self.net = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels, features_d, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 -> 16x16
            nn.Conv2d(features_d, features_d * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_d * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 -> 8x8
            nn.Conv2d(features_d * 2, features_d * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_d * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 8x8 -> 4x4
            nn.Conv2d(features_d * 4, features_d * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(features_d * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # 4x4 -> 1x1
            nn.Conv2d(features_d * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img):
        return self.net(img).view(img.size(0), -1)
```

### 5.2 DCGAN 训练循环

```python
def train_dcgan(generator, discriminator, dataloader, optimizer_G, optimizer_D, latent_dim, device, epochs):
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for i, (real_images, _) in enumerate(dataloader):
            batch_size = real_images.size(0)
            real_images = real_images.to(device)

            # 标签
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # ========== 训练判别器 ==========
            optimizer_D.zero_grad()

            # 真实样本损失
            outputs = discriminator(real_images)
            d_loss_real = criterion(outputs, real_labels)

            # 生成假样本
            z = torch.randn(batch_size, latent_dim).to(device)
            fake_images = generator(z)
            outputs = discriminator(fake_images.detach())
            d_loss_fake = criterion(outputs, fake_labels)

            # 总判别器损失
            d_loss = (d_loss_real + d_loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========== 训练生成器 ==========
            optimizer_G.zero_grad()

            z = torch.randn(batch_size, latent_dim).to(device)
            fake_images = generator(z)
            outputs = discriminator(fake_images)
            g_loss = criterion(outputs, real_labels)

            g_loss.backward()
            optimizer_G.step()

            if i % 100 == 0:
                print(f"Epoch [{epoch}/{epochs}] Batch [{i}/{len(dataloader)}] "
                      f"D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f}")
```

---

## 6. DCGAN 与 WGAN 的比较

| 特性 | DCGAN | WGAN |
|------|-------|------|
| **度量方式** | Jensen-Shannon 散度 | Wasserstein 距离 |
| **训练稳定性** | 中等（依赖技巧） | 稳定 |
| **损失函数** | 对数似然（Binary Cross-Entropy） | 线性损失 |
| **梯度特性** | 可能梯度消失/爆炸 | 梯度始终有意义 |
| **收敛性** | 难以判断 | 损失与图像质量相关 |
| **判别器设计** | Sigmoid 输出（概率） | 无激活/线性输出 |

---

## 7. 小结

DCGAN 和 WGAN 分别从工程实践和理论分析两个角度推动了 GAN 的发展：

**DCGAN 的贡献：**
- 系统化地将卷积神经网络引入 GAN
- 确立了深度卷积 GAN 的设计原则
- 批量归一化是稳定训练的关键技术
- 为后续 StyleGAN 等高级架构奠定基础

**WGAN 的贡献：**
- 从理论上解释了 GAN 训练困难的根源（JS 散度问题）
- 提出使用 Wasserstein 距离作为替代度量
- WGAN-GP 的梯度惩罚提供了稳定的训练方法
- 损失函数与生成质量有直接关联，便于监控训练

这两种方法的结合——使用 DCGAN 的深度卷积架构配合 WGAN 的损失函数——是现代 GAN 应用中最常用的组合策略。
