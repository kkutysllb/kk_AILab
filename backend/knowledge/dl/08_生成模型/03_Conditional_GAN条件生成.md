# Conditional GAN 条件生成对抗网络

---

## 1. 概述

条件生成对抗网络（Conditional GAN，CGAN）由 Mehdi Mirza 和 Simon Osindero 在 2014 年提出，是 GAN 的重要扩展。原始 GAN 无条件地从随机噪声生成样本，而 CGAN 通过引入条件信息（类别标签、文本描述、图像等）来控制生成过程，实现有条件的样本生成。

CGAN 的核心思想简单而强大：将条件信息同时输入生成器和判别器，使生成过程受到条件的约束和引导。这使得 GAN 从一个无监督生成模型转变为半监督/条件生成模型。

---

## 2. CGAN 架构与原理

### 2.1 条件信息引入

在原始 GAN 中，生成器 $G$ 只接收噪声 $z$：

$$
G: z \rightarrow G(z)
$$

在 CGAN 中，生成器同时接收噪声 $z$ 和条件信息 $y$：

$$
G: (z, y) \rightarrow G(z|y)
$$

判别器也相应地同时接收真实/生成样本和条件信息：

$$
D: (x, y) \rightarrow D(x|y)
$$

### 2.2 CGAN 目标函数

CGAN 的目标函数在原始 GAN 基础上加入了条件信息：

$$
\min_G \max_D L(D, G) = \mathbb{E}_{x \sim p_{data}}[\log D(x|y)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z|y)|y))]
$$

条件 $y$ 可以是任意形式：
- 类别标签（one-hot 编码）
- 文本嵌入
- 图像特征
- 多模态信息的组合

### 2.3 CGAN 网络结构

```
生成器 G:
噪声 z ──┐
         ├──→ concat → 全连接/卷积层 → 生成图像
条件 y ──┘

判别器 D:
真实/生成图像 ──┐
                ├──→ concat → 全连接/卷积层 → 概率输出
条件 y ─────────┘
```

---

## 3. 类别标签条件生成

### 3.1 嵌入层实现

最常见的 CGAN 应用是基于类别标签生成对应类别的图像。实现方式有两种：

**方式一：标签嵌入 + 拼接**

```python
import torch
import torch.nn as nn

class ConditionalGenerator(nn.Module):
    """带类别条件的生成器"""
    def __init__(self, latent_dim=100, num_classes=10, img_shape=(1, 28, 28)):
        super(ConditionalGenerator, self).__init__()

        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.img_shape = img_shape

        # 标签嵌入与噪声拼接后通过全连接层
        self.model = nn.Sequential(
            nn.Linear(latent_dim + latent_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, int(torch.prod(torch.tensor(img_shape)))),
            nn.Tanh()
        )

    def forward(self, z, labels):
        # 嵌入标签并与噪声拼接
        label_embedding = self.label_emb(labels)
        gen_input = torch.cat([z, label_embedding], dim=1)
        img = self.model(gen_input)
        return img.view(img.size(0), *self.img_shape)


class ConditionalDiscriminator(nn.Module):
    """带类别条件的判别器"""
    def __init__(self, num_classes=10, img_shape=(1, 28, 28)):
        super(ConditionalDiscriminator, self).__init__()

        self.label_emb = nn.Embedding(num_classes, int(torch.prod(torch.tensor(img_shape))))

        self.model = nn.Sequential(
            nn.Linear(int(torch.prod(torch.tensor(img_shape))) + int(torch.prod(torch.tensor(img_shape))), 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img, labels):
        # 嵌入标签并与图像拼接
        label_embedding = self.label_emb(labels)
        d_in = torch.cat([img.view(img.size(0), -1), label_embedding], dim=1)
        validity = self.model(d_in)
        return validity
```

### 3.2 训练过程

```python
def train_cgan(generator, discriminator, dataloader, optimizer_G, optimizer_D,
               latent_dim, num_classes, device, epochs):
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        for real_images, labels in dataloader:
            batch_size = real_images.size(0)
            real_images = real_images.to(device)
            labels = labels.to(device)

            # 标签
            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)

            # ========== 训练判别器 ==========
            optimizer_D.zero_grad()

            # 真实样本 + 对应标签
            d_loss_real = criterion(discriminator(real_images, labels), valid)

            # 生成假样本 + 随机标签（训练判别器识别错误标签）
            z = torch.randn(batch_size, latent_dim).to(device)
            fake_labels = torch.randint(0, num_classes, (batch_size,)).to(device)
            fake_images = generator(z, fake_labels)
            d_loss_fake = criterion(discriminator(fake_images.detach(), fake_labels), fake)

            d_loss = (d_loss_real + d_loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========== 训练生成器 ==========
            optimizer_G.zero_grad()

            z = torch.randn(batch_size, latent_dim).to(device)
            gen_labels = torch.randint(0, num_classes, (batch_size,)).to(device)
            fake_images = generator(z, gen_labels)
            g_loss = criterion(discriminator(fake_images, gen_labels), valid)

            g_loss.backward()
            optimizer_G.step()
```

---

## 4. 图像到图像翻译

### 4.1 Pix2Pix 有配对图像翻译

Pix2Pix 是由 Isola 等人在 2016 年提出的图像到图像翻译框架，使用条件 GAN 实现有配对数据的图像转换。

**核心思想：**  Pix2Pix 的生成器接收源域图像作为条件，而不是随机噪声：

$$
G: x \rightarrow y
$$

判别器接收成对图像 $(x, y)$ 或 $(x, G(x))$，判断是否是真实配对。

**Pix2Pix 损失函数：**

$$
L = \underbrace{\mathbb{E}_{x,y}[\log D(x,y)]}_{\text{判别器损失}} + \underbrace{\mathbb{E}_{x,z}[\log(1-D(x,G(x,z)))]}_{\text{生成器对抗损失}} + \underbrace{\lambda L_{L1}(G)}_{\text{重建损失}}
$$

L1 重建损失确保生成图像与目标图像在像素级别的相似性：

$$
L_{L1}(G) = \mathbb{E}_{x,y,z}[\| y - G(x,z) \|_1]
$$

### 4.2 Pix2Pix PyTorch 实现

```python
class UNetGenerator(nn.Module):
    """U-Net 生成器用于 Pix2Pix"""
    def __init__(self, input_channels=3, output_channels=3):
        super(UNetGenerator, self).__init__()

        def down_block(in_channels, out_channels, normalize=True):
            layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        def up_block(in_channels, out_channels, dropout=False):
            layers = [
                nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1),
                nn.BatchNorm2d(out_channels)
            ]
            if dropout:
                layers.append(nn.Dropout(0.5))
            layers.append(nn.ReLU(True))
            return layers

        # 编码器（下采样）
        self.enc1 = nn.Sequential(*down_block(input_channels, 64, normalize=False))
        self.enc2 = nn.Sequential(*down_block(64, 128))
        self.enc3 = nn.Sequential(*down_block(128, 256))
        self.enc4 = nn.Sequential(*down_block(256, 512))
        self.enc5 = nn.Sequential(*down_block(512, 512))
        self.enc6 = nn.Sequential(*down_block(512, 512))

        # 解码器（上采样）+ 跳跃连接
        self.dec1 = nn.Sequential(*up_block(512, 512, dropout=True))
        self.dec2 = nn.Sequential(*up_block(1024, 512, dropout=True))
        self.dec3 = nn.Sequential(*up_block(1024, 512, dropout=True))
        self.dec4 = nn.Sequential(*up_block(1024, 256))
        self.dec5 = nn.Sequential(*up_block(512, 128))
        self.dec6 = nn.Sequential(*up_block(256, 64))

        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, output_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # 编码
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)

        # 解码（带跳跃连接）
        d1 = self.dec1(e6)
        d2 = self.dec2(torch.cat([d1, e5], 1))
        d3 = self.dec3(torch.cat([d2, e4], 1))
        d4 = self.dec4(torch.cat([d3, e3], 1))
        d5 = self.dec5(torch.cat([d4, e2], 1))
        d6 = self.dec6(torch.cat([d5, e1], 1))

        return self.final(d6)


class PatchDiscriminator(nn.Module):
    """Patch GAN 判别器"""
    def __init__(self, input_channels=6):  # 输入为条件图像+目标/生成图像
        super(PatchDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, 1, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, 1, 1)  # 输出为 patch 级别的预测
        )

    def forward(self, x, y):
        # 拼接条件图像和目标/生成图像
        xy = torch.cat([x, y], dim=1)
        return self.model(xy)
```

---

## 5. CycleGAN 无配对图像翻译

### 5.1 循环一致性思想

CycleGAN 由 Zhu 等人在 2017 年提出，实现了无配对数据的图像到图像翻译。其核心思想是循环一致性（Cycle Consistency）：

$$
x \xrightarrow{G} y \xrightarrow{F} \hat{x} \approx x
$$

如果将图像从域 X 转换到域 Y，再从域 Y 转换回域 X，应该得到与原始图像相似的结果。

### 5.2 CycleGAN 目标函数

**对抗损失：** 两个域各自使用独立的 GAN

$$
L_{GAN}(G, D_Y, X, Y) = \mathbb{E}_{y \sim p_{data}}[\log D_Y(y)] + \mathbb{E}_{x \sim p_{data}}[\log(1 - D_Y(G(x)))]
$$

**循环一致性损失：**

$$
L_{cyc}(G, F) = \mathbb{E}_{x \sim p_{data}}[\| F(G(x)) - x \|_1] + \mathbb{E}_{y \sim p_{data}}[\| G(F(y)) - y \|_1]
$$

**总损失：**

$$
L = L_{GAN}(G, D_Y, X, Y) + L_{GAN}(F, D_X, Y, X) + \lambda L_{cyc}(G, F)
$$

### 5.3 CycleGAN 应用场景

| 应用 | 域 X | 域 Y |
|------|------|------|
| 马到斑马 | 马的照片 | 斑马的照片 |
| 莫奈到照片 | 莫奈画作 | 真实照片 |
| 夏季到冬季 | 夏季风景 | 冬季风景 |
| 苹果到橙子 | 苹果 | 橙子 |

---

## 6. CGAN 的应用领域

### 6.1 文本到图像生成

将文本描述作为条件，生成符合描述的图像：

$$
y = \text{CLIP}(text) \xrightarrow{} G(y, z)
$$

### 6.2 图像编辑与操作

- **风格迁移**：以目标风格作为条件
- **人脸属性编辑**：以目标属性（年龄、发型等）作为条件
- **超分辨率**：以低分辨率图像作为条件

### 6.3 数据增强

在数据稀缺场景下，使用 CGAN 生成带标签的增强数据：

- 医学影像增强
- 罕见类别样本生成
- 保护隐私的数据生成

---

## 7. 小结

条件 GAN 扩展了原始 GAN 的能力边界：

- **条件生成**：通过引入条件信息 $y$，实现对生成过程的控制
- **类别条件**：基于标签生成特定类别的样本
- **Pix2Pix**：有配对数据的图像到图像转换
- **CycleGAN**：无配对数据的图像到图像转换
- **循环一致性**：CycleGAN 的核心约束，保证转换的可逆性

CGAN 的条件机制为后续更复杂的生成模型（如扩散模型）提供了重要的思想基础，使得条件生成成为现代生成式人工智能的标准范式。
