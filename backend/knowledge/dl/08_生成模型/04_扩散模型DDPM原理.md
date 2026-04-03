# 扩散模型 DDPM 原理

---

## 1. 概述

扩散模型（Diffusion Model）是近年来在生成式人工智能领域取得突破性进展的生成模型。2020 年提出的去噪扩散概率模型（Denoising Diffusion Probabilistic Model，DDPM）奠定了现代扩散模型的基础，随后 DDIM、Stable Diffusion 等模型都是在这一框架上的改进。

与 GAN 不同，扩散模型通过一个逐步加噪的正向过程和一个逐步去噪的反向过程来实现数据生成。这种渐进式的生成方式使得扩散模型能够生成高质量、多样化的样本，同时训练过程比 GAN 更加稳定。

---

## 2. 正向扩散过程

### 2.1 逐步加噪

正向扩散过程（Forward Process）是一个预先定义的马氏链，它逐步向真实数据添加高斯噪声，直到数据完全被噪声淹没。

给定真实数据样本 $x_0 \sim q(x_0)$，正向过程在 $T$ 步内逐步添加噪声：

$$
q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I)
$$

其中 $\beta_t$ 是第 $t$ 步的噪声方差调度（通常从 $10^{-4}$ 线性增加到 $0.02$）。

### 2.2 封闭形式采样

由于高斯噪声的叠加性质，我们可以直接采样任意时间步 $t$ 的 $x_t$ 而不需要逐步计算：

$$
q(x_t | x_0) = \mathcal{N}\left(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I\right)
$$

其中：
- $\alpha_t = 1 - \beta_t$
- $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$

这意味着给定 $x_0$，我们可以直接计算出任意 $x_t$：

$$
x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
$$

### 2.3 方差调度

常用的噪声调度策略：

**线性调度（Linear）：**
$$
\beta_t = \beta_1 + \frac{t}{T}(\beta_T - \beta_1)
$$

**余弦调度（Cosine）：**
$$
\beta_t = \beta_{min} + \frac{1}{2}(\beta_{max} - \beta_{min})(1 + \cos(\frac{t}{T}\pi))
$$

余弦调度通常能够产生更好的效果，因为噪声水平在整个过程中更加平滑。

---

## 3. 反向去噪过程

### 3.1 学习去噪

反向过程（Reverse Process）是我们需要学习的：给定 $x_t$，预测 $x_{t-1}$。

理论上，当 $\beta_t$ 足够小时，反向过程 $q(x_{t-1}|x_t)$ 也是高斯分布：

$$
q(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2 I)
$$

但我们不知道真实的 $\mu$ 和 $\sigma$，需要用神经网络 $\theta$ 来近似。

### 3.2 损失函数推导

通过变分推断，DDPM 的目标是最大化真实数据的对数似然下界（ELBO）：

$$
L = L_{simple} + L_{vlb}
$$

其中简化损失为噪声预测损失：

$$
L_{simple} = \mathbb{E}_{t, x_0, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]
$$

其中 $\epsilon_\theta$ 是预测噪声的网络。

### 3.3 简化损失的有效性

研究发现，简化损失 $L_{simple}$ 已经足够有效，而复杂的 $L_{vlb}$ 带来的提升有限。简化损失的优势：

- 计算简单高效
- 梯度噪声较小
- 训练稳定
- 生成质量好

---

## 4. U-Net 主干网络

### 4.1 噪声预测网络

DDPM 通常使用 U-Net 架构作为噪声预测网络 $\epsilon_\theta(x_t, t)$：

- **编码器（下采样）**：提取图像特征，逐步降低分辨率
- **解码器（上采样）**：逐步恢复空间信息
- **跳跃连接**：保留细粒度空间信息
- **时间步嵌入**：将时间步 $t$ 编码后加入到各层

### 4.2 时间步嵌入

时间步信息通过正弦位置编码注入网络：

```python
import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    """时间步正弦位置编码"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
```

### 4.3 U-Net 实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """带时间步条件的残差块"""
    def __init__(self, in_channels, out_channels, time_dim=None):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # 时间步条件映射
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        ) if time_dim else None

        # 残差连接
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

        # Group Normalization
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)

    def forward(self, x, time_emb=None):
        h = self.norm1(x)
        h = F.silu(h)

        h = self.conv1(h)

        if time_emb is not None:
            h = h + self.time_mlp(time_emb)[:, :, None, None]

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)

        return h + self.shortcut(x)


class UNet(nn.Module):
    """DDPM 使用的 U-Net 主干网络"""
    def __init__(self, in_channels=3, base_channels=128, channel_mults=(1, 2, 4, 8)):
        super().__init__()

        self.base_channels = base_channels
        time_dim = base_channels * 4

        # 时间步编码
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim)
        )

        # 初始卷积
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # 编码器（下采样）
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()

        channels = [base_channels]
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            self.encoders.append(ResidualBlock(channels[-1], out_ch, time_dim))
            channels.append(out_ch)
            if i != len(channel_mults) - 1:
                self.downs.append(nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1))

        # 中间层
        self.mid = ResidualBlock(channels[-1], channels[-1], time_dim)

        # 解码器（上采样）
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()

        for i, mult in reversed(list(enumerate(channel_mults))):
            self.ups.append(nn.ConvTranspose2d(channels[i+1], channels[i+1], 2, 2))
            self.decoders.append(ResidualBlock(channels[i+1] + channels[i], channels[i], time_dim))

        # 输出层
        self.norm = nn.GroupNorm(8, base_channels)
        self.final_conv = nn.Conv2d(base_channels, in_channels, 3, padding=1)

    def forward(self, x, time):
        # 时间步编码
        t = self.time_mlp(time)

        # 初始特征
        x = self.init_conv(x)

        # 编码器
        enc_features = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x, t)
            enc_features.append(x)
            x = down(x)

        # 中间层
        x = self.mid(x, t)

        # 解码器
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(enc_features)):
            x = up(x)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x, t)

        # 输出噪声
        x = self.norm(x)
        x = F.silu(x)
        x = self.final_conv(x)

        return x
```

---

## 5. DDPM PyTorch 实现

### 5.1 完整 DDPM 模型

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

class DDPM(nn.Module):
    """去噪扩散概率模型"""
    def __init__(self, network, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()

        self.network = network
        self.timesteps = timesteps

        # 噪声调度
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)

    def forward_diffusion(self, x0, t, device):
        """正向加噪过程"""
        noise = torch.randn_like(x0).to(device)
        sqrt_alpha_bar = self.alpha_bar[t][:, None, None, None].to(device)
        sqrt_one_minus_alpha_bar = torch.sqrt(1 - sqrt_alpha_bar ** 2).to(device)

        # 公式: x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * noise
        xt = sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
        return xt, noise

    def training_loss(self, x0, device):
        """计算训练损失"""
        batch_size = x0.shape[0]

        # 随机采样时间步
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()

        # 正向扩散得到 x_t 和添加的噪声
        xt, added_noise = self.forward_diffusion(x0, t, device)

        # 网络预测噪声
        predicted_noise = self.network(xt, t)

        # MSE 损失
        loss = F.mse_loss(predicted_noise, added_noise)
        return loss

    @torch.no_grad()
    def sampling(self, shape, device):
        """从纯噪声生成样本"""
        # 从纯噪声开始
        xt = torch.randn(shape).to(device)

        # 逐步去噪
        for t in reversed(range(self.timesteps)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)

            # 预测噪声
            predicted_noise = self.network(xt, t_batch)

            # 计算均值
            alpha = self.alphas[t]
            alpha_bar = self.alpha_bar[t]

            # 公式推导的去噪步骤
            mean = (xt - (1 - alpha) / torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)

            # 添加噪声（除了最后一步）
            if t > 0:
                noise = torch.randn_like(xt)
                variance = self.betas[t]
                xt = mean + torch.sqrt(variance) * noise
            else:
                xt = mean

        return xt
```

### 5.2 训练循环

```python
def train_ddpm(ddpm, dataloader, optimizer, device, epochs):
    ddpm.to(device)

    for epoch in range(epochs):
        epoch_loss = 0.0

        for batch_idx, (images, _) in enumerate(dataloader):
            images = images.to(device)

            optimizer.zero_grad()

            # 计算损失
            loss = ddpm.training_loss(images, device)

            # 反向传播
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        # 每个 epoch 结束后生成样本
        if (epoch + 1) % 10 == 0:
            samples = ddpm.sampling((16, 3, 32, 32), device)
            # 可视化 samples
```

---

## 6. DDPM 与 GAN 的比较

| 特性 | DDPM | GAN |
|------|------|-----|
| **训练稳定性** | 稳定（重参数化技巧） | 不稳定（需要平衡 G/D） |
| **生成质量** | 高（渐进式生成） | 高（对抗训练） |
| **多样性** | 好（隐变量均匀分布） | 较差（模式崩溃） |
| **采样速度** | 慢（1000+ 步） | 快（单步） |
| **损失函数** | MSE（简单） | 对抗损失（复杂） |
| **理论保证** | 变分推断（强） | 启发式（弱） |
| **模型规模** | 通常较大 | 可大可小 |

---

## 7. 小结

DDPM 通过两个对称的马尔可夫链实现数据生成：

**正向过程（已知）：**
- 逐步添加高斯噪声 $q(x_t|x_{t-1})$
- 封闭形式采样：$x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$

**反向过程（学习）：**
- 学习去噪 $p_\theta(x_{t-1}|x_t)$
- 预测添加的噪声 $\epsilon_\theta(x_t, t)$
- 简化损失：$L = \mathbb{E}[\| \epsilon - \epsilon_\theta(x_t, t) \|^2]$

**U-Net 主干网络：**
- 编码器-解码器架构 + 跳跃连接
- 时间步正弦位置编码
- Group Normalization 稳定训练

DDPM 虽然采样速度较慢，但训练稳定性和生成多样性方面的优势使其成为现代高质量图像生成的基础，后续的 DDIM、Stable Diffusion 等模型都是在这一框架上的改进。
