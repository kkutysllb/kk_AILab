# Stable Diffusion 架构

---

## 1. 概述

Stable Diffusion 是由 Stability AI 在 2022 年发布的开源图像生成模型，是首个面向公众的大规模文生图（Text-to-Image）扩散模型。Stable Diffusion 的核心创新在于 latent diffusion（潜在扩散）架构，它将扩散过程从像素空间转移到压缩的潜在空间，大幅降低了计算成本，使得高质量图像生成在消费级 GPU 上成为可能。

Stable Diffusion 的成功源于三个关键组件的结合：VAE 潜在空间、U-Net 噪声预测网络、以及 CLIP 文本编码器。

---

## 2. Latent Diffusion 原理

### 2.1 像素空间的问题

传统扩散模型（如 DDPM）在像素空间操作，对于 512×512×3 的图像，每次迭代需要处理约 786,000 个像素值。这导致：

- 巨大的计算和内存开销
- 训练和推理速度极慢
- 难以扩展到高分辨率图像

### 2.2 潜在空间的优势

Latent Diffusion 将扩散过程转移到压缩的潜在空间：

$$
z_t = \mathcal{E}(x), \quad x \approx \mathcal{D}(z_t)
$$

其中 $\mathcal{E}$ 是编码器，$\mathcal{D}$ 是解码器（VAE）。典型的压缩比是 8 倍，意味着 512×512 的图像在潜在空间只有 64×64。

**计算量对比（以 512×512 图像为例）：**

| 空间 | 分辨率 | 元素数量 | 相对计算量 |
|------|--------|----------|------------|
| 像素空间 | 512×512 | 786,432 | 1x |
| 潜在空间 (8x) | 64×64 | 4,096 | ~192x 加速 |

### 2.3 感知压缩 vs 语义压缩

Stable Diffusion 的 VAE 实现的是"感知压缩"（Perceptual Compression）而非"语义压缩"：

- **感知压缩**：移除高频噪声细节，保留主要视觉特征
- **语义压缩**：保留高层语义信息（如物体、场景）

VAE 的压缩比例经过设计，既能大幅降低计算成本，又不会丢失生成图像所需的细节。

---

## 3. VAE 变分自编码器

### 3.1 VAE 架构

Stable Diffusion 使用的 VAE 是基于残差网络的层次化自编码器：

```python
import torch
import torch.nn as nn

class VAE(nn.Module):
    """Stable Diffusion 使用的 VAE"""
    def __init__(self, in_channels=3, latent_dim=4, base_channels=128):
        super().__init__()

        # 编码器
        self.encoder = Encoder(in_channels, latent_dim, base_channels)
        # 解码器
        self.decoder = Decoder(latent_dim, in_channels, base_channels)
        # 量化层（用于学习离散潜在表示）
        self.quant_conv = nn.Conv2d(2 * latent_dim, 2 * latent_dim, 1)

    def encode(self, x):
        """编码图像到潜在空间"""
        h = self.encoder(x)
        moments = self.quant_conv(h)
        mean, logvar = torch.chunk(moments, 2, dim=1)
        # 重参数化采样
        logvar = torch.clamp(logvar, -30.0, 20.0)
        std = torch.exp(0.5 * logvar)
        z = mean + std * torch.randn_like(std)
        return z

    def decode(self, z):
        """从潜在空间解码图像"""
        return self.decoder(self.quant_conv(torch.cat([z, z], dim=1)))
```

### 3.2 损失函数

VAE 的训练目标结合了重建损失和 KL 散度正则化：

$$
L_{VAE} = \mathbb{E}_{z \sim q_\phi(z|x)}[\log p_\theta(x|z)] - \beta D_{KL}(q_\phi(z|x) \| p(z))
$$

其中：
- 重建损失确保解码器能够恢复原始图像
- KL 散度确保潜在分布接近标准正态分布
- $\beta$ 是权衡参数

### 3.3 VAE 在生成中的作用

VAE 在 Stable Diffusion 中有几个关键作用：

1. **下采样**：将高分辨率图像压缩为低维潜在表示
2. **上采样**：将去噪后的潜在表示恢复为图像
3. **细 节增强**：VAE 解码器能够恢复高频细节，提升图像质量

---

## 4. U-Net 与 Cross-Attention

### 4.1 条件潜在扩散

Stable Diffusion 的核心是条件潜在扩散模型：

$$
p_\theta(x_{t-1}|x_t, y) = \mathcal{N}(\mu_\theta(x_t, t, c(y)), \sigma_t^2 I)
$$

其中 $c(y)$ 是条件 $y$（文本）的嵌入表示。

### 4.2 Cross-Attention 机制

为了将文本条件融入扩散过程，U-Net 使用了 Cross-Attention 层：

```python
class CrossAttention(nn.Module):
    """交叉注意力层"""
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64):
        super().__init__()

        self.heads = heads
        self.dim_head = dim_head
        hidden_dim = heads * dim_head

        context_dim = context_dim or query_dim

        self.to_q = nn.Linear(query_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(context_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(context_dim, hidden_dim, bias=False)
        self.to_out = nn.Linear(hidden_dim, query_dim)

    def forward(self, x, context=None, mask=None):
        """
        x: 潜在表示 (B, N, D)
        context: 文本嵌入 (B, M, D_text)
        """
        h = self.heads

        q = self.to_q(x)
        context = context if context is not None else x
        k = self.to_k(context)
        v = self.to_v(context)

        # 多头注意力
        q, k, v = [t.reshape(t.size(0), -1, h, self.dim_head).transpose(1, 2)
                   for t in [q, k, v]]

        # 注意力计算
        sim = torch.einsum('b h n d, b h m d -> b h n m', q, k) / (self.dim_head ** 0.5)

        if mask is not None:
            sim = sim.masked_fill(mask == 0, float('-inf'))

        attn = sim.softmax(dim=-1)

        out = torch.einsum('b h n m, b h m d -> b h n d', attn, v)
        out = out.transpose(1, 2).reshape(out.size(0), -1, h * self.dim_head)

        return self.to_out(out)
```

### 4.3 带条件的 U-Net 结构

```python
class UNetWithCondition(nn.Module):
    """用于条件生成的 U-Net"""
    def __init__(self, latent_dim=4, text_dim=768, base_channels=320):
        super().__init__()

        self.time_embedding = TimeEmbedding(base_channels)
        self.text_embedding = nn.Linear(text_dim, base_channels * 4)

        # 编码器（带文本 Cross-Attention）
        self.encoders = nn.ModuleList([
            ResBlock(latent_dim, base_channels, self.time_dim),
            ResBlock(base_channels, base_channels, self.time_dim, text_dim),
            # ...
        ])

        # 中间层（带文本 Cross-Attention）
        self.mid = ResBlock(base_channels, base_channels, self.time_dim, text_dim)

        # 解码器（带文本 Cross-Attention 和跳跃连接）
        self.decoders = nn.ModuleList([
            # ...
        ])

    def forward(self, z, t, text_emb):
        """
        z: 噪声潜在表示 (B, 4, 64, 64)
        t: 时间步
        text_emb: 文本嵌入 (B, seq_len, 768)
        """
        # 时间步嵌入
        t_emb = self.time_embedding(t)
        t_emb = self.text_embedding(t_emb)  # 映射到网络维度

        # 文本嵌入用于 Cross-Attention
        # ... 编码器前向传播 ...

        return z  # 去噪后的潜在表示
```

---

## 5. CLIP 文本编码

### 5.1 CLIP 原理

CLIP（Contrastive Language-Image Pre-training）是由 OpenAI 训练的多模态模型，能够理解和关联图像与文本。Stable Diffusion 使用 CLIP 的文本编码器将文本转换为特征向量。

CLIP 的核心是对比学习损失：
$$
L = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(I_i \cdot T_i / \tau)}{\sum_{j=1}^{N} \exp(I_i \cdot T_j / \tau)}
$$

其中 $\tau$ 是温度参数，$I_i$ 和 $T_i$ 是匹配的图像-文本对的嵌入。

### 5.2 文本处理流程

Stable Diffusion 的文本处理流程：

1. **分词（Tokenization）**：将文本分割为词元（tokens）
2. **嵌入（Embedding）**：将词元转换为向量表示
3. **位置编码**：添加位置信息
4. **Transformer 编码**：通过 CLIP Transformer 获取上下文感知表示
5. **池化**：获取全局文本嵌入

### 5.3 CLIP 文本编码实现

```python
from transformers import CLIPTextModel, CLIPTokenizer

class CLIPTextEncoder:
    """CLIP 文本编码器封装"""
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModel.from_pretrained(model_name)

    @torch.no_grad()
    def encode(self, texts, max_length=77):
        """
        texts: 文本列表
        return: 文本嵌入 (B, seq_len, 768)
        """
        # 分词
        tokens = self.tokenizer(
            texts,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids

        # 编码
        outputs = self.model(tokens)
        return outputs.last_hidden_state  # (B, seq_len, 768)
```

---

## 6. 图像生成 Pipeline

### 6.1 完整生成流程

```python
import torch
from diffusers import StableDiffusionPipeline

class StableDiffusionGenerator:
    """Stable Diffusion 图像生成器"""
    def __init__(self, model_path="stabilityai/stable-diffusion-2-1"):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16
        )

    @torch.no_grad()
    def generate(self, prompt, negative_prompt="", num_inference_steps=50,
                 guidance_scale=7.5, height=512, width=512):
        """文生图"""
        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width
        ).images[0]

        return image
```

### 6.2 Image-to-Image 流程

Image-to-Image（Img2Img）利用 Stable Diffusion 在已有图像基础上进行改造：

```python
def img2img(original_image, prompt, strength=0.75, guidance_scale=7.5):
    """
    original_image: PIL Image 或 torch.Tensor
    strength: 噪声强度，1 表示完全重新生成，0 表示保持原样
    """
    # 1. 将原图编码到潜在空间
    latents = vae.encode(original_image)

    # 2. 确定添加的噪声量
    # strength 决定噪声水平
    noise_latents = torch.randn_like(latents)
    timesteps = int((1 - strength) * 1000)

    # 3. 添加噪声
    noisy_latents = sqrt(alpha_bar[timesteps]) * latents + \
                    sqrt(1 - alpha_bar[timesteps]) * noise_latents

    # 4. 去噪过程（条件为 prompt）
    denoised_latents = ddpm.denoise(noisy_latents, prompt, timesteps)

    # 5. 解码回像素空间
    generated_image = vae.decode(denoised_latents)

    return generated_image
```

### 6.3 Inpainting 流程

Inpainting 是在指定区域生成新内容的技术：

```python
def inpainting(image, mask, prompt):
    """
    image: 原始图像
    mask: 蒙版（白色表示需要生成，黑色表示保留）
    prompt: 文本提示
    """
    # 1. 编码图像
    latents = vae.encode(image)

    # 2. 只在蒙版区域添加噪声
    # 蒙版区域添加噪声，非蒙版区域保持不变
    noise = torch.randn_like(latents)
    masked_latents = latents * (1 - mask) + noise * mask

    # 3. 带蒙版条件的去噪
    denoised_latents = ddpm.denoise_with_mask(
        masked_latents,
        prompt,
        mask
    )

    # 4. 解码
    result = vae.decode(denoised_latents)

    # 5. 混合：保留非蒙版区域
    final = image * (1 - mask) + result * mask

    return final
```

---

## 7. ControlNet 控制网络

### 7.1 ControlNet 原理

ControlNet 是由张吕等人在 2023 年提出的神经网络架构，用于对扩散模型的生成过程进行精确控制。ControlNet 通过额外的输入条件（如边缘图、姿态、骨骼等）来控制图像生成。

**核心思想：** 复制 U-Net 的编码器部分作为"训练分支"，冻结原始 U-Net 的权重，只训练额外的控制分支。

### 7.2 ControlNet 结构

```
输入条件 c (如边缘图)
       ↓
Conv Block 1 → Zero Conv → 连接到 U-Net 中层 1
       ↓
Conv Block 2 → Zero Conv → 连接到 U-Net 中层 2
       ↓
     ...
       ↓
Conv Block N → Zero Conv → 连接到 U-Net 中层 N
```

**Zero Convolution：** ControlNet 使用零初始化的 1×1 卷积，确保初始输出为零，不会干扰预训练模型的输出。

### 7.3 常用 ControlNet 类型

| ControlNet 类型 | 输入条件 | 应用场景 |
|----------------|----------|----------|
| Canny Edge | 边缘检测图 | 精确轮廓控制 |
| M-LSD | 线段检测 | 建筑、室内设计 |
| HED Edge | 软边缘 | 图像编辑 |
| Human Pose | 骨骼姿态 | 人物姿态控制 |
| Depth | 深度图 | 空间结构控制 |
| Normal Map | 法线图 | 3D 表面控制 |

---

## 8. 小结

Stable Diffusion 代表了现代图像生成模型的最高水平，其架构整合了多个关键技术：

**Latent Diffusion 架构：**
- VAE 压缩到潜在空间，8 倍下采样
- U-Net 在低维空间进行扩散，大幅降低计算成本
- Cross-Attention 机制融入文本条件

**核心组件：**
- **VAE**：感知压缩，平衡计算效率和图像质量
- **U-Net + Cross-Attention**：文本条件的潜在扩散
- **CLIP Text Encoder**：将文本转换为可用的条件嵌入

**扩展能力：**
- **Image-to-Image**：在原图基础上改造
- **Inpainting**：局部区域编辑
- **ControlNet**：多模态条件控制

Stable Diffusion 的开源使得高质量图像生成技术民主化，成为生成式人工智能领域最重要的里程碑之一。
