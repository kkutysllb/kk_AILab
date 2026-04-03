# DDIM 与加速采样

---

## 1. 概述

去噪扩散隐式模型（Denoising Diffusion Implicit Models，DDIM）由 Song 等人在 2020 年提出，是一种比原始 DDPM 快 10-100 倍的加速采样方法。DDIM 的核心发现是：扩散模型的采样过程并不必须是马尔可夫的，可以设计确定性的隐式模型来实现更快的采样。

DDIM 的出现解决了扩散模型最大的痛点——极慢的采样速度，使得扩散模型在实际应用中变得可行。同时，DDIM 还引入了 Classifier-Free Guidance（CFG）技术，成为现代文生图模型的核心组件。

---

## 2. DDIM 的核心思想

### 2.1 从 DDPM 到 DDIM

原始 DDPM 的采样过程是随机的马尔可夫过程：

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z
$$

其中 $z \sim \mathcal{N}(0, I)$ 是随机噪声。

DDIM 将这个过程重新解释为一种隐式概率模型，采样轨迹是确定性的（如果 $\sigma_t = 0$）。

### 2.2 非马尔可夫采样

DDIM 定义了一个非马尔可夫的前向过程，其边缘分布与 DDPM 相同，但条件分布不同：

$$
q_\sigma(x_{t-1}|x_t, x_0) = \mathcal{N}\left( \sqrt{1 - \alpha_{t-1} - \sigma_t^2} \cdot x_0 + \sqrt{\sigma_t^2} \cdot x_t, \sigma_t^2 I \right)
$$

当 $\sigma_t = 0$ 时，采样过程完全确定性，$x_{t-1}$ 完全由 $x_t$ 和 $x_0$ 决定。

### 2.3 DDIM 采样公式

给定 $\epsilon_\theta$ 预测的噪声，DDIM 的采样更新公式为：

$$
x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \cdot \underbrace{\left( \frac{x_t - \sqrt{1 - \bar{\alpha}_t} \epsilon_\theta(x_t, t)}{\sqrt{\bar{\alpha}_t}} \right)}_{x_0 \text{ 预测}} + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2} \cdot \epsilon_\theta(x_t, t) + \sigma_t \epsilon_t
$$

其中：
- 当 $\sigma_t = 0$ 时，为完全确定性采样
- 当 $\sigma_t = \sqrt{(1 - \bar{\alpha}_{t-1})/(1 - \bar{\alpha}_t)} \cdot \sqrt{1 - \alpha_t/\bar{\alpha}_t/\bar{\alpha}_{t-1}}$ 时，恢复 DDPM 的随机采样

### 2.4 加速采样的直觉

DDIM 通过跳过中间步骤实现加速。例如，从 $T = 1000$ 步减少到 $S = 50$ 步：

- **原始步数**：$1000 \to 999 \to \dots \to 0$
- **DDIM 步数**：$1000 \to 980 \to 960 \to \dots \to 20 \to 0$（每 20 步采样一次）

由于 DDIM 的非马尔可夫性质，跳过中间步骤不会导致误差累积。

---

## 3. DDIM PyTorch 实现

### 3.1 DDIM 采样器

```python
import torch
import numpy as np

class DDIMSampler:
    """DDIM 加速采样器"""
    def __init__(self, ddpm, eta=0.0):
        """
        ddpm: 训练好的 DDPM 模型
        eta: 0 表示确定性采样, 1 表示近似 DDPM 采样
        """
        self.ddpm = ddpm
        self.eta = eta

        # 预计算系数
        self.alphas = ddpm.alphas
        self.alpha_bar = ddpm.alpha_bar

    def get_schedule(self, num_steps):
        """获取采样时间步序列"""
        # 均匀选择 num_steps 个时间步
        step_list = torch.linspace(0, self.ddpm.timesteps - 1, num_steps, dtype=torch.long)
        # 转换为实际的时间步索引
        timesteps = (step_list.flip(0) + 1).long()
        return timesteps

    @torch.no_grad()
    def sampling(self, shape, device, num_steps=50):
        """DDIM 采样"""
        batch_size = shape[0]

        # 从纯噪声开始
        xt = torch.randn(shape).to(device)

        # 时间步序列（倒序）
        timesteps = self.get_schedule(num_steps)

        for i in range(num_steps):
            t = timesteps[i]
            t_next = timesteps[i + 1] if i < num_steps - 1 else torch.tensor([0])

            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # 预测噪声
            predicted_noise = self.ddpm.network(xt, t_batch)

            # 提取系数
            alpha_t = self.alphas[t].to(device)
            alpha_bar_t = self.alpha_bar[t].to(device)
            alpha_t_next = self.alphas[t_next].to(device) if t_next > 0 else torch.tensor(1.0).to(device)
            alpha_bar_t_next = self.alpha_bar[t_next].to(device) if t_next > 0 else torch.tensor(1.0).to(device)

            # 计算 x_0 预测
            x0_pred = (xt - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)

            # DDIM 更新
            if self.eta > 0:
                # 随机采样（接近 DDPM）
                noise = torch.randn_like(xt)
                sigma_t = self.eta * torch.sqrt((1 - alpha_bar_t_next) / (1 - alpha_bar_t)) * torch.sqrt(1 - alpha_t / alpha_bar_t / alpha_t_next / alpha_bar_t_next)
            else:
                # 确定性采样（DDIM）
                sigma_t = 0
                noise = 0

            xt = torch.sqrt(alpha_bar_t_next) * x0_pred + \
                 torch.sqrt(1 - alpha_bar_t_next - sigma_t ** 2) * predicted_noise + \
                 sigma_t * noise

        return xt

    @torch.no_grad()
    def interpolate(self, xT1, xT2, num_steps=50, lambda_=0.5):
        """在两个噪声之间插值"""
        # 两个起始点
        xt1 = xT1.clone()
        xt2 = xT2.clone()

        timesteps = self.get_schedule(num_steps)

        for i in range(num_steps):
            t = timesteps[i]

            # 分别预测噪声
            pred_noise1 = self.ddpm.network(xt1, t)
            pred_noise2 = self.ddpm.network(xt2, t)

            # 混合预测
            predicted_noise = (1 - lambda_) * pred_noise1 + lambda_ * pred_noise2

            # DDIM 更新步骤
            alpha_bar_t = self.alpha_bar[t].to(xt1.device)
            alpha_t_next = self.alpha_bar[timesteps[i + 1]].to(xt1.device) if i < num_steps - 1 else torch.tensor(1.0).to(xt1.device)

            x0_pred = (xt1 - torch.sqrt(1 - alpha_bar_t) * predicted_noise) / torch.sqrt(alpha_bar_t)

            xt1 = torch.sqrt(alpha_t_next) * x0_pred + torch.sqrt(1 - alpha_t_next) * predicted_noise
            xt2 = xt1.clone()

        return xt1
```

---

## 4. 随机 vs 确定性采样

### 4.1 采样多样性

DDIM 揭示了扩散模型采样过程中的一个重要权衡：

| 采样方式 | $\sigma_t$ | 特点 |
|----------|------------|------|
| **DDPM** | $> 0$ | 高多样性，每次采样不同 |
| **DDIM ($\eta = 1$)** | $> 0$ | 接近 DDPM，多样性高 |
| **DDIM (完全确定性)** | $= 0$ | 低多样性，但一致性高 |

### 4.2 轨迹可视化

确定性 DDIM 的一个重要特性是：**相同的终点的噪声 $x_T$ 总是产生相同的输出 $x_0$**。

这意味着我们可以将扩散模型视为一个从噪声空间到图像空间的确定性映射：

$$
x_0 = f(x_T; \theta)
$$

### 4.3 潜在空间操作

由于 DDIM 的确定性映射，我们可以在噪声空间中进行有意义的插值和操作：

- **噪声插值**：在两个不同噪声之间插值，生成平滑过渡的图像
- **噪声编辑**：修改噪声向量的某些分量，实现对生成图像的编辑

---

## 5. Classifier-Free Guidance (CFG)

### 5.1 CFG 原理

Classifier-Free Guidance 是由 Ho 等人在 2022 年提出的引导技术，用于增强条件扩散模型的生成质量。

CFG 同时训练带条件和不带条件的模型：

$$
\tilde{\epsilon}_\theta(x_t, y) = \epsilon_\theta(x_t, \emptyset) + w \cdot (\epsilon_\theta(x_t, y) - \epsilon_\theta(x_t, \emptyset))
$$

其中：
- $w$ 是引导强度（通常 $7 \sim 15$）
- $\epsilon_\theta(x_t, y)$ 是有条件地预测噪声
- $\epsilon_\theta(x_t, \emptyset)$ 是无条件地预测噪声

### 5.2 为什么 CFG 有效

CFG 的直觉是：条件和无条件预测的差值代表了条件信息对去噪过程的贡献。通过放大这个差值，我们可以增强条件的影响：

- **高 $w$**：更强的条件遵循，图像更符合文本描述，但可能降低多样性
- **低 $w$**：更自然多样，但条件遵循可能较弱

### 5.3 CFG 实现

```python
@torch.no_grad()
def sampling_with_cfg(model, xt, t, y, cfg_scale=7.5, empty_token_id=0):
    """
    使用 CFG 进行条件采样
    model: 接受 (x, t, y) 的扩散模型
    xt: 当前噪声图像
    t: 时间步
    y: 条件 (如文本嵌入)
    cfg_scale: 引导强度
    """
    # 有条件预测
    epsilon_cond = model(xt, t, y)

    # 无条件预测（使用空条件）
    epsilon_uncond = model(xt, t, empty_token_id)

    # CFG 组合
    epsilon = epsilon_uncond + cfg_scale * (epsilon_cond - epsilon_uncond)

    return epsilon
```

---

## 6. 采样步骤与质量权衡

### 6.1 步数 vs 质量

DDIM 允许在采样质量和速度之间进行权衡：

| 采样步数 | 相对速度 | 生成质量 | 适用场景 |
|----------|----------|----------|----------|
| 1000 | 1x | 最高 | 基准评估 |
| 100 | ~10x | 接近最高 | 质量敏感应用 |
| 50 | ~20x | 良好 | 日常使用 |
| 20 | ~50x | 尚可 | 快速预览 |
| 10 | ~100x | 明显下降 | 仅预览 |

### 6.2 最优步数选择

实际应用中的建议：

```python
def select_sampling_steps(quality_needed, default_steps=50):
    """
    根据质量需求选择采样步数
    """
    if quality_needed == "highest":
        return 100  # 或更多
    elif quality_needed == "high":
        return 50
    elif quality_needed == "medium":
        return 20
    elif quality_needed == "preview":
        return 10
    else:
        return default_steps
```

### 6.3 噪声调度的影响

除了步数，噪声调度策略也会影响生成质量：

- **DDIM 噪声调度**：对于加速采样，建议使用与训练不同的噪声调度
- **最优调度选择**：一些研究表明，训练和采样的噪声调度应该匹配

---

## 7. 小结

DDIM 及相关技术解决了扩散模型的最大应用瓶颈：

**DDIM 核心贡献：**
- 非马尔可夫采样过程
- 确定性采样（$\sigma_t = 0$）实现 10-100 倍加速
- 保持与 DDPM 相当的生成质量
- 支持有意义的噪声空间操作

**Classifier-Free Guidance：**
- 无需外部分类器的引导技术
- 通过条件/无条件预测的差异实现引导
- CFG 强度 $w$ 控制条件遵循与多样性的权衡
- 是现代文生图模型的核心组件

**采样优化总结：**
| 技术 | 加速比 | 质量影响 |
|------|--------|----------|
| DDIM (50 步) | ~20x | 接近原始 |
| DDIM (20 步) | ~50x | 轻微下降 |
| CFG ($w=7.5$) | 1x | 显著提升 |

DDIM 的出现使得高质量图像生成变得实用化，为后续 Stable Diffusion 等大规模应用奠定了基础。
