# PPO 原理

---

## 1. PPO 的诞生动机

Proximal Policy Optimization（PPO，近端策略优化）由 OpenAI 的 Schulman 等人于 2017 年在论文 "Proximal Policy Optimization Algorithms" 中首次提出。PPO 的设计哲学可以概括为：**将 TRPO 的核心思想（限制策略更新的幅度）用一种计算上更简洁、更易于实现的方式表达出来。**

回顾 TRPO 的核心优化问题：

$$\theta_{\text{new}} = \arg\max_\theta \mathbb{E}\left[\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} \cdot A^{\pi_{\theta_{\text{old}}}}(s, a)\right] \quad \text{s.t.} \quad \mathbb{E}[KL(\pi_{\theta_{\text{old}}} || \pi_\theta)] \leq \bar{D}_{KL}$$

TRPO 虽然在理论上优雅，但存在两个主要的工程实现障碍：约束优化问题需要使用共轭梯度法求解，计算开销大；KL 约束的上限 $\bar{D}_{KL}$ 需要精心调参，且在不同任务之间的可迁移性差。

PPO 的设计目标正是解决这两个问题：避免复杂的二阶优化，使用一阶随机梯度上升即可求解；同时将 KL 约束「软化」到目标函数中，使得超参数的选择更加鲁棒。

---

## 2. PPO-Clip 目标函数

PPO 的核心创新在于提出了一个新的目标函数——PPO-Clip 目标函数，其数学形式简洁而深刻：

$$\mathcal{L}^{\text{PPO-Clip}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta) \cdot \hat{A}_t,\; \text{clip}(r_t(\theta), 1 - \varepsilon, 1 + \varepsilon) \cdot \hat{A}_t\right)\right]$$

其中：
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ 是重要性采样比（probability ratio）。
- $\hat{A}_t$ 是优势函数的估计（通常使用 GAE）。
- $\varepsilon$ 是 clip ratio（裁剪比例），通常取 $0.1$ 或 $0.2$。
- $\text{clip}(x, a, b)$ 将 $x$ 裁剪到 $[a, b]$ 区间内。

**目标函数的直观理解**：

当优势函数 $\hat{A}_t > 0$（动作 $a_t$ 比平均动作好）时，目标函数鼓励提高 $\pi_\theta(a_t|s_t)$ 的概率。但由于有 clip 机制，$r_t(\theta)$ 最多只能被提高到 $(1 + \varepsilon)$ 倍，超出部分被裁剪掉。这意味着即使新策略想要大幅提高该动作的概率，更新幅度也被限制在 $(1+\varepsilon)$ 倍以内。

当优势函数 $\hat{A}_t < 0$（动作 $a_t$ 比平均动作差）时，目标函数抑制该动作的概率。Clip 机制在这里保护的是下限：$r_t(\theta)$ 最多只能被降低到 $(1 - \varepsilon)$ 倍，减少了过度惩罚「尚可」动作的风险。

**Clip 机制的图解理解**：

```
当 A > 0:
    r(θ) * A ──────────── 上限: (1+ε) * A
    ┌──────────────────────────────────────
    │                              /
    │                          /
    │                      /
    │                  /
    └─────────────── clip(r, 1-ε, 1+ε) * A
    0          1-ε   1          1+ε        r(θ)

当 A < 0:
    r(θ) * A ──────────── 下限: (1-ε) * A
    ┌──────────────────────────────────────
    │                  \
    │                      \
    │                          \
    │                              \
    └─────────────── clip(r, 1-ε, 1+ε) * A
    0          1-ε   1          1+ε        r(θ)
```

图中实线表示未经裁剪的原始目标 $r(\theta) \cdot A$，虚线表示经裁剪后的目标 $\text{clip}(r(\theta), 1-\varepsilon, 1+\varepsilon) \cdot A$。Clip 操作的效果是：当 $r(\theta)$ 超出 $[1-\varepsilon, 1+\varepsilon]$ 的范围时，目标函数变成恒定的——无论 $r(\theta)$ 如何变化，梯度都为零。这在数学上等价于对过大的策略更新施加了一个「停止梯度」的惩罚。

---

## 3. PPO 的理论解释

PPO 与 TRPO 之间存在深刻的理论联系。TRPO 通过显式的 KL 散度约束来限制策略更新，PPO 通过 clip 机制在目标函数层面实现了类似的约束效果。

**从 TRPO 到 PPO 的推导思路**：TRPO 的约束 $\mathbb{E}[KL(\pi_{\theta_{\text{old}}} || \pi_\theta)] \leq \bar{D}_{KL}$ 可以通过对 KL 散度进行一阶泰勒近似转化为线性约束。假设 $KL(\pi_{\theta_{\text{old}}} || \pi_\theta) \approx \frac{1}{2} (\theta - \theta_{\text{old}})^\top F (\theta - \theta_{\text{old}})$，其中 $F$ 是 Fisher 信息矩阵，则 TRPO 的约束可以被近似为参数空间中的一个椭圆约束。通过拉格朗日方法和对偶变换，可以将这个约束优化问题转化为一个无约束的惩罚问题，其解恰好具有 clip 的形式。

**PPO 的替代优势函数**：从替代优势函数（Surrogate Advantage Function）的角度理解，TRPO 和 PPO 都在最大化一个「代理」优势函数：

$$\hat{A}^{\text{surrogate}}(\theta) = \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} \cdot A^{\pi_{\theta_{\text{old}}}}(s, a)$$

TRPO 直接约束新旧策略之间的 KL 散度。PPO 则通过 clip 操作间接实现了相同的效果——当代理优势函数因为 $r(\theta)$ 过大而被裁剪时，后续的优化过程会自动避免继续朝这个方向移动，从而间接实现了对策略更新幅度的控制。

**为什么 PPO 比 TRPO 更实用**：

- **无需二阶优化**：PPO 使用标准的一阶随机梯度上升，无需计算 Fisher 信息矩阵或求解共轭梯度方程。
- **超参数更少**：TRPO 需要同时调参 $\bar{D}_{KL}$（约束上限）和学习率；PPO 只需调参 $\varepsilon$（clip ratio）和学习率，且 $\varepsilon$ 的选择相对鲁棒（$\varepsilon = 0.1$ 或 $0.2$ 在大多数任务中效果都不错）。
- **易于与其他技术结合**：PPO 的目标函数可以直接融入标准的深度学习训练循环，便于与并行采样、经验回放的变体等技术结合。

---

## 4. PPO 的完整目标函数

在实际实现中，PPO 的完整目标函数通常包含三个部分：

$$\mathcal{L}^{\text{PPO}}(\theta) = \mathcal{L}^{\text{Policy}}(\theta) + c_1 \cdot \mathcal{L}^{\text{Value}}(\theta) - c_2 \cdot \mathcal{H}(\theta)$$

**策略损失（Policy Loss）**：即 PPO-Clip 目标函数。

$$\mathcal{L}^{\text{Policy}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta) \cdot \hat{A}_t,\; \text{clip}(r_t(\theta), 1 - \varepsilon, 1 + \varepsilon) \cdot \hat{A}_t\right)\right]$$

**价值损失（Value Loss）**：使用均方误差损失来更新价值网络。

$$\mathcal{L}^{\text{Value}}(\theta) = \mathbb{E}_t\left[(V_\theta(s_t) - V_{\text{target},t})^2\right]$$

其中 $V_{\text{target},t}$ 可以是实际回报 $G_t$ 或 GAE 调整后的价值目标。系数 $c_1$ 通常取 $0.5$ 或 $1.0$。

**熵损失（Entropy Loss）**：通过最大化策略熵 $\mathcal{H}(\pi_\theta)$ 来鼓励探索。熵是策略随机性的度量，熵越高意味着策略越接近均匀分布，探索越多。系数 $c_2$ 通常取 $0.01$ 到 $0.001$ 之间。

$$\mathcal{H}(\theta) = \mathbb{E}_t\left[-\sum_a \pi_\theta(a|s_t) \log \pi_\theta(a|s_t)\right]$$

---

## 5. PPO 的训练流程

PPO 的训练流程基于一种被称为 PPO-Penalty（而非 PPO-Clip）的变体形式，但实际上通常使用 clip 版本。以下是 PPO 的典型训练流程：

**阶段一：数据收集**

使用当前策略 $\pi_{\theta_{\text{old}}}$ 与 $N$ 个并行环境交互，收集 $T$ 个时间步的经验数据 $(s_t, a_t, r_t, \text{done}_t, \hat{A}_t, V_\theta(s_t))$。

**阶段二：多轮优化**

对收集到的数据执行 $K$ 轮（通常 $K = 4 \sim 10$）随机梯度上升更新：

1. 计算每个时间步的重要性采样比 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$。
2. 计算 PPO-Clip 损失 $\mathcal{L}^{\text{Policy}}$。
3. 计算价值损失 $\mathcal{L}^{\text{Value}}$。
4. 计算熵损失 $\mathcal{H}$。
5. 总损失 = $\mathcal{L}^{\text{Policy}} + c_1 \cdot \mathcal{L}^{\text{Value}} - c_2 \cdot \mathcal{H}$。
6. 执行梯度上升。

**阶段三：重复**

返回阶段一，用更新后的策略重新收集数据。

这个流程中一个关键的细节是：**数据收集阶段的策略 $\pi_{\theta_{\text{old}}}$ 和优化阶段的策略 $\pi_\theta$ 是相同的**——也就是说，PPO 是一种 on-policy 算法。数据被收集一次，然后用于多轮更新，然后被丢弃（因为使用更新后的策略会产生分布偏移）。

---

## 6. 总结

PPO 通过引入 clip 机制，在一阶优化的框架下实现了类似 TRPO 的信赖域控制效果。PPO-Clip 目标函数简洁而深刻：min 操作和 clip 操作共同确保了策略更新不会超出信赖域，同时保持了梯度下降的可计算性。PPO 的成功在于它完美地平衡了理论优雅性和工程实用性——既有可靠的收敛保证，又有简洁的实现代码。这使得 PPO 成为 OpenAI 默认的强化学习算法，也是当前工业界和学术界最广泛使用的策略优化算法之一。
