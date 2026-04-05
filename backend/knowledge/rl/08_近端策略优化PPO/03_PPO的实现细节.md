# PPO 的实现细节

---

## 1. 网络架构设计

PPO 的网络架构设计是影响算法性能的关键因素之一。在实践中，Actor-Critic 共享特征提取层（Shared Backbone）的架构被广泛采用，因为它可以同时学习有意义的特征表示用于策略决策和价值估计，提高参数效率和特征共享程度。

### 1.1 共享特征层设计

典型的 PPO 网络架构分为三个部分：

**特征提取骨干网络**：负责从原始状态输入中提取高层次的特征表示。对于图像输入，通常使用卷积神经网络（CNN）；对于向量输入，则使用多层感知机（MLP）。

**Actor Head（策略头）**：接收骨干网络的特征输出，输出动作的概率分布。对于离散动作空间，使用 softmax 输出；对于连续动作空间，使用均值和标准差参数化的高斯分布。

**Critic Head（价值头）**：同样接收骨干网络的特征输出，输出状态价值 $V_\phi(s)$ 的标量估计。

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import gym

class PPONetwork(nn.Module):
    """
    PPO 的 Actor-Critic 共享网络架构
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64, activation='relu'):
        super().__init__()
        self.action_dim = action_dim

        # 激活函数
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")

        # 共享特征层
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            act_fn(),
            nn.Linear(hidden_dim, hidden_dim),
            act_fn(),
        )

        # Actor head
        self.actor_head = nn.Linear(hidden_dim, action_dim)

        # Critic head
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        """
        前向传播
        返回: (action_probs, value)
        """
        features = self.feature_net(state)
        action_logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        action_probs = F.softmax(action_logits, dim=-1)
        return action_probs, value

    def get_action(self, state):
        """采样动作，返回 (action, log_prob, entropy)"""
        action_probs, value = self.forward(state)
        dist = torch.distributions.Categorical(action_probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value

    def evaluate_actions(self, state, actions):
        """批量评估动作，返回 (log_probs, entropy, values)"""
        action_probs, values = self.forward(state)
        dist = torch.distributions.Categorical(action_probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values
```

### 1.2 连续动作空间的 PPO 网络

对于连续控制任务（如 MuJoCo 环境），PPO 的网络架构需要相应调整：

```python
class PPONetworkContinuous(nn.Module):
    """
    连续动作空间的 PPO 网络
    使用对角高斯策略（对数标准差参数化）
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()

        # 共享特征层
        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor: 输出均值和对数标准差
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        features = self.feature_net(state)
        mean = self.actor_mean(features)
        log_std = torch.clamp(self.actor_log_std, -20, 2)  # 防止数值爆炸
        std = log_std.exp()
        value = self.critic_head(features).squeeze(-1)
        return mean, std, value

    def get_action(self, state, deterministic=False):
        mean, std, value = self.forward(state)
        dist = torch.distributions.Normal(mean, std)

        if deterministic:
            action = torch.tanh(mean)
        else:
            action = torch.tanh(dist.sample())

        # 计算 log_prob（包含 tanh squashing 的雅可比修正）
        log_prob = dist.log_prob(mean + std * torch.randn_like(mean))
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob.squeeze(), entropy.squeeze(), value

    def evaluate_actions(self, state, actions):
        mean, std, values = self.forward(state)
        dist = torch.distributions.Normal(mean, std)

        # 原始高斯空间的对数概率
        log_probs = dist.log_prob(torch.atanh(torch.clamp(
            actions, -0.999, 0.999
        )))
        entropy = dist.entropy().sum(dim=-1)

        return log_probs.sum(dim=-1), entropy, values
```

---

## 2. GAE（广义优势估计）

GAE（Generalized Advantage Estimation）是 PPO 实现中最关键的优势估计技术。GAE 在偏差和方差之间提供了连续可调的权衡参数 $\lambda$，使得算法可以适应不同任务的需求。

**GAE 的数学定义**：

$$\hat{A}_t^{GAE(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l} = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)}$$

其中 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 是 TD 误差，$\hat{A}_t^{(n)}$ 是 n-step 优势估计。

**递推形式**（工程实现中使用）：

$$\hat{A}_t^{GAE} = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}^{GAE}$$

其中 $d_t = 1$ 如果 $s_t$ 是终止状态，否则 $d_t = 0$。

```python
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    计算 GAE（广义优势估计）

    参数:
        rewards: list of rewards
        values: list of V(s), 长度为 len(rewards) + 1 (包含 bootstrap value)
        dones: list of done flags
        gamma: 折扣因子
        lam: GAE 参数 (0=低方差高偏差, 1=高方差低偏差)

    返回:
        advantages: GAE 调整后的优势估计
        returns: 价值目标 (advantages + values[:-1])
    """
    advantages = []
    gae = 0.0

    # 从后向前递推
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = values[t + 1]
        else:
            next_value = values[t + 1]

        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = advantages + torch.tensor(values[:-1], dtype=torch.float32)

    # 标准化优势估计（可选但推荐）
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return advantages, returns
```

**GAE 参数 $\lambda$ 的影响**：

| $\lambda$ 值 | 特性 | 适用场景 |
|-------------|------|---------|
| $\lambda = 0$ | $\hat{A} = \delta$（单步 TD） | 快速但高偏差，需要大的 batch size |
| $\lambda \to 1$ | $\hat{A} \approx G - V(s)$（蒙特卡洛） | 低偏差但高方差 |
| $\lambda = 0.95$ | 平衡点 | 大多数连续控制任务 |

---

## 3. 奖励归一化与状态预处理

在 PPO 的实现中，数据预处理和归一化对于训练的稳定性和收敛速度有显著影响。

**奖励归一化**：不同环境中的奖励尺度差异巨大。Atari 游戏中的奖励通常是 $\{-1, 0, +1\}$，而机器人控制任务中的奖励可能覆盖数千甚至更大的数值范围。奖励归一化可以平衡不同时间步的梯度贡献，避免数值不稳定。

常见的奖励归一化策略包括：

- **运行统计归一化**：使用运行均值和标准差对奖励进行 Z-score 归一化。
- **回报缩放**：将累计回报裁剪到固定范围 $[-R_{\max}, +R_{\max}]$。
- **无归一化**：对于奖励尺度已经合理的任务，可能不需要归一化。

**状态预处理**：对于图像输入（Atari 游戏等），通常需要进行预处理：

- 灰度化转换（降低维度）
- 帧堆叠（保留时序信息）
- 像素值归一化（$[0, 255] \to [0, 1]$）
- 区域裁剪（移除无关区域）

```python
class RunningMeanStd:
    """
    运行均值和标准差计算器（用于奖励/状态归一化）
    """
    def __init__(self, shape=(), epsilon=1e-8):
        self.count = epsilon
        self.mean = torch.zeros(shape)
        self.var = torch.ones(shape)

    def update(self, x):
        """更新运行统计量"""
        x = torch.tensor(x, dtype=torch.float32)
        batch_mean = x.mean(dim=0) if x.dim() > 1 else x.mean()
        batch_var = x.var(dim=0) if x.dim() > 1 else x.var()
        batch_count = x.shape[0] if x.dim() > 1 else 1

        self.mean = (self.count * self.mean + batch_count * batch_mean) / (self.count + batch_count)
        delta = batch_mean - self.mean
        self.var = (self.count * self.var + batch_count * batch_var + delta.pow(2) * batch_count) / (self.count + batch_count)
        self.count += batch_count

    def normalize(self, x):
        """归一化"""
        return (x - self.mean) / torch.sqrt(self.var + 1e-8)
```

---

## 4. 超参数选择

PPO 的超参数选择对训练效果有显著影响。以下是经过大量实验验证的超参数推荐范围：

**核心超参数**：

```python
class PPOHyperparams:
    """
    PPO 推荐超参数（经过大量实验验证）
    """
    # 环境相关
    gamma = 0.99                    # 折扣因子
    lam = 0.95                      # GAE lambda (0.9~0.99 适合大多数任务)

    # 优化器相关
    lr = 3e-4                        # 学习率 (2e-4 ~ 3e-4)
    clip_ratio = 0.2                 # clip ratio ε (0.1 ~ 0.3)
    entropy_coef = 0.01             # 熵系数 (0.0 ~ 0.01)
    value_coef = 0.5                 # 价值损失系数 (0.5 ~ 1.0)

    # 网络相关
    hidden_dim = 64                  # 隐藏层维度
    num_updates = 10                 # 每批数据的更新轮数 (4~10)

    # 梯度裁剪
    max_grad_norm = 0.5              # 梯度裁剪阈值 (0.5 ~ 1.0)

    # 数据收集
    rollout_steps = 2048             # 每次收集的时间步数 (1024~4096)
    num_envs = 8                     # 并行环境数量
```

**Clip Ratio $\varepsilon$**：是 PPO 最核心的超参数。OpenAI 的实验建议 $\varepsilon = 0.2$（即 $20\%$ 的概率比变化上限）是大多数任务的良好默认值。较小的 $\varepsilon$（如 $0.1$）使策略更新更保守，适合需要精细控制的场景；较大的 $\varepsilon$（如 $0.3$）允许更激进的更新，可能加速初期学习但有震荡风险。

**学习率调度**：固定学习率在大多数任务中效果良好，但也可以使用线性衰减来平滑收敛过程。典型的衰减策略是：在训练的前 $10\%$ 使用初始学习率，然后在剩余的 $90\%$ 中线性衰减到初始学习率的 $10\%$。

**GAE $\lambda$**：$\lambda = 0.95$ 是大多数任务的安全选择。它提供了接近蒙特卡洛（低偏差）的优势估计，同时方差保持在可控范围内。对于需要快速学习的任务，可以尝试 $\lambda = 0.99$。

---

## 5. Python 实现：PPO 核心代码

以下是 PPO 算法的完整 PyTorch 实现，包含所有关键实现细节。

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import gym
from gym.vector import AsyncVectorEnv

class PPONetwork(nn.Module):
    """PPO 的 Actor-Critic 网络"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.action_dim = action_dim

        self.feature_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.actor_head = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        features = self.feature_net(state)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def pi(self, state):
        logits, _ = self.forward(state)
        return F.softmax(logits, dim=-1)

    def evaluate_actions(self, state, actions):
        logits, values = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values


class PPO:
    """
    PPO 算法实现（PPO-Clip 版本）
    """
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, lam=0.95,
                 clip_ratio=0.2, entropy_coef=0.01, value_coef=0.5,
                 num_updates=10, max_grad_norm=0.5):
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_updates = num_updates
        self.max_grad_norm = max_grad_norm

        self.network = PPONetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

    def compute_gae(self, rewards, values, dones):
        """计算 GAE 优势估计"""
        advantages = []
        gae = 0.0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)

        advantages = torch.FloatTensor(advantages)
        returns = advantages + torch.FloatTensor(values[:-1])
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def update(self, states, actions, old_log_probs, advantages, returns):
        """
        执行 PPO 的策略更新（多轮 SGD）
        """
        for _ in range(self.num_updates):
            # 评估动作
            log_probs, entropy, values = self.network.evaluate_actions(states, actions)

            # 计算 ratio: π_θ(a|s) / π_θ_old(a|s)
            # 由于我们在同一批次上评估，old_log_probs 是收集数据时的 log_probs
            ratio = torch.exp(log_probs - old_log_probs)

            # PPO-Clip 目标
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # 熵损失
            entropy_loss = -entropy.mean()

            # 价值损失
            value_loss = F.mse_loss(values, returns)

            # 总损失
            loss = policy_loss + self.entropy_coef * entropy_loss + self.value_coef * value_loss

            # 梯度下降
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
            self.optimizer.step()

        return policy_loss.item(), value_loss.item(), entropy.mean().item()

    def get_action(self, state):
        """获取动作和相关信息"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        logits, value = self.network(state_tensor)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.item()

    def collect_rollout(self, envs, num_steps):
        """从并行环境收集 rollout 数据"""
        states_list, actions_list, rewards_list, dones_list = [], [], [], []
        values_list, log_probs_list = [], []

        states = envs.reset()

        for _ in range(num_steps):
            state_tensor = torch.FloatTensor(states)
            logits, values = self.network(state_tensor)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

            next_states, rewards, terminations, truncations, _ = envs.step(actions.numpy())
            dones = terminations | truncations

            states_list.append(states)
            actions_list.append(actions.numpy())
            rewards_list.append(rewards)
            dones_list.append(dones)
            values_list.append(values.detach().numpy())
            log_probs_list.append(log_probs.detach())

            states = next_states

        # 添加 bootstrap value
        with torch.no_grad():
            final_value = self.network(torch.FloatTensor(states))[1].numpy()
        values_list.append(final_value)

        return {
            'states': np.array(states_list),
            'actions': np.array(actions_list),
            'rewards': np.array(rewards_list),
            'dones': np.array(dones_list),
            'values': np.array(values_list),
            'log_probs': torch.stack(log_probs_list).detach()
        }

    def train(self, env_fn, total_steps=1000000, rollout_steps=2048, num_envs=8):
        """训练循环"""
        envs = AsyncVectorEnv([env_fn for _ in range(num_envs)])
        step_count = 0
        reward_history = deque(maxlen=100)

        print("开始训练 PPO...")

        while step_count < total_steps:
            # 收集 rollout
            rollout = self.collect_rollout(envs, rollout_steps)

            # 计算 GAE
            advantages, returns = self.compute_gae(
                rollout['rewards'].tolist(),
                rollout['values'].tolist(),
                rollout['dones'].tolist()
            )

            # 展平批次数据
            states = torch.FloatTensor(rollout['states'])
            actions = torch.LongTensor(rollout['actions'])
            log_probs = rollout['log_probs']

            # 展平优势估计
            advantages = advantages.flatten()
            returns = returns.flatten()

            # 更新
            policy_loss, value_loss, entropy = self.update(
                states, actions, log_probs, advantages, returns
            )

            # 记录 episode 返回
            for i in range(num_envs):
                ep_start = 0
                for step in range(rollout_steps):
                    if rollout['dones'][step, i]:
                        ep_return = rollout['rewards'][ep_start:step+1, i].sum()
                        reward_history.append(ep_return)
                        ep_start = step + 1

            step_count += rollout_steps * num_envs
            avg_reward = np.mean(reward_history) if reward_history else 0.0

            if step_count % (rollout_steps * num_envs * 10) == 0:
                print(f"Steps {step_count:8d} | Avg Reward: {avg_reward:6.1f} | "
                      f"Policy Loss: {policy_loss:6.3f} | Value Loss: {value_loss:6.3f}")

            if avg_reward >= 475:
                print(f"CartPole 已解决！")
                break

        envs.close()
        return self.network


if __name__ == '__main__':
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    env.close()

    ppo = PPO(state_dim, action_dim, lr=3e-4, gamma=0.99, lam=0.95,
              clip_ratio=0.2, entropy_coef=0.01, num_updates=10)

    trained_network = ppo.train(
        lambda: gym.make('CartPole-v1'),
        total_steps=1000000,
        rollout_steps=2048,
        num_envs=8
    )
```

---

## 6. 总结

PPO 的实现细节涵盖了网络架构、优势估计、数据预处理和超参数选择等多个方面。GAE 参数 $\lambda$ 和 clip ratio $\varepsilon$ 是两个最关键的超参数，需要根据具体任务进行调整。合理的网络架构设计（共享特征层）和数据归一化策略可以显著提升训练的稳定性和收敛速度。PPO 的实现简洁性——仅使用一阶优化即可实现信赖域控制——使其成为强化学习研究和应用的首选算法。
