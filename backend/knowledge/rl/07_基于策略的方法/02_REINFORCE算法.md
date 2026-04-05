# REINFORCE 算法

---

## 1. Monte Carlo 策略梯度的基本思想

REINFORCE 是策略梯度方法的开山之作，由 Ronald Williams 于 1992 年提出。其核心思想是直接应用策略梯度定理，用蒙特卡洛采样的轨迹来估计期望梯度，并据此更新策略参数。由于使用了完整的回合数据（Monte Carlo sampling），REINFORCE 无需对环境模型有任何假设，是一种典型的 model-free 算法。

回顾策略梯度定理：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot Q^{\pi_\theta}(s_t, a_t)\right]$$

REINFORCE 使用从当前策略 $\pi_\theta$ 采样得到的轨迹，计算每一步的累计回报 $G_t$（从时间步 $t$ 到回合结束的折扣奖励总和）作为 $Q^{\pi_\theta}(s_t, a_t)$ 的无偏估计：

$$\hat{g} = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_{i,t} | s_{i,t}) \cdot G_{i,t}$$

其中 $N$ 是采样的回合数，$G_{i,t} = \sum_{t'=t}^{T_i-1} \gamma^{t'-t} r_{i,t'}$ 是第 $i$ 个回合中时间步 $t$ 的折扣累计回报。

---

## 2. REINFORCE 算法的完整步骤

REINFORCE 的算法流程可以概括为以下几个步骤：

**输入**：可微分的策略网络 $\pi_\theta(a|s)$，折扣因子 $\gamma$，学习率 $\alpha$，最大回合数 $M$。

**输出**：优化后的策略参数 $\theta$。

**算法步骤**：

1. **采样阶段**：使用当前策略 $\pi_\theta$ 与环境交互，收集 $N$ 条完整的轨迹 $\{\tau_1, \tau_2, \ldots, \tau_N\}$。

2. **回报计算**：对每条轨迹中的每个时间步 $t$，计算折扣累计回报 $G_t = \sum_{t'=t}^{T-1} \gamma^{t'-t} r_{t'}$。

3. **梯度估计**：对所有采样的回合和所有时间步，计算策略梯度的蒙特卡洛估计：
   $$\hat{g} = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_{i,t} | s_{i,t}) \cdot G_{i,t}$$

4. **参数更新**：执行梯度上升 $\theta \leftarrow \theta + \alpha \hat{g}$。

5. 重复上述过程直至收敛。

从直觉上看，REINFORCE 的更新规则非常直观：如果一个动作 $a_t$ 在特定状态 $s_t$ 下的累计回报 $G_t$ 较高，则增加在该状态下选择该动作的概率（增加 $\log \pi_\theta(a_t|s_t)$）；反之，如果 $G_t$ 较低，则减少选择该动作的概率。整个更新过程完全基于采样数据，无需任何价值函数的显式学习。

---

## 3. 方差问题与基线的引入

尽管策略梯度定理保证 $\hat{g}$ 是 $\nabla_\theta J(\theta)$ 的无偏估计，但蒙特卡洛采样的固有方差使得 REINFORCE 的实际表现面临严峻挑战。考虑一条长度为 $T$ 的轨迹，累计回报 $G_t$ 的方差通常随 $t$ 的增大而急剧增加——这是因为 $G_t$ 是 $T-t$ 个随机变量的加权和，每个时间步的奖励 $r_t$ 和状态转移 $s_{t+1}$ 都引入了随机性。

方差过高的后果是深远的：梯度估计的噪声大，导致参数更新方向不稳定，学习过程震荡剧烈；为了获得可靠的梯度估计，需要大量采样轨迹，这严重降低了样本效率；在实际计算中，有限精度的浮点数运算可能在极端情况下进一步放大数值问题。

为了解决方差问题，可以引入一个与动作无关的基线（baseline）函数 $b(s)$，将策略梯度修改为：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot (G_t - b(s_t))\right]$$

**关键性质**：只要基线 $b(s_t)$ 不依赖于动作 $a_t$，上述修改不会引入偏差。这是因为：

$$\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t | s_t) \cdot b(s_t)] = b(s_t) \cdot \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t | s_t)] = b(s_t) \cdot 0 = 0$$

这一恒等式源自 score function 的期望为零的性质 $\mathbb{E}_{a \sim \pi_\theta(\cdot|s)}[\nabla_\theta \log \pi_\theta(a|s)] = 0$。

直观上，基线 $b(s_t)$ 相当于一个该状态下的「平均好」标准——它告诉算法，这个动作比该状态的平均水平是好是坏，而不是仅仅关注绝对回报。这与策略梯度定理中「优势」的概念直接相关。选择合适的基线可以显著降低方差而不引入偏差。

---

## 4. 使用基线的 REINFORCE 算法

引入基线后，REINFORCE 的梯度估计变为：

$$\hat{g} = \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_{i,t} | s_{i,t}) \cdot (G_{i,t} - b(s_{i,t}))$$

实践中，最常用的基线是状态价值函数 $V^{\pi_\theta}(s)$ 的估计，即：

$$\hat{A}(s_t, a_t) = G_t - \hat{V}(s_t)$$

其中 $\hat{V}(s_t)$ 可以通过简单地计算同一状态下多个回合回报的均值来近似。更精确的做法是在线拟合一个价值网络，但简单形式的基线也足以显著改善 REINFORCE 的性能。

---

## 5. Python 实现：REINFORCE 解决 CartPole

以下是 REINFORCE 算法的完整 PyTorch 实现，使用 CartPole-v1 作为基准环境。

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import gym

class PolicyNetwork(nn.Module):
    """
    REINFORCE 策略网络：离散动作空间的 softmax 策略
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()  # 配合 CartPole 的连续控制输出
        )
        self.action_dim = action_dim

    def forward(self, state):
        logits = self.net(state)
        return logits

    def pi(self, state):
        """返回动作概率分布"""
        logits = self.forward(state)
        return F.softmax(logits, dim=-1)

    def sample_action(self, state):
        """从策略中采样一个动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        probs = self.pi(state_tensor).squeeze().numpy()
        action = np.random.choice(self.action_dim, p=probs)
        return action

    def get_log_prob(self, state, action):
        """计算 log π(a|s)，用于 score function"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        logits = self.forward(state_tensor)
        log_probs = F.log_softmax(logits, dim=-1)
        action_tensor = torch.LongTensor([action])
        log_prob = log_probs.gather(1, action_tensor.unsqueeze(1)).squeeze()
        return log_prob


class Reinforce:
    """
    REINFORCE 算法实现
    包括基线版本（使用状态价值基线）
    """
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, use_baseline=True):
        self.gamma = gamma
        self.action_dim = action_dim
        self.use_baseline = use_baseline

        # 策略网络
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # 基线网络（价值估计）
        if use_baseline:
            self.value_net = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            )
            self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr)

    def compute_returns(self, rewards, dones):
        """
        计算折扣累计回报 G_t
        rewards: list of rewards
        returns[t] = sum_{k=t}^{T-1} gamma^{k-t} * rewards[k]
        """
        returns = []
        G = 0.0
        for r, done in zip(reversed(rewards), reversed(dones)):
            G = r + self.gamma * G * (1 - done)  # done=True 时重置
            returns.insert(0, G)
        return torch.tensor(returns, dtype=torch.float32)

    def update(self, trajectory):
        """
        根据一条完整的轨迹更新策略
        trajectory: dict with keys: states, actions, rewards, dones
        """
        states = torch.FloatTensor(np.array(trajectory['states']))
        actions = torch.LongTensor(trajectory['actions'])
        rewards = trajectory['rewards']
        dones = trajectory['dones']

        # 计算折扣回报
        returns = self.compute_returns(rewards, dones)

        if self.use_baseline:
            # 计算基线（价值估计）
            with torch.no_grad():
                values = self.value_net(states).squeeze()
            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        else:
            advantages = returns

        # 计算策略梯度: -E[G_t * log π(a_t|s_t)]
        log_probs = []
        for t, (s, a) in enumerate(zip(states, actions)):
            log_probs.append(self.policy.get_log_prob(s.numpy(), a.item()))
        log_probs = torch.stack(log_probs)

        # 策略损失
        policy_loss = -(log_probs * advantages).mean()

        self.optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()

        # 更新基线网络（如果启用）
        if self.use_baseline:
            values = self.value_net(states).squeeze()
            value_loss = F.mse_loss(values, returns)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()

        return policy_loss.item(), returns.mean().item()

    def collect_trajectory(self, env, max_steps=1000):
        """使用当前策略收集一条轨迹"""
        state, _ = env.reset()
        trajectory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'dones': []
        }

        for _ in range(max_steps):
            action = self.policy.sample_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            trajectory['states'].append(state)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            trajectory['dones'].append(done)

            state = next_state
            if done:
                break

        return trajectory


def train_reinforce(env_name='CartPole-v1', num_episodes=2000, use_baseline=True):
    """
    训练 REINFORCE 智能体
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = Reinforce(state_dim, action_dim, lr=3e-4, gamma=0.99, use_baseline=use_baseline)

    reward_history = deque(maxlen=100)
    print(f"训练 REINFORCE (baseline={use_baseline})...")

    for episode in range(num_episodes):
        # 收集一条轨迹
        trajectory = agent.collect_trajectory(env)
        # 更新策略
        policy_loss, mean_return = agent.update(trajectory)

        reward_history.append(sum(trajectory['rewards']))
        avg_reward = np.mean(reward_history)

        if episode % 100 == 0:
            print(f"Episode {episode:4d} | Avg Reward (last 100): {avg_reward:6.1f} | "
                  f"Policy Loss: {policy_loss:6.3f} | Mean Return: {mean_return:6.1f}")

        # CartPole-v1 达到 500 即可认为解决
        if avg_reward >= 475:
            print(f"环境已解决于 Episode {episode}！")
            break

    env.close()
    return agent


if __name__ == '__main__':
    agent_baseline = train_reinforce(use_baseline=True)
    agent_no_baseline = train_reinforce(use_baseline=False)
```

---

## 6. REINFORCE 的优缺点分析

REINFORCE 作为策略梯度方法的原型算法，其优缺点都非常鲜明。**主要优点**包括：实现简单直观，仅需要策略网络和梯度计算，无需单独的价值网络（不使用基线时）；理论基础扎实，策略梯度定理保证了梯度的无偏性；可以处理连续和离散动作空间；能够学习随机策略，这对于某些需要保持探索的问题非常重要。

**主要缺点**包括：方差极高，需要完整的回合数据才能进行梯度更新，无法利用时序差分（TD）学习的高效性；样本效率低，每个回合仅能进行一次参数更新；收敛速度慢且不稳定，容易陷入局部最优；梯度估计的方差随轨迹长度呈指数增长，不适合长序列任务。

这些缺点直接推动了 Actor-Critic 方法的发展——通过引入一个学习的价值函数（Critic）来替代蒙特卡洛回报估计，可以在保持策略梯度无偏性的同时显著降低方差，提高样本效率。

---

## 7. 总结

REINFORCE 算法是策略梯度方法的奠基之作，它通过蒙特卡洛采样和 score function 技巧实现了策略的直接优化。尽管其方差问题限制了直接应用的效果，但 REINFORCE 的核心思想——将策略梯度转化为期望形式并通过采样估计——构成了整个策略梯度方法家族的基石。引入基线的思想为后续的方差缩减技术（Actor-Critic、GAE 等）铺平了道路，是理解现代强化学习算法演进的必经之路。
