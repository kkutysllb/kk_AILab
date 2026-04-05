# Double DQN

Double DQN（Double Deep Q-Network）是由 van Hasselt 等人在 2015 年提出的一种改进 DQN 算法，主要解决标准 DQN 中的Q值过估计（overestimation）问题。Double DQN 通过分离动作选择和动作评估两个过程，显著提升了 DQN 的性能和稳定性。

---

## Q值过估计问题

### 问题的来源

标准 Q-Learning 和 DQN 使用 $\max$ 操作来计算TD目标：

$$y = r + \gamma \max_{a'} Q(s', a')$$

这个 $\max$ 操作会导致系统性的正向偏差（过估计）。原因如下：

假设 $Q(s', a')$ 对每个动作的真实值 $Q^*(s', a')$ 加上了一个均值为零的噪声：

$$Q(s', a') = Q^*(s', a') + \epsilon_{s',a'}$$

其中 $\mathbb{E}[\epsilon_{s',a'}] = 0$。那么：

$$\mathbb{E}\left[\max_{a'} Q(s', a')\right] = \mathbb{E}\left[\max_{a'} (Q^*(s', a') + \epsilon_{s',a'})\right] \geq \max_{a'} \mathbb{E}[Q^*(s', a') + \epsilon_{s',a'}] = \max_{a'} Q^*(s', a')$$

由于 $\max$ 是一个凸函数，根据 Jensen 不等式，$\max$ 的期望大于等于期望的 $\max$。这意味着 $\max$ 操作会对Q值产生正向偏差，即系统性地过估计。

### 过估计的危害

1. **次优策略**：过估计可能导致某个次优动作的Q值被高估，使其被错误地选择
2. **训练不稳定**：过估计会通过自举传播到其他状态，导致级联的过估计
3. **性能下降**：在极端情况下，过估计可能使智能体学到完全错误的策略

### 实验证据

van Hasselt 等人在论文中展示了 DQN 在所有 Atari 游戏上都存在过估计问题。通过比较 DQN 估计的Q值和真实的最优Q值，发现 DQN 的估计值系统性偏高。

---

## Double Q-Learning 原理

### 基本思想

Double Q-Learning 的核心思想是将动作选择和动作评估解耦，使用两个独立的Q函数：
- $Q_A$ 用于选择动作
- $Q_B$ 用于评估该动作的值

### 更新规则

Double Q-Learning 的更新规则：

**使用 $Q_A$ 选择动作**：

$$a^* = \arg\max_a Q_A(s', a)$$

**使用 $Q_B$ 评估该动作**：

$$y = r + \gamma Q_B(s', a^*)$$

然后更新 $Q_A$：

$$Q_A(s, a) \leftarrow Q_A(s, a) + \alpha [y - Q_A(s, a)]$$

对称地，也可以用 $Q_B$ 选择、$Q_A$ 评估来更新 $Q_B$。

### 为什么能减少过估计

假设 $Q_A$ 和 $Q_B$ 的估计误差是独立的。当 $Q_A$ 选择了一个被过估计的动作 $a^*$ 时，$Q_B(s', a^*)$ 对这个动作的估计更有可能是无偏的（因为 $Q_B$ 的误差与 $Q_A$ 独立）。因此，$Q_B(s', a^*)$ 不会系统性地过高，从而减少了过估计。

数学上：

$$\mathbb{E}\left[Q_B(s', \arg\max_a Q_A(s', a))\right] \approx \mathbb{E}\left[Q^*(s', a^*)\right]$$

虽然这不完全等于 $\max_a Q^*(s', a)$（因为 $Q_A$ 可能选择了次优动作），但它避免了 $\max$ 操作的系统性正向偏差。

---

## DQN 中的过估计分析

### 标准 DQN 的更新

标准 DQN 使用目标网络计算TD目标：

$$y = r + \gamma \max_{a'} Q_{\theta^-}(s', a')$$

目标网络 $Q_{\theta^-}$ 虽然与在线网络 $Q_\theta$ 参数不同，但由于目标网络是定期从在线网络复制的，两者的估计高度相关。因此，$\max_{a'} Q_{\theta^-}(s', a')$ 仍然存在过估计问题。

### 过估计的传播

DQN 中的过估计会通过以下机制传播和放大：

1. **自举传播**：状态 $s'$ 的Q值被过估计后，通过TD更新传播到前驱状态 $s$
2. **经验回放放大**：过估计的经验被反复采样，加剧过估计
3. **神经网络泛化**：神经网络会将过估计泛化到相似的状态

---

## Double DQN 的改进

### 核心改进：分离选择与评估

Double DQN 巧妙地利用了 DQN 中已有的两个网络（在线网络和目标网络）来实现 Double Q-Learning 的思想：

- **在线网络 $Q_\theta$ 用于选择动作**（与标准 DQN 相同）
- **目标网络 $Q_{\theta^-}$ 用于评估动作**（与标准 DQN 相同）

但关键区别在于如何组合这两个网络：

**标准 DQN**（选择和评估都用目标网络）：

$$y^{\text{DQN}} = r + \gamma \max_{a'} Q_{\theta^-}(s', a') = r + \gamma Q_{\theta^-}(s', \arg\max_{a'} Q_{\theta^-}(s', a'))$$

**Double DQN**（用在线网络选择，用目标网络评估）：

$$y^{\text{DoubleDQN}} = r + \gamma Q_{\theta^-}\left(s', \arg\max_{a'} Q_\theta(s', a')\right)$$

这个简单的改动几乎不增加任何计算成本，但有效减少了过估计。

### 算法步骤

1. 从经验回放中采样一个小批量 $(s_i, a_i, r_i, s'_i)$
2. 使用在线网络选择下一状态的最优动作：$a^*_i = \arg\max_{a'} Q_\theta(s'_i, a')$
3. 使用目标网络评估该动作：$y_i = r_i + \gamma Q_{\theta^-}(s'_i, a^*_i)$
4. 计算损失并更新在线网络

---

## 实验结果对比

### Atari 游戏上的表现

van Hasselt 等人在 57 款 Atari 游戏上对比了 DQN 和 Double DQN：

1. **过估计减少**：Double DQN 的Q值估计显著低于 DQN，更接近真实值
2. **性能提升**：在大多数游戏上，Double DQN 的得分高于 DQN
3. **稳定性提升**：Double DQN 的学习曲线更平滑

### 定量对比

| 指标 | DQN | Double DQN |
|------|-----|------------|
| 平均归一化得分 | 约 120% | 约 140% |
| 过估计程度 | 高 | 显著降低 |
| 训练稳定性 | 一般 | 较好 |

---

## Python 实现

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque, namedtuple


Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))


class QNetwork(nn.Module):
    """Q网络"""
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class DoubleDQNAgent:
    """Double DQN 智能体"""

    def __init__(self, state_dim, action_dim, hidden_dim=128,
                 lr=0.001, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.995,
                 buffer_capacity=10000, batch_size=64,
                 target_update_freq=500):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.step_count = 0

        # 在线网络和目标网络
        self.policy_net = QNetwork(state_dim, hidden_dim, action_dim)
        self.target_net = QNetwork(state_dim, hidden_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.buffer = deque(maxlen=buffer_capacity)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            return self.policy_net(state_t).argmax(dim=1).item()

    def store(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def compute_dqn_target(self, rewards, next_states, dones):
        """标准DQN目标: max Q_target(s', a')"""
        with torch.no_grad():
            next_q = self.target_net(next_states)
            max_next_q = next_q.max(dim=1)[0]
            targets = rewards + self.gamma * max_next_q * (1 - dones)
        return targets

    def compute_double_dqn_target(self, rewards, next_states, dones):
        """Double DQN目标: Q_target(s', argmax_a Q_policy(s', a))"""
        with torch.no_grad():
            # 在线网络选择动作
            next_q_policy = self.policy_net(next_states)
            best_actions = next_q_policy.argmax(dim=1, keepdim=True)

            # 目标网络评估该动作
            next_q_target = self.target_net(next_states)
            selected_q = next_q_target.gather(1, best_actions).squeeze(1)

            targets = rewards + self.gamma * selected_q * (1 - dones)
        return targets

    def train_step(self, use_double=True):
        if len(self.buffer) < self.batch_size:
            return 0.0, 0.0

        batch = Transition(*zip(*random.sample(self.buffer, self.batch_size)))

        states = torch.FloatTensor(np.array(batch.state))
        actions = torch.LongTensor(batch.action).unsqueeze(1)
        rewards = torch.FloatTensor(batch.reward)
        next_states = torch.FloatTensor(np.array(batch.next_state))
        dones = torch.FloatTensor(batch.done)

        # 当前Q值
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)

        # 计算目标
        if use_double:
            target_q = self.compute_double_dqn_target(rewards, next_states, dones)
        else:
            target_q = self.compute_dqn_target(rewards, next_states, dones)

        loss = nn.SmoothL1Loss()(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()

        # 硬更新目标网络
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # 衰减 epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # 计算平均Q值用于监测过估计
        avg_q = current_q.mean().item()

        return loss.item(), avg_q


def compare_dqn_vs_double_dqn():
    """对比 DQN 和 Double DQN"""
    np.random.seed(42)
    torch.manual_seed(42)

    state_dim = 4
    action_dim = 3
    n_episodes = 300
    max_steps = 200

    # 简单的测试环境
    class SimpleEnv:
        def __init__(self):
            self.state = None

        def reset(self):
            self.state = np.random.randn(state_dim) * 0.5
            return self.state.copy()

        def step(self, action):
            reward = -np.sum(self.state ** 2) + action * 0.1
            self.state += np.random.randn(state_dim) * 0.1
            done = np.random.random() < 0.05
            return self.state.copy(), reward, done

    env = SimpleEnv()

    # 训练标准 DQN
    dqn_agent = DoubleDQNAgent(state_dim, action_dim)
    dqn_q_values = []

    for ep in range(n_episodes):
        state = env.reset()
        for _ in range(max_steps):
            action = dqn_agent.choose_action(state)
            next_state, reward, done = env.step(action)
            dqn_agent.store(state, action, reward, next_state, float(done))
            loss, avg_q = dqn_agent.train_step(use_double=False)
            state = next_state
            if done:
                break
        if ep % 50 == 0:
            with torch.no_grad():
                test_state = torch.zeros(1, state_dim)
                q = dqn_agent.policy_net(test_state).max().item()
                dqn_q_values.append(q)

    # 训练 Double DQN
    torch.manual_seed(42)
    ddqn_agent = DoubleDQNAgent(state_dim, action_dim)
    ddqn_q_values = []

    for ep in range(n_episodes):
        state = env.reset()
        for _ in range(max_steps):
            action = ddqn_agent.choose_action(state)
            next_state, reward, done = env.step(action)
            ddqn_agent.store(state, action, reward, next_state, float(done))
            loss, avg_q = ddqn_agent.train_step(use_double=True)
            state = next_state
            if done:
                break
        if ep % 50 == 0:
            with torch.no_grad():
                test_state = torch.zeros(1, state_dim)
                q = ddqn_agent.policy_net(test_state).max().item()
                ddqn_q_values.append(q)

    print("DQN vs Double DQN Q值对比（初始状态的max Q值）：")
    print(f"{'回合':>6} | {'DQN':>8} | {'Double DQN':>11}")
    print("-" * 32)
    for i, (q1, q2) in enumerate(zip(dqn_q_values, ddqn_q_values)):
        print(f"{i*50:>6} | {q1:>8.3f} | {q2:>11.3f}")

    print(f"\nDQN 平均Q值: {np.mean(dqn_q_values):.3f}")
    print(f"Double DQN 平均Q值: {np.mean(ddqn_q_values):.3f}")
    print(f"Double DQN Q值更低（减少过估计）: "
          f"{np.mean(dqn_q_values) > np.mean(ddqn_q_values)}")


if __name__ == "__main__":
    compare_dqn_vs_double_dqn()
```

---

## 总结

Double DQN 是对标准 DQN 的一个优雅且有效的改进：

1. **解决过估计**：通过分离动作选择和评估，减少了 $\max$ 操作导致的系统性正向偏差
2. **几乎零额外成本**：利用 DQN 已有的在线网络和目标网络，不需要额外的网络或参数
3. **简单实现**：仅需修改TD目标的计算方式
4. **广泛适用**：可以与其他 DQN 改进（Dueling、PER等）结合使用
5. **理论支持**：有数学分析证明其能减少过估计
