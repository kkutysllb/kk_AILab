# DQN原理

深度Q网络（Deep Q-Network, DQN）是深度强化学习的里程碑之作，由 DeepMind 团队在 2013 年和 2015 年分别发表。DQN 成功地将深度学习与Q学习结合，实现了从原始像素输入直接学习控制策略的突破，在 Atari 2600 游戏上达到了人类水平的性能。本节将系统介绍 DQN 的原理、架构和训练技巧。

---

## DeepMind 2013/2015 突破

### 2013 年：初始版本

DeepMind 在 2013 年发表的论文 "Playing Atari with Deep Reinforcement Learning" 首次展示了端到端的深度强化学习方法：
- 直接从原始像素输入学习
- 统一的架构处理多种不同游戏
- 超越了之前的所有方法

### 2015 年：Nature 版本

2015 年发表在 Nature 上的 "Human-level control through deep reinforcement learning" 进一步改进：
- 引入目标网络（Target Network）
- 更稳定的训练过程
- 在 49 款 Atari 游戏中的 29 款达到人类水平

### 关键贡献

1. **端到端学习**：从像素到动作，无需手工特征工程
2. **通用架构**：同一网络结构和超参数适用于不同游戏
3. **训练稳定性**：通过经验回放和目标网络解决不稳定性问题
4. **超越传统方法**：大幅超越了之前的线性方法和表格方法

---

## DQN架构

### CNN处理像素输入

DQN 使用卷积神经网络（CNN）来处理游戏画面的像素输入。原始的 DQN 网络架构如下：

**输入预处理**：
- 原始图像：$210 \times 160$ 像素，RGB 三通道
- 灰度化 + 下采样：$84 \times 84$ 灰度图
- 堆叠最近 4 帧：$84 \times 84 \times 4$ 的输入张量

**网络结构**：

| 层 | 输入尺寸 | 卷积核 | 步长 | 滤波器数量 | 激活函数 |
|----|---------|--------|------|-----------|---------|
| Conv1 | $84 \times 84 \times 4$ | $8 \times 8$ | 4 | 32 | ReLU |
| Conv2 | $20 \times 20 \times 32$ | $4 \times 4$ | 2 | 64 | ReLU |
| Conv3 | $9 \times 9 \times 64$ | $3 \times 3$ | 1 | 64 | ReLU |
| FC1 | $7 \times 7 \times 64 = 3136$ | - | - | 512 | ReLU |
| FC2 (输出) | 512 | - | - | $|\mathcal{A}|$ | 线性 |

最终输出层的每个神经元对应一个动作的 $Q$ 值，这种设计使得一次前向传播即可获得所有动作的 $Q$ 值，计算效率高。

### 为什么选择CNN？

1. **空间局部性**：游戏画面中相邻像素通常有强相关性
2. **平移不变性**：相同的物体出现在不同位置应有相似的特征
3. **层次特征**：低层提取边缘、纹理，高层提取物体、场景
4. **参数共享**：卷积核在整个画面上共享参数，减少参数数量

---

## 预处理流程

DQN 的输入预处理是确保训练效果的重要环节：

### 1. 帧预处理

$$\text{灰度图} = 0.299R + 0.587G + 0.114B$$

将 RGB 图像转换为灰度图，减少输入维度。

### 2. 下采样

将 $210 \times 160$ 的图像下采样到 $84 \times 84$，减少计算量。

### 3. 帧堆叠

堆叠最近 4 帧作为输入，解决部分可观测问题（POMDP）：
- 单帧无法判断运动方向和速度
- 4 帧堆叠可以隐含地编码运动信息

### 4. 帧跳过

在 Atari 环境中，通常使用帧跳过（frame skip）技术：
- 每隔 4 帧才执行一次动作选择
- 中间帧重复上一次的动作
- 大幅减少决策频率，提高训练效率

---

## 训练技巧

### 经验回放（Experience Replay）

经验回放是 DQN 训练稳定性的第一个关键技巧：

1. **存储**：将每一步的经验 $(s_t, a_t, r_{t+1}, s_{t+1})$ 存入回放缓冲区 $\mathcal{D}$
2. **采样**：训练时从 $\mathcal{D}$ 中均匀随机采样一个小批量
3. **更新**：使用采样的小批量数据进行梯度更新

经验回放的好处：
- 打破数据的时间相关性
- 提高样本利用率
- 稳定训练过程

### 目标网络（Target Network）

目标网络是 DQN 训练稳定性的第二个关键技巧：

- 维护两个网络：在线网络 $Q_\theta$ 和目标网络 $Q_{\theta^-}$
- 在线网络每步更新
- 目标网络定期从在线网络复制参数（每 $C$ 步）
- TD目标使用目标网络计算：

$$y_i = r_{i} + \gamma \max_{a'} Q_{\theta^-}(s'_i, a')$$

目标网络的关键作用是"冻结"TD目标，使得在一段时间内目标是固定的，从而避免了"追逐移动目标"的不稳定性。

---

## 损失函数推导

DQN 的损失函数定义为：

$$\mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[\left(y - Q_\theta(s, a)\right)^2\right]$$

其中目标值：

$$y = r + \gamma \max_{a'} Q_{\theta^-}(s', a')$$

对于一个小批量样本 $\{(s_i, a_i, r_i, s'_i)\}_{i=1}^{B}$，损失函数为：

$$\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \left(r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a') - Q_\theta(s_i, a_i)\right)^2$$

### 梯度计算

对 $\theta$ 的梯度为：

$$\nabla_\theta \mathcal{L}(\theta) = -\frac{2}{B} \sum_{i=1}^{B} \left(r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a') - Q_\theta(s_i, a_i)\right) \nabla_\theta Q_\theta(s_i, a_i)$$

注意：梯度计算中，目标网络的参数 $\theta^-$ 被视为常数（不计算梯度），这就是为什么使用目标网络可以稳定训练。

### 奖励裁剪

在实践中，DQN 通常将奖励裁剪到 $[-1, 1]$：

$$r_t = \text{clip}(r_t, -1, 1)$$

这有助于处理不同游戏之间奖励尺度的巨大差异，使得同一组超参数可以适用于不同游戏。

### 误差裁剪

DQN 还对TD误差进行裁剪：

$$\delta_i = \text{clip}\left(r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a') - Q_\theta(s_i, a_i), -1, 1\right)$$

等价于使用 Huber 损失：

$$\mathcal{L}_\text{huber}(x) = \begin{cases} \frac{1}{2}x^2, & |x| \leq 1 \\ |x| - \frac{1}{2}, & |x| > 1 \end{cases}$$

误差裁剪防止单个异常样本对参数造成过大更新，提高训练稳定性。

---

## Python DQN 框架代码

```python
import numpy as np
import random
from collections import deque, namedtuple
import torch
import torch.nn as nn
import torch.optim as optim


# 经验元组
Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)


class DQNetwork(nn.Module):
    """DQN 网络架构"""

    def __init__(self, input_channels=4, n_actions=18):
        super(DQNetwork, self).__init__()

        # 卷积层
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # 全连接层
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        # 归一化到 [0, 1]
        x = x.float() / 255.0
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        q_values = self.fc_layers(x)
        return q_values


class DQNAgent:
    """DQN 智能体"""

    def __init__(self, input_channels=4, n_actions=18,
                 lr=0.00025, gamma=0.99, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.999,
                 buffer_capacity=100000, batch_size=32,
                 target_update_freq=10000):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.step_count = 0

        # 在线网络和目标网络
        self.policy_net = DQNetwork(input_channels, n_actions)
        self.target_net = DQNetwork(input_channels, n_actions)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.RMSprop(
            self.policy_net.parameters(), lr=lr, alpha=0.95,
            eps=0.01, momentum=0.0
        )

        # 经验回放
        self.replay_buffer = ReplayBuffer(buffer_capacity)

    def choose_action(self, state):
        """epsilon-greedy 动作选择"""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """执行一次训练步骤"""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        # 从经验回放中采样
        batch = self.replay_buffer.sample(self.batch_size)

        state_batch = torch.FloatTensor(np.array(batch.state))
        action_batch = torch.LongTensor(batch.action).unsqueeze(1)
        reward_batch = torch.FloatTensor(batch.reward)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state))
        done_batch = torch.FloatTensor(batch.done)

        # 计算当前Q值: Q(s, a)
        current_q = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)

        # 计算目标Q值: r + gamma * max Q_target(s', a')
        with torch.no_grad():
            next_q_max = self.target_net(next_state_batch).max(dim=1)[0]
            target_q = reward_batch + self.gamma * next_q_max * (1 - done_batch)

        # Huber 损失
        loss = nn.SmoothL1Loss()(current_q, target_q)

        # 梯度更新
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()

        # 定期更新目标网络
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # 衰减 epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()


def train_dqn(env, agent, n_episodes=1000, max_steps=10000):
    """DQN 训练循环"""
    rewards_history = []

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0

        for step in range(max_steps):
            action = agent.choose_action(state)
            next_state, reward, done, info = env.step(action)

            # 裁剪奖励
            clipped_reward = max(-1.0, min(1.0, reward))
            agent.store_transition(state, action, clipped_reward,
                                   next_state, float(done))

            # 训练
            agent.train_step()

            state = next_state
            total_reward += reward

            if done:
                break

        rewards_history.append(total_reward)

        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"回合 {episode+1:4d} | "
                  f"奖励: {total_reward:.1f} | "
                  f"100回合平均: {avg_reward:.1f} | "
                  f"epsilon: {agent.epsilon:.3f}")

    return rewards_history


if __name__ == "__main__":
    print("DQN 框架演示")
    print("=" * 50)

    # 创建一个简单的 DQN agent 用于演示
    agent = DQNAgent(
        input_channels=4,
        n_actions=6,
        lr=0.00025,
        gamma=0.99,
        epsilon=1.0,
        buffer_capacity=10000,
        batch_size=32,
        target_update_freq=1000
    )

    print(f"在线网络参数量: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
    print(f"目标网络参数量: {sum(p.numel() for p in agent.target_net.parameters()):,}")
    print(f"经验回放容量: {agent.replay_buffer.buffer.maxlen}")
    print(f"目标网络更新频率: 每 {agent.target_update_freq} 步")
```

---

## 总结

DQN 是深度强化学习的里程碑，其核心贡献包括：

1. **深度学习与强化学习的结合**：首次成功地将深度神经网络用作Q学习的函数逼近器
2. **经验回放机制**：打破数据相关性，提高样本效率和训练稳定性
3. **目标网络**：通过分离目标计算和参数更新来稳定训练
4. **端到端学习**：从原始像素直接学习到控制策略
5. **通用架构**：同一套架构和超参数适用于多种不同任务

DQN 的成功开启了深度强化学习的浪潮，催生了 Double DQN、Dueling DQN、Prioritized Experience Replay 等一系列改进算法。
