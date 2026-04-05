# SARSA算法

SARSA（State-Action-Reward-State-Action）是一种经典的在线策略（on-policy）时序差分控制算法。其名称来源于更新所需的五元组 $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$。SARSA直接学习当前策略下的动作值函数 $Q(s, a)$，是TD控制方法中最基础且最重要的算法之一。

---

## On-Policy 特性

SARSA 是一种 on-policy 算法，这意味着它学习和改进的策略与用于选择动作的策略是同一个策略。这一特性有几个重要含义：

- **行为一致性**：用于与环境交互的策略（行为策略）和被评估改进的策略（目标策略）是相同的
- **安全性**：因为学习的策略考虑了实际采取的动作，所以对于需要考虑探索风险的任务更为安全
- **保守性**：SARSA会考虑探索动作带来的负面影响，因此学到的策略可能更保守

与 off-policy 方法（如 Q-Learning）相比，on-policy 方法通常更稳定，但可能收敛到次优解。

---

## 更新规则

SARSA的核心更新规则为：

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha [R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)]$$

其中：
- $S_t, A_t$：当前状态和当前动作
- $R_{t+1}$：执行动作后获得的即时奖励
- $S_{t+1}$：转移到的下一状态
- $A_{t+1}$：在下一状态根据当前策略选择的下一动作
- $\alpha$：学习率
- $\gamma$：折扣因子

方括号内的部分是TD误差：

$$\delta_t = R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)$$

注意 $A_{t+1}$ 是用当前策略在 $S_{t+1}$ 处实际选择的动作，而不是取最大值。这正是 on-policy 的体现。

---

## 算法完整步骤

SARSA 算法的完整流程如下：

**输入**：学习率 $\alpha \in (0, 1]$，折扣因子 $\gamma \in [0, 1)$，探索率 $\epsilon$

**初始化**：对所有 $s \in \mathcal{S}, a \in \mathcal{A}(s)$，任意初始化 $Q(s, a)$，$Q(\text{终止状态}, \cdot) = 0$

**对每个回合循环**：
1. 初始化状态 $S$
2. 使用 $\epsilon$-greedy 策略从 $Q$ 中选择动作 $A$
3. 对回合中的每一步：
   - 执行动作 $A$，观察奖励 $R$ 和下一状态 $S'$
   - 使用 $\epsilon$-greedy 策略从 $Q$ 中选择下一动作 $A'$
   - $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma Q(S', A') - Q(S, A)]$
   - $S \leftarrow S'$，$A \leftarrow A'$
4. 直到 $S$ 为终止状态

### 收敛性条件

SARSA 保证收敛到最优 $Q^*$ 需要满足以下条件（GLIE条件）：
1. 所有状态-动作对被无限次访问
2. 策略最终收敛到贪心策略（即 $\epsilon_t \to 0$）
3. 学习率满足 Robbins-Monro 条件：$\sum_t \alpha_t = \infty$，$\sum_t \alpha_t^2 < \infty$

---

## Cliff Walking 示例

Cliff Walking 是展示 SARSA on-policy 特性的经典示例。

### 环境描述

- 棋盘大小：$4 \times 12$
- 起点：$(3, 0)$（左下角）
- 终点：$(3, 11)$（右下角）
- 悬崖：$(3, 1)$ 到 $(3, 10)$（底行除起点和终点外）
- 动作：上、下、左、右
- 奖励：每步 $-1$，掉入悬崖 $-100$ 并回到起点

### SARSA 与 Q-Learning 在 Cliff Walking 中的表现差异

在 Cliff Walking 中，最优路径是沿着悬崖边缘行走（最短路径）。然而：
- **Q-Learning**（off-policy）学到了沿悬崖走的"最优"路径，但在执行时因为 $\epsilon$-greedy 探索可能掉入悬崖
- **SARSA**（on-policy）考虑了探索时掉入悬崖的风险，学到了沿上方墙壁走的更安全路径

这种差异正好体现了 on-policy 和 off-policy 的本质区别：SARSA 优化的是包含探索的实际执行策略的表现，而不是理想贪心策略的表现。

---

## 与 Q-Learning 的区别

SARSA 和 Q-Learning 是两种最经典的 TD 控制算法，它们在更新规则上有微妙但重要的差异：

### 更新规则对比

**SARSA**：
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha [R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)]$$

**Q-Learning**：
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha [R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)]$$

### 核心差异

| 特性 | SARSA | Q-Learning |
|------|-------|------------|
| 策略类型 | On-policy | Off-policy |
| 下一动作选择 | 当前策略选择 $A_{t+1}$ | 取最大值 $\max_{a'} Q(S', a')$ |
| 学习目标 | 当前策略的Q值 | 最优策略的Q值 |
| 收敛行为 | 收敛到当前策略下的最优 | 收敛到全局最优 |
| 探索影响 | 受探索动作影响 | 不受探索动作影响 |
| 实际表现 | 更安全、更稳定 | 更激进、可能不稳定 |

---

## Python 实现

```python
import numpy as np
import matplotlib.pyplot as plt


class CliffWalkingEnv:
    """悬崖行走环境"""
    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start = (rows - 1, 0)
        self.goal = (rows - 1, cols - 1)
        self.cliff = [(rows - 1, c) for c in range(1, cols - 1)]
        self.state = self.start
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上下左右
        self.n_actions = len(self.actions)

    def reset(self):
        self.state = self.start
        return self._state_to_idx(self.state)

    def step(self, action_idx):
        dr, dc = self.actions[action_idx]
        r, c = self.state
        nr, nc = r + dr, c + dc

        # 边界检查
        nr = max(0, min(self.rows - 1, nr))
        nc = max(0, min(self.cols - 1, nc))

        self.state = (nr, nc)

        # 掉入悬崖
        if self.state in self.cliff:
            return self._state_to_idx(self.start), -100, True

        # 到达终点
        if self.state == self.goal:
            return self._state_to_idx(self.state), -1, True

        return self._state_to_idx(self.state), -1, False

    def _state_to_idx(self, pos):
        return pos[0] * self.cols + pos[1]

    @property
    def n_states(self):
        return self.rows * self.cols


class SARSAAgent:
    """SARSA 智能体"""

    def __init__(self, n_states, n_actions, alpha=0.5, gamma=1.0, epsilon=0.1):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def choose_action(self, state):
        """epsilon-greedy 动作选择"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, a_next, done):
        """SARSA 更新"""
        if done:
            target = r
        else:
            target = r + self.gamma * self.Q[s_next, a_next]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class QLearningAgent:
    """Q-Learning 智能体（用于对比）"""

    def __init__(self, n_states, n_actions, alpha=0.5, gamma=1.0, epsilon=0.1):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, done):
        """Q-Learning 更新"""
        if done:
            target = r
        else:
            target = r + self.gamma * np.max(self.Q[s_next])
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


def train_sarsa(env, agent, n_episodes=500):
    """训练 SARSA 智能体"""
    rewards_history = []

    for ep in range(n_episodes):
        state = env.reset()
        action = agent.choose_action(state)
        total_reward = 0
        done = False

        while not done:
            next_state, reward, done = env.step(action)
            next_action = agent.choose_action(next_state)
            agent.update(state, action, reward, next_state, next_action, done)
            state = next_state
            action = next_action
            total_reward += reward

        rewards_history.append(total_reward)

    return rewards_history


def train_qlearning(env, agent, n_episodes=500):
    """训练 Q-Learning 智能体"""
    rewards_history = []

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)

    return rewards_history


def compare_sarsa_qlearning(n_episodes=500, n_runs=50):
    """对比 SARSA 和 Q-Learning"""
    env = CliffWalkingEnv()
    sarsa_rewards = np.zeros(n_episodes)
    ql_rewards = np.zeros(n_episodes)

    for run in range(n_runs):
        sarsa_agent = SARSAAgent(env.n_states, env.n_actions,
                                  alpha=0.5, gamma=1.0, epsilon=0.1)
        ql_agent = QLearningAgent(env.n_states, env.n_actions,
                                   alpha=0.5, gamma=1.0, epsilon=0.1)

        sarsa_r = train_sarsa(env, sarsa_agent, n_episodes)
        ql_r = train_qlearning(env, ql_agent, n_episodes)

        sarsa_rewards += np.array(sarsa_r)
        ql_rewards += np.array(ql_r)

    sarsa_rewards /= n_runs
    ql_rewards /= n_runs

    # 平滑处理
    window = 20
    sarsa_smooth = np.convolve(sarsa_rewards, np.ones(window)/window, mode='valid')
    ql_smooth = np.convolve(ql_rewards, np.ones(window)/window, mode='valid')

    print(f"SARSA     最后100回合平均奖励: {np.mean(sarsa_rewards[-100:]):.1f}")
    print(f"Q-Learning 最后100回合平均奖励: {np.mean(ql_rewards[-100:]):.1f}")


if __name__ == "__main__":
    compare_sarsa_qlearning()
```

---

## 总结

SARSA 算法作为 on-policy TD 控制的代表，具有以下特点：

1. **在线策略学习**：直接学习并改进执行策略，适合需要安全探索的场景
2. **简单高效**：仅需五元组 $(S, A, R, S', A')$ 即可完成更新
3. **考虑探索代价**：在 Cliff Walking 等环境中，SARSA 能学到考虑探索风险的更安全策略
4. **收敛性保证**：在 GLIE 条件下保证收敛到最优策略
5. **实用价值**：SARSA 的思想被广泛应用于实际的强化学习系统中，特别是在线安全关键场景
