# Q-Learning

Q-Learning 是由 Watkins 于 1989 年提出的经典离线策略（off-policy）时序差分控制算法，是强化学习中最重要、应用最广泛的算法之一。它直接逼近最优动作值函数 $Q^*(s, a)$，而不需要依赖任何特定策略。Q-Learning 的突破性在于它简化了最优策略的学习过程，成为后续深度强化学习（DQN 等）的基础。

---

## Off-Policy 特性

Q-Learning 是一种 off-policy 算法，其核心特征是：

- **目标策略与行为策略分离**：Q-Learning 学习的是最优贪心策略（目标策略），但与环境交互时使用的是另一个可能包含探索的策略（行为策略）
- **更新使用最大值**：在更新 $Q$ 值时，使用的是下一状态下所有动作的最大 $Q$ 值，而非行为策略实际选择的动作的 $Q$ 值
- **灵活性**：可以使用任意的探索策略（如 $\epsilon$-greedy、Boltzmann 等）来收集经验，而不影响最终学到的最优策略

这种 off-policy 特性使得 Q-Learning 能够从任何经验中学习最优策略，包括从人类示范、旧策略产生的数据等来源中学习。

---

## 贝尔曼最优方程的在线近似

Q-Learning 本质上是在线近似求解贝尔曼最优方程。贝尔曼最优方程为：

$$Q^*(s, a) = \mathbb{E}\left[R_{t+1} + \gamma \max_{a'} Q^*(S_{t+1}, a') \mid S_t = s, A_t = a\right]$$

Q-Learning 将这个期望更新转化为增量式的随机梯度更新。每获得一个转移样本 $(s, a, r, s')$，就用这个样本来近似贝尔曼最优方程的右侧期望：

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]$$

这个更新可以看作是以下目标函数的随机梯度下降：

$$\mathcal{L} = \mathbb{E}\left[\left(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right)^2\right]$$

由于使用了当前 $Q$ 函数的最大值作为目标的一部分（自举），这并不是真正的梯度下降，而是一种半梯度（semi-gradient）方法。

---

## 更新规则

Q-Learning 的标准更新规则为：

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t)\right]$$

其中：
- $\alpha \in (0, 1]$：学习率，控制每次更新的步长
- $\gamma \in [0, 1)$：折扣因子，控制未来奖励的重要性
- $\max_{a} Q(S_{t+1}, a)$：下一状态的最大 $Q$ 值
- 方括号内为TD误差：$\delta_t = R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t)$

### 算法流程

1. 初始化 $Q(s, a)$ 为任意值，对所有 $s \in \mathcal{S}, a \in \mathcal{A}(s)$
2. 设 $Q(\text{终止状态}, \cdot) = 0$
3. 对每个回合：
   - 初始化状态 $S$
   - 对每一步：
     - 使用行为策略（如 $\epsilon$-greedy）从 $Q$ 中选择动作 $A$
     - 执行动作 $A$，观察奖励 $R$ 和下一状态 $S'$
     - $Q(S, A) \leftarrow Q(S, A) + \alpha [R + \gamma \max_{a} Q(S', a) - Q(S, A)]$
     - $S \leftarrow S'$
   - 直到 $S$ 为终止状态

---

## 收敛性条件

Q-Learning 的收敛性是一个重要的理论问题。 Watkins 和 Dayan 在 1992 年证明了 Q-Learning 在以下条件下以概率 1 收敛到最优 $Q^*$：

### 表格情况下的收敛条件

1. **状态-动作空间有限**：$|\mathcal{S}| < \infty$，$|\mathcal{A}| < \infty$
2. **充分探索**：所有状态-动作对 $(s, a)$ 被无限次访问
3. **Robbins-Monro 条件**：学习率序列满足：
   $$\sum_{t=0}^{\infty} \alpha_t(s, a) = \infty, \quad \sum_{t=0}^{\infty} \alpha_t^2(s, a) < \infty$$
   对所有 $(s, a)$ 成立
4. **有界奖励**：奖励 $|R_t|$ 有界

### 实践中的注意事项

在实际应用中，通常使用固定的学习率 $\alpha$（虽然不严格满足收敛条件），这在大多数情况下仍然能获得良好的效果。更严格的做法是使用衰减的学习率，如 $\alpha_t = 1/(t+1)$。

---

## 探索策略的重要性

Q-Learning 的性能高度依赖于探索策略的质量。常见的探索策略包括：

### $\epsilon$-Greedy 策略

$$A_t = \begin{cases} \arg\max_a Q(S_t, a), & \text{以概率 } 1 - \epsilon \\ \text{随机动作}, & \text{以概率 } \epsilon \end{cases}$$

- 简单有效，最常用
- $\epsilon$ 通常设为 0.1 左右
- 可以随训练进行逐渐衰减

### Boltzmann（softmax）探索

$$\pi(a|s) = \frac{e^{Q(s,a)/\tau}}{\sum_{a'} e^{Q(s,a')/\tau}}$$

- 温度参数 $\tau$ 控制探索程度
- $\tau$ 越大，探索越均匀；$\tau$ 越小，越倾向于利用

### 乐观初始化

- 将 $Q(s, a)$ 初始化为较高的值（如 $Q(s, a) = +5$）
- 鼓励智能体尝试不同的状态-动作对
- 但只能保证初始阶段的探索

### 上置信界（UCB）

$$A_t = \arg\max_a \left[Q(S_t, a) + c \sqrt{\frac{\ln t}{N_t(a)}}\right]$$

- 基于访问次数的不确定性度量
- 访问次数少的动作更可能被选择

---

## Python 实现：Q-Learning 解决迷宫问题

```python
import numpy as np


class MazeEnv:
    """迷宫环境

    S: 起点  G: 终点  #: 墙壁  .: 通路
    """
    def __init__(self):
        self.maze = [
            ['#', '#', '#', '#', '#', '#', '#'],
            ['#', 'S', '.', '.', '#', '.', '#'],
            ['#', '.', '#', '.', '#', '.', '#'],
            ['#', '.', '#', '.', '.', '.', '#'],
            ['#', '.', '#', '#', '#', '.', '#'],
            ['#', '.', '.', '.', '.', 'G', '#'],
            ['#', '#', '#', '#', '#', '#', '#'],
        ]
        self.rows = len(self.maze)
        self.cols = len(self.maze[0])
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上下左右
        self.n_actions = len(self.actions)

        # 找到起点和终点
        for r in range(self.rows):
            for c in range(self.cols):
                if self.maze[r][c] == 'S':
                    self.start = (r, c)
                elif self.maze[r][c] == 'G':
                    self.goal = (r, c)

        self.state = self.start

    def reset(self):
        self.state = self.start
        return self._pos_to_idx(self.state)

    def step(self, action_idx):
        dr, dc = self.actions[action_idx]
        r, c = self.state
        nr, nc = r + dr, c + dc

        # 墙壁检测
        if self.maze[nr][nc] == '#':
            return self._pos_to_idx(self.state), -1.0, False

        self.state = (nr, nc)

        if self.state == self.goal:
            return self._pos_to_idx(self.state), 10.0, True
        return self._pos_to_idx(self.state), -0.1, False

    def _pos_to_idx(self, pos):
        return pos[0] * self.cols + pos[1]

    @property
    def n_states(self):
        return self.rows * self.cols


class QLearningAgent:
    """Q-Learning 智能体"""

    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions

    def choose_action(self, state):
        """epsilon-greedy 动作选择"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, done):
        """Q-Learning 更新"""
        if done:
            td_target = r
        else:
            td_target = r + self.gamma * np.max(self.Q[s_next])
        td_error = td_target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        return abs(td_error)

    def decay_epsilon(self):
        """衰减探索率"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_qlearning(env, agent, n_episodes=1000, max_steps=200):
    """训练 Q-Learning"""
    rewards = []
    steps_history = []

    for ep in range(n_episodes):
        state = env.reset()
        total_reward = 0
        step = 0
        done = False

        while not done and step < max_steps:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
            step += 1

        agent.decay_epsilon()
        rewards.append(total_reward)
        steps_history.append(step)

        if (ep + 1) % 100 == 0:
            avg_r = np.mean(rewards[-100:])
            avg_s = np.mean(steps_history[-100:])
            print(f"回合 {ep+1:4d} | "
                  f"平均奖励: {avg_r:.2f} | "
                  f"平均步数: {avg_s:.1f} | "
                  f"epsilon: {agent.epsilon:.3f}")

    return rewards, steps_history


def visualize_policy(env, agent):
    """可视化学到的策略"""
    action_symbols = ['^', 'v', '<', '>']
    policy = np.full((env.rows, env.cols), ' ')

    for r in range(env.rows):
        for c in range(env.cols):
            cell = env.maze[r][c]
            if cell == '#':
                policy[r][c] = '#'
            elif cell == 'G':
                policy[r][c] = 'G'
            elif cell == 'S':
                policy[r][c] = 'S'
            else:
                idx = r * env.cols + c
                best_action = np.argmax(agent.Q[idx])
                policy[r][c] = action_symbols[best_action]

    print("\n学到的策略：")
    for row in policy:
        print(' '.join(row))

    # 显示Q值热力图
    q_values = np.max(agent.Q, axis=1).reshape(env.rows, env.cols)
    print("\nQ值热力图（每个状态的最大Q值）：")
    for r in range(env.rows):
        row_str = ""
        for c in range(env.cols):
            if env.maze[r][c] == '#':
                row_str += "  ###  "
            else:
                row_str += f" {q_values[r, c]:6.2f}"
        print(row_str)


if __name__ == "__main__":
    env = MazeEnv()
    agent = QLearningAgent(
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995
    )

    print("开始训练 Q-Learning...")
    rewards, steps = train_qlearning(env, agent, n_episodes=1000)
    visualize_policy(env, agent)
```

---

## 总结

Q-Learning 作为强化学习的基石算法，具有以下重要特点：

1. **Off-Policy 学习**：可以从任何策略产生的经验中学习最优策略
2. **模型无关**：不需要环境的转移概率模型
3. **灵活的探索**：支持多种探索策略
4. **理论保证**：在表格情况下有严格的收敛性证明
5. **可扩展性**：是 DQN 及其变体的理论基础
6. **简单高效**：实现简单，计算效率高

Q-Learning 的核心思想——使用 $\max$ 操作来近似贝尔曼最优方程——直接启发了深度强化学习中的一系列重要算法。
