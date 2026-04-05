# Model-free与Model-based

## 1. 概述

在强化学习领域，智能体（Agent）与环境（Environment）的交互学习过程中，是否需要建立对环境的"模型"（Model）是区分两类核心方法的关键标准。**Model-based方法**假设智能体能够学习或利用环境的状态转移函数和奖励函数，从而能够通过"做梦"或"规划"来模拟与环境的交互；**Model-free方法**则直接通过与真实环境的反复试错来学习最优策略，无需显式建模环境动态。

理解这两类方法的区别与联系对于设计强化学习系统至关重要。Model-free方法实现简单、理论成熟，是当前深度强化学习的主流选择；Model-based方法则具有样本效率高的优势，特别适用于真实环境交互成本高昂的场景，如机器人控制、自动驾驶等。正如Sutton与Barto在经典教材中所指出的，Model-based方法本质上是一种"间接"学习方法，而Model-free方法则是"直接"学习策略或价值函数[1]。

---

## 2. 基本概念

### 2.1 马尔可夫决策过程（MDP）

强化学习问题通常建模为**马尔可夫决策过程（Markov Decision Process, MDP）**，记作一个五元组 $(S, A, P, R, \gamma)$：

- **$S$**：状态空间（State space）
- **$A$**：动作空间（Action space）
- **$P(s'|s,a)$**：状态转移概率函数，表示在状态$s$下执行动作$a$后转移到状态$s'$的概率
- **$R(s,a,s')$**：奖励函数（Reward function）
- **$\gamma \in [0,1]$**：折扣因子（Discount factor）

智能体的目标是找到最优策略 $\pi^*(a|s)$，最大化累积折扣奖励的期望：

$$G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$$

### 2.2 价值函数与贝尔曼方程

**状态价值函数** $V^\pi(s)$ 表示从状态$s$开始，按照策略$\pi$行事的期望回报：

$$V^\pi(s) = \mathbb{E}_\pi[G_t | S_t = s] = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty} \gamma^k R_{t+k+1} \middle| S_t = s\right]$$

**动作价值函数** $Q^\pi(s,a)$ 表示在状态$s$下执行动作$a$，之后按照策略$\pi$行事的期望回报：

$$Q^\pi(s,a) = \mathbb{E}_\pi[G_t | S_t = s, A_t = a]$$

它们满足**贝尔曼方程**：

$$V^\pi(s) = \sum_{a} \pi(a|s) \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + \gamma V^\pi(s') \right]$$

$$Q^\pi(s,a) = \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + \gamma \sum_{a'} \pi(a'|s') Q^\pi(s',a') \right]$$

### 2.3 Model的定义

在强化学习中，"**Model**"特指对环境动态的数学描述，通常包括：

- **状态转移模型** $P(s'|s,a)$：预测在给定状态-动作对下将转移到哪个状态
- **奖励模型** $R(s,a,s')$ 或 $R(s,a)$：预测将获得多少奖励

拥有这些模型意味着智能体可以**模拟**与环境的交互，而无需真正执行动作。

---

## 3. 核心内容

### 3.1 Model-based强化学习

**Model-based方法**的核心思想是：首先学习一个环境的模型（$P$和$R$），然后基于学到的模型进行规划（Planning）来选择动作。

**学习阶段**：通过观察智能体与环境交互的样本 $(s_t, a_t, r_t, s_{t+1})$，估计状态转移概率和奖励函数。常用的方法包括：

- **查表法**：对于离散、小规模状态空间，直接统计转移频率
$$\hat{P}(s'|s,a) = \frac{\text{Count}(s,a,s')}{\text{Count}(s,a)}$$
$$\hat{R}(s,a) = \frac{\sum \text{reward}}{\text{Count}(s,a)}$$

- **函数近似法**：对于大规模状态空间，使用神经网络等函数近似器学习 $f(s,a) \to (s', r)$

**规划阶段**：获得模型后，通过动态规划、树搜索（如蒙特卡洛树搜索MCTS）或模型预测控制（MPC）等方法计算最优动作。

**Dyna-Q算法**是Sutton和Barto书中提出的经典Model-based方法，它在每个时间步同时执行：
1. **直接强化学习**：从真实经验中学习Q值
2. **间接强化学习**：从模拟经验（梦中经验）中学习Q值

```
┌─────────────────────────────────────────────────────────┐
│                    Dyna-Q 架构                          │
│                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐   │
│  │ 真实环境  │───▶│ 直接学习  │───▶│ 更新动作价值函数  │   │
│  └──────────┘    └──────────┘    └──────────────────┘   │
│       │                                           ▲     │
│       ▼                                           │     │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐  │     │
│  │ 学习模型  │───▶│ 模拟经验  │───▶│ 间接学习(Q学习)│──┘   │
│  └──────────┘    └──────────┘    └──────────────┘      │
└─────────────────────────────────────────────────────────┘
```

### 3.2 Model-free强化学习

**Model-free方法**不学习环境模型，而是直接通过与环境的交互来学习最优策略或价值函数。主要分为两大类：

#### 3.2.1 基于值函数的方法（Value-based）

直接学习状态-动作价值函数 $Q(s,a)$，代表性算法为 **Q-Learning**：

$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]$$

其中 $\alpha$ 为学习率，$\gamma$ 为折扣因子。Q-Learning是一种**离策略（Off-policy）**算法，学习的最优动作价值函数与采用的探索策略无关。

#### 3.2.2 基于策略的方法（Policy-based）

直接参数化策略函数 $\pi_\theta(a|s)$，通过梯度上升优化累积奖励的期望：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau) \nabla_\theta \log \pi_\theta(\tau)]$$

**REINFORCE**算法是经典的策略梯度方法。**Actor-Critic**方法结合了值函数近似与策略梯度，引入优势函数减少方差：

$$A(s,a) = Q(s,a) - V(s) \approx r + \gamma V(s') - V(s)$$

#### 3.2.3 On-policy vs Off-policy

| 特性 | On-policy | Off-policy |
|------|-----------|------------|
| 学习策略与采样策略 | 相同 | 不同 |
| 代表算法 | SARSA, REINFORCE | Q-Learning, DQN, DDPG |
| 样本效率 | 较低（只能用新数据） | 较高（可利用历史数据） |
| 收敛性 | 较稳定 | 可能发散（需技巧稳定） |

### 3.3 Model-free与Model-based对比

| 特性 | Model-based | Model-free |
|------|-------------|------------|
| **模型需求** | 需要学习或已知环境模型 | 不需要环境模型 |
| **样本效率** | 较高（可从模型模拟） | 较低（需大量真实交互） |
| **实现复杂度** | 较高（需建模+规划） | 较低（端到端学习） |
| **累积误差** | 可能存在模型误差 | 无模型误差 |
| **泛化能力** | 模型泛化困难 | 可泛化到未见状态 |
| **计算成本** | 规划阶段计算量大 | 训练阶段计算量大 |
| **典型应用** | AlphaGo, MPC | DQN, PPO, SAC |

### 3.4 融合方法：Model-based与Model-free结合

现代研究趋势是将两者结合，以兼得样本效率与鲁棒性：

- **Dyna-Q+**：增强探索的Dyna变体
- **Dreamer/World Models**：学习世界模型用于规划
- **Model-Ensemble Trust Policy (ME-TRPO)**：使用集成模型减少误差

```
┌─────────────────────────────────────────────────────────────────┐
│                     方法光谱 (Spectrum)                          │
│                                                                 │
│  纯Model-free ◀─────────────▶ 混合方法 ◀─────────────▶ 纯Model-based │
│     DQN, PPO           Dyna-Q, Dreamer           AlphaGo, MPC    │
│                                                                 │
│  样本效率: 低 ────────────────────────────────▶ 高               │
│  灵活性:   高 ────────────────────────────────▶ 低               │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. 代码示例

### 4.1 Q-Learning（Model-free）实现

```python
import numpy as np
import gym

class QLearningAgent:
    """Q-Learning智能体 - Off-policy Model-free算法"""
    
    def __init__(self, state_space, action_space, learning_rate=0.1, 
                 gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.lr = learning_rate      # 学习率 α
        self.gamma = gamma           # 折扣因子 γ
        self.epsilon = epsilon       # 探索率 ε
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # 初始化Q表
        self.q_table = np.zeros((state_space, action_space))
    
    def choose_action(self, state):
        """ε-贪婪策略选择动作"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.q_table.shape[1])  # 探索
        return np.argmax(self.q_table[state])               # 利用
    
    def learn(self, state, action, reward, next_state, done):
        """Q-Learning更新"""
        current_q = self.q_table[state, action]
        if done:
            target_q = reward  # 终止状态，无未来奖励
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])
        
        # Q值更新
        self.q_table[state, action] += self.lr * (target_q - current_q)
        
        # ε衰减
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_q_learning(env_name='FrozenLake-v1', episodes=1000):
    """训练Q-Learning智能体"""
    env = gym.make(env_name)
    
    agent = QLearningAgent(
        state_space=env.observation_space.n,
        action_space=env.action_space.n,
        learning_rate=0.1,
        gamma=0.99
    )
    
    rewards_history = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.learn(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
        
        rewards_history.append(total_reward)
        
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Episode {episode+1}, Avg Reward (last 100): {avg_reward:.2f}")
    
    env.close()
    return agent

# 运行示例
if __name__ == "__main__":
    print("=" * 50)
    print("Q-Learning (Model-free) 训练开始")
    print("=" * 50)
    agent = train_q_learning()
```

### 4.2 简化的Model-based实现（基于查表）

```python
import numpy as np
from collections import defaultdict

class ModelBasedAgent:
    """基于模型的强化学习智能体 - 使用查表法估计环境模型"""
    
    def __init__(self, state_space, action_space, gamma=0.99, alpha=0.1, n_planning=10):
        self.gamma = gamma
        self.alpha = alpha          # 学习率
        self.n_planning = n_planning  # 每次真实交互后的规划步数
        
        # Q表
        self.Q = np.zeros((state_space, action_space))
        
        # 模型：存储转移计数和奖励
        # 模型[s][a] = [(next_state, reward, count), ...]
        self.model = defaultdict(lambda: defaultdict(list))
        self.transition_count = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.reward_sum = defaultdict(lambda: defaultdict(float))
        self.visit_count = defaultdict(lambda: defaultdict(int))
    
    def choose_action(self, state, epsilon=0.1):
        """ε-贪婪策略"""
        if np.random.random() < epsilon:
            return np.random.randint(self.Q.shape[1])
        return np.argmax(self.Q[state])
    
    def update_model(self, state, action, reward, next_state):
        """从经验中学习模型"""
        if next_state not in self.transition_count[state][action]:
            self.transition_count[state][action][next_state] = 0
            self.model[state][action].append(next_state)
        
        self.transition_count[state][action][next_state] += 1
        self.reward_sum[state][action] += reward
        self.visit_count[state][action] += 1
    
    def get_model_reward(self, state, action, next_state):
        """查询模型的奖励估计"""
        if self.visit_count[state][action] == 0:
            return 0
        return self.reward_sum[state][action] / self.visit_count[state][action]
    
    def get_model_transition(self, state, action):
        """查询模型的状态转移概率"""
        if self.visit_count[state][action] == 0:
            return {}
        total = sum(self.transition_count[state][action].values())
        probs = {s: c / total for s, c in self.transition_count[state][action].items()}
        return probs
    
    def planning(self):
        """基于模型的规划 - 使用Q-learning更新"""
        for _ in range(self.n_planning):
            # 随机选择已访问过的状态-动作对
            if not self.visit_count:
                continue
                
            state = np.random.choice(list(self.visit_count.keys()))
            action = np.random.choice(list(self.visit_count[state].keys()))
            
            # 基于模型模拟一步
            transition_probs = self.get_model_transition(state, action)
            if not transition_probs:
                continue
            
            next_state = np.random.choice(
                list(transition_probs.keys()),
                p=list(transition_probs.values())
            )
            reward = self.get_model_reward(state, action, next_state)
            
            # Q-learning更新（梦中经验）
            self.Q[state, action] += self.alpha * (
                reward + self.gamma * np.max(self.Q[next_state]) - self.Q[state, action]
            )
    
    def learn(self, state, action, reward, next_state, done):
        """主学习循环"""
        # 更新模型
        self.update_model(state, action, reward, next_state)
        
        # 直接Q-learning更新（真实经验）
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
        
        # 模型规划
        self.planning()


def train_model_based(env_name='FrozenLake-v1', episodes=1000):
    """训练基于模型的智能体"""
    env = gym.make(env_name)
    
    agent = ModelBasedAgent(
        state_space=env.observation_space.n,
        action_space=env.action_space.n,
        gamma=0.99,
        alpha=0.1,
        n_planning=5  # 每次真实交互后规划5步
    )
    
    rewards_history = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.learn(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
        
        rewards_history.append(total_reward)
        
        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Episode {episode+1}, Avg Reward (last 100): {avg_reward:.2f}")
    
    env.close()
    return agent

# 运行示例
if __name__ == "__main__":
    print("=" * 50)
    print("Model-based RL 训练开始")
    print("=" * 50)
    agent = train_model_based()
```

---

## 5. 实际应用

### 5.1 Model-free的典型应用

**Deep Q-Network (DQN)**及其变体广泛应用于游戏AI：
- **Atari游戏**：DQN通过Model-free的Q-learning在大量雅达利游戏中达到人类水平
- **AlphaGo**：围棋AI使用Monte Carlo Tree Search（MCTS），本质上是Model-based方法
- **推荐系统**：训练序列推荐模型时无法精确建模用户行为，故采用Model-free方法

**Proximal Policy Optimization (PPO)**等策略梯度方法用于机器人控制：
- OpenAI的机械臂操控
- Boston Dynamics机器人的运动控制

### 5.2 Model-based的典型应用

**模型预测控制（MPC）**在自动驾驶和机器人控制中广泛应用：
- 无人车轨迹规划：使用预测模型模拟交通参与者行为
- 四旋翼飞行器：预测空气动力学模型进行实时控制

**AlphaFold**等科学应用：
- 蛋白质结构预测：学习分子动力学模型辅助折叠过程预测

### 5.3 工业案例

| 场景 | 方法选择 | 原因 |
|------|----------|------|
| 游戏AI | Model-free为主 | 环境可无限模拟 |
| 自动驾驶 | Model-based + 仿真 | 实车测试成本高、危险大 |
| 工业机器人 | 混合方法 | 需要高样本效率 + 安全性 |
| 金融交易 | Model-free | 市场模型复杂、难以精确建模 |

---

## 6. 小结

本文系统介绍了强化学习中**Model-free**与**Model-based**两大范式的核心概念与实践方法：

1. **核心区别**：Model-based方法通过学习环境模型进行"规划"，具有样本效率优势但存在模型误差；Model-free方法直接学习价值函数或策略，实现简单但需要大量交互。

2. **算法框架**：Model-free以Q-Learning、SARSA等时序差分方法为核心；Model-based以Dyna-Q等架构实现直接学习与间接学习的结合。

3. **实际选择**：应根据具体问题的环境可建模程度、样本成本、计算资源等因素综合考虑，混合方法正成为研究热点。

4. **发展方向**：学习世界模型、神经模型预测控制、model-based强化学习与大型语言模型的结合等前沿方向值得关注[1][2]。

**参考书籍**：
- Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press, 2018.
- Silver, D. et al. "Mastering the game of Go with deep neural networks and tree search." *Nature*, 2016.