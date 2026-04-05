# UCB算法完整教学文档

## 1. 算法概述

### 1.1 算法定义和基本思想

UCB（Upper Confidence Bound，上置信界）算法是解决多臂老虎机（Multi-Armed Bandit）问题的一种经典探索-利用平衡策略。该算法由Auer、Cesa-Bianchi和Fischer于2002年正式提出，其核心理念在于：**不仅关注每个动作的当前估计收益，还要考虑这些估计的不确定性**。

在强化学习的基本框架中，智能体面临一个根本性的权衡问题：究竟是选择当前看起来最优的动作（exploitation，利用），还是尝试其他可能带来更好结果的动作（exploration，探索）。传统的$\epsilon$-greedy方法通过随机探索来解决这一问题，但这种方式往往不够高效。UCB算法则通过引入置信区间的概念，系统性地平衡探索与利用。

UCB的基本思想可以概括为：为每个动作$Q(a)$构建一个置信上界$\hat{U}_t(a)$，这个上界代表了该动作真实收益的不确定程度。算法总是选择具有最大置信上界的动作，即：

$$A_t = \arg\max_a \left[ \hat{Q}_t(a) + \hat{U}_t(a) \right]$$

这种设计确保了算法能够自然地在早期进行更多探索（此时不确定性大），随着数据积累而逐渐收敛到最优动作（不确定性减小）。

### 1.2 算法的历史和发展

UCB算法的理论基础可以追溯到Lai和Robbins在1985年的开创性工作，他们证明了对于渐近最优的 bandit 算法，累计 regrets 必须是对数增长的。Auer等人将这一理论成果转化为实际可行的算法，提出了UCB1算法，并提供了有限时间界的分析。

此后，研究者们提出了多种UCB变体，包括：UCB2（通过引入指数衰减提高性能）、UCB-V（处理方差未知的场景）、KL-UCB（利用Kullback-Leibler散度获得更紧的界）、以及针对上下文 bandit 的LinUCB等。这些变体在不同方面对原始算法进行了优化和改进。

在Sutton和Barto的经典教材《强化学习（第2版）》中，UCB算法被作为解决探索-利用权衡的重要方法进行介绍。书中指出，UCB方法的一个显著优势是**无需显式设定探索参数**，而$\epsilon$-greedy则需要人工设置探索概率。

### 1.3 算法的应用场景

UCB算法在实际中有着广泛的应用，包括但不限于：

- **在线广告投放**：选择最优广告展示策略，平衡收益与用户反馈
- **推荐系统**：在探索新内容和推荐已知偏好之间取得平衡
- **临床试验**：在确定有效治疗方案与测试新疗法之间做出决策
- **网络路由**：在已知最优路径与探索新路由之间平衡
- **金融投资**：在已验证的投资策略与新机会之间分配资金
- **自适应实验**：网站A/B测试中的动态流量分配

## 2. 数学原理

### 2.1 问题定义

多臂老虎机问题是强化学习中最基础的问题之一，其数学定义如下：

设共有$K$个动作（$K$个臂），每个动作$a$的真实期望收益为$\mu_a$。在每个时间步$t$，智能体选择动作$A_t$并获得实际收益$X_t$，该收益服从均值为$\mu_{A_t}$、方差有限的随机分布。

智能体的目标是最大化$T$个时间步的累计收益：

$$\max \sum_{t=1}^{T} X_t$$

或者等价地，最小化累计regret（后悔值）：

$$\mathcal{R}(T) = T\mu^* - \sum_{t=1}^{T} X_t$$

其中$\mu^* = \max_a \mu_a$是所有动作中的最优期望收益。

### 2.2 数学推导

**置信界的构造**

根据 Hoeffding 不等式，对于有限方差$\sigma^2$的 bounded 收益（$[0,1]$区间），我们有：

$$P\left( \hat{\mu}_a - \mu_a \geq u \right) \leq e^{-2Nu^2}$$

其中$\hat{\mu}_a$是动作$a$的样本均值，$N$是采样次数，$u$为误差边界。

设置信水平为$\delta$，令$e^{-2Nu^2} = \delta$，解得：

$$u = \sqrt{\frac{-\ln \delta}{2N}}$$

为了得到一个随时间自适应调整的置信界，我们通常将$\delta$设置为与$t$相关的形式。一种常见选择是：

$$\delta_t = \frac{1}{t^\alpha}, \quad \alpha > 0$$

**UCB1算法的置信界**

UCB1算法采用如下置信上界：

$$\hat{U}_t(a) = \sqrt{\frac{2\ln t}{N_t(a)}}$$

其中$N_t(a)$表示截至时间$t$动作$a$被选择的次数，$t$为当前时间步总数。

这个选择基于以下推导：设置信水平$\delta_t = t^{-4}$，则：

$$u = \sqrt{\frac{-\ln t^{-4}}{2N}} = \sqrt{\frac{4\ln t}{2N}} = \sqrt{\frac{2\ln t}{N}}$$

**期望regret界**

UCB1的累计regret满足如下理论界（Sutton & Barto, 2018）：

$$\mathbb{E}[\mathcal{R}(T)] \leq \left( \sum_{a:\mu_a < \mu^*} \frac{8\ln T}{\Delta_a} + \Delta_a \right)$$

其中$\Delta_a = \mu^* - \mu_a$是动作$a$与最优动作的收益差距。**这个界是对数增长的**，这意味着UCB1在渐近意义上是最优的。

**UCB1的选择公式**

综合以上分析，UCB1算法在时间步$t$选择动作：

$$A_t = \arg\max_a \left[ \hat{Q}_t(a) + \sqrt{\frac{2\ln t}{N_t(a)}} \right]$$

其中$\hat{Q}_t(a)$是动作$a$截至当前的样本均值。

### 2.3 算法步骤

**算法流程**：

1. **初始化**：对所有$K$个动作，设置$Q(a) = 0$，$N(a) = 0$
2. **预热阶段**：对每个动作至少执行一次，确保初始估计可靠
3. **迭代选择**：
   - 令$t$为当前时间步，$N(a)$为动作$a$的选择次数
   - 对每个动作计算：

$$U(a) = Q(a) + \sqrt{\frac{2\ln t}{N(a)}}$$

   - 选择具有最大$U(a)$的动作：$A_t = \arg\max_a U(a)$
4. **执行与更新**：
   - 执行动作$A_t$，获得收益$R_t$
   - 更新计数：$N(A_t) = N(A_t) + 1$
   - 更新估计：$Q(A_t) = Q(A_t) + \frac{R_t - Q(A_t)}{N(A_t)}$
5. 重复步骤3-4直到满足终止条件

**伪代码**：

```
输入: K (动作数量), T (时间步数)
初始化: 
    Q[a] = 0, N[a] = 0, 对所有 a ∈ {1,...,K}
    对每个动作执行一次获得初始收益

for t = K+1 to T do
    for each action a do
        if N[a] > 0 then
            U[a] = Q[a] + sqrt(2 * ln(t) / N[a])
        else
            U[a] = ∞  // 未选择过的动作有无限优先级
        end if
    end for
    
    A = argmax_a U[a]
    R = execute(A)
    N[A] = N[A] + 1
    Q[A] = Q[A] + (R - Q[A]) / N[A]
end for
```

## 3. Python实现

```python
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import gym

class UCBBandit:
    """UCB1算法实现"""
    
    def __init__(self, n_arms: int, c: float = 2.0):
        """
        初始化UCB bandit
        
        参数:
            n_arms: 动作/臂的数量
            c: 探索系数，默认值为2.0（UCB1标准值）
        """
        self.n_arms = n_arms
        self.c = c
        self.reset()
    
    def reset(self):
        """重置环境"""
        self.Q = np.zeros(self.n_arms)      # 动作价值估计
        self.N = np.zeros(self.n_arms, dtype=int)  # 动作选择次数
        self.t = 0                           # 当前时间步
        self.total_reward = 0                # 累计收益
        self.action_history = []             # 动作历史
    
    def select_action(self) -> int:
        """
        根据UCB策略选择动作
        
        返回:
            selected_arm: 选择的动作索引
        """
        self.t += 1
        
        # 所有动作都至少选择一次的贪心初始化
        if 0 in self.N:
            arm = np.argmin(self.N)  # 选择选择次数最少的动作
        else:
            # 计算每个动作的UCB值
            U = self.Q + self.c * np.sqrt(np.log(self.t) / self.N)
            arm = np.argmax(U)
        
        return arm
    
    def update(self, arm: int, reward: float):
        """
        更新动作价值估计
        
        参数:
            arm: 执行的动作
            reward: 获得的收益
        """
        self.N[arm] += 1
        self.Q[arm] += (reward - self.Q[arm]) / self.N[arm]
        self.total_reward += reward
        self.action_history.append(arm)
    
    def run(self, n_steps: int, true_means: Optional[np.ndarray] = None) -> dict:
        """
        运行UCB算法
        
        参数:
            n_steps: 运行步数
            true_means: 每个动作的真实均值（用于模拟）
        
        返回:
            results: 包含收益历史和动作选择的字典
        """
        if true_means is not None:
            np.random.seed(42)
            rewards = []
            for _ in range(n_steps):
                arm = self.select_action()
                reward = np.random.normal(true_means[arm], 1.0)
                self.update(arm, reward)
                rewards.append(reward)
            return {
                'rewards': rewards,
                'actions': self.action_history,
                'estimated_means': self.Q.copy(),
                'selection_counts': self.N.copy()
            }
        return {
            'actions': self.action_history,
            'estimated_means': self.Q.copy(),
            'selection_counts': self.N.copy()
        }


def compare_algorithms(true_means: np.ndarray, n_steps: int = 1000, 
                       n_experiments: int = 50) -> dict:
    """
    比较UCB与epsilon-greedy算法
    
    参数:
        true_means: 真实均值数组
        n_steps: 每个实验的步数
        n_experiments: 实验次数
    
    返回:
        comparison_results: 比较结果
    """
    n_arms = len(true_means)
    optimal_arm = np.argmax(true_means)
    
    # 算法参数
    epsilon_values = [0.1, 0.01]
    c_values = [2.0]
    
    results = {alg: {'rewards': [], 'optimal_rates': []} for alg in ['UCB'] + [f'epsilon_{e}' for e in epsilon_values]}
    
    for exp in range(n_experiments):
        np.random.seed(exp)
        
        for alg, params in [
            ('UCB', {'c': 2.0}),
            ('epsilon_0.1', {'epsilon': 0.1}),
            ('epsilon_0.01', {'epsilon': 0.01})
        ]:
            bandit = UCBBandit(n_arms, c=params.get('c', 2.0))
            
            if 'epsilon' in alg:
                epsilon = params['epsilon']
            
            exp_rewards = []
            optimal_counts = 0
            
            for t in range(n_steps):
                if 'epsilon' in alg:
                    if np.random.random() < epsilon:
                        arm = np.random.randint(n_arms)
                    else:
                        arm = np.argmax(bandit.Q)
                else:
                    arm = bandit.select_action()
                
                reward = np.random.normal(true_means[arm], 1.0)
                bandit.update(arm, reward)
                exp_rewards.append(reward)
                
                if arm == optimal_arm:
                    optimal_counts += 1
            
            results[alg]['rewards'].append(np.sum(exp_rewards))
            results[alg]['optimal_rates'].append(optimal_counts / n_steps)
    
    return results


def visualize_results(results: dict, labels: dict):
    """可视化算法比较结果"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    algorithms = list(results.keys())
    total_rewards = [np.mean(results[alg]['rewards']) for alg in algorithms]
    optimal_rates = [np.mean(results[alg]['optimal_rates']) for alg in algorithms]
    
    # 累计收益比较
    axes[0].bar(range(len(algorithms)), total_rewards, color=['#2ecc71', '#3498db', '#9b59b6'])
    axes[0].set_xticks(range(len(algorithms)))
    axes[0].set_xticklabels([labels.get(alg, alg) for alg in algorithms])
    axes[0].set_ylabel('平均累计收益')
    axes[0].set_title('累计收益对比')
    axes[0].grid(axis='y', alpha=0.3)
    
    # 最优动作选择率
    axes[1].bar(range(len(algorithms)), optimal_rate, color=['#2ecc71', '#3498db', '#9b59b6'])
    axes[1].set_xticks(range(len(algorithms)))
    axes[1].set_xticklabels([labels.get(alg, alg) for alg in algorithms])
    axes[1].set_ylabel('最优动作选择率')
    axes[1].set_title('探索效率对比')
    axes[1].set_ylim(0, 1)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ucb_comparison.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    # 定义具有不同收益的多臂老虎机
    true_means = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    
    print("=" * 50)
    print("UCB算法演示")
    print("=" * 50)
    print(f"\n真实动作均值: {true_means}")
    print(f"最优动作索引: {np.argmax(true_means)}, 均值: {np.max(true_means)}")
    
    # 运行UCB算法
    bandit = UCBBandit(n_arms=5, c=2.0)
    results = bandit.run(n_steps=10000, true_means=true_means)
    
    print(f"\n最终估计均值: {np.round(results['estimated_means'], 3)}")
    print(f"动作选择次数: {results['selection_counts']}")
    print(f"累计收益: {np.sum(results['rewards']):.2f}")
    
    # 计算最优动作选择率
    optimal_rate = np.mean(np.array(results['actions']) == np.argmax(true_means))
    print(f"最优动作选择率: {optimal_rate:.2%}")
    
    # 算法比较
    print("\n" + "=" * 50)
    print("算法比较实验")
    print("=" * 50)
    
    comparison = compare_algorithms(true_means, n_steps=1000, n_experiments=100)
    
    labels = {
        'UCB': 'UCB (c=2.0)',
        'epsilon_0.1': 'ε-greedy (ε=0.1)',
        'epsilon_0.01': 'ε-greedy (ε=0.01)'
    }
    
    print("\n各算法性能统计:")
    for alg in comparison.keys():
        reward_mean = np.mean(comparison[alg]['rewards'])
        reward_std = np.std(comparison[alg]['rewards'])
        opt_rate = np.mean(comparison[alg]['optimal_rates'])
        print(f"  {labels[alg]:20s}: 收益 = {reward_mean:.2f} ± {reward_std:.2f}, 最优选择率 = {opt_rate:.2%}")
```

## 4. 参数说明

UCB算法中包含几个关键参数，它们对算法性能有着重要影响：

| 参数 | 符号 | 默认值 | 含义 |
|------|------|--------|------|
| 探索系数 | $c$ | 2.0 | 控制探索与利用的平衡 |
| 时间步 | $t$ | 自动 | 当前迭代次数 |
| 选择计数 | $N(a)$ | 自动 | 动作$a$被选择的次数 |
| 动作价值 | $Q(a)$ | 0 | 动作$a$的当前估计价值 |

**探索系数$c$的影响**：

- $c$值较大：增强探索倾向，算法更愿意尝试未知动作，但可能导致利用不足
- $c$值较小：增强利用倾向，算法更倾向于选择当前最优动作，但可能陷入局部最优
- $c = \sqrt{2}$是理论上对于某些分布最优的选择（Sutton & Barto建议）

**置信界项的作用**：

$$\sqrt{\frac{2\ln t}{N_t(a)}}$$

- 分子$\ln t$随时间对数增长，鼓励探索历史选择较少的动作
- 分母$N_t(a)$随该动作被选择次数增长，置信界逐渐收紧
- 当$N_t(a)$较小时，置信界项主导选择；随着数据积累，$Q(a)$项逐渐主导

**初始化敏感性**：UCB对初始$Q$值不敏感，因为置信界项会在初期自动探索所有动作。

## 5. 优缺点分析

### 5.1 优点

- **无需手动设置探索参数**：相比$\epsilon$-greedy需要人工调整$\epsilon$，UCB通过置信界自动平衡探索与利用
- **理论保证**：具有可证明的对数regret界（Sutton & Barto, 2018, Chapter 2）
- **无随机性**：确定性策略，便于复现和调试
- **自适应收敛**：随着数据积累自然收敛到最优动作
- **实现简单**：计算复杂度$O(K)$，易于实现

### 5.2 缺点

- **参数敏感性**：探索系数$c$需要根据具体问题调整
- **不适用于非平稳问题**：标准UCB假设环境平稳，收益分布不随时间变化
- **对稀疏奖励不友好**：可能过度探索低价值动作
- **仅考虑均值不确定性**：未考虑方差的影响
- **扩展性有限**：在连续或大规模动作空间中需要修改

### 5.3 适用场景

UCB算法最适合以下场景：

- **平稳环境**：收益分布不随时间变化的多臂老虎机问题
- **需要确定性策略**：如临床试验等不能接受随机决策的领域
- **动作空间适中**：动作数量不宜过大（计算复杂度随动作数线性增长）
- **离线评估困难**：无法进行大规模探索的场景
- **需要理论保证**：对算法性能有严格理论要求的研究和应用

## 6. 实际案例：广告投放优化

以下使用OpenAI Gym环境演示UCB在广告投放优化中的应用。假设有三个广告位置，每个位置的真实点击率（CTR）未知，我们需要通过实验学习最优投放策略。

```python
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

class AdPlacementEnvironment:
    """广告投放模拟环境"""
    
    def __init__(self, true_ctrs: list):
        """
        初始化环境
        
        参数:
            true_ctrs: 每个广告位的真实点击率
        """
        self.true_ctrs = np.array(true_ctrs)
        self.n_ads = len(true_ctrs)
        self.reset()
    
    def reset(self):
        """重置环境"""
        self.total_impressions = 0
        self.total_clicks = 0
        return 0
    
    def step(self, ad_position: int) -> tuple:
        """
        执行广告投放
        
        参数:
            ad_position: 广告位置索引
        
        返回:
            (reward, done): 收益和是否结束
        """
        ctr = self.true_ctrs[ad_position]
        click = np.random.random() < ctr
        reward = 1.0 if click else 0.0
        
        self.total_impressions += 1
        self.total_clicks += click
        
        return reward, False
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        ctr = self.total_clicks / max(1, self.total_impressions)
        return {
            'impressions': self.total_impressions,
            'clicks': self.total_clicks,
            'ctr': ctr
        }


class UCBAgent:
    """UCB广告投放智能体"""
    
    def __init__(self, n_ads: int, confidence_level: float = 2.0):
        self.n_ads = n_ads
        self.c = confidence_level
        self.reset()
    
    def reset(self):
        """重置智能体状态"""
        self.Q = np.zeros(self.n_ads)      # 点击率估计
        self.N = np.zeros(self.n_ads, dtype=int)  # 展示次数
        self.t = 0
    
    def select_ad(self) -> int:
        """选择广告位置"""
        self.t += 1
        
        if 0 in self.N:
            return np.argmin(self.N)
        
        ucb_values = self.Q + self.c * np.sqrt(np.log(self.t) / self.N)
        return np.argmax(ucb_values)
    
    def update(self, ad: int, reward: float):
        """更新估计"""
        self.N[ad] += 1
        self.Q[ad] += (reward - self.Q[ad]) / self.N[ad]


def run_ad_optimization_experiment():
    """运行广告优化实验"""
    
    # 设置实验参数
    np.random.seed(42)
    true_ctrs = [0.05, 0.12, 0.08]  # 三个广告位的真实点击率
    n_impressions = 10000
    n_experiments = 100
    
    # 算法对比
    algorithms = {
        'UCB (c=2.0)': {'type': 'ucb', 'params': {'c': 2.0}},
        'ε-greedy (ε=0.1)': {'type': 'epsilon_greedy', 'params': {'epsilon': 0.1}},
        'Random': {'type': 'random', 'params': {}}
    }
    
    results = defaultdict(list)
    learning_curves = defaultdict(list)
    
    optimal_ad = np.argmax(true_ctrs)
    optimal_ctr = max(true_ctrs)
    
    print("=" * 60)
    print("广告投放优化实验")
    print("=" * 60)
    print(f"\n广告位点击率: {true_ctrs}")
    print(f"最优广告位: {optimal_ad} (CTR: {optimal_ctr:.1%})")
    print(f"总展示次数: {n_impressions}")
    print(f"实验次数: {n_experiments}")
    
    for exp in range(n_experiments):
        np.random.seed(exp)
        
        for alg_name, alg_config in algorithms.items():
            env = AdPlacementEnvironment(true_ctrs)
            agent = UCBAgent(n_ads=3)
            
            cumulative_rewards = []
            total_reward = 0
            
            for t in range(n_impressions):
                if alg_config['type'] == 'ucb':
                    ad = agent.select_ad()
                elif alg_config['type'] == 'epsilon_greedy':
                    epsilon = alg_config['params']['epsilon']
                    if np.random.random() < epsilon:
                        ad = np.random.randint(3)
                    else:
                        ad = np.argmax(agent.Q)
                else:
                    ad = np.random.randint(3)
                
                reward, _ = env.step(ad)
                
                if alg_config['type'] == 'ucb':
                    agent.update(ad, reward)
                
                total_reward += reward
                
                if (t + 1) % 100 == 0:
                    cumulative_rewards.append(total_reward)
            
            results[alg_name].append(total_reward)
            learning_curves[alg_name].append(cumulative_rewards)
    
    # 统计结果
    print("\n" + "-" * 60)
    print("实验结果统计")
    print("-" * 60)
    
    theoretical_max = n_impressions * optimal_ctr
    
    for alg_name in algorithms.keys():
        mean_reward = np.mean(results[alg_name])
        std_reward = np.std(results[alg_name])
        efficiency = mean_reward / theoretical_max * 100
        print(f"\n{alg_name}:")
        print(f"  平均收益: {mean_reward:.2f} ± {std_reward:.2f}")
        print(f"  理论最大值: {theoretical_max:.2f}")
        print(f"  相对效率: {efficiency:.1f}%")
    
    # 可视化学习曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 学习曲线
    colors = {'UCB (c=2.0)': '#2ecc71', 'ε-greedy (ε=0.1)': '#3498db', 'Random': '#e74c3c'}
    
    for alg_name, curves in learning_curves.items():
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        x = np.arange(len(mean_curve)) * 100 + 100
        
        axes[0].plot(x, mean_curve, label=alg_name, color=colors[alg_name], linewidth=2)
        axes[0].fill_between(x, mean_curve - std_curve, mean_curve + std_curve, 
                            color=colors[alg_name], alpha=0.2)
    
    axes[0].axhline(y=theoretical_max, color='gray', linestyle='--', label='理论最优')
    axes[0].set_xlabel('展示次数', fontsize=11)
    axes[0].set_ylabel('累计点击数', fontsize=11)
    axes[0].set_title('学习曲线对比', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 箱线图比较
    box_data = [results[alg_name] for alg_name in algorithms.keys()]
    bp = axes[1].boxplot(box_data, labels=list(algorithms.keys()), patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[1].set_ylabel('累计点击数', fontsize=11)
    axes[1].set_title('收益分布对比', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('ad_optimization_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return results, learning_curves


if __name__ == '__main__':
    results, curves = run_ad_optimization_experiment()
```

运行结果分析表明，UCB算法在该场景下相比ε-greedy和随机策略表现更优，体现了其高效的探索-利用平衡能力。

## 7. 与相关算法的对比

### 7.1 UCB vs ε-greedy

| 特性 | UCB | ε-greedy |
|------|-----|----------|
| 探索机制 | 确定性，基于置信界 | 随机，探索率固定 |
| 参数调整 | 需要调整$c$ | 需要调整$\epsilon$ |
| 理论保证 | 有对数regret界 | 无理论保证 |
| 收敛性 | 收敛到最优 | 可能收敛到近似最优 |
| 适用场景 | 平稳环境 | 快速初始探索 |

Sutton和Barto（2018）指出，ε-greedy方法在长期运行中会浪费过多的探索在次优动作上，而UCB通过优先探索不确定性大的动作实现了更高效的采样。

### 7.2 UCB vs Thompson Sampling

| 特性 | UCB | Thompson Sampling |
|------|-----|-------------------|
| 基础思想 | 置信上界 | 贝叶斯后验采样 |
| 随机性 | 确定性 | 随机性 |
| 理论基础 | Hoeffding不等式 | 贝叶斯推断 |
| 参数 | 探索系数 | 先验分布选择 |

Thompson Sampling在某些场景下（如二元奖励的Bernoulli bandit）通常具有更好的经验表现，但UCB的优势在于其简洁的理论分析和确定性行为。

### 7.3 UCB变体对比

- **UCB1**：标准版本，适用于一般场景
- **UCB2**：引入衰减因子，适合需要更精细探索控制的场景
- **KL-UCB**：利用KL散度获得更紧的置信界，适合指数族分布
- **UCB-V**：估计方差而非使用假设方差，适合高方差环境

### 7.4 算法选择指南

根据Sutton & Barto的建议，选择算法的原则如下：

1. **需要确定性策略** → 选择UCB
2. **需要理论regret保证** → 选择UCB或KL-UCB
3. **高方差环境** → 选择UCB-V
4. **需要快速初始探索** → 选择ε-greedy（短期）或UCB（长期）
5. **Beta先验合理** → 选择Thompson Sampling

## 参考资料

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. Chapter 2: Multi-arm Bandits.
2. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time Analysis of the Multiarmed Bandit Problem. *Machine Learning*, 47(2-3), 235-256.
3. Lai, T. L., & Robbins, H. (1985). Asymptotically Efficient Adaptive Allocation Rules. *Advances in Applied Mathematics*, 6(1), 4-22.

---

*本教程由强化学习专家撰写，适合初学者到中级学习者阅读。建议读者在理解基本原理后，通过实验调整参数以适应具体应用场景。*