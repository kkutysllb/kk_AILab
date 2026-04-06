"""
RL 算法执行服务
支持 18 个强化学习算法的运行，返回指标和可视化数据
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Any, Optional
import time


def _get_device() -> str:
    """获取设备：CUDA > MPS > CPU"""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── rl-01: 多臂老虎机 ────────────────────────────────────────────────────────

def run_multi_armed_bandit(config: dict) -> dict:
    """
    多臂老虎机实验
    支持 Epsilon-Greedy, UCB, Thompson Sampling
    """
    import numpy as np

    n_arms = config.get("n_arms", 3)
    n_episodes = config.get("n_episodes", 1000)
    algorithm = config.get("algorithm", "epsilon_greedy")
    epsilon = config.get("epsilon", 0.1)
    c = config.get("ucb_c", 2.0)  # UCB 参数

    # 真实的奖励分布（每只臂的真实均值）
    true_means = np.random.randn(n_arms) * 0.5
    true_std = 0.1

    # 估计的奖励
    estimated_means = np.zeros(n_arms)
    counts = np.zeros(n_arms)

    rewards_per_episode = []
    cumulative_reward = 0
    cumulative_rewards = []

    for ep in range(n_episodes):
        if algorithm == "epsilon_greedy":
            if np.random.random() < epsilon:
                arm = np.random.randint(n_arms)
            else:
                arm = np.argmax(estimated_means)
        elif algorithm == "ucb":
            if ep < n_arms:
                arm = ep
            else:
                ucb_values = estimated_means + c * np.sqrt(np.log(ep) / (counts + 1e-8))
                arm = np.argmax(ucb_values)
        else:  # thompson_sampling
            samples = np.random.randn(n_arms) * 0.1 + estimated_means
            arm = np.argmax(samples)

        # 采样奖励
        reward = np.random.normal(true_means[arm], true_std)
        counts[arm] += 1
        estimated_means[arm] += (reward - estimated_means[arm]) / counts[arm]

        cumulative_reward += reward
        rewards_per_episode.append(reward)
        cumulative_rewards.append(cumulative_reward)

    # 计算后悔值
    best_reward = n_episodes * np.max(true_means)
    regret = best_reward - cumulative_reward

    # 滑动平均
    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    return {
        "metrics": {
            "total_reward": round(float(cumulative_reward), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "regret": round(float(regret), 4),
            "best_arm": int(np.argmax(true_means)),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:200],  # 前 200 个 episode
                "smoothed": smoothed[:200].tolist(),
                "cumulative": cumulative_rewards[:200],
                "estimated_means": estimated_means.tolist(),
                "true_means": true_means.tolist(),
                "arms": list(range(n_arms)),
            }
        },
        "model_info": {
            "algorithm": algorithm,
            "n_arms": n_arms,
            "n_episodes": n_episodes,
        }
    }


# ── rl-02: 策略迭代 ──────────────────────────────────────────────────────────

def run_policy_iteration(config: dict) -> dict:
    """
    策略迭代算法
    使用 FrozenLake 4x4 环境
    """
    import numpy as np
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    gamma = config.get("gamma", 0.9)
    theta = config.get("theta", 1e-8)
    max_iterations = config.get("max_iterations", 1000)

    # 初始化
    V = np.zeros(n_states)
    policy = np.ones((n_states, n_actions)) / n_actions

    def compute_v(policy):
        V_new = np.zeros(n_states)
        for s in range(n_states):
            v = 0
            for a in range(n_actions):
                for prob, s_next, r, done in env.unwrapped.P[s][a]:
                    v += policy[s][a] * prob * (r + gamma * (0 if done else V[s_next]))
            V_new[s] = v
        return V_new

    def extract_policy(V):
        new_policy = np.zeros((n_states, n_actions))
        for s in range(n_states):
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                for prob, s_next, r, done in env.unwrapped.P[s][a]:
                    q_values[a] += prob * (r + gamma * (0 if done else V[s_next]))
            new_policy[s, np.argmax(q_values)] = 1.0
        return new_policy

    # 策略迭代
    iterations = 0
    for _ in range(max_iterations):
        V = compute_v(policy)
        new_policy = extract_policy(V)
        if np.allclose(policy, new_policy, atol=theta):
            policy = new_policy
            break
        policy = new_policy
        iterations += 1

    # 生成策略热力图
    grid_size = int(np.sqrt(n_states))
    v_grid = V.reshape(grid_size, grid_size)
    policy_grid = policy.argmax(axis=1).reshape(grid_size, grid_size)

    # 训练曲线（价值收敛）
    v_history = [V.copy()]

    env.close()

    return {
        "metrics": {
            "converged": True,
            "iterations": iterations,
            "final_value": round(float(np.mean(V)), 4),
        },
        "visualization": {
            "type": "policy_heatmap",
            "data": {
                "v_grid": v_grid.tolist(),
                "policy_grid": policy_grid.tolist(),
                "grid_size": grid_size,
            }
        },
        "model_info": {
            "algorithm": "policy_iteration",
            "gamma": gamma,
            "n_states": n_states,
            "n_actions": n_actions,
        }
    }


# ── rl-03: 价值迭代 ──────────────────────────────────────────────────────────

def run_value_iteration(config: dict) -> dict:
    """
    价值迭代算法
    使用 FrozenLake 4x4 环境
    """
    import numpy as np
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    gamma = config.get("gamma", 0.9)
    theta = config.get("theta", 1e-8)
    max_iterations = config.get("max_iterations", 1000)

    V = np.zeros(n_states)
    V_history = [V.copy()]

    for _ in range(max_iterations):
        V_new = np.zeros(n_states)
        for s in range(n_states):
            q_values = np.zeros(n_actions)
            for a in range(n_actions):
                for prob, s_next, r, done in env.unwrapped.P[s][a]:
                    q_values[a] += prob * (r + gamma * (0 if done else V[s_next]))
            V_new[s] = np.max(q_values)

        if np.max(np.abs(V_new - V)) < theta:
            V = V_new
            break
        V = V_new
        V_history.append(V.copy())

    # 提取最优策略
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        q_values = np.zeros(n_actions)
        for a in range(n_actions):
            for prob, s_next, r, done in env.unwrapped.P[s][a]:
                q_values[a] += prob * (r + gamma * (0 if done else V[s_next]))
        policy[s, np.argmax(q_values)] = 1.0

    grid_size = int(np.sqrt(n_states))
    v_grid = V.reshape(grid_size, grid_size)
    policy_grid = policy.argmax(axis=1).reshape(grid_size, grid_size)

    # V 值收敛曲线
    v_convergence = [np.mean(v) for v in V_history]

    env.close()

    return {
        "metrics": {
            "converged": True,
            "iterations": len(V_history),
            "final_value": round(float(np.mean(V)), 4),
        },
        "visualization": {
            "type": "policy_heatmap",
            "data": {
                "v_grid": v_grid.tolist(),
                "policy_grid": policy_grid.tolist(),
                "grid_size": grid_size,
                "v_convergence": v_convergence,
            }
        },
        "model_info": {
            "algorithm": "value_iteration",
            "gamma": gamma,
            "n_states": n_states,
            "n_actions": n_actions,
        }
    }


# ── rl-04: Q-Learning ───────────────────────────────────────────────────────

def run_q_learning(config: dict) -> dict:
    """
    Q-Learning 算法（离线策略）
    使用 FrozenLake 4x4 环境
    """
    import numpy as np
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    alpha = config.get("alpha", 0.1)
    gamma = config.get("gamma", 0.9)
    epsilon = config.get("epsilon", 0.1)
    n_episodes = config.get("n_episodes", 1000)

    Q = np.zeros((n_states, n_actions))
    rewards_per_episode = []
    q_convergence = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
            state = next_state
            total_reward += reward

        rewards_per_episode.append(total_reward)
        q_convergence.append(np.mean(Q))

    # 提取最优策略
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        policy[s, np.argmax(Q[s])] = 1.0

    grid_size = int(np.sqrt(n_states))
    q_max_grid = np.max(Q, axis=1).reshape(grid_size, grid_size)

    # 滑动平均
    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "success_rate": round(float(np.mean(rewards_per_episode[-100:]) * 100), 2),
        },
        "visualization": {
            "type": "q_table",
            "data": {
                "q_max_grid": q_max_grid.tolist(),
                "policy_grid": policy.argmax(axis=1).reshape(grid_size, grid_size).tolist(),
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
                "q_convergence": q_convergence[:200],
                "grid_size": grid_size,
            }
        },
        "model_info": {
            "algorithm": "q_learning",
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "n_episodes": n_episodes,
        }
    }


# ── rl-05: SARSA ─────────────────────────────────────────────────────────────

def run_sarsa(config: dict) -> dict:
    """
    SARSA 算法（在线策略）
    使用 FrozenLake 4x4 环境
    """
    import numpy as np
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=False)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    alpha = config.get("alpha", 0.1)
    gamma = config.get("gamma", 0.9)
    epsilon = config.get("epsilon", 0.1)
    n_episodes = config.get("n_episodes", 1000)

    Q = np.zeros((n_states, n_actions))
    rewards_per_episode = []
    q_convergence = []

    def choose_action(state):
        if np.random.random() < epsilon:
            return env.action_space.sample()
        return np.argmax(Q[state])

    for ep in range(n_episodes):
        state, _ = env.reset()
        action = choose_action(state)
        total_reward = 0
        done = False

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_action = choose_action(next_state)

            if not done:
                Q[state, action] += alpha * (reward + gamma * Q[next_state, next_action] - Q[state, action])
            else:
                Q[state, action] += alpha * (reward - Q[state, action])

            state = next_state
            action = next_action
            total_reward += reward

        rewards_per_episode.append(total_reward)
        q_convergence.append(np.mean(Q))

    # 提取策略
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        policy[s, np.argmax(Q[s])] = 1.0

    grid_size = int(np.sqrt(n_states))
    q_max_grid = np.max(Q, axis=1).reshape(grid_size, grid_size)

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "success_rate": round(float(np.mean(rewards_per_episode[-100:]) * 100), 2),
        },
        "visualization": {
            "type": "q_table",
            "data": {
                "q_max_grid": q_max_grid.tolist(),
                "policy_grid": policy.argmax(axis=1).reshape(grid_size, grid_size).tolist(),
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
                "q_convergence": q_convergence[:200],
                "grid_size": grid_size,
            }
        },
        "model_info": {
            "algorithm": "sarsa",
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "n_episodes": n_episodes,
        }
    }


# ── rl-06: DQN ───────────────────────────────────────────────────────────────

def run_dqn(config: dict) -> dict:
    """
    Deep Q-Network 算法
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # 超参数
    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon", 1.0)
    epsilon_min = config.get("epsilon_min", 0.01)
    epsilon_decay = config.get("epsilon_decay", 0.995)
    lr = config.get("lr", 0.001)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    target_update = config.get("target_update", 10)
    n_episodes = config.get("n_episodes", 500)

    # Q 网络
    class DQN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions)
            )
        def forward(self, x):
            return self.net(x)

    q_net = DQN().to(device)
    target_net = DQN().to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []
    loss_history = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            # Epsilon-greedy
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(state).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            # 训练
            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.LongTensor(actions).to(device)
                rewards = torch.FloatTensor(rewards).to(device)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device)

                q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    max_q = target_net(next_states).max(1)[0]
                    target = rewards + gamma * max_q * (1 - dones)

                loss = nn.MSELoss()(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_history.append(loss.item())

        # epsilon 衰减
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        # 目标网络更新
        if ep % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        rewards_per_episode.append(total_reward)

        if ep % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            print(f"Episode {ep}: avg_reward={avg_reward:.1f}, epsilon={epsilon:.3f}")

    # 滑动平均
    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:300],
                "smoothed": smoothed[:300].tolist() if len(smoothed) >= 300 else smoothed.tolist(),
                "loss": loss_history[:500],
            }
        },
        "model_info": {
            "algorithm": "dqn",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-07: Double DQN ────────────────────────────────────────────────────────

def run_double_dqn(config: dict) -> dict:
    """
    Double DQN 算法（解决 Q 值过估计）
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon", 1.0)
    epsilon_min = config.get("epsilon_min", 0.01)
    epsilon_decay = config.get("epsilon_decay", 0.995)
    lr = config.get("lr", 0.001)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    target_update = config.get("target_update", 10)
    n_episodes = config.get("n_episodes", 500)

    class DQN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions)
            )
        def forward(self, x):
            return self.net(x)

    q_net = DQN().to(device)
    target_net = DQN().to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(state).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.LongTensor(actions).to(device)
                rewards = torch.FloatTensor(rewards).to(device)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device)

                q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze()

                # Double DQN: 用 q_net 选动作，用 target_net 评估
                with torch.no_grad():
                    next_actions = q_net(next_states).argmax(1)
                    max_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
                    target = rewards + gamma * max_q * (1 - dones)

                loss = nn.MSELoss()(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        if ep % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        rewards_per_episode.append(total_reward)

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:300],
                "smoothed": smoothed[:300].tolist() if len(smoothed) >= 300 else smoothed.tolist(),
            }
        },
        "model_info": {
            "algorithm": "double_dqn",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-08: Dueling DQN ───────────────────────────────────────────────────────

def run_dueling_dqn(config: dict) -> dict:
    """
    Dueling DQN 算法（优势函数分解）
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    epsilon = config.get("epsilon", 1.0)
    epsilon_min = config.get("epsilon_min", 0.01)
    epsilon_decay = config.get("epsilon_decay", 0.995)
    lr = config.get("lr", 0.001)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    target_update = config.get("target_update", 10)
    n_episodes = config.get("n_episodes", 500)

    class DuelingDQN(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            # 状态价值 V(s)
            self.value = nn.Linear(hidden_dim, 1)
            # 优势函数 A(s,a)
            self.advantage = nn.Linear(hidden_dim, n_actions)

        def forward(self, x):
            features = self.feature(x)
            v = self.value(features)
            a = self.advantage(features)
            # Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
            return v + (a - a.mean(dim=-1, keepdim=True))

    q_net = DuelingDQN().to(device)
    target_net = DuelingDQN().to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []
    v_history = []
    a_history = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(state).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.LongTensor(actions).to(device)
                rewards = torch.FloatTensor(rewards).to(device)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device)

                q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze()

                with torch.no_grad():
                    next_actions = q_net(next_states).argmax(1)
                    max_q = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze()
                    target = rewards + gamma * max_q * (1 - dones)

                loss = nn.MSELoss()(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # 记录 V 和 A 的均值
                with torch.no_grad():
                    q_vals = q_net(state)
                    v_history.append(q_vals.mean().item())
                    a_history.append(q_vals.max(0)[0].item() - q_vals.mean().item())

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        if ep % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        rewards_per_episode.append(total_reward)

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:300],
                "smoothed": smoothed[:300].tolist() if len(smoothed) >= 300 else smoothed.tolist(),
                "v_history": v_history[:300],
                "a_history": a_history[:300],
            }
        },
        "model_info": {
            "algorithm": "dueling_dqn",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }
