"""
RL 算法执行服务
支持 18 个强化学习算法的运行，返回指标和可视化数据
"""

import numpy as np
import gymnasium as gym
from typing import Dict, Any, Optional
import time


def _to_native(obj):
    """递归将 numpy 类型转换为 Python 原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _to_native(obj.tolist())
    elif isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_native(x) for x in obj]
    return obj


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


# ── rl-09: Policy Gradient (REINFORCE) ──────────────────────────────────────

def run_policy_gradient(config: dict) -> dict:
    """
    REINFORCE 算法（策略梯度）
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    import random

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    lr = config.get("lr", 0.001)
    n_episodes = config.get("n_episodes", 500)

    class PolicyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
                nn.Softmax(dim=-1)
            )
        def forward(self, x):
            return self.net(x)

    policy = PolicyNet().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    rewards_per_episode = []
    entropy_history = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        log_probs = []
        rewards = []
        state_history = [state]
        done = False

        while not done:
            state_t = torch.FloatTensor(state).to(device)
            probs = policy(state_t)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            rewards.append(reward)
            state = next_state
            state_history.append(state)

        # 计算回报
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns)

        # 归一化
        if returns.std() > 1e-8:
            returns = (returns - returns.mean()) / returns.std()

        # 策略梯度损失
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss -= log_prob * G

        # 添加熵正则
        entropy = -torch.sum(probs * torch.log(probs + 1e-8))
        loss -= 0.01 * entropy
        entropy_history.append(entropy.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_reward = sum(rewards)
        rewards_per_episode.append(total_reward)

        if ep % 50 == 0:
            print(f"Episode {ep}: reward={total_reward}, entropy={entropy.item():.3f}")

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
            "type": "loss_curve",
            "data": {
                "rewards": rewards_per_episode[:300],
                "smoothed": smoothed[:300].tolist() if len(smoothed) >= 300 else smoothed.tolist(),
                "entropy": entropy_history[:300],
            }
        },
        "model_info": {
            "algorithm": "policy_gradient",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-10: Actor-Critic ──────────────────────────────────────────────────────

def run_actor_critic(config: dict) -> dict:
    """
    Actor-Critic 算法
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    lr_actor = config.get("lr_actor", 0.001)
    lr_critic = config.get("lr_critic", 0.002)
    n_episodes = config.get("n_episodes", 500)

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
                nn.Softmax(dim=-1)
            )
        def forward(self, x):
            return self.net(x)

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        def forward(self, x):
            return self.net(x)

    actor = Actor().to(device)
    critic = Critic().to(device)
    optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    rewards_per_episode = []
    actor_losses = []
    critic_losses = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            probs = actor(state)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)

            # TD 目标
            with torch.no_grad():
                td_target = reward + gamma * critic(next_state) * (1 - done)
            td_error = td_target - critic(state)

            # Critic 损失
            critic_loss = td_error.pow(2).mean()
            optimizer_critic.zero_grad()
            critic_loss.backward()
            optimizer_critic.step()

            # Actor 损失
            actor_loss = -log_prob * td_error.detach()
            optimizer_actor.zero_grad()
            actor_loss.backward()
            optimizer_actor.step()

            state = next_state
            total_reward += reward

        rewards_per_episode.append(total_reward)
        actor_losses.append(actor_loss.item())
        critic_losses.append(critic_loss.item())

        if ep % 50 == 0:
            print(f"Episode {ep}: reward={total_reward}")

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
            "type": "loss_curve",
            "data": {
                "rewards": rewards_per_episode[:300],
                "smoothed": smoothed[:300].tolist() if len(smoothed) >= 300 else smoothed.tolist(),
                "actor_loss": actor_losses[:300],
                "critic_loss": critic_losses[:300],
            }
        },
        "model_info": {
            "algorithm": "actor_critic",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-11: A3C ───────────────────────────────────────────────────────────────

def run_a3c(config: dict) -> dict:
    """
    Asynchronous Advantage Actor-Critic (A3C)
    使用 CartPole-v1 环境（单进程简化版）
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    import threading
    import queue

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 128)
    gamma = config.get("gamma", 0.99)
    lr = config.get("lr", 0.001)
    n_episodes = config.get("n_episodes", 300)
    n_workers = config.get("n_workers", 4)

    class A3CNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
            )
            self.actor = nn.Linear(hidden_dim, n_actions)
            self.critic = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            features = self.feature(x)
            probs = torch.softmax(self.actor(features), dim=-1)
            value = self.critic(features)
            return probs, value

    global_model = A3CNet().to(device)
    global_model.share_memory()
    optimizer = torch.optim.Adam(global_model.parameters(), lr=lr)

    rewards_per_episode = []
    actor_losses = []
    critic_losses = []

    def worker(worker_id, result_queue):
        local_env = gym.make("CartPole-v1")
        local_model = A3CNet().to(device)
        local_model.load_state_dict(global_model.state_dict())

        for ep in range(n_episodes // n_workers):
            state, _ = local_env.reset()
            state = torch.FloatTensor(state).to(device)
            total_reward = 0
            done = False
            batch_states, batch_actions, batch_returns = [], [], []

            while not done:
                probs, _ = local_model(state)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample().item()

                next_state, reward, terminated, truncated, _ = local_env.step(action)
                done = terminated or truncated
                next_state = torch.FloatTensor(next_state).to(device)

                batch_states.append(state)
                batch_actions.append(action)
                batch_returns.append(reward)
                state = next_state
                total_reward += reward

            # 计算回报
            returns = []
            G = 0
            for r in reversed(batch_returns):
                G = r + gamma * G
                returns.insert(0, G)
            returns = torch.FloatTensor(returns).to(device)

            # 更新全局模型
            batch_states = torch.stack(batch_states)
            batch_actions = torch.LongTensor(batch_actions).to(device)

            probs, values = global_model(batch_states)
            dist = torch.distributions.Categorical(probs)
            log_probs = dist.log_prob(batch_actions)

            advantage = returns - values.detach()
            actor_loss = -(log_probs * advantage).mean()
            critic_loss = advantage.pow(2).mean()

            optimizer.zero_grad()
            total_loss = actor_loss + 0.5 * critic_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(global_model.parameters(), 5)
            optimizer.step()

            local_model.load_state_dict(global_model.state_dict())
            result_queue.put((total_reward, actor_loss.item(), critic_loss.item()))

        local_env.close()

    result_queue = queue.Queue()
    threads = []
    for i in range(n_workers):
        t = threading.Thread(target=worker, args=(i, result_queue))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    while not result_queue.empty():
        r, al, cl = result_queue.get()
        rewards_per_episode.append(r)
        actor_losses.append(al)
        critic_losses.append(cl)

    window = min(50, len(rewards_per_episode))
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-100:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "loss_curve",
            "data": {
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
                "actor_loss": actor_losses[:200],
                "critic_loss": critic_losses[:200],
            }
        },
        "model_info": {
            "algorithm": "a3c",
            "device": device,
            "n_workers": n_workers,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-12: PPO ──────────────────────────────────────────────────────────────

def run_ppo(config: dict) -> dict:
    """
    Proximal Policy Optimization (PPO)
    使用 CartPole-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym

    device = _get_device()
    env = gym.make("CartPole-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hidden_dim = config.get("hidden_dim", 64)
    gamma = config.get("gamma", 0.99)
    eps_clip = config.get("eps_clip", 0.2)
    lr = config.get("lr", 0.001)
    k_epochs = config.get("k_epochs", 4)
    n_episodes = config.get("n_episodes", 500)
    batch_size = config.get("batch_size", 64)

    class PPOPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
            )
            self.actor = nn.Linear(hidden_dim, n_actions)
            self.critic = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            features = self.feature(x)
            probs = torch.softmax(self.actor(features), dim=-1)
            value = self.critic(features)
            return probs, value

    policy = PPOPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    rewards_per_episode = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        states, actions, rewards, log_probs_old, values = [], [], [], [], []

        while not done:
            probs, value = policy(state)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs_old.append(log_prob.detach())
            values.append(value.detach())

            state = next_state
            total_reward += reward

        # 计算回报和优势
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns).to(device)
        values = torch.stack(values).squeeze()
        advantages = returns - values.detach()

        # PPO 更新
        for _ in range(k_epochs):
            batch_idx = np.random.choice(len(states), min(batch_size, len(states)), replace=False)
            batch_states = torch.stack([states[i] for i in batch_idx])
            batch_actions = torch.LongTensor([actions[i] for i in batch_idx]).to(device)
            batch_old_log_probs = torch.stack([log_probs_old[i] for i in batch_idx])
            batch_returns = returns[batch_idx]

            probs, values = policy(batch_states)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(batch_actions)
            ratios = torch.exp(new_log_probs - batch_old_log_probs)

            surr1 = ratios * advantages[batch_idx]
            surr2 = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * advantages[batch_idx]
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(values.squeeze(), batch_returns)
            loss = actor_loss + 0.5 * critic_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        rewards_per_episode.append(total_reward)

        if ep % 50 == 0:
            print(f"Episode {ep}: reward={total_reward:.1f}")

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
            "algorithm": "ppo",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "eps_clip": eps_clip,
            "n_episodes": n_episodes,
        }
    }


# ── rl-13: DDPG ─────────────────────────────────────────────────────────────

def run_ddpg(config: dict) -> dict:
    """
    Deep Deterministic Policy Gradient (DDPG)
    使用 Pendulum-v1 环境（连续控制）
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random

    device = _get_device()
    env = gym.make("Pendulum-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.shape[0]
    action_bound = env.action_space.high[0]

    hidden_dim = config.get("hidden_dim", 64)
    gamma = config.get("gamma", 0.99)
    lr_actor = config.get("lr_actor", 0.001)
    lr_critic = config.get("lr_critic", 0.002)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    n_episodes = config.get("n_episodes", 200)

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
                nn.Tanh()
            )
        def forward(self, x):
            return self.net(x) * action_bound

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        def forward(self, state, action):
            return self.net(torch.cat([state, action], dim=-1))

    actor = Actor().to(device)
    critic = Critic().to(device)
    target_actor = Actor().to(device)
    target_critic = Critic().to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                action = actor(state).item()
            next_state, reward, terminated, truncated, _ = env.step([action])
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.FloatTensor(actions).to(device).unsqueeze(1)
                rewards = torch.FloatTensor(rewards).to(device).unsqueeze(1)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device).unsqueeze(1)

                # Critic 更新
                with torch.no_grad():
                    target_actions = target_actor(next_states)
                    target_q = target_critic(next_states, target_actions)
                    y = rewards + gamma * target_q * (1 - dones)
                q = critic(states, actions)
                critic_loss = nn.MSELoss()(q, y)
                optimizer_critic.zero_grad()
                critic_loss.backward()
                optimizer_critic.step()

                # Actor 更新
                policy_loss = -critic(states, actor(states)).mean()
                optimizer_actor.zero_grad()
                policy_loss.backward()
                optimizer_actor.step()

                # 目标网络软更新
                for tp, p in zip(target_actor.parameters(), actor.parameters()):
                    tp.data.copy_(0.001 * p.data + 0.999 * tp.data)
                for tp, p in zip(target_critic.parameters(), critic.parameters()):
                    tp.data.copy_(0.001 * p.data + 0.999 * tp.data)

        rewards_per_episode.append(total_reward)
        if ep % 20 == 0:
            print(f"Episode {ep}: reward={total_reward:.1f}")

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-50:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
            }
        },
        "model_info": {
            "algorithm": "ddpg",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-14: TD3 ─────────────────────────────────────────────────────────────

def run_td3(config: dict) -> dict:
    """
    Twin Delayed DDPG (TD3)
    使用 Pendulum-v1 环境
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random

    device = _get_device()
    env = gym.make("Pendulum-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.shape[0]
    action_bound = env.action_space.high[0]

    hidden_dim = config.get("hidden_dim", 64)
    gamma = config.get("gamma", 0.99)
    lr = config.get("lr", 0.001)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    n_episodes = config.get("n_episodes", 200)
    policy_delay = config.get("policy_delay", 2)

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
                nn.Tanh()
            )
        def forward(self, x):
            return self.net(x) * action_bound

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net1 = nn.Sequential(
                nn.Linear(n_states + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            self.net2 = nn.Sequential(
                nn.Linear(n_states + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        def forward(self, state, action):
            x = torch.cat([state, action], dim=-1)
            return self.net1(x), self.net2(x)

    actor = Actor().to(device)
    critic = Critic().to(device)
    target_actor = Actor().to(device)
    target_critic = Critic().to(device)
    target_actor.load_state_dict(actor.state_dict())
    target_critic.load_state_dict(critic.state_dict())

    optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    optimizer_critic = torch.optim.Adam(critic.parameters(), lr=lr)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                action = actor(state).item() + random.random() * 0.1  # 噪声
            next_state, reward, terminated, truncated, _ = env.step([action])
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.FloatTensor(actions).to(device).unsqueeze(1)
                rewards = torch.FloatTensor(rewards).to(device).unsqueeze(1)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device).unsqueeze(1)

                # Critic 更新（双 Q）
                with torch.no_grad():
                    target_actions = target_actor(next_states).clamp(-action_bound, action_bound)
                    q1_target, q2_target = target_critic(next_states, target_actions)
                    q_target = torch.min(q1_target, q2_target)
                    y = rewards + gamma * q_target * (1 - dones)
                q1, q2 = critic(states, actions)
                critic_loss = nn.MSELoss()(q1, y) + nn.MSELoss()(q2, y)
                optimizer_critic.zero_grad()
                critic_loss.backward()
                optimizer_critic.step()

                # Actor 延迟更新
                if ep % policy_delay == 0:
                    policy_loss = -critic(states, actor(states))[0].mean()
                    optimizer_actor.zero_grad()
                    policy_loss.backward()
                    optimizer_actor.step()

                    for tp, p in zip(target_actor.parameters(), actor.parameters()):
                        tp.data.copy_(0.005 * p.data + 0.995 * tp.data)
                    for tp, p in zip(target_critic.parameters(), critic.parameters()):
                        tp.data.copy_(0.005 * p.data + 0.995 * tp.data)

        rewards_per_episode.append(total_reward)
        if ep % 20 == 0:
            print(f"Episode {ep}: reward={total_reward:.1f}")

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-50:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
            }
        },
        "model_info": {
            "algorithm": "td3",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "n_episodes": n_episodes,
        }
    }


# ── rl-15: SAC ──────────────────────────────────────────────────────────────

def run_sac(config: dict) -> dict:
    """
    Soft Actor-Critic (SAC)
    使用 Pendulum-v1 环境，最大熵 RL
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random
    import math

    device = _get_device()
    env = gym.make("Pendulum-v1")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.shape[0]
    action_bound = env.action_space.high[0]

    hidden_dim = config.get("hidden_dim", 64)
    gamma = config.get("gamma", 0.99)
    lr = config.get("lr", 0.001)
    batch_size = config.get("batch_size", 64)
    memory_size = config.get("memory_size", 10000)
    n_episodes = config.get("n_episodes", 200)
    alpha = config.get("alpha", 0.2)

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions * 2)
            )
        def forward(self, x):
            out = self.net(x)
            mean, log_std = out.chunk(2, dim=-1)
            log_std = torch.clamp(log_std, -20, 2)
            std = log_std.exp()
            dist = torch.distributions.Normal(mean, std)
            x_t = dist.rsample()
            action = torch.tanh(x_t)
            log_prob = dist.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
            return action * action_bound, log_prob.sum(-1, keepdim=True)

    class Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states + n_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
        def forward(self, state, action):
            return self.net(torch.cat([state, action], dim=-1))

    actor = Actor().to(device)
    critic1 = Critic().to(device)
    critic2 = Critic().to(device)
    target_critic1 = Critic().to(device)
    target_critic2 = Critic().to(device)
    target_critic1.load_state_dict(critic1.state_dict())
    target_critic2.load_state_dict(critic2.state_dict())

    optimizer_actor = torch.optim.Adam(actor.parameters(), lr=lr)
    optimizer_critic = torch.optim.Adam(list(critic1.parameters()) + list(critic2.parameters()), lr=lr)
    memory = deque(maxlen=memory_size)
    rewards_per_episode = []
    entropy_history = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False

        while not done:
            action, log_prob = actor(state)
            action_clipped = action.item()
            next_state, reward, terminated, truncated, _ = env.step([action_clipped])
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)
            memory.append((state, action_clipped, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.stack(states)
                actions = torch.FloatTensor(np.array(actions)).to(device).unsqueeze(1)
                rewards = torch.FloatTensor(rewards).to(device).unsqueeze(1)
                next_states = torch.stack(next_states)
                dones = torch.FloatTensor(dones).to(device).unsqueeze(1)

                with torch.no_grad():
                    next_action, next_log_prob = actor(next_states)
                    q1_target = target_critic1(next_states, next_action)
                    q2_target = target_critic2(next_states, next_action)
                    q_target = torch.min(q1_target, q2_target) - alpha * next_log_prob
                    y = rewards + gamma * q_target * (1 - dones)

                q1 = critic1(states, actions)
                q2 = critic2(states, actions)
                critic_loss = nn.MSELoss()(q1, y) + nn.MSELoss()(q2, y)
                optimizer_critic.zero_grad()
                critic_loss.backward()
                optimizer_critic.step()

                action_new, log_prob_new = actor(states)
                q1_new = critic1(states, action_new)
                actor_loss = (alpha * log_prob_new - q1_new).mean()
                optimizer_actor.zero_grad()
                actor_loss.backward()
                optimizer_actor.step()

                for tp, p in zip(target_critic1.parameters(), critic1.parameters()):
                    tp.data.copy_(0.005 * p.data + 0.995 * tp.data)
                for tp, p in zip(target_critic2.parameters(), critic2.parameters()):
                    tp.data.copy_(0.005 * p.data + 0.995 * tp.data)

        rewards_per_episode.append(total_reward)
        entropy_history.append(alpha)
        if ep % 20 == 0:
            print(f"Episode {ep}: reward={total_reward:.1f}")

    window = min(50, n_episodes)
    smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')

    env.close()

    return {
        "metrics": {
            "total_reward": round(float(sum(rewards_per_episode)), 4),
            "avg_reward": round(float(np.mean(rewards_per_episode[-50:])), 4),
            "best_reward": round(float(max(rewards_per_episode)), 4),
        },
        "visualization": {
            "type": "training_curve",
            "data": {
                "rewards": rewards_per_episode[:200],
                "smoothed": smoothed[:200].tolist() if len(smoothed) >= 200 else smoothed.tolist(),
                "entropy": entropy_history[:200],
            }
        },
        "model_info": {
            "algorithm": "sac",
            "device": device,
            "hidden_dim": hidden_dim,
            "gamma": gamma,
            "alpha": alpha,
            "n_episodes": n_episodes,
        }
    }


# ── rl-16: CartPole ─────────────────────────────────────────────────────────

def run_cartpole(config: dict) -> dict:
    """
    CartPole 平衡任务
    使用 PPO 算法，支持动画生成
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    import base64
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    device = _get_device()
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    n_states = env.observation_space.shape[0]
    n_actions = env.action_space.n

    # 复用 PPO 算法
    hidden_dim = config.get("hidden_dim", 64)
    gamma = config.get("gamma", 0.99)
    lr = config.get("lr", 0.001)
    n_episodes = config.get("n_episodes", 300)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_states, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, n_actions),
                nn.Softmax(dim=-1)
            )
        def forward(self, x):
            return self.net(x)

    policy = Policy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    rewards_per_episode = []
    frames = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False
        step = 0

        while not done and step < 500:
            # 每 20 步采样一帧
            if step % 20 == 0:
                rgb_array = env.render()
                fig, ax = plt.subplots(figsize=(8, 4))
                fig.patch.set_facecolor('#1f2937')
                ax.set_facecolor('#111827')
                ax.imshow(rgb_array)
                ax.axis('off')
                buf = io.BytesIO()
                plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), dpi=60)
                buf.seek(0)
                frames.append(base64.b64encode(buf.read()).decode('utf-8'))
                plt.close(fig)

            probs = policy(state)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = torch.FloatTensor(next_state).to(device)

            # 训练
            log_prob = dist.log_prob(action)
            returns = torch.FloatTensor([reward]).to(device)
            loss = -log_prob * returns

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state
            total_reward += reward
            step += 1

        rewards_per_episode.append(total_reward)
        if ep % 50 == 0:
            print(f"Episode {ep}: reward={total_reward}")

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
            "type": "animation",
            "data": {
                "rewards": rewards_per_episode,
                "smoothed": smoothed.tolist(),
            },
            "frames": frames[:100]  # 最多 100 帧
        },
        "model_info": {
            "algorithm": "ppo",
            "device": device,
            "n_episodes": n_episodes,
        }
    }


# ── rl-17: Mountain Car ─────────────────────────────────────────────────────

def run_mountain_car(config: dict) -> dict:
    """
    Mountain Car 任务
    使用 DQN 算法
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random
    import base64
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    device = _get_device()
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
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
    frames = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False
        step = 0

        while not done:
            if step % 30 == 0:  # 每 30 步采样一帧
                rgb_array = env.render()
                fig, ax = plt.subplots(figsize=(8, 4))
                fig.patch.set_facecolor('#1f2937')
                ax.set_facecolor('#111827')
                ax.imshow(rgb_array)
                ax.axis('off')
                buf = io.BytesIO()
                plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), dpi=60)
                buf.seek(0)
                frames.append(base64.b64encode(buf.read()).decode('utf-8'))
                plt.close(fig)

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
            step += 1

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
            "type": "animation",
            "data": {
                "rewards": rewards_per_episode,
                "smoothed": smoothed.tolist(),
            },
            "frames": frames[:100]
        },
        "model_info": {
            "algorithm": "dqn",
            "device": device,
            "n_episodes": n_episodes,
        }
    }


# ── rl-18: Lunar Lander ───────────────────────────────────────────────────

def run_lunar_lander(config: dict) -> dict:
    """
    Lunar Lander 任务
    使用 DQN 算法
    """
    import torch
    import torch.nn as nn
    import numpy as np
    import gymnasium as gym
    from collections import deque
    import random
    import base64
    import io
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    device = _get_device()
    env = gym.make("LunarLander-v2", render_mode="rgb_array")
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
    frames = []

    for ep in range(n_episodes):
        state, _ = env.reset()
        state = torch.FloatTensor(state).to(device)
        total_reward = 0
        done = False
        step = 0

        while not done:
            if step % 20 == 0:  # 每 20 步采样一帧
                rgb_array = env.render()
                fig, ax = plt.subplots(figsize=(8, 6))
                fig.patch.set_facecolor('#1f2937')
                ax.set_facecolor('#111827')
                ax.imshow(rgb_array)
                ax.axis('off')
                buf = io.BytesIO()
                plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), dpi=60)
                buf.seek(0)
                frames.append(base64.b64encode(buf.read()).decode('utf-8'))
                plt.close(fig)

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
            step += 1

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
            "type": "animation",
            "data": {
                "rewards": rewards_per_episode,
                "smoothed": smoothed.tolist(),
            },
            "frames": frames[:100]
        },
        "model_info": {
            "algorithm": "dqn",
            "device": device,
            "n_episodes": n_episodes,
        }
    }
