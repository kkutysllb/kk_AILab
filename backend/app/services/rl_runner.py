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
