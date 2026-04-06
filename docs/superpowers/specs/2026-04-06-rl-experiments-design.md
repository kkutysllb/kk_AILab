# RL 交互实验设计方案

**日期**：2026-04-06
**状态**：已确认
**粒度**：一键运行、完整指标 + 可视化演示
**用户决策**：实时动画展示 + RL 专用环境 + 按算法类型分类 + 顺序实现

---

## 1. 后端架构

### 1.1 新增文件

```
backend/app/
├── api/rl.py                  # RL API 路由（新建）
├── services/
│   └── rl_runner.py           # RL 算法执行器（新建，18个算法）
├── config/
│   └── rl_templates.json      # 18 个模板配置（新建）
```

### 1.2 新增依赖

```
gymnasium>=0.29.0
numpy>=1.24.0
torch>=2.0.0
```

### 1.3 算法清单

| ID | 函数 | 环境 | 类型 |
|----|------|------|------|
| rl-01 | `run_multi_armed_bandit` | 自定义（3-arm bandits） | 基础 |
| rl-02 | `run_policy_iteration` | 自定义 FrozenLake 4x4 | 规划 |
| rl-03 | `run_value_iteration` | 自定义 FrozenLake 4x4 | 规划 |
| rl-04 | `run_q_learning` | FrozenLake 4x4 | 表格 |
| rl-05 | `run_sarsa` | FrozenLake 4x4 | 表格 |
| rl-06 | `run_dqn` | CartPole-v1 | 深度 |
| rl-07 | `run_double_dqn` | CartPole-v1 | 深度 |
| rl-08 | `run_dueling_dqn` | CartPole-v1 | 深度 |
| rl-09 | `run_policy_gradient` | CartPole-v1 | 策略 |
| rl-10 | `run_actor_critic` | CartPole-v1 | 策略 |
| rl-11 | `run_a3c` | CartPole-v1 | 策略 |
| rl-12 | `run_ppo` | CartPole-v1 | 高级 |
| rl-13 | `run_ddpg` | Pendulum-v1 | 高级 |
| rl-14 | `run_td3` | Pendulum-v1 | 高级 |
| rl-15 | `run_sac` | Pendulum-v1 | 高级 |
| rl-16 | `run_cartpole` | CartPole-v1 | 环境 |
| rl-17 | `run_mountain_car` | MountainCar-v0 | 环境 |
| rl-18 | `run_lunar_lander` | LunarLander-v2 | 环境 |

### 1.4 统一返回格式

```python
{
    "metrics": {
        "total_reward": float,       # 总奖励
        "avg_reward": float,         # 平均奖励（最后10 episodes滑动平均）
        "episode_length": int,       # 平均 episode 长度
        "training_time": float,      # 训练时间（秒）
        "convergence_episode": int,  # 收敛 episode 数（可选）
    },
    "visualization": {
        "type": "training_curve" | "q_table" | "animation" | "policy_heatmap",
        "data": {...},              # 图表数据
        "frames": ["base64_img_1", "base64_img_2", ...],  # 动画帧
    },
    "model_info": {
        "algorithm": str,
        "params": dict,
        "converged": bool,
    }
}
```

### 1.5 可视化类型

| type | 说明 | 适用算法 |
|------|------|----------|
| `training_curve` | 每 episode 奖励曲线，滑动平均 | 全部 |
| `q_table` | Q 值热力图 | rl-04, rl-05 |
| `animation` | base64 帧序列 | rl-16, rl-17, rl-18 |
| `policy_heatmap` | 策略热力图 | rl-02, rl-03 |
| `comparison_curve` | 多算法对比曲线 | rl-07, rl-14 |
| `loss_curve` | Loss 曲线 | rl-09 ~ rl-15 |
| `entropy_curve` | 熵曲线 | rl-09, rl-10, rl-11, rl-12, rl-15 |

---

## 2. 前端架构

### 2.1 新增文件

```
frontend/src/components/rl/
├── RLTemplateGallery.tsx       # 模板画廊
├── RLExperimentCard.tsx        # 实验卡片
├── RLCustomExperimentWizard.tsx # 自定义实验向导
└── RLAnimationPlayer.tsx       # Canvas 动画播放器

components/tabs/
└── AnalysisTab.tsx             # 增强：新增动画 Tab
```

### 2.2 分类结构

| Category Key | Label | 实验数 | 颜色 |
|--------------|-------|--------|------|
| foundation | 基础概念 | 1 | #10b981 |
| planning | MDP/动态规划 | 2 | #3b82f6 |
| value_based | 基于价值 | 5 | #f59e0b |
| policy_based | 基于策略 | 3 | #8b5cf6 |
| advanced | 高级策略 | 4 | #ef4444 |
| environments | 经典环境 | 3 | #06b6d4 |

### 2.3 动画播放器规格

**后端**：
- 使用 `matplotlib` 绘制每帧
- 帧率：10 FPS
- 每 episode 采样 20 帧
- 输出：base64 PNG 数组

**前端** (`RLAnimationPlayer.tsx`)：
```tsx
interface RLAnimationPlayerProps {
  frames: string[]  // base64 图片数组
  fps?: number      // 默认 10
  title?: string    // 动画标题
}
```
- `<canvas>` 渲染
- 控制：播放/暂停、速度调节（0.5x/1x/2x）、进度条
- 暗色主题

---

## 3. 自定义实验预设

### 3.1 预定义变量

```python
PREDEFINED_VARIABLES = {
    "gymnasium": gymnasium,
    "np": numpy,
    "torch": torch,
    "nn": torch.nn,
    "optim": torch.optim,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "Agent": <BaseAgent>,  # 简单的 Agent 基类
}
```

### 3.2 Agent 基类（可选使用）

```python
class Agent:
    def select_action(self, state) -> int | np.ndarray:
        raise NotImplementedError

    def update(self, state, action, reward, next_state, done) -> None:
        raise NotImplementedError
```

---

## 4. 实现顺序

### Phase 1：基础层（rl-01 ~ rl-03）
- rl-01 多臂老虎机
- rl-02 策略迭代
- rl-03 价值迭代

### Phase 2：表格型 RL（rl-04 ~ rl-05）
- rl-04 Q-Learning
- rl-05 SARSA

### Phase 3：深度 RL - Value Based（rl-06 ~ rl-08）
- rl-06 DQN
- rl-07 Double DQN
- rl-08 Dueling DQN

### Phase 4：深度 RL - Policy Based（rl-09 ~ rl-11）
- rl-09 Policy Gradient (REINFORCE)
- rl-10 Actor-Critic
- rl-11 A3C

### Phase 5：高级算法（rl-12 ~ rl-15）
- rl-12 PPO
- rl-13 DDPG
- rl-14 TD3
- rl-15 SAC

### Phase 6：经典环境（rl-16 ~ rl-18）
- rl-16 CartPole
- rl-17 Mountain Car
- rl-18 Lunar Lander

---

## 5. 设计约束

1. **环境兼容**：`gymnasium>=0.29.0`（原 `gym==0.26+`）
2. **渲染方式**：matplotlib（暗色主题）生成 base64，不依赖 pygame
3. **设备自适应**：CUDA > MPS > CPU
4. **训练限制**：单实验最大 500 episodes，超时自动停止
5. **与 ML/DL 风格一致**：复用相同的前端组件结构和后端模式
