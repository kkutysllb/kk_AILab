"""
概率图模型 (PGM) 算法执行服务
支持贝叶斯网络、隐马尔可夫模型、马尔可夫链的运行与推理
"""

import numpy as np
from typing import Any, Dict, List, Optional


class PGMRunner:
    """概率图模型算法执行器"""

    def run_bayesian_network(
        self,
        query_type: str = "probability",
        evidence: Optional[Dict[str, int]] = None,
        n_samples: int = 500,
        generate_data: bool = True
    ) -> Dict[str, Any]:
        """
        贝叶斯网络推理 - 使用经典的 Student 模型

        模型结构: D -> I -> G -> L, I -> S
        - D: 智力 (0=低, 1=高)
        - I: 课程难度 (0=简单, 1=困难)
        - G: 成绩 (0-2: A/B/C)
        - S: SAT 分数 (0=低, 1=高)
        - L: 推荐信 (0=差, 1=好)

        Args:
            query_type: 查询类型，支持 "probability"（条件概率查询）
            evidence: 证据变量，格式如 {"D": 1, "I": 0}
            n_samples: 自动生成的数据样本数（默认500）
            generate_data: 是否自动生成数据（默认True）

        Returns:
            包含推理结果的字典
        """
        try:
            from pgmpy.models import DiscreteBayesianNetwork
            from pgmpy.inference import VariableElimination
            from pgmpy.factors.discrete import TabularCPD
        except ImportError:
            return {"error": "pgmpy 库未安装，请运行: pip install pgmpy"}

        # 定义模型结构: D -> I -> G -> L, I -> S
        model = DiscreteBayesianNetwork([
            ('D', 'I'),   # 智力 -> 课程难度
            ('I', 'G'),   # 课程难度 -> 成绩
            ('G', 'L'),   # 成绩 -> 推荐信
            ('I', 'S'),   # 课程难度 -> SAT分数
        ])

        # CPD for D (智力): P(D)
        cpd_d = TabularCPD(
            variable='D',
            variable_card=2,
            values=[[0.6], [0.4]],  # P(D=0)=0.6, P(D=1)=0.4
            state_names={'D': [0, 1]}
        )

        # CPD for I (课程难度): P(I|D)
        cpd_i = TabularCPD(
            variable='I',
            variable_card=2,
            values=[
                [0.7, 0.4],  # P(I=0|D=0), P(I=0|D=1)
                [0.3, 0.6],  # P(I=1|D=0), P(I=1|D=1)
            ],
            evidence=['D'],
            evidence_card=[2],
            state_names={'I': [0, 1], 'D': [0, 1]}
        )

        # CPD for G (成绩): P(G|I)
        cpd_g = TabularCPD(
            variable='G',
            variable_card=3,
            values=[
                [0.3, 0.05],  # P(G=0|I=0), P(G=0|I=1) - 成绩C
                [0.4, 0.25],  # P(G=1|I=0), P(G=1|I=1) - 成绩B
                [0.3, 0.70],  # P(G=2|I=0), P(G=2|I=1) - 成绩A
            ],
            evidence=['I'],
            evidence_card=[2],
            state_names={'G': [0, 1, 2], 'I': [0, 1]}
        )

        # CPD for S (SAT分数): P(S|I)
        cpd_s = TabularCPD(
            variable='S',
            variable_card=2,
            values=[
                [0.8, 0.3],  # P(S=0|I=0), P(S=0|I=1)
                [0.2, 0.7],  # P(S=1|I=0), P(S=1|I=1)
            ],
            evidence=['I'],
            evidence_card=[2],
            state_names={'S': [0, 1], 'I': [0, 1]}
        )

        # CPD for L (推荐信): P(L|G)
        cpd_l = TabularCPD(
            variable='L',
            variable_card=2,
            values=[
                [0.1, 0.4, 0.8],  # P(L=0|G=0), P(L=0|G=1), P(L=0|G=2)
                [0.9, 0.6, 0.2],  # P(L=1|G=0), P(L=1|G=1), P(L=1|G=2)
            ],
            evidence=['G'],
            evidence_card=[3],
            state_names={'L': [0, 1], 'G': [0, 1, 2]}
        )

        # 添加 CPDs 到模型
        model.add_cpds(cpd_d, cpd_i, cpd_g, cpd_s, cpd_l)

        # 验证模型
        assert model.check_model()

        # ─── 自动数据生成 ─────────────────────────────────────────────────────
        data_info = {}
        if generate_data:
            try:
                from pgmpy.sampling import BayesianModelSampling
                sampler = BayesianModelSampling(model)
                # 从模型中采样生成数据
                samples = sampler.forward_sample(n_samples)
                data_info = {
                    "samples": samples.to_dict('records'),
                    "n_samples": len(samples),
                    "columns": list(samples.columns),
                }
            except Exception as e:
                data_info = {"error": str(e)}

        # 创建推理引擎
        inference = VariableElimination(model)

        # 执行推理
        if evidence is None:
            # 查询 L 的边缘概率 P(L)
            result = inference.query(variables=['L'])
        else:
            # 查询 L 的条件概率 P(L|evidence)
            result = inference.query(variables=['L'], evidence=evidence)

        # 转换结果
        probs = result.values
        l_probs = {
            "推荐信=差(0)": round(float(probs[0]), 4),
            "推荐信=好(1)": round(float(probs[1]), 4),
        }

        # 模型信息
        model_info = {
            "结构": "D -> I -> G -> L, I -> S",
            "变量": {
                "D (智力)": "0=低, 1=高",
                "I (课程难度)": "0=简单, 1=困难",
                "G (成绩)": "0=C, 1=B, 2=A",
                "S (SAT分数)": "0=低, 1=高",
                "L (推荐信)": "0=差, 1=好",
            },
            "查询类型": query_type,
            "evidence": evidence if evidence else "无（边缘概率）",
        }

        return {
            "algorithm": "Bayesian Network (Student Model)",
            "metrics": l_probs,
            "model_info": model_info,
            "visualization": {
                "type": "bayesian_network",
                "structure": "D -> I -> G -> L, I -> S",
                "node_labels": {
                    "D": "智力",
                    "I": "难度",
                    "G": "成绩",
                    "S": "SAT",
                    "L": "推荐信",
                },
            },
            "generated_data": data_info,
        }

    def run_hmm(
        self,
        observations: Optional[List[int]] = None,
        model_type: str = "discrete",
        n_sequences: int = 1,
        seq_length: int = 20,
        generate_data: bool = True
    ) -> Dict[str, Any]:
        """
        隐马尔可夫模型 - 天气-活动预测案例

        隐藏状态: 晴天(0), 雨天(1)
        观测序列: 散步(0), 购物(1), 宅家(2)

        Args:
            observations: 观测序列，如 [0, 1, 2] 表示 "散步、购物、宅家"
            model_type: 模型类型，当前仅支持 "discrete"
            n_sequences: 自动生成的序列数量（默认1）
            seq_length: 每个序列的长度（默认20）
            generate_data: 是否自动生成数据（默认True）

        Returns:
            包含前向算法和维特比算法结果的字典
        """
        # HMM 参数定义
        # 隐藏状态: 0=晴天, 1=雨天
        n_states = 2
        state_names = ["晴天", "雨天"]
        observation_names = ["散步", "购物", "宅家"]

        # 初始概率: P(晴天)=0.6, P(雨天)=0.4
        pi = np.array([0.6, 0.4])

        # 转移概率矩阵 A
        # A[i,j] = P(状态j | 状态i)
        A = np.array([
            [0.7, 0.3],  # P(晴天->晴天)=0.7, P(晴天->雨天)=0.3
            [0.4, 0.6],  # P(雨天->晴天)=0.4, P(雨天->雨天)=0.6
        ])

        # 发射概率矩阵 B
        # B[i,j] = P(观测j | 状态i)
        B = np.array([
            [0.5, 0.3, 0.2],  # 晴天: P(散步)=0.5, P(购物)=0.3, P(宅家)=0.2
            [0.2, 0.4, 0.4],  # 雨天: P(散步)=0.2, P(购物)=0.4, P(宅家)=0.4
        ])

        # ─── 自动数据生成 ─────────────────────────────────────────────────────
        data_info = {}
        if generate_data:
            try:
                rng = np.random.default_rng(42)
                # 生成隐藏状态序列
                hidden_states = []
                observations_seq = []
                current_state = rng.choice(n_states, p=pi)
                for _ in range(seq_length):
                    hidden_states.append(current_state)
                    # 根据当前隐藏状态生成观测
                    obs_idx = rng.choice(len(observation_names), p=B[current_state])
                    observations_seq.append(obs_idx)
                    # 根据转移概率转移到下一个状态
                    current_state = rng.choice(n_states, p=A[current_state])
                data_info = {
                    "hidden_states": hidden_states,
                    "observations": observations_seq,
                    "observation_labels": [observation_names[o] for o in observations_seq],
                    "state_labels": [state_names[s] for s in hidden_states],
                    "n_sequences": 1,
                    "seq_length": seq_length,
                }
            except Exception as e:
                data_info = {"error": str(e)}

        # 默认观测序列: 散步、购物、宅家
        if observations is None:
            # 如果启用了数据生成，使用生成的序列
            if generate_data and data_info:
                observations = data_info.get("observations", [0, 1, 2])
            else:
                observations = [0, 1, 2]

        obs = np.array(observations)
        T = len(obs)

        # ─── 前向算法 (Forward Algorithm) ───────────────────────────────────
        # 使用对数域避免概率下溢
        log_pi = np.log(pi + 1e-300)
        log_A = np.log(A + 1e-300)
        log_B = np.log(B + 1e-300)

        log_alpha = np.zeros((T, n_states))

        # 初始化
        log_alpha[0] = log_pi + log_B[:, obs[0]]

        # 递归
        for t in range(1, T):
            for j in range(n_states):
                # log-sum-exp 技巧: log(sum(exp(log_a + log_b)))
                log_transitions = log_alpha[t-1] + log_A[:, j]
                log_alpha[t, j] = np.logaddexp.reduce(log_transitions) + log_B[j, obs[t]]

        # 终止: 观测序列的概率 (对数域)
        log_prob_obs = np.logaddexp.reduce(log_alpha[T-1])
        prob_obs = np.exp(log_prob_obs)

        # ─── 维特比算法 (Viterbi Algorithm) ───────────────────────────────────
        # 使用对数域避免概率下溢
        log_delta = np.zeros((T, n_states))
        psi = np.zeros((T, n_states), dtype=int)

        # 初始化
        log_delta[0] = log_pi + log_B[:, obs[0]]

        # 递归 (在对数域中，加法即乘法)
        for t in range(1, T):
            for j in range(n_states):
                # 在对数域中找最大值: log_delta[t-1,i] + log_A[i,j] + log_B[j,obs[t]]
                scores = log_delta[t-1] + log_A[:, j] + log_B[j, obs[t]]
                log_delta[t, j] = np.max(scores)
                psi[t, j] = np.argmax(scores)

        # 终止: 找到最优路径
        best_path_prob = np.exp(np.max(log_delta[T-1]))
        best_last_state = np.argmax(log_delta[T-1])

        # 回溯: 重建最优状态序列
        best_path = np.zeros(T, dtype=int)
        best_path[T-1] = best_last_state
        for t in range(T-2, -1, -1):
            best_path[t] = psi[t+1, best_path[t+1]]

        # ─── 整理结果 ─────────────────────────────────────────────────────────
        # 观测序列描述
        obs_description = " -> ".join([observation_names[o] for o in obs])

        # 隐藏状态描述
        state_description = [state_names[s] for s in best_path]

        return {
            "algorithm": "Hidden Markov Model",
            "model_type": model_type,
            "observations": obs.tolist(),
            "observation_names": obs_description,
            "metrics": {
                "观测序列概率 P(O|λ)": f"{prob_obs:.2e}" if prob_obs < 1e-6 else round(float(prob_obs), 6),
                "最优路径概率": f"{best_path_prob:.2e}" if best_path_prob < 1e-6 else round(float(best_path_prob), 6),
                "log(P(O|λ))": round(float(log_prob_obs), 4),
            },
            "forward_algorithm": {
                "alpha": np.exp(log_alpha).tolist(),
                "log_probability": round(float(log_prob_obs), 4),
                "final_probability": prob_obs,
            },
            "viterbi_algorithm": {
                "log_delta": log_delta.tolist(),
                "psi": psi.tolist(),
                "best_path": best_path.tolist(),
                "best_path_states": state_description,
                "best_path_probability": best_path_prob,
            },
            "model_info": {
                "隐藏状态": state_names,
                "观测序列": observation_names,
                "初始概率 π": pi.tolist(),
                "转移矩阵 A": A.tolist(),
                "发射矩阵 B": B.tolist(),
            },
            "visualization": {
                "type": "hmm_sequence",
                "observations": obs.tolist(),
                "observation_labels": [observation_names[o] for o in obs],
                "best_path": best_path.tolist(),
                "state_labels": state_description,
            },
            "generated_data": data_info,
        }

    def run_markov_chain(
        self,
        n_steps: int = 1000,
        initial_state: float = 0.0,
        generate_data: bool = True
    ) -> Dict[str, Any]:
        """
        马尔可夫链 - 高斯 AR(1) 过程

        X_t = mu + phi * X_{t-1} + epsilon_t
        其中 epsilon_t ~ N(0, sigma^2)

        Args:
            n_steps: 模拟步数
            initial_state: 初始状态 X_0
            generate_data: 是否返回完整数据（默认True）

        Returns:
            包含模拟轨迹和统计信息的字典
        """
        # AR(1) 过程参数
        mu = 0.0      # 均值
        phi = 0.8     # 自相关系数 (|phi| < 1 保证平稳性)
        sigma = 1.0   # 噪声标准差

        # 设置随机种子以保证可重复性
        rng = np.random.default_rng(42)

        # 生成噪声序列
        epsilon = rng.standard_normal(n_steps) * sigma

        # 初始化状态序列
        X = np.zeros(n_steps)
        X[0] = initial_state

        # AR(1) 模拟: X_t = mu + phi * X_{t-1} + epsilon_t
        for t in range(1, n_steps):
            X[t] = mu + phi * X[t-1] + epsilon[t]

        # 计算统计量
        sample_mean = float(np.mean(X))
        sample_var = float(np.var(X))
        sample_std = float(np.std(X))

        # 理论均值和方差（对于平稳 AR(1) 过程）
        theoretical_mean = mu
        theoretical_var = sigma**2 / (1 - phi**2)
        theoretical_std = np.sqrt(theoretical_var)

        # 自相关函数 (ACF) - 计算滞后 1 到 20 的自相关
        max_lag = min(20, n_steps // 4)
        acf_values = []
        for lag in range(1, max_lag + 1):
            # 使用相关性公式计算自相关
            c = np.corrcoef(X[lag:], X[:-lag])[0, 1]
            acf_values.append(round(float(c), 4) if not np.isnan(c) else 0.0)

        # 轨迹采样（用于可视化，采样 200 个点）
        n_sample = min(200, n_steps)
        sample_indices = np.linspace(0, n_steps - 1, n_sample, dtype=int)
        trajectory_sample = X[sample_indices].tolist()

        return {
            "algorithm": "Markov Chain (Gaussian AR(1))",
            "parameters": {
                "mu (均值)": mu,
                "phi (自相关系数)": phi,
                "sigma (噪声标准差)": sigma,
                "n_steps": n_steps,
                "initial_state": initial_state,
            },
            "metrics": {
                "样本均值": round(sample_mean, 4),
                "样本方差": round(sample_var, 4),
                "样本标准差": round(sample_std, 4),
                "理论均值": round(float(theoretical_mean), 4),
                "理论方差": round(float(theoretical_var), 4),
                "理论标准差": round(float(theoretical_std), 4),
            },
            "acf": {
                "lags": list(range(1, max_lag + 1)),
                "values": acf_values,
            },
            "trajectory": {
                "indices": sample_indices.tolist(),
                "values": [round(float(x), 4) for x in trajectory_sample],
                "full_length": n_steps,
                "sampled_length": n_sample,
            },
            "model_info": {
                "model": "X_t = μ + φ * X_{t-1} + ε_t",
                "stationarity": "平稳" if abs(phi) < 1 else "非平稳",
                "ergodicity": "遍历" if abs(phi) < 1 else "非遍历",
            },
            "visualization": {
                "type": "time_series",
                "trajectory": [round(float(x), 4) for x in trajectory_sample],
                "indices": sample_indices.tolist(),
                "theoretical_mean": round(float(theoretical_mean), 4),
                "theoretical_std": round(float(theoretical_std), 4),
            },
            "generated_data": {
                "time_series": [round(float(x), 6) for x in X.tolist()],
                "n_steps": n_steps,
                "parameters": {
                    "mu": mu,
                    "phi": phi,
                    "sigma": sigma,
                    "initial_state": initial_state,
                },
            } if generate_data else {},
        }


# ── 单例实例 ──────────────────────────────────────────────────────────────────

pgm_runner = PGMRunner()
