"""
批量生成强化学习知识文档
使用项目的 LLM 服务生成所有 RL 知识文档
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


# 定义所有要生成的 RL 知识文档
RL_KNOWLEDGE_DOCS = [
    # 01_强化学习基础 (5篇 - 概念)
    {"topic": "强化学习简介", "file_path": "01_强化学习基础/01_强化学习简介.md", "category": "强化学习基础", "tags": ["RL", "智能体", "环境"], "difficulty": "beginner"},
    {"topic": "智能体与环境", "file_path": "01_强化学习基础/02_智能体与环境.md", "category": "强化学习基础", "tags": ["智能体", "环境", "交互"], "difficulty": "beginner"},
    {"topic": "状态动作奖励", "file_path": "01_强化学习基础/03_状态动作奖励.md", "category": "强化学习基础", "tags": ["状态", "动作", "奖励"], "difficulty": "beginner"},
    {"topic": "策略与价值函数", "file_path": "01_强化学习基础/04_策略与价值函数.md", "category": "强化学习基础", "tags": ["策略", "价值函数", "V函数", "Q函数"], "difficulty": "intermediate"},
    {"topic": "强化学习分类", "file_path": "01_强化学习基础/05_强化学习分类.md", "category": "强化学习基础", "tags": ["Model-based", "Model-free", "On-policy", "Off-policy"], "difficulty": "beginner"},

    # 02_数学基础 (5篇 - 概念)
    {"topic": "概率论基础", "file_path": "02_数学基础/01_概率论基础.md", "category": "数学基础", "tags": ["概率", "期望", "方差"], "difficulty": "intermediate"},
    {"topic": "期望与贝尔曼方程", "file_path": "02_数学基础/02_期望与贝尔曼方程.md", "category": "数学基础", "tags": ["期望", "贝尔曼方程"], "difficulty": "intermediate"},
    {"topic": "马尔可夫链", "file_path": "02_数学基础/03_马尔可夫链.md", "category": "数学基础", "tags": ["马尔可夫链", "状态转移"], "difficulty": "intermediate"},
    {"topic": "动态规划", "file_path": "02_数学基础/04_动态规划.md", "category": "数学基础", "tags": ["动态规划", "策略迭代", "值迭代"], "difficulty": "intermediate"},
    {"topic": "蒙特卡洛方法", "file_path": "02_数学基础/05_蒙特卡洛方法.md", "category": "数学基础", "tags": ["蒙特卡洛", "MC", "采样"], "difficulty": "intermediate"},

    # 03_马尔可夫决策过程 (5篇 - 算法)
    {"topic": "马尔可夫决策过程", "file_path": "03_马尔可夫决策过程/01_马尔可夫决策过程.md", "category": "马尔可夫决策过程", "tags": ["MDP", "马尔可夫", "决策"], "difficulty": "intermediate"},
    {"topic": "状态转移与奖励", "file_path": "03_马尔可夫决策过程/02_状态转移与奖励.md", "category": "马尔可夫决策过程", "tags": ["转移概率", "奖励函数", "折扣因子"], "difficulty": "intermediate"},
    {"topic": "策略评估", "file_path": "03_马尔可夫决策过程/03_策略评估.md", "category": "马尔可夫决策过程", "tags": ["策略评估", "价值函数", "贝尔曼方程"], "difficulty": "intermediate"},
    {"topic": "策略改进", "file_path": "03_马尔可夫决策过程/04_策略改进.md", "category": "马尔可夫决策过程", "tags": ["策略改进", "贪心策略", "策略迭代"], "difficulty": "intermediate"},
    {"topic": "值迭代与策略迭代", "file_path": "03_马尔可夫决策过程/05_值迭代与策略迭代.md", "category": "马尔可夫决策过程", "tags": ["值迭代", "策略迭代", "最优策略"], "difficulty": "intermediate"},

    # 04_多臂老虎机 (4篇 - 算法)
    {"topic": "探索与利用", "file_path": "04_多臂老虎机/01_探索与利用.md", "category": "多臂老虎机", "tags": ["探索", "利用", "遗憾"], "difficulty": "beginner"},
    {"topic": "贪心与衰减策略", "file_path": "04_多臂老虎机/02_贪心与衰减策略.md", "category": "多臂老虎机", "tags": ["ε-greedy", "贪心", "衰减"], "difficulty": "beginner"},
    {"topic": "UCB算法", "file_path": "04_多臂老虎机/03_UCB算法.md", "category": "多臂老虎机", "tags": ["UCB", "置信区间", "上界"], "difficulty": "intermediate"},
    {"topic": "汤普森采样", "file_path": "04_多臂老虎机/04_汤普森采样.md", "category": "多臂老虎机", "tags": ["汤普森采样", "贝叶斯", "Beta分布"], "difficulty": "intermediate"},

    # 05_基于价值的方法 (5篇 - 算法)
    {"topic": "时序差分学习", "file_path": "05_基于价值的方法/01_时序差分学习.md", "category": "基于价值的方法", "tags": ["TD", "时序差分", "自举"], "difficulty": "intermediate"},
    {"topic": "SARSA算法", "file_path": "05_基于价值的方法/02_SARSA算法.md", "category": "基于价值的方法", "tags": ["SARSA", "on-policy", "时序差分"], "difficulty": "intermediate"},
    {"topic": "Q-Learning", "file_path": "05_基于价值的方法/03_Q-Learning.md", "category": "基于价值的方法", "tags": ["Q-Learning", "off-policy", "最优策略"], "difficulty": "intermediate"},
    {"topic": "经验回放", "file_path": "05_基于价值的方法/04_经验回放.md", "category": "基于价值的方法", "tags": ["经验回放", "缓冲区", "DQN"], "difficulty": "intermediate"},
    {"topic": "函数逼近", "file_path": "05_基于价值的方法/05_函数逼近.md", "category": "基于价值的方法", "tags": ["函数逼近", "神经网络", "深度RL"], "difficulty": "advanced"},

    # 06_深度Q网络 (5篇 - 算法)
    {"topic": "DQN原理", "file_path": "06_深度Q网络/01_DQN原理.md", "category": "深度Q网络", "tags": ["DQN", "深度Q网络", "CNN"], "difficulty": "intermediate"},
    {"topic": "目标网络", "file_path": "06_深度Q网络/02_目标网络.md", "category": "深度Q网络", "tags": ["目标网络", "Target Network", "稳定训练"], "difficulty": "intermediate"},
    {"topic": "Double DQN", "file_path": "06_深度Q网络/03_Double_DQN.md", "category": "深度Q网络", "tags": ["Double DQN", "过估计", "Q值"], "difficulty": "intermediate"},
    {"topic": "Dueling DQN", "file_path": "06_深度Q网络/04_Dueling_DQN.md", "category": "深度Q网络", "tags": ["Dueling DQN", "优势函数", "价值分解"], "difficulty": "intermediate"},
    {"topic": "优先经验回放", "file_path": "06_深度Q网络/05_优先经验回放.md", "category": "深度Q网络", "tags": ["PER", "优先级", "重要性采样"], "difficulty": "intermediate"},

    # 07_基于策略的方法 (5篇 - 算法)
    {"topic": "策略梯度定理", "file_path": "07_基于策略的方法/01_策略梯度定理.md", "category": "基于策略的方法", "tags": ["策略梯度", "Policy Gradient", "定理"], "difficulty": "advanced"},
    {"topic": "REINFORCE算法", "file_path": "07_基于策略的方法/02_REINFORCE算法.md", "category": "基于策略的方法", "tags": ["REINFORCE", "MC策略梯度", "Actor"], "difficulty": "intermediate"},
    {"topic": "基线与方差缩减", "file_path": "07_基于策略的方法/03_基线与方差缩减.md", "category": "基于策略的方法", "tags": ["基线", "方差缩减", "优势函数"], "difficulty": "advanced"},
    {"topic": "行动者-评论家", "file_path": "07_基于策略的方法/04_行动者-评论家.md", "category": "基于策略的方法", "tags": ["Actor-Critic", "行动者", "评论家"], "difficulty": "advanced"},
    {"topic": "A3C与A2C", "file_path": "07_基于策略的方法/05_A3C与A2C.md", "category": "基于策略的方法", "tags": ["A3C", "A2C", "异步"], "difficulty": "advanced"},

    # 08_近端策略优化PPO (4篇 - 算法)
    {"topic": "信赖域方法TRPO", "file_path": "08_近端策略优化PPO/01_信赖域方法TRPO.md", "category": "近端策略优化PPO", "tags": ["TRPO", "信赖域", "KL散度"], "difficulty": "advanced"},
    {"topic": "PPO原理", "file_path": "08_近端策略优化PPO/02_PPO原理.md", "category": "近端策略优化PPO", "tags": ["PPO", "Clip", "近端策略"], "difficulty": "advanced"},
    {"topic": "PPO的实现细节", "file_path": "08_近端策略优化PPO/03_PPO的实现细节.md", "category": "近端策略优化PPO", "tags": ["GAE", "PPO实现", "超参数"], "difficulty": "advanced"},
    {"topic": "PPO的应用与变体", "file_path": "08_近端策略优化PPO/04_PPO的应用与变体.md", "category": "近端策略优化PPO", "tags": ["PPO应用", "PPO变体", "OpenAI"], "difficulty": "advanced"},

    # 09_强化学习方法总结 (4篇 - 概念)
    {"topic": "算法分类与对比", "file_path": "09_强化学习方法总结/01_算法分类与对比.md", "category": "强化学习方法总结", "tags": ["算法对比", "分类", "综述"], "difficulty": "intermediate"},
    {"topic": "Model-free与Model-based", "file_path": "09_强化学习方法总结/02_Model-free_vs_model-based.md", "category": "强化学习方法总结", "tags": ["Model-based", "Dyna", "规划"], "difficulty": "intermediate"},
    {"topic": "强化学习应用", "file_path": "09_强化学习方法总结/03_强化学习应用.md", "category": "强化学习方法总结", "tags": ["应用", "游戏AI", "机器人"], "difficulty": "beginner"},
    {"topic": "前沿方向与挑战", "file_path": "09_强化学习方法总结/04_前沿方向与挑战.md", "category": "强化学习方法总结", "tags": ["前沿", "Offline RL", "多智能体"], "difficulty": "intermediate"},
]


# 概念文档的 Prompt 模板（针对强化学习调整）
RL_CONCEPT_PROMPT = """你是一位强化学习领域的专家和技术文档撰写专家。
你精通强化学习的基础理论，包括马尔可夫决策过程、动态规划、蒙特卡洛方法、时序差分学习等核心概念。

请按照以下结构生成关于「{topic}」的知识文档：

# {topic}

## 1. 概述
简要介绍该主题的核心概念和重要性（200-300字）

## 2. 基本概念
详细解释相关的基本概念和术语，包含必要的数学公式（使用LaTeX $$...$$语法）

## 3. 核心内容
深入讲解主题的核心知识点，配合图示说明

## 4. 代码示例
提供Python代码示例（使用 gym 或简单实现）
```python
# 示例代码
```

## 5. 实际应用
举例说明在实际问题中的应用场景

## 6. 小结
总结要点

要求：
1. 使用Markdown格式
2. 数学公式使用 $$...$$ 或 $...$
3. 代码使用 ```python 代码块
4. 内容准确、完整、易懂
5. 适合初学者阅读
6. 总字数控制在2000-3500字
7. 参考 Richard S. Sutton 和 Andrew G. Barto 的《强化学习》经典教材

请生成完整的Markdown文档："""


# 算法文档的 Prompt 模板（针对强化学习调整）
RL_ALGORITHM_PROMPT = """你是一位强化学习专家，请生成关于「{algorithm}」算法的完整教学文档。

请按照以下结构生成文档：

# {algorithm}

## 1. 算法概述
- 算法定义和基本思想
- 算法的历史和发展
- 算法的应用场景

## 2. 数学原理
### 2.1 问题定义
明确算法要解决的问题

### 2.2 数学推导
使用LaTeX公式详细推导算法原理
$$数学公式推导$$

### 2.3 算法步骤
清晰列出算法的执行步骤（伪代码或流程）

## 3. Python实现
```python
# 提供完整的Python代码实现（可使用 gym 环境）
```

## 4. 参数说明
详细说明算法的关键参数及其影响

## 5. 优缺点分析
- 优点
- 缺点
- 适用场景

## 6. 实际案例
提供一个完整的实际应用案例（可使用 OpenAI Gym 环境）

## 7. 与相关算法的对比
对比相关算法（如Q-Learning vs SARSA, PPO vs TRPO 等）

格式要求：
1. 使用Markdown格式
2. 数学公式使用LaTeX语法（$$...$$ 或 $...$）
3. 代码使用```python代码块
4. 内容准确、完整、易懂
5. 适合初学者到中级学习者阅读
6. 总字数控制在2500-4000字
7. 参考 Richard S. Sutton 和 Andrew G. Barto 的《强化学习（第2版）》

请生成完整的Markdown文档："""


def generate_rl_knowledge():
    """批量生成 RL 知识文档"""
    db = SessionLocal()
    knowledge_dir = Path(__file__).parent.parent / "knowledge" / "rl"

    print(f"RL 知识目录: {knowledge_dir}")
    print(f"共 {len(RL_KNOWLEDGE_DOCS)} 篇文档待生成\n")

    generated = 0
    skipped = 0
    failed = 0

    for i, doc in enumerate(RL_KNOWLEDGE_DOCS):
        file_path = knowledge_dir / doc["file_path"]

        # 检查是否已存在
        if file_path.exists() and file_path.stat().st_size > 100:
            print(f"[{i+1}/{len(RL_KNOWLEDGE_DOCS)}] 跳过(已存在): {doc['topic']}")
            skipped += 1
            continue

        try:
            print(f"[{i+1}/{len(RL_KNOWLEDGE_DOCS)}] 生成中: {doc['topic']}...")

            # 选择 prompt 模板
            # 算法类文档用算法模板
            algorithm_keywords = ["算法", "TRPO", "PPO", "DQN", "SARSA", "Q-Learning",
                                  "REINFORCE", "A3C", "A2C", "UCB", "Actor", "Critic"]
            is_algorithm = any(kw in doc["topic"] for kw in algorithm_keywords)

            if is_algorithm:
                prompt = RL_ALGORITHM_PROMPT.format(algorithm=doc["topic"])
            else:
                prompt = RL_CONCEPT_PROMPT.format(topic=doc["topic"])

            # 调用 LLM 生成
            from app.services.llm_service import llm_service
            content = llm_service.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=8192,
                enable_search=True
            )

            # 清理输出（移除 <|reasoning|> 等标签）
            import re
            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
            content = content.strip()

            if len(content) < 500:
                print(f"  内容过短，可能生成失败: {len(content)} 字符")
                failed += 1
                continue

            # 保存到文件系统
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content, encoding="utf-8")

            # 保存到数据库
            db_file_path = f"rl/{doc['file_path']}"
            from app.models.db import KnowledgeArticle

            existing = db.query(KnowledgeArticle).filter(
                KnowledgeArticle.file_path == db_file_path
            ).first()

            # 提取标题
            lines = content.split("\n")
            title = doc["topic"]
            for line in lines:
                if line.startswith("# "):
                    title = line[2:].strip()
                    break

            summary = " ".join(content.split()[:100])[:200]

            if existing:
                existing.title = title
                existing.summary = summary
                existing.content = content[:5000]
                existing.category = doc["category"]
                existing.tags = doc["tags"]
                existing.difficulty = doc["difficulty"]
            else:
                article = KnowledgeArticle(
                    module="rl",
                    title=title,
                    summary=summary,
                    content=content[:5000],
                    file_path=db_file_path,
                    category=doc["category"],
                    tags=doc["tags"],
                    difficulty=doc["difficulty"],
                    is_published=True,
                )
                db.add(article)

            db.commit()
            print(f"  ✓ 完成 ({len(content)} 字符)")
            generated += 1

        except Exception as e:
            print(f"  ✗ 失败: {e}")
            db.rollback()
            failed += 1

    print(f"\n{'='*50}")
    print(f"完成! 生成: {generated}, 跳过: {skipped}, 失败: {failed}")
    print(f"文档保存在: {knowledge_dir}")

    db.close()


if __name__ == "__main__":
    generate_rl_knowledge()
