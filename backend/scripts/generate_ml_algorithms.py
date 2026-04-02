"""
补充生成 ML 模块算法知识文档
新增：KNN、SVM、概率图模型、集成学习
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import MagicMock
import app.services.knowledge_generator as _kg_module
_kg_module.vector_store = MagicMock()

from pathlib import Path
from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator

DOCS = [
    # ── KNN ──────────────────────────────────────────────────────────────────
    {
        "title": "K近邻算法（KNN）",
        "file_path": "04_KNN与距离方法/01_KNN算法.md",
        "tags": ["KNN", "分类", "回归", "距离度量", "懒惰学习"],
        "difficulty": "beginner",
        "prompt": r"""生成一篇关于 K 近邻算法（KNN）的机器学习知识文档，要求全面、深入、实用。

内容结构：
1. 算法原理
   - 核心思想：物以类聚，近朱者赤
   - 分类 KNN：多数投票，$\hat{y} = \arg\max_c \sum_{x_i \in N_k(x)} \mathbf{1}[y_i = c]$
   - 回归 KNN：均值预测，$\hat{y} = \frac{1}{k}\sum_{x_i \in N_k(x)} y_i$
2. 距离度量
   - 欧氏距离：$d(x,y) = \sqrt{\sum_i (x_i - y_i)^2}$
   - 曼哈顿距离：$d(x,y) = \sum_i |x_i - y_i|$
   - 闵可夫斯基距离：$d(x,y) = \left(\sum_i |x_i - y_i|^p\right)^{1/p}$
   - 余弦距离：$d(x,y) = 1 - \frac{x \cdot y}{\|x\|\|y\|}$
3. K 值的选择
   - K 太小：过拟合，对噪声敏感
   - K 太大：欠拟合，边界模糊
   - 交叉验证选 K
4. 加权 KNN（距离加权投票）
5. KD 树与 Ball 树加速（时间复杂度分析）
6. 特征缩放的重要性
7. 维度灾难（Curse of Dimensionality）
8. 优缺点分析与适用场景
9. Python 实现（从零实现 + sklearn 对比 + 可视化决策边界）

要求：LaTeX 公式、完整代码示例、图表说明、与其他算法对比"""
    },
    {
        "title": "KNN 的优化与变体",
        "file_path": "04_KNN与距离方法/02_KNN优化与变体.md",
        "tags": ["KNN", "KD树", "Ball树", "近似最近邻", "LSH"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于 KNN 优化与变体的机器学习知识文档。

内容结构：
1. 暴力搜索的复杂度问题：$O(nd)$ 每次查询
2. KD 树（K-Dimensional Tree）
   - 构建过程（递归划分）
   - 查询过程（回溯搜索）
   - 时间复杂度：构建 $O(n\log n)$，查询 $O(\log n)$（低维）
   - 高维失效问题
3. Ball 树
   - 球形划分 vs 超矩形划分
   - 高维优势
4. 近似最近邻（ANN）
   - 局部敏感哈希（LSH）原理
   - FAISS、Annoy 等工具简介
5. 半径近邻（Radius Neighbors）
6. 距离加权 KNN 的数学推导
7. 在推荐系统中的应用（协同过滤）
8. Python 实现（KD 树手动实现 + sklearn KDTree/BallTree）

要求：算法复杂度分析（LaTeX）、代码示例、实际应用"""
    },

    # ── SVM ──────────────────────────────────────────────────────────────────
    {
        "title": "支持向量机（SVM）原理",
        "file_path": "05_支持向量机/01_SVM原理.md",
        "tags": ["SVM", "支持向量机", "最大间隔", "超平面", "分类"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于支持向量机（SVM）原理的机器学习知识文档，要求深入透彻。

内容结构：
1. 直觉理解：最大间隔分类器
2. 硬间隔 SVM
   - 决策超平面：$w^\top x + b = 0$
   - 函数间隔与几何间隔：$\gamma = \frac{y_i(w^\top x_i + b)}{\|w\|}$
   - 优化问题：$\min \frac{1}{2}\|w\|^2$ s.t. $y_i(w^\top x_i + b) \geq 1$
3. 拉格朗日对偶推导
   - 原始问题 → 拉格朗日函数
   - 对偶问题：$\max_\alpha \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^\top x_j$
   - KKT 条件与支持向量
4. 软间隔 SVM（处理线性不可分）
   - 松弛变量 $\xi_i$
   - 惩罚参数 C 的作用
5. 核技巧
   - 核函数：$k(x_i, x_j) = \phi(x_i)^\top \phi(x_j)$
   - 常用核：线性、多项式、RBF（高斯）、Sigmoid
   - RBF 核：$k(x,y) = \exp(-\gamma\|x-y\|^2)$
6. 多分类 SVM（OvO、OvR）
7. SVR（支持向量回归）
8. Python 实现（sklearn SVM + 决策边界可视化 + 核函数对比）

要求：完整数学推导（LaTeX）、几何直觉、代码示例"""
    },
    {
        "title": "SVM 参数调优与实践",
        "file_path": "05_支持向量机/02_SVM调优与实践.md",
        "tags": ["SVM", "核函数选择", "参数调优", "C参数", "gamma"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于 SVM 参数调优与实践的机器学习知识文档。

内容结构：
1. 关键参数解析
   - C（正则化强度）：大 C 低偏差高方差，小 C 高偏差低方差
   - gamma（RBF 核宽度）：大 gamma 过拟合，小 gamma 欠拟合
   - kernel 选择策略
2. 参数调优方法
   - 网格搜索（GridSearchCV）
   - 随机搜索（RandomizedSearchCV）
   - 贝叶斯优化
3. 特征缩放的必要性（SVM 对尺度敏感）
4. 不平衡数据处理（class_weight）
5. 大规模数据的 SVM（LinearSVC、SGD）
6. 核函数选择指南
   - 线性核：高维稀疏数据（文本分类）
   - RBF 核：通用首选
   - 多项式核：图像处理
7. 实战案例（文本分类 / 图像分类）
8. Python 完整流程（预处理 + 调参 + 评估）

要求：实践导向、代码完整、调参技巧"""
    },

    # ── 概率图模型 ────────────────────────────────────────────────────────────
    {
        "title": "概率图模型基础",
        "file_path": "06_概率图模型/01_概率图模型基础.md",
        "tags": ["概率图模型", "贝叶斯网络", "马尔可夫随机场", "图模型"],
        "difficulty": "advanced",
        "prompt": r"""生成一篇关于概率图模型基础的机器学习知识文档。

内容结构：
1. 为什么需要概率图模型
   - 联合分布的维度灾难
   - 条件独立性的利用
2. 图的基本概念（有向图、无向图、因子图）
3. 贝叶斯网络（有向图模型）
   - 联合概率分解：$p(x_1,...,x_n) = \prod_i p(x_i | \text{pa}(x_i))$
   - 条件独立性：d-分离
   - 典型结构：链式、树形、朴素贝叶斯
   - 参数学习（MLE）
4. 马尔可夫随机场（无向图模型）
   - 团分解：$p(x) = \frac{1}{Z}\prod_c \psi_c(x_c)$
   - 配分函数 Z 的计算难题
   - 条件随机场（CRF）简介
5. 精确推断
   - 变量消除法
   - 信念传播（BP）
6. 近似推断简介（MCMC、变分推断）
7. 在机器学习中的应用（朴素贝叶斯、HMM、LDA）
8. Python 实现（pgmpy 库示例）

要求：图示说明、数学推导（LaTeX）、代码示例"""
    },
    {
        "title": "朴素贝叶斯分类器",
        "file_path": "06_概率图模型/02_朴素贝叶斯.md",
        "tags": ["朴素贝叶斯", "概率图模型", "文本分类", "条件独立"],
        "difficulty": "beginner",
        "prompt": r"""生成一篇关于朴素贝叶斯分类器的机器学习知识文档。

内容结构：
1. 贝叶斯定理回顾：$p(y|x) = \frac{p(x|y)p(y)}{p(x)}$
2. 朴素贝叶斯假设：特征条件独立
   $$p(x|y) = \prod_{j=1}^d p(x_j|y)$$
3. 分类决策：$\hat{y} = \arg\max_y p(y)\prod_j p(x_j|y)$
4. 三种变体
   - 高斯朴素贝叶斯（连续特征）
   - 多项式朴素贝叶斯（文本计数）
   - 伯努利朴素贝叶斯（二值特征）
5. 拉普拉斯平滑（处理零概率）：$p(x_j|y) = \frac{N_{yj} + \alpha}{N_y + \alpha d}$
6. 对数概率（避免下溢）
7. 优缺点分析
   - 优点：快速、少样本有效、可解释
   - 缺点：条件独立假设强
8. 实战：垃圾邮件分类 / 情感分析
9. Python 实现（从零实现 + sklearn 对比）

要求：LaTeX 公式、完整代码、实际案例"""
    },
    {
        "title": "隐马尔可夫模型（HMM）",
        "file_path": "06_概率图模型/03_隐马尔可夫模型.md",
        "tags": ["HMM", "隐马尔可夫", "序列模型", "维特比算法"],
        "difficulty": "advanced",
        "prompt": r"""生成一篇关于隐马尔可夫模型（HMM）的机器学习知识文档。

内容结构：
1. HMM 的三要素
   - 状态转移矩阵 $A$：$a_{ij} = p(z_t=j|z_{t-1}=i)$
   - 发射矩阵 $B$：$b_j(x_t) = p(x_t|z_t=j)$
   - 初始状态分布 $\pi$
2. HMM 的三个基本问题
   - 评估问题：前向算法（Forward Algorithm）
   - 解码问题：维特比算法（Viterbi Algorithm）
   - 学习问题：Baum-Welch 算法（EM 的特例）
3. 前向算法推导
   $$\alpha_t(j) = p(x_1,...,x_t, z_t=j|\lambda)$$
4. 维特比算法（动态规划）
   $$\delta_t(j) = \max_{z_1,...,z_{t-1}} p(x_1,...,x_t, z_t=j|\lambda)$$
5. Baum-Welch 算法（E步/M步）
6. 在机器学习中的应用
   - 语音识别
   - 词性标注（NLP）
   - 生物信息学（基因序列）
7. Python 实现（hmmlearn 库 + 手动实现维特比）

要求：算法推导（LaTeX）、动态规划图示、代码示例"""
    },
    {
        "title": "条件随机场（CRF）",
        "file_path": "06_概率图模型/04_条件随机场.md",
        "tags": ["CRF", "条件随机场", "序列标注", "NLP"],
        "difficulty": "advanced",
        "prompt": r"""生成一篇关于条件随机场（CRF）的机器学习知识文档。

内容结构：
1. 从 HMM 到 CRF 的演进
   - 生成模型 vs 判别模型
   - HMM 的局限性
2. 线性链 CRF 定义
   $$p(y|x) = \frac{1}{Z(x)}\exp\left(\sum_{t=1}^T \sum_k \lambda_k f_k(y_{t-1}, y_t, x, t)\right)$$
3. 特征函数设计
   - 转移特征
   - 状态特征
4. 前向-后向算法（计算配分函数）
5. 维特比解码
6. 参数学习（最大似然 + L-BFGS）
7. 与 HMM、MEMM 的对比
8. 在 NLP 中的应用（命名实体识别、词性标注）
9. Python 实现（sklearn-crfsuite）

要求：数学推导（LaTeX）、与 HMM 对比、代码示例"""
    },

    # ── 集成学习 ──────────────────────────────────────────────────────────────
    {
        "title": "集成学习基础与 Bagging",
        "file_path": "07_集成学习/01_集成学习与Bagging.md",
        "tags": ["集成学习", "Bagging", "随机森林", "偏差方差"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于集成学习基础与 Bagging 的机器学习知识文档。

内容结构：
1. 集成学习的核心思想
   - 三个臭皮匠顶个诸葛亮
   - 偏差-方差分解视角
   - 集成的条件：基学习器要有差异性
2. Bagging（Bootstrap Aggregating）
   - 自助采样（Bootstrap Sampling）
   - 并行训练多个基学习器
   - 分类：多数投票；回归：平均
   - 偏差不变，方差降低：$\text{Var}(\bar{X}) = \frac{\sigma^2}{n}$
3. 随机森林
   - 在 Bagging 基础上增加特征随机性
   - 特征重要性计算（基尼不纯度减少）
   - Out-of-Bag（OOB）误差估计
   - 超参数：n_estimators、max_features、max_depth
4. Extra Trees（极端随机树）
5. Bagging 的理论分析
6. 优缺点与适用场景
7. Python 实现（从零实现 Bagging + sklearn RandomForest + 特征重要性可视化）

要求：LaTeX 公式、偏差方差分析、完整代码"""
    },
    {
        "title": "Boosting：AdaBoost 与梯度提升",
        "file_path": "07_集成学习/02_Boosting.md",
        "tags": ["集成学习", "Boosting", "AdaBoost", "GBDT", "XGBoost"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于 Boosting 方法的机器学习知识文档，涵盖 AdaBoost 和梯度提升。

内容结构：
1. Boosting 的核心思想
   - 串行训练，关注错误样本
   - 偏差降低为主
2. AdaBoost
   - 样本权重更新：$w_i^{(t+1)} = w_i^{(t)} \exp(-\alpha_t y_i h_t(x_i))$
   - 弱学习器权重：$\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}$
   - 最终分类器：$H(x) = \text{sign}\left(\sum_t \alpha_t h_t(x)\right)$
   - 指数损失函数视角
3. 梯度提升（Gradient Boosting）
   - 函数空间的梯度下降
   - 残差拟合的直觉
   - 通用框架：任意可微损失函数
   - GBDT（Gradient Boosting Decision Tree）
4. XGBoost 关键改进
   - 二阶泰勒展开
   - 正则化项（叶子数 + 叶子权重）
   - 列采样、行采样
   - 缺失值处理
5. LightGBM 与 CatBoost 简介
6. Bagging vs Boosting 对比
7. Python 实现（AdaBoost 从零实现 + XGBoost 实战）

要求：完整推导（LaTeX）、算法对比、代码示例"""
    },
    {
        "title": "Stacking 与模型融合",
        "file_path": "07_集成学习/03_Stacking与模型融合.md",
        "tags": ["集成学习", "Stacking", "模型融合", "元学习"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于 Stacking 与模型融合的机器学习知识文档。

内容结构：
1. Stacking（堆叠泛化）
   - 两层结构：基学习器（Level-0）+ 元学习器（Level-1）
   - 交叉验证生成元特征（防止泄露）
   - 多层 Stacking
2. Blending（简化版 Stacking）
   - 留出集生成元特征
   - 与 Stacking 的对比
3. 投票集成（Voting）
   - 硬投票 vs 软投票
   - 加权投票
4. 平均集成
   - 简单平均
   - 加权平均（权重来自验证集性能）
5. 模型多样性的来源
   - 不同算法
   - 不同超参数
   - 不同特征子集
   - 不同训练数据
6. 竞赛中的集成策略（Kaggle 实战经验）
7. Python 实现（完整 Stacking 流程 + sklearn StackingClassifier）

要求：流程图说明、代码完整、实战技巧"""
    },

    # ── 其他重要算法 ──────────────────────────────────────────────────────────
    {
        "title": "朴素贝叶斯与贝叶斯分类器",
        "file_path": "08_贝叶斯方法/01_贝叶斯分类器.md",
        "tags": ["贝叶斯", "朴素贝叶斯", "贝叶斯最优分类器", "生成模型"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于贝叶斯分类器的机器学习知识文档，从理论到实践。

内容结构：
1. 贝叶斯决策理论
   - 贝叶斯最优分类器：$h^*(x) = \arg\max_y p(y|x)$
   - 贝叶斯错误率（理论下界）
2. 生成模型 vs 判别模型
   - 生成模型：建模 $p(x,y) = p(x|y)p(y)$
   - 判别模型：直接建模 $p(y|x)$
3. 线性判别分析（LDA）
   - 假设：各类高斯分布，共享协方差矩阵
   - 决策边界：线性
   - Fisher 判别准则
4. 二次判别分析（QDA）
   - 各类独立协方差矩阵
   - 决策边界：二次曲线
5. 高斯朴素贝叶斯
6. 参数估计（MLE）
7. 正则化 LDA（处理高维数据）
8. Python 实现（LDA/QDA/GNB 对比 + 决策边界可视化）

要求：LaTeX 推导、几何直觉、代码示例"""
    },
    {
        "title": "半监督学习",
        "file_path": "09_高级主题/01_半监督学习.md",
        "tags": ["半监督学习", "标签传播", "自训练", "生成对抗网络"],
        "difficulty": "advanced",
        "prompt": r"""生成一篇关于半监督学习的机器学习知识文档。

内容结构：
1. 半监督学习的动机
   - 标注数据昂贵，未标注数据丰富
   - 基本假设：平滑性、聚类、流形
2. 自训练（Self-Training）
   - 迭代伪标签
   - 置信度阈值
3. 生成模型方法
   - EM 算法 + 混合模型
4. 图方法
   - 标签传播（Label Propagation）
   - 标签扩散（Label Spreading）
   - 图拉普拉斯正则化
5. 一致性正则化
   - $\Pi$ 模型
   - Mean Teacher
6. 伪标签（Pseudo-Label）
7. 在实际中的应用（图像分类、文本分类）
8. Python 实现（sklearn 标签传播 + 自训练示例）

要求：算法流程（LaTeX）、对比分析、代码示例"""
    },
    {
        "title": "异常检测",
        "file_path": "09_高级主题/02_异常检测.md",
        "tags": ["异常检测", "孤立森林", "One-Class SVM", "自编码器"],
        "difficulty": "intermediate",
        "prompt": r"""生成一篇关于异常检测的机器学习知识文档。

内容结构：
1. 异常检测的定义与类型
   - 点异常、上下文异常、集体异常
   - 监督 vs 无监督 vs 半监督
2. 统计方法
   - Z-score：$z = \frac{x - \mu}{\sigma}$
   - IQR 方法
   - 马氏距离：$d_M(x) = \sqrt{(x-\mu)^\top \Sigma^{-1}(x-\mu)}$
3. 基于密度的方法
   - LOF（局部离群因子）
   - DBSCAN 异常检测
4. 孤立森林（Isolation Forest）
   - 核心思想：异常点更容易被孤立
   - 异常分数：$s(x,n) = 2^{-E[h(x)]/c(n)}$
5. One-Class SVM
6. 自编码器异常检测（重构误差）
7. 评估指标（ROC-AUC、PR 曲线）
8. Python 实现（多方法对比 + 可视化）

要求：LaTeX 公式、方法对比、代码示例"""
    },
]


def generate_docs():
    db = SessionLocal()
    print("=" * 70)
    print(f"生成 ML 算法知识文档，共 {len(DOCS)} 篇")
    print("=" * 70)

    ok, fail = 0, []
    try:
        for i, cfg in enumerate(DOCS, 1):
            print(f"\n[{i}/{len(DOCS)}] {cfg['title']}")
            fp = Path(f"knowledge/ml/{cfg['file_path']}")
            if fp.exists():
                print("⏭️  已存在，跳过")
                ok += 1
                continue
            try:
                content = knowledge_generator.llm.chat(
                    [{"role": "user", "content": cfg["prompt"]}],
                    temperature=0.7, max_tokens=6144, enable_search=True
                )
                content = knowledge_generator._clean_llm_output(content)
                r = knowledge_generator.save_knowledge_doc(
                    db=db, module="ml", file_path=cfg["file_path"],
                    content=content,
                    metadata={"title": cfg["title"], "category": "concept",
                              "tags": cfg["tags"], "difficulty": cfg["difficulty"]}
                )
                print(f"✅ {r['file_path']}  ({len(content.splitlines())} lines)")
                ok += 1
            except Exception as e:
                print(f"❌ {e}")
                fail.append(cfg["title"])
    finally:
        db.close()

    print("\n" + "=" * 70)
    print(f"完成：{ok}/{len(DOCS)}")
    if fail:
        print("失败：" + ", ".join(fail))
    print("=" * 70)


if __name__ == "__main__":
    generate_docs()
