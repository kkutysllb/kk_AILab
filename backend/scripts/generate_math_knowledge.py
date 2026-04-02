"""
生成机器学习数学基础知识库
包括：高等数学、线性代数、概率统计、信息论、泛函分析、数值优化、图论
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 禁用向量化（避免 Chroma 下载 ONNX 模型阻塞生成）
from unittest.mock import MagicMock
import app.services.knowledge_generator as _kg_module
_kg_module.vector_store = MagicMock()

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator

# 知识文档配置
MATH_DOCS = [
    # 1. 高等数学（Calculus）
    {
        "title": "微分学基础：导数与偏导数",
        "file_path": "math/01_calculus/01_微分学基础.md",
        "tags": ["高等数学", "微分学", "导数", "偏导数"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于微分学基础的机器学习数学知识文档，包括：
1. 导数的定义与几何意义
2. 偏导数与多元函数
3. 导数的计算规则
4. 在机器学习中的应用（损失函数的梯度）
5. Python 实现（使用 NumPy 计算数值导数）
6. 常见问题与注意事项

要求：
- 使用 LaTeX 公式（KaTeX 格式，行内公式用 $...$，块级公式用 $$...$$）
- 包含可运行的代码示例
- 强调与机器学习的联系
- 适合初学者理解"""
    },
    {
        "title": "梯度与方向导数",
        "file_path": "math/01_calculus/02_梯度与方向导数.md",
        "tags": ["高等数学", "梯度", "方向导数", "优化"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于梯度与方向导数的机器学习数学知识文档，包括：
1. 梯度的定义与性质
2. 方向导数
3. 梯度的几何意义（最速下降方向）
4. 在机器学习中的应用（梯度下降法）
5. Python 实现（计算梯度、可视化梯度场）
6. 常见问题

要求：包含 LaTeX 公式（$...$和$$...$$格式）、代码示例"""
    },
    {
        "title": "链式法则与反向传播",
        "file_path": "math/01_calculus/03_链式法则与反向传播.md",
        "tags": ["高等数学", "链式法则", "反向传播", "神经网络"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于链式法则与反向传播的机器学习数学知识文档，包括：
1. 链式法则的数学定义
2. 多元复合函数的链式法则
3. 反向传播算法的数学原理
4. 计算图与自动微分
5. Python 实现（手动实现简单的反向传播）
6. 与深度学习框架的联系

要求：详细推导（LaTeX 公式）、代码示例、图解说明"""
    },
    {
        "title": "泰勒展开与函数近似",
        "file_path": "math/01_calculus/04_泰勒展开与近似.md",
        "tags": ["高等数学", "泰勒展开", "函数近似"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于泰勒展开的机器学习数学知识文档，包括：
1. 泰勒级数与泰勒展开
2. 多元函数的泰勒展开
3. 在优化中的应用（牛顿法）
4. 函数近似与误差分析
5. Python 实现（泰勒展开近似）
6. 应用案例

要求：包含公式推导（LaTeX）、代码示例、可视化"""
    },
    {
        "title": "优化理论基础：极值与约束优化",
        "file_path": "math/01_calculus/05_优化理论基础.md",
        "tags": ["高等数学", "优化", "拉格朗日乘数", "KKT条件"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于优化理论基础的机器学习数学知识文档，包括：
1. 无约束优化：极值的必要条件和充分条件
2. 凸函数与凸优化
3. 拉格朗日乘数法
4. KKT 条件
5. 在机器学习中的应用（SVM、正则化）
6. Python 实现（使用 scipy.optimize）

要求：严格的数学定义（LaTeX）、实际应用、代码示例"""
    },

    # 2. 线性代数（Linear Algebra）
    {
        "title": "向量与矩阵运算",
        "file_path": "math/02_linear_algebra/01_向量与矩阵运算.md",
        "tags": ["线性代数", "向量", "矩阵", "运算"],
        "difficulty": "beginner",
        "prompt": """生成一篇关于向量与矩阵运算的机器学习数学知识文档，包括：
1. 向量的定义与运算
2. 矩阵的定义与运算
3. 矩阵乘法的几何意义
4. 转置、逆矩阵、行列式
5. 在机器学习中的应用（数据表示、线性变换）
6. Python 实现（NumPy 矩阵运算）

要求：基础但全面（LaTeX 公式）、代码示例丰富"""
    },
    {
        "title": "特征值与特征向量",
        "file_path": "math/02_linear_algebra/02_特征值与特征向量.md",
        "tags": ["线性代数", "特征值", "特征向量", "对角化"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于特征值与特征向量的机器学习数学知识文档，包括：
1. 特征值与特征向量的定义
2. 特征值分解（对角化）
3. 特征值的性质与计算
4. 在机器学习中的应用（PCA、谱聚类）
5. Python 实现（计算特征值、可视化）
6. 实际案例

要求：理论与应用结合（LaTeX）、代码示例"""
    },
    {
        "title": "奇异值分解（SVD）",
        "file_path": "math/02_linear_algebra/03_奇异值分解SVD.md",
        "tags": ["线性代数", "SVD", "矩阵分解", "降维"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于奇异值分解的机器学习数学知识文档，包括：
1. SVD 的数学定义与定理
2. SVD 的几何意义
3. 与特征值分解的关系
4. 在机器学习中的应用（降维、推荐系统、图像压缩）
5. Python 实现（NumPy SVD、应用示例）
6. 截断 SVD 与低秩近似

要求：详细推导（LaTeX）、丰富应用、代码示例"""
    },
    {
        "title": "范数与距离度量",
        "file_path": "math/02_linear_algebra/04_范数与距离度量.md",
        "tags": ["线性代数", "范数", "距离", "度量"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于范数与距离度量的机器学习数学知识文档，包括：
1. 向量范数（L0, L1, L2, L∞）
2. 矩阵范数
3. 距离度量（欧氏距离、曼哈顿距离、余弦距离）
4. 在机器学习中的应用（正则化、相似度计算）
5. Python 实现（计算各种范数和距离）
6. 范数的选择与影响

要求：全面覆盖（LaTeX）、实际应用、代码示例"""
    },
    {
        "title": "正交性与投影",
        "file_path": "math/02_linear_algebra/05_正交性与投影.md",
        "tags": ["线性代数", "正交", "投影", "QR分解"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于正交性与投影的机器学习数学知识文档，包括：
1. 内积与正交性
2. 正交矩阵与正交基
3. 投影与最小二乘
4. QR 分解
5. 在机器学习中的应用（线性回归、Gram-Schmidt）
6. Python 实现

要求：几何直观（LaTeX）、代码示例"""
    },

    # 3. 概率论与数理统计
    {
        "title": "概率基础：概率空间与公理",
        "file_path": "math/03_probability/01_概率基础.md",
        "tags": ["概率论", "概率空间", "条件概率", "贝叶斯"],
        "difficulty": "beginner",
        "prompt": """生成一篇关于概率基础的机器学习数学知识文档，包括：
1. 概率空间（样本空间、事件、概率测度）
2. 条件概率与独立性
3. 全概率公式
4. 贝叶斯定理
5. 在机器学习中的应用（朴素贝叶斯、贝叶斯网络）
6. Python 实现（概率计算）

要求：严格定义（LaTeX）、实际应用、代码示例"""
    },
    {
        "title": "随机变量与概率分布",
        "file_path": "math/03_probability/02_随机变量与分布.md",
        "tags": ["概率论", "随机变量", "概率分布", "PDF", "CDF"],
        "difficulty": "beginner",
        "prompt": """生成一篇关于随机变量与概率分布的机器学习数学知识文档，包括：
1. 随机变量的定义（离散、连续）
2. 概率质量函数（PMF）与概率密度函数（PDF）
3. 累积分布函数（CDF）
4. 随机变量的变换
5. 在机器学习中的应用（数据建模）
6. Python 实现（scipy.stats）

要求：清晰定义（LaTeX）、代码示例、可视化"""
    },
    {
        "title": "期望、方差与协方差",
        "file_path": "math/03_probability/03_期望与方差.md",
        "tags": ["概率论", "期望", "方差", "协方差"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于期望、方差与协方差的机器学习数学知识文档，包括：
1. 期望的定义与性质
2. 方差与标准差
3. 协方差与相关系数
4. 协方差矩阵
5. 在机器学习中的应用（特征标准化、PCA）
6. Python 实现

要求：数学严格（LaTeX）、应用丰富、代码示例"""
    },
    {
        "title": "常见概率分布",
        "file_path": "math/03_probability/04_常见概率分布.md",
        "tags": ["概率论", "正态分布", "伯努利分布", "泊松分布"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于常见概率分布的机器学习数学知识文档，包括：
1. 伯努利分布与二项分布
2. 泊松分布
3. 正态分布（高斯分布）
4. 指数分布与伽马分布
5. Beta 分布与 Dirichlet 分布
6. 在机器学习中的应用
7. Python 实现（生成样本、可视化）

要求：全面覆盖（LaTeX）、参数说明、代码示例"""
    },
    {
        "title": "贝叶斯定理与贝叶斯推断",
        "file_path": "math/03_probability/05_贝叶斯定理.md",
        "tags": ["概率论", "贝叶斯定理", "先验", "后验"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于贝叶斯定理与贝叶斯推断的机器学习数学知识文档，包括：
1. 贝叶斯定理的推导
2. 先验概率、似然、后验概率
3. 贝叶斯推断框架
4. 共轭先验
5. 在机器学习中的应用（朴素贝叶斯、贝叶斯优化）
6. Python 实现

要求：详细推导（LaTeX）、实际应用、代码示例"""
    },
    {
        "title": "参数估计：MLE 与 MAP",
        "file_path": "math/03_probability/06_参数估计MLE与MAP.md",
        "tags": ["统计学", "MLE", "MAP", "参数估计"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于参数估计的机器学习数学知识文档，包括：
1. 最大似然估计（MLE）
2. 最大后验估计（MAP）
3. MLE 与 MAP 的关系
4. 偏差-方差权衡
5. 在机器学习中的应用（逻辑回归、神经网络训练）
6. Python 实现

要求：数学推导（LaTeX）、对比分析、代码示例"""
    },
    {
        "title": "多元统计基础",
        "file_path": "math/03_probability/07_多元统计基础.md",
        "tags": ["统计学", "多元统计", "联合分布", "多元正态"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于多元统计基础的机器学习数学知识文档，包括：
1. 联合分布、边缘分布、条件分布
2. 多元正态分布
3. 协方差矩阵的性质
4. 马氏距离
5. 在机器学习中的应用（高斯混合模型、异常检测）
6. Python 实现

要求：理论完整（LaTeX）、应用丰富、代码示例"""
    },

    # 4. 信息论
    {
        "title": "熵与信息量",
        "file_path": "math/04_information_theory/01_熵与信息量.md",
        "tags": ["信息论", "熵", "信息量", "不确定性"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于熵与信息量的机器学习数学知识文档，包括：
1. 信息量的定义
2. 熵的定义与性质
3. 联合熵、条件熵
4. 熵的最大化原理
5. 在机器学习中的应用（决策树、信息增益）
6. Python 实现

要求：直观解释（LaTeX）、数学严格、代码示例"""
    },
    {
        "title": "交叉熵与 KL 散度",
        "file_path": "math/04_information_theory/02_交叉熵与KL散度.md",
        "tags": ["信息论", "交叉熵", "KL散度", "损失函数"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于交叉熵与 KL 散度的机器学习数学知识文档，包括：
1. 交叉熵的定义
2. KL 散度（相对熵）
3. KL 散度的性质（非对称性、非负性）
4. JS 散度
5. 在机器学习中的应用（分类损失函数、VAE）
6. Python 实现

要求：详细推导（LaTeX）、应用广泛、代码示例"""
    },
    {
        "title": "互信息",
        "file_path": "math/04_information_theory/03_互信息.md",
        "tags": ["信息论", "互信息", "特征选择"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于互信息的机器学习数学知识文档，包括：
1. 互信息的定义
2. 互信息与熵的关系
3. 互信息的性质
4. 在机器学习中的应用（特征选择、聚类评估）
5. Python 实现（sklearn.feature_selection）
6. 实际案例

要求：理论清晰（LaTeX）、应用实用、代码示例"""
    },

    # 5. 泛函分析
    {
        "title": "函数空间基础",
        "file_path": "math/05_functional_analysis/01_函数空间基础.md",
        "tags": ["泛函分析", "函数空间", "赋范空间"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于函数空间基础的机器学习数学知识文档，包括：
1. 赋范空间的定义
2. 内积空间
3. 完备性与巴拿赫空间
4. Lp 空间
5. 在机器学习中的应用（函数逼近、核方法）
6. Python 实现概念

要求：数学严格但易懂（LaTeX）、联系机器学习"""
    },
    {
        "title": "希尔伯特空间",
        "file_path": "math/05_functional_analysis/02_希尔伯特空间.md",
        "tags": ["泛函分析", "希尔伯特空间", "内积空间"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于希尔伯特空间的机器学习数学知识文档，包括：
1. 希尔伯特空间的定义
2. 正交性与投影定理
3. 里斯表示定理
4. 在机器学习中的应用（核方法、RKHS）
5. Python 概念实现

要求：理论完整（LaTeX）、应用导向"""
    },
    {
        "title": "核方法与 RKHS",
        "file_path": "math/05_functional_analysis/03_核方法与RKHS.md",
        "tags": ["泛函分析", "核方法", "RKHS", "SVM"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于核方法与 RKHS 的机器学习数学知识文档，包括：
1. 核函数的定义
2. 再生核希尔伯特空间（RKHS）
3. 常见核函数（线性、多项式、RBF）
4. 核技巧（Kernel Trick）
5. 在机器学习中的应用（SVM、核 PCA）
6. Python 实现

要求：理论与应用结合（LaTeX）、代码示例"""
    },

    # 6. 数值优化
    {
        "title": "梯度下降法",
        "file_path": "math/06_optimization/01_梯度下降法.md",
        "tags": ["优化", "梯度下降", "学习率"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于梯度下降法的机器学习数学知识文档，包括：
1. 梯度下降的数学原理
2. 学习率的选择
3. 收敛性分析
4. 批量梯度下降 vs 小批量梯度下降
5. 在机器学习中的应用（神经网络训练）
6. Python 实现（从零实现）

要求：详细推导（LaTeX）、实际应用、代码示例"""
    },
    {
        "title": "随机梯度下降与变体",
        "file_path": "math/06_optimization/02_随机梯度下降.md",
        "tags": ["优化", "SGD", "Mini-batch"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于随机梯度下降的机器学习数学知识文档，包括：
1. SGD 的数学原理
2. Mini-batch SGD
3. SGD 的收敛性
4. 学习率调度策略
5. 在深度学习中的应用
6. Python 实现

要求：理论分析（LaTeX）、实践技巧、代码示例"""
    },
    {
        "title": "动量与自适应优化方法",
        "file_path": "math/06_optimization/03_动量与自适应方法.md",
        "tags": ["优化", "动量", "Adam", "RMSprop"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于动量与自适应优化方法的机器学习数学知识文档，包括：
1. 动量法（Momentum）
2. Nesterov 加速梯度
3. AdaGrad 与 RMSprop
4. Adam 优化器
5. 各方法的对比与选择
6. Python 实现

要求：算法详解（LaTeX）、对比分析、代码示例"""
    },
    {
        "title": "牛顿法与拟牛顿法",
        "file_path": "math/06_optimization/04_牛顿法与拟牛顿法.md",
        "tags": ["优化", "牛顿法", "BFGS", "二阶方法"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于牛顿法与拟牛顿法的机器学习数学知识文档，包括：
1. 牛顿法的数学原理
2. 海塞矩阵与二阶信息
3. 拟牛顿法（BFGS、L-BFGS）
4. 与一阶方法的对比
5. 在机器学习中的应用
6. Python 实现（scipy.optimize）

要求：数学推导（LaTeX）、实际应用、代码示例"""
    },
    {
        "title": "约束优化方法",
        "file_path": "math/06_optimization/05_约束优化.md",
        "tags": ["优化", "约束优化", "拉格朗日", "投影梯度"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于约束优化方法的机器学习数学知识文档，包括：
1. 约束优化问题的形式
2. 投影梯度法
3. 增广拉格朗日法
4. 内点法
5. 在机器学习中的应用（SVM、稀疏学习）
6. Python 实现

要求：理论完整（LaTeX）、应用实用、代码示例"""
    },

    # 7. 图论
    {
        "title": "图论基础",
        "file_path": "math/07_graph_theory/01_图论基础.md",
        "tags": ["图论", "图", "邻接矩阵", "图遍历"],
        "difficulty": "intermediate",
        "prompt": """生成一篇关于图论基础的机器学习数学知识文档，包括：
1. 图的定义与表示（邻接矩阵、邻接表）
2. 图的类型（有向图、无向图、加权图）
3. 图的遍历（BFS、DFS）
4. 最短路径算法
5. 在机器学习中的应用（图神经网络、社交网络分析）
6. Python 实现（NetworkX）

要求：基础全面（LaTeX）、应用导向、代码示例"""
    },
    {
        "title": "拉普拉斯矩阵",
        "file_path": "math/07_graph_theory/02_拉普拉斯矩阵.md",
        "tags": ["图论", "拉普拉斯矩阵", "谱图理论"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于拉普拉斯矩阵的机器学习数学知识文档，包括：
1. 拉普拉斯矩阵的定义
2. 拉普拉斯矩阵的性质
3. 归一化拉普拉斯矩阵
4. 在机器学习中的应用（谱聚类、图卷积）
5. Python 实现

要求：数学严格（LaTeX）、应用丰富、代码示例"""
    },
    {
        "title": "谱图理论与图卷积",
        "file_path": "math/07_graph_theory/03_谱图理论.md",
        "tags": ["图论", "谱图理论", "图卷积", "GNN"],
        "difficulty": "advanced",
        "prompt": """生成一篇关于谱图理论与图卷积的机器学习数学知识文档，包括：
1. 谱图理论基础
2. 图的特征值与特征向量
3. 图傅里叶变换
4. 图卷积的数学原理
5. 在机器学习中的应用（GCN、图神经网络）
6. Python 实现概念

要求：理论深入（LaTeX）、前沿应用、代码示例"""
    },
]


def generate_all_math_docs():
    """生成所有数学基础文档"""
    db = SessionLocal()

    print("=" * 80)
    print("开始生成机器学习数学基础知识库")
    print(f"总计 {len(MATH_DOCS)} 篇文档")
    print("=" * 80)

    success_count = 0
    failed_docs = []

    try:
        for i, doc_config in enumerate(MATH_DOCS, 1):
            print(f"\n[{i}/{len(MATH_DOCS)}] 生成: {doc_config['title']}")
            print(f"文件路径: {doc_config['file_path']}")

            # 断点续传：跳过已存在的文件
            from pathlib import Path
            full_path = Path(f"knowledge/ml/{doc_config['file_path']}")
            if full_path.exists():
                print(f"⏭️  已存在，跳过")
                success_count += 1
                continue

            try:
                # 使用 LLM 生成内容
                messages = [{"role": "user", "content": doc_config["prompt"]}]
                content = knowledge_generator.llm.chat(
                    messages,
                    temperature=0.7,
                    max_tokens=6144,
                    enable_search=True
                )
                content = knowledge_generator._clean_llm_output(content)

                # 保存文档
                result = knowledge_generator.save_knowledge_doc(
                    db=db,
                    module="ml",
                    file_path=doc_config["file_path"],
                    content=content,
                    metadata={
                        'title': doc_config["title"],
                        'category': 'concept',
                        'tags': doc_config["tags"],
                        'difficulty': doc_config.get('difficulty', 'intermediate')
                    }
                )

                print(f"✅ 成功生成: {result['file_path']}")
                success_count += 1

            except Exception as e:
                print(f"❌ 异常: {str(e)}")
                failed_docs.append(doc_config['title'])

    finally:
        db.close()

    print("\n" + "=" * 80)
    print("生成完成！")
    print(f"成功: {success_count}/{len(MATH_DOCS)}")
    if failed_docs:
        print(f"失败: {len(failed_docs)} 篇")
        print("失败文档:")
        for title in failed_docs:
            print(f"  - {title}")
    print("=" * 80)


if __name__ == "__main__":
    generate_all_math_docs()
