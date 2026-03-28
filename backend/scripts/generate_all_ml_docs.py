"""
一键生成所有ML知识库文档
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


def generate_all_ml_docs():
    """生成所有ML文档"""

    # 基础概念
    concepts = [
        {
            "topic": "什么是机器学习",
            "file_path": "01_基础概念/01_什么是机器学习.md",
            "category": "concept",
            "tags": ["基础概念", "入门", "机器学习定义"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》第1章",
            "requirements": [
                "包含机器学习的定义",
                "解释机器学习的三要素（模型、策略、算法）",
                "说明机器学习与传统编程的区别",
                "列举机器学习的主要应用场景",
                "包含简单的示例帮助理解"
            ]
        },
        {
            "topic": "监督学习",
            "file_path": "01_基础概念/02_监督学习.md",
            "category": "concept",
            "tags": ["基础概念", "监督学习", "分类", "回归"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》第1章",
            "requirements": [
                "清晰定义监督学习",
                "区分分类问题和回归问题",
                "解释标注数据的重要性",
                "列举常见的监督学习算法",
                "提供实际应用案例"
            ]
        },
        {
            "topic": "无监督学习",
            "file_path": "01_基础概念/03_无监督学习.md",
            "category": "concept",
            "tags": ["基础概念", "无监督学习", "聚类", "降维"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》第1章",
            "requirements": [
                "清晰定义无监督学习",
                "解释聚类和降维的概念",
                "说明无监督学习的应用场景",
                "列举常见的无监督学习算法",
                "对比监督学习和无监督学习"
            ]
        },
        {
            "topic": "强化学习简介",
            "file_path": "01_基础概念/04_强化学习简介.md",
            "category": "concept",
            "tags": ["基础概念", "强化学习", "入门"],
            "difficulty": "beginner",
            "reference": "相关强化学习资料",
            "requirements": [
                "简要介绍强化学习的基本概念",
                "解释智能体、环境、奖励等核心概念",
                "说明强化学习与监督学习的区别",
                "列举强化学习的典型应用",
                "为后续RL模块做铺垫"
            ]
        },
        {
            "topic": "模型评估指标",
            "file_path": "01_基础概念/05_模型评估指标.md",
            "category": "concept",
            "tags": ["基础概念", "评估指标", "准确率", "召回率", "F1"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》第1章",
            "requirements": [
                "详细介绍分类问题的评估指标（准确率、精确率、召回率、F1分数）",
                "解释混淆矩阵",
                "介绍ROC曲线和AUC",
                "详细介绍回归问题的评估指标（MSE、RMSE、MAE、R²）",
                "说明如何选择合适的评估指标",
                "包含计算示例"
            ]
        },
        {
            "topic": "训练集、验证集和测试集",
            "file_path": "01_基础概念/06_训练集测试集验证集.md",
            "category": "concept",
            "tags": ["基础概念", "数据集划分", "交叉验证"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》第1章",
            "requirements": [
                "解释数据集划分的原则和重要性",
                "详细说明训练集、验证集、测试集的作用",
                "介绍K折交叉验证",
                "解释过拟合和欠拟合",
                "提供数据集划分的最佳实践",
                "包含Python代码示例"
            ]
        }
    ]

    # 线性模型
    linear_models = [
        {
            "name": "线性回归",
            "file_path": "02_线性模型/01_线性回归.md",
            "category": "algorithm",
            "tags": ["线性模型", "回归", "梯度下降", "最小二乘法"],
            "difficulty": "beginner",
            "reference": "李航《统计学习方法》相关章节",
            "requirements": [
                "详细解释线性回归的原理",
                "推导最小二乘法",
                "推导梯度下降法",
                "说明正规方程",
                "介绍多元线性回归",
                "介绍多项式回归",
                "提供完整的Python实现（从零实现）",
                "提供sklearn实现示例",
                "包含可视化示例",
                "说明参数的含义和影响"
            ]
        },
        {
            "name": "逻辑回归",
            "file_path": "02_线性模型/02_逻辑回归.md",
            "category": "algorithm",
            "tags": ["线性模型", "分类", "Sigmoid", "交叉熵"],
            "difficulty": "intermediate",
            "reference": "李航《统计学习方法》第6章",
            "requirements": [
                "详细解释逻辑回归的原理",
                "推导Sigmoid函数",
                "推导交叉熵损失函数",
                "推导梯度下降优化过程",
                "介绍多分类问题（Softmax回归）",
                "提供完整的Python实现",
                "提供sklearn实现示例",
                "包含决策边界可视化",
                "说明参数的含义和影响"
            ]
        },
        {
            "name": "正则化方法",
            "file_path": "02_线性模型/03_正则化.md",
            "category": "concept",
            "tags": ["正则化", "L1", "L2", "过拟合"],
            "difficulty": "intermediate",
            "reference": "李航《统计学习方法》相关章节",
            "requirements": [
                "解释过拟合问题",
                "详细介绍L1正则化（Lasso）",
                "详细介绍L2正则化（Ridge）",
                "介绍Elastic Net",
                "说明正则化参数的选择方法",
                "对比L1和L2的区别和应用场景",
                "提供Python实现示例",
                "包含可视化对比"
            ]
        }
    ]

    # 树模型
    tree_models = [
        {
            "name": "决策树",
            "file_path": "03_树模型/01_决策树.md",
            "category": "algorithm",
            "tags": ["树模型", "分类", "ID3", "C4.5", "CART"],
            "difficulty": "intermediate",
            "reference": "李航《统计学习方法》第5章",
            "requirements": [
                "详细解释决策树的原理",
                "介绍特征选择方法（信息增益、信息增益比、基尼指数）",
                "详细讲解ID3算法",
                "详细讲解C4.5算法",
                "详细讲解CART算法",
                "介绍决策树剪枝策略（预剪枝、后剪枝）",
                "提供完整的Python实现",
                "提供sklearn实现示例",
                "包含树结构可视化示例",
                "说明参数的含义和影响"
            ]
        },
        {
            "name": "随机森林",
            "file_path": "03_树模型/02_随机森林.md",
            "category": "algorithm",
            "tags": ["树模型", "集成学习", "Bagging", "特征重要性"],
            "difficulty": "intermediate",
            "reference": "李航《统计学习方法》第8章",
            "requirements": [
                "介绍集成学习的基本概念",
                "详细解释Bagging方法",
                "详细解释随机森林的原理",
                "说明特征随机选择的作用",
                "介绍特征重要性的计算",
                "介绍OOB（Out-of-Bag）误差",
                "提供完整的Python实现",
                "提供sklearn实现示例",
                "包含特征重要性可视化",
                "说明参数的含义和影响"
            ]
        },
        {
            "name": "梯度提升树",
            "file_path": "03_树模型/03_梯度提升树.md",
            "category": "algorithm",
            "tags": ["树模型", "集成学习", "Boosting", "GBDT", "XGBoost"],
            "difficulty": "advanced",
            "reference": "李航《统计学习方法》第8章",
            "requirements": [
                "介绍Boosting方法的基本思想",
                "详细解释梯度提升的原理",
                "推导GBDT算法",
                "简要介绍XGBoost的改进",
                "简要介绍LightGBM的特点",
                "对比Bagging和Boosting",
                "提供sklearn GBDT实现示例",
                "提供XGBoost使用示例",
                "说明参数调优建议",
                "包含性能对比"
            ]
        }
    ]

    db = SessionLocal()

    try:
        print("=" * 70)
        print("开始生成ML知识库文档")
        print("=" * 70)
        print()

        # 1. 生成基础概念
        print("📚 第一步：生成基础概念文档（6篇）")
        print("-" * 70)
        concept_results = knowledge_generator.batch_generate_concepts(
            db=db,
            module="ml",
            concepts=concepts
        )

        # 2. 生成线性模型
        print("\n📚 第二步：生成线性模型文档（3篇）")
        print("-" * 70)
        linear_results = knowledge_generator.batch_generate_algorithms(
            db=db,
            module="ml",
            algorithms=linear_models
        )

        # 3. 生成树模型
        print("\n📚 第三步：生成树模型文档（3篇）")
        print("-" * 70)
        tree_results = knowledge_generator.batch_generate_algorithms(
            db=db,
            module="ml",
            algorithms=tree_models
        )

        # 统计总结果
        all_results = concept_results + linear_results + tree_results
        success_count = sum(1 for r in all_results if r['status'] == 'success')
        error_count = len(all_results) - success_count

        print()
        print("=" * 70)
        print("✅ 所有文档生成完成！")
        print("=" * 70)
        print(f"总计: {len(all_results)} 个文档")
        print(f"成功: {success_count} 个")
        print(f"失败: {error_count} 个")
        print()
        print("文档保存位置: knowledge/ml/")
        print("=" * 70)

        # 显示失败的文档
        if error_count > 0:
            print("\n❌ 失败的文档:")
            for r in all_results:
                if r['status'] == 'error':
                    topic = r.get('topic') or r.get('algorithm')
                    print(f"  - {topic}: {r['error']}")

    except Exception as e:
        print(f"\n❌ 生成过程出错: {e}")
        import traceback
        traceback.print_exc()

    finally:
        db.close()


if __name__ == "__main__":
    generate_all_ml_docs()
