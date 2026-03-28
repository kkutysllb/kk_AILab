"""
批量生成ML基础概念文档
参考李航《统计学习方法》
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


# ML基础概念列表
ML_BASIC_CONCEPTS = [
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


def main():
    """主函数"""
    print("=" * 60)
    print("开始批量生成ML基础概念文档")
    print("=" * 60)
    print()

    # 创建数据库会话
    db = SessionLocal()

    try:
        # 批量生成
        results = knowledge_generator.batch_generate_concepts(
            db=db,
            module="ml",
            concepts=ML_BASIC_CONCEPTS
        )

        # 统计结果
        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = len(results) - success_count

        print()
        print("=" * 60)
        print(f"生成完成！")
        print(f"总计: {len(results)} 个文档")
        print(f"成功: {success_count} 个")
        print(f"失败: {error_count} 个")
        print("=" * 60)

        # 显示详细结果
        if error_count > 0:
            print("\n失败的文档:")
            for r in results:
                if r['status'] == 'error':
                    print(f"  - {r['topic']}: {r['error']}")

    except Exception as e:
        print(f"\n❌ 批量生成失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        db.close()


if __name__ == "__main__":
    main()
