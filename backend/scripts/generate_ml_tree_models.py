"""
批量生成ML树模型文档
参考李航《统计学习方法》
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


# ML树模型算法列表
ML_TREE_MODELS = [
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


def main():
    """主函数"""
    print("=" * 60)
    print("开始批量生成ML树模型文档")
    print("=" * 60)
    print()

    # 创建数据库会话
    db = SessionLocal()

    try:
        # 批量生成
        results = knowledge_generator.batch_generate_algorithms(
            db=db,
            module="ml",
            algorithms=ML_TREE_MODELS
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
                    print(f"  - {r['algorithm']}: {r['error']}")

    except Exception as e:
        print(f"\n❌ 批量生成失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        db.close()


if __name__ == "__main__":
    main()
