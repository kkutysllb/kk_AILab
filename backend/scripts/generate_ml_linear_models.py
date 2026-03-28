"""
批量生成ML线性模型文档
参考李航《统计学习方法》
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


# ML线性模型算法列表
ML_LINEAR_MODELS = [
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


def main():
    """主函数"""
    print("=" * 60)
    print("开始批量生成ML线性模型文档")
    print("=" * 60)
    print()

    # 创建数据库会话
    db = SessionLocal()

    try:
        # 批量生成
        results = knowledge_generator.batch_generate_algorithms(
            db=db,
            module="ml",
            algorithms=ML_LINEAR_MODELS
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
