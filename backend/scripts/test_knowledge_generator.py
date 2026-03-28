"""
测试知识生成工具
生成一篇测试文档验证功能
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator


def test_generate():
    """测试生成单个文档"""
    print("=" * 60)
    print("测试知识生成工具")
    print("=" * 60)
    print()

    db = SessionLocal()

    try:
        print("正在生成测试文档: 什么是机器学习...")
        print()

        # 生成文档
        content = knowledge_generator.generate_concept_doc(
            topic="什么是机器学习",
            reference="李航《统计学习方法》第1章",
            additional_requirements=[
                "包含机器学习的定义",
                "解释机器学习的三要素",
                "包含简单示例"
            ]
        )

        print("✓ 文档生成成功！")
        print(f"文档长度: {len(content)} 字符")
        print()
        print("=" * 60)
        print("文档预览（前500字符）:")
        print("=" * 60)
        print(content[:500])
        print("...")
        print("=" * 60)
        print()

        # 保存文档
        print("正在保存文档...")
        result = knowledge_generator.save_knowledge_doc(
            db=db,
            module="ml",
            file_path="test/test_什么是机器学习.md",
            content=content,
            metadata={
                'title': '什么是机器学习（测试）',
                'category': 'concept',
                'tags': ['测试', '基础概念'],
                'difficulty': 'beginner'
            }
        )

        print("✓ 文档保存成功！")
        print(f"文章ID: {result['article_id']}")
        print(f"文件路径: {result['file_path']}")
        print(f"完整路径: {result['full_path']}")
        print(f"摘要: {result['summary'][:100]}...")
        print(f"预计阅读时间: {result['reading_time']} 分钟")
        print()
        print("=" * 60)
        print("✅ 测试成功！工具运行正常。")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        db.close()


if __name__ == "__main__":
    test_generate()
