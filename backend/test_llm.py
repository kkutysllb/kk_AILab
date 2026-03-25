#!/usr/bin/env python3
"""
LLM 服务测试脚本
用于验证配置和 LLM 功能是否正常
"""

import sys
from pathlib import Path

# 添加 backend 到路径
sys.path.insert(0, str(Path(__file__).parent))


def test_config():
    """测试配置加载"""
    print("=" * 50)
    print("测试配置加载...")
    print("=" * 50)
    
    try:
        from app.core.config import settings
        print(f"✅ 配置加载成功")
        print(f"   模型: {settings.LLM_MODEL}")
        print(f"   Base URL: {settings.LLM_BASE_URL}")
        print(f"   网络搜索: {'启用' if settings.LLM_ENABLE_WEB_SEARCH else '禁用'}")
        print(f"   API Key: {'已配置' if settings.LLM_API_KEY else '未配置'}")
        return True
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        return False


def test_llm_chat():
    """测试 LLM 对话"""
    print("\n" + "=" * 50)
    print("测试 LLM 对话...")
    print("=" * 50)
    
    try:
        from app.services.llm_service import llm_service
        
        messages = [
            {"role": "user", "content": "你好，请简单介绍一下自己"}
        ]
        
        print("发送请求...")
        response = llm_service.chat(messages, enable_search=False)
        
        print(f"✅ 对话成功")
        print(f"   响应: {response[:100]}...")
        return True
    except Exception as e:
        print(f"❌ 对话失败: {e}")
        return False


def test_llm_with_search():
    """测试带搜索的 LLM"""
    print("\n" + "=" * 50)
    print("测试 LLM 网络搜索...")
    print("=" * 50)
    
    try:
        from app.services.llm_service import llm_service
        
        question = "2024年机器学习领域有哪些重要进展？"
        print(f"问题: {question}")
        print("发送请求（启用搜索）...")
        
        response = llm_service.answer_question(
            question=question,
            enable_search=True
        )
        
        print(f"✅ 搜索对话成功")
        print(f"   响应: {response[:150]}...")
        return True
    except Exception as e:
        print(f"❌ 搜索对话失败: {e}")
        return False


def test_summarize():
    """测试内容总结"""
    print("\n" + "=" * 50)
    print("测试内容总结...")
    print("=" * 50)
    
    try:
        from app.services.llm_service import llm_service
        
        content = """
        机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习并改进。
        主要类型包括监督学习、无监督学习和强化学习。
        监督学习使用标记数据训练模型，无监督学习发现数据中的隐藏模式，
        强化学习通过与环境交互来学习最优策略。
        """
        
        print("总结内容...")
        summary = llm_service.summarize_content(content, max_length=100)
        
        print(f"✅ 总结成功")
        print(f"   摘要: {summary}")
        return True
    except Exception as e:
        print(f"❌ 总结失败: {e}")
        return False


def main():
    """主函数"""
    print("\n" + "🧪 AILab LLM 服务测试".center(50, "=") + "\n")
    
    results = []
    
    # 测试配置
    results.append(("配置加载", test_config()))
    
    # 测试对话
    results.append(("LLM 对话", test_llm_chat()))
    
    # 测试搜索
    results.append(("网络搜索", test_llm_with_search()))
    
    # 测试总结
    results.append(("内容总结", test_summarize()))
    
    # 汇总结果
    print("\n" + "=" * 50)
    print("测试结果汇总")
    print("=" * 50)
    
    for name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"   {name}: {status}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\n总计: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print("\n⚠️ 部分测试失败，请检查配置")
        return 1


if __name__ == "__main__":
    sys.exit(main())
