# 知识库生成工具使用指南

## 📋 概述

本工具利用LLM（MiniMax API）自动生成机器学习知识库文档，参考李航《统计学习方法》。

## 🚀 快速开始

### 1. 确保环境配置正确

检查 `.env` 文件中的LLM配置：

```bash
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://api.minimaxi.com/v1
LLM_MODEL=MiniMax-M2.7-highspeed
LLM_ENABLE_WEB_SEARCH=true
```

### 2. 一键生成所有ML文档

```bash
cd backend
python scripts/generate_all_ml_docs.py
```

这将生成：
- 6篇基础概念文档
- 3篇线性模型文档
- 3篇树模型文档

总计12篇文档，预计耗时10-15分钟。

### 3. 分步生成（可选）

如果想分步生成，可以使用：

```bash
# 只生成基础概念
python scripts/generate_ml_concepts.py

# 只生成线性模型
python scripts/generate_ml_linear_models.py

# 只生成树模型
python scripts/generate_ml_tree_models.py
```

## 📁 生成的文档结构

```
knowledge/ml/
├── 01_基础概念/
│   ├── 01_什么是机器学习.md
│   ├── 02_监督学习.md
│   ├── 03_无监督学习.md
│   ├── 04_强化学习简介.md
│   ├── 05_模型评估指标.md
│   └── 06_训练集测试集验证集.md
├── 02_线性模型/
│   ├── 01_线性回归.md
│   ├── 02_逻辑回归.md
│   └── 03_正则化.md
└── 03_树模型/
    ├── 01_决策树.md
    ├── 02_随机森林.md
    └── 03_梯度提升树.md
```

## 🔧 API使用

### 生成单个概念文档

```bash
curl -X POST "http://localhost:8000/api/knowledge/generate/concept" \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "什么是机器学习",
    "reference": "李航《统计学习方法》第1章",
    "requirements": [
      "包含机器学习的定义",
      "解释机器学习的三要素"
    ]
  }'
```

### 生成单个算法文档

```bash
curl -X POST "http://localhost:8000/api/knowledge/generate/algorithm" \
  -H "Content-Type: application/json" \
  -d '{
    "algorithm": "线性回归",
    "reference": "李航《统计学习方法》",
    "requirements": [
      "详细解释线性回归的原理",
      "推导最小二乘法"
    ]
  }'
```

### 保存文档

```bash
curl -X POST "http://localhost:8000/api/knowledge/save" \
  -H "Content-Type: application/json" \
  -d '{
    "module": "ml",
    "file_path": "01_基础概念/01_什么是机器学习.md",
    "content": "# 什么是机器学习\n\n...",
    "title": "什么是机器学习",
    "category": "concept",
    "tags": ["基础概念", "入门"],
    "difficulty": "beginner"
  }'
```

### 批量生成

```bash
curl -X POST "http://localhost:8000/api/knowledge/batch/generate-concepts" \
  -H "Content-Type: application/json" \
  -d '{
    "module": "ml",
    "concepts": [
      {
        "topic": "什么是机器学习",
        "file_path": "01_基础概念/01_什么是机器学习.md",
        "category": "concept",
        "tags": ["基础概念"],
        "difficulty": "beginner"
      }
    ]
  }'
```

## 📊 文档特点

每篇生成的文档包含：

### 基础概念文档
1. 概述
2. 基本概念
3. 核心内容
4. 实际应用
5. 学习建议
6. 扩展阅读

### 算法文档
1. 算法概述
2. 数学原理（含LaTeX公式）
3. Python实现（从零实现 + sklearn）
4. 参数说明
5. 优缺点分析
6. 实际案例
7. 常见问题
8. 扩展阅读

## 🎯 文档质量控制

- ✅ 参考李航《统计学习方法》
- ✅ 启用网络搜索获取最新信息
- ✅ 包含完整的数学推导
- ✅ 提供可运行的代码示例
- ✅ 适合初学者到中级学习者
- ✅ Markdown格式规范

## 📝 自定义生成

如果需要生成其他主题的文档，可以参考脚本模板：

```python
from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator

db = SessionLocal()

# 生成自定义概念
content = knowledge_generator.generate_concept_doc(
    topic="你的主题",
    reference="参考资料",
    additional_requirements=["要求1", "要求2"]
)

# 保存
result = knowledge_generator.save_knowledge_doc(
    db=db,
    module="ml",
    file_path="分类/文件名.md",
    content=content,
    metadata={
        'title': '标题',
        'category': 'concept',
        'tags': ['标签1', '标签2'],
        'difficulty': 'beginner'
    }
)

db.close()
```

## 🔍 查看生成的文档

### 通过API查看

```bash
# 获取文档列表
curl "http://localhost:8000/api/knowledge/list/ml"

# 获取文档详情
curl "http://localhost:8000/api/knowledge/detail/1"
```

### 通过前端查看

启动前端后，访问对应模块的"知识库"Tab即可浏览所有文档。

## ⚠️ 注意事项

1. **API配额**: 生成文档会消耗LLM API配额，请注意控制
2. **生成时间**: 每篇文档生成约需30-60秒
3. **网络连接**: 需要稳定的网络连接访问LLM API
4. **文档审核**: 生成后建议人工审核文档质量
5. **版本控制**: 建议将生成的文档纳入Git版本控制

## 🐛 故障排查

### 生成失败

1. 检查API Key是否正确
2. 检查网络连接
3. 查看错误日志
4. 尝试减少requirements数量

### 文档质量不佳

1. 调整temperature参数（在llm_service.py中）
2. 优化Prompt模板
3. 增加更具体的requirements
4. 人工编辑优化

## 📚 扩展

后续可以添加：
- DL模块文档生成
- RL模块文档生成
- LLM模块文档生成
- 文档版本管理
- 文档质量评分
- 多语言支持

---

*工具开发日期: 2026-03-27*
