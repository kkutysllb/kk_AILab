# Phase 2: ML模块开发计划（修订版）

> 开始日期: 2026-03-27
> 预计完成: Week 3-4
> 状态: 🚧 进行中

---

## 📋 总体目标

完成ML模块的知识库体系建设和基础实验功能，建立"知识先行、实验跟进"的开发模式。

**核心理念**:
- 知识先行：先用LLM生成完整的知识库内容
- 实验跟进：基于知识点设计对应的交互实验
- 循序渐进：从基础概念到具体算法，逐步深入

---

## 🎯 开发阶段划分

### 阶段一：知识库体系建设（Week 3，Day 1-4）

**目标**: 利用LLM生成完整的ML知识库内容

#### 1.1 基础概念模块 (Day 1-2)

**参考资料**: 李航《统计学习方法》第1章

**知识点清单**:
- [ ] `knowledge/ml/01_基础概念/01_什么是机器学习.md`
  - 机器学习定义
  - 机器学习的三要素（模型、策略、算法）
  - 机器学习的分类
  - 机器学习的应用场景

- [ ] `knowledge/ml/01_基础概念/02_监督学习.md`
  - 监督学习定义
  - 分类问题
  - 回归问题
  - 标注数据的重要性
  - 常见监督学习算法概览

- [ ] `knowledge/ml/01_基础概念/03_无监督学习.md`
  - 无监督学习定义
  - 聚类问题
  - 降维问题
  - 密度估计
  - 常见无监督学习算法概览

- [ ] `knowledge/ml/01_基础概念/04_强化学习简介.md`
  - 强化学习基本概念
  - 与监督学习的区别
  - 应用场景

- [ ] `knowledge/ml/01_基础概念/05_模型评估指标.md`
  - 分类问题评估指标
    - 准确率、精确率、召回率、F1分数
    - 混淆矩阵
    - ROC曲线和AUC
  - 回归问题评估指标
    - MSE、RMSE、MAE
    - R²决定系数
  - 交叉验证
  - 过拟合与欠拟合

- [ ] `knowledge/ml/01_基础概念/06_训练集测试集验证集.md`
  - 数据集划分原则
  - 训练集、验证集、测试集的作用
  - K折交叉验证
  - 留一法

#### 1.2 线性模型模块 (Day 3)

**参考资料**: 李航《统计学习方法》第2章（感知机）、第6章（逻辑回归）

**知识点清单**:
- [ ] `knowledge/ml/02_线性模型/01_线性回归.md`
  - 线性回归原理
  - 最小二乘法
  - 梯度下降法
  - 正规方程
  - 多元线性回归
  - 多项式回归
  - Python实现示例

- [ ] `knowledge/ml/02_线性模型/02_逻辑回归.md`
  - 逻辑回归原理
  - Sigmoid函数
  - 交叉熵损失
  - 梯度下降优化
  - 多分类问题（Softmax）
  - Python实现示例

- [ ] `knowledge/ml/02_线性模型/03_正则化.md`
  - 过拟合问题
  - L1正则化（Lasso）
  - L2正则化（Ridge）
  - Elastic Net
  - 正则化参数选择

#### 1.3 树模型模块 (Day 4)

**参考资料**: 李航《统计学习方法》第5章（决策树）、第8章（提升方法）

**知识点清单**:
- [ ] `knowledge/ml/03_树模型/01_决策树.md`
  - 决策树原理
  - 特征选择（信息增益、信息增益比、基尼指数）
  - ID3、C4.5、CART算法
  - 决策树剪枝
  - Python实现示例

- [ ] `knowledge/ml/03_树模型/02_随机森林.md`
  - 集成学习概念
  - Bagging方法
  - 随机森林原理
  - 特征重要性
  - OOB误差
  - Python实现示例

- [ ] `knowledge/ml/03_树模型/03_梯度提升树.md`
  - Boosting方法
  - GBDT原理
  - XGBoost简介
  - LightGBM简介
  - Python实现示例

#### 1.4 其他经典算法（可选，时间允许）

- [ ] `knowledge/ml/04_其他算法/01_KNN.md`
- [ ] `knowledge/ml/04_其他算法/02_朴素贝叶斯.md`
- [ ] `knowledge/ml/04_其他算法/03_SVM.md`
- [ ] `knowledge/ml/04_其他算法/04_KMeans聚类.md`

---

### 阶段二：LLM知识生成工具开发（Week 3，Day 2-3）

**目标**: 开发自动化知识文档生成工具

#### 2.1 后端API开发

**新增API端点**:

```python
# POST /api/knowledge/generate
{
  "module": "ml",
  "topic": "什么是机器学习",
  "reference": "李航《统计学习方法》第1章",
  "requirements": [
    "包含定义和基本概念",
    "包含机器学习的三要素",
    "包含实际应用案例",
    "使用Markdown格式",
    "包含代码示例"
  ]
}

# Response
{
  "code": 0,
  "data": {
    "content": "# 什么是机器学习\n\n## 1. 定义...",
    "file_path": "knowledge/ml/01_基础概念/01_什么是机器学习.md"
  }
}

# POST /api/knowledge/save
{
  "module": "ml",
  "file_path": "knowledge/ml/01_基础概念/01_什么是机器学习.md",
  "content": "...",
  "metadata": {
    "title": "什么是机器学习",
    "tags": ["基础概念", "入门"],
    "difficulty": "beginner"
  }
}
```

**实现文件**:
- [ ] `backend/app/api/knowledge.py` - 知识库API路由
- [ ] `backend/app/services/knowledge_generator.py` - 知识生成服务

#### 2.2 知识生成服务实现

```python
# backend/app/services/knowledge_generator.py

class KnowledgeGenerator:
    """知识文档生成器"""

    def __init__(self):
        self.llm = llm_service

    def generate_ml_concept(
        self,
        topic: str,
        reference: str = "",
        requirements: list[str] = None
    ) -> str:
        """
        生成ML基础概念文档

        Args:
            topic: 主题名称
            reference: 参考资料
            requirements: 具体要求列表

        Returns:
            Markdown格式的文档内容
        """
        system_prompt = """你是一位机器学习领域的专家和技术文档撰写专家。
你精通李航的《统计学习方法》，能够将复杂的机器学习概念用清晰易懂的方式讲解。

请按照以下结构生成知识文档：

# 标题

## 1. 概述
简要介绍该主题的核心概念和重要性

## 2. 基本概念
详细解释相关的基本概念和术语

## 3. 数学原理（如适用）
使用LaTeX数学公式详细推导

## 4. 算法步骤（如适用）
清晰列出算法的执行步骤

## 5. Python实现
提供完整的代码示例，包含注释

## 6. 实际应用
举例说明在实际问题中的应用

## 7. 常见问题
列出学习过程中的常见疑问和解答

## 8. 扩展阅读
推荐相关的学习资源

要求：
1. 使用Markdown格式
2. 数学公式使用LaTeX语法（$...$或$$...$$）
3. 代码使用```python代码块
4. 内容准确、完整、易懂
5. 适合初学者阅读
"""

        user_prompt = f"""请生成关于「{topic}」的知识文档。

参考资料：{reference if reference else '李航《统计学习方法》'}

具体要求：
{chr(10).join(f'- {req}' for req in (requirements or []))}

请生成完整的Markdown文档："""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        return self.llm.chat(
            messages,
            temperature=0.7,
            max_tokens=4096,
            enable_search=True  # 启用网络搜索获取最新信息
        )

    def save_knowledge_doc(
        self,
        module: str,
        file_path: str,
        content: str,
        metadata: dict
    ) -> dict:
        """
        保存知识文档到文件系统和数据库

        Args:
            module: 模块名称（ml/dl/rl/llm）
            file_path: 相对路径
            content: 文档内容
            metadata: 元数据（标题、标签等）

        Returns:
            保存结果
        """
        # 1. 保存到文件系统
        full_path = Path(f"knowledge/{file_path}")
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding='utf-8')

        # 2. 保存到数据库
        article = KnowledgeArticle(
            module=module,
            title=metadata.get('title'),
            file_path=file_path,
            tags=metadata.get('tags', []),
            summary=self._extract_summary(content),
            difficulty=metadata.get('difficulty', 'beginner')
        )
        db.add(article)
        db.commit()

        # 3. 向量化并存储（用于语义搜索）
        vector_store.add_document(
            text=content,
            metadata={
                'module': module,
                'title': metadata.get('title'),
                'file_path': file_path
            }
        )

        return {
            'file_path': file_path,
            'article_id': article.id
        }
```

#### 2.3 前端管理界面（可选）

**知识库管理Tab扩展**:
- [ ] 添加"生成知识文档"按钮
- [ ] 知识生成表单（主题、参考资料、要求）
- [ ] 生成进度显示
- [ ] 生成结果预览和编辑
- [ ] 一键保存到知识库

---

### 阶段三：基础实验开发（Week 4，Day 5-10）

**目标**: 开发与知识点对应的交互实验

#### 3.1 线性回归实验 (Day 5-6)

**基于知识点**: `02_线性模型/01_线性回归.md`

**实验功能**:
- [ ] 数据生成器（可调节样本数、噪声、特征维度）
- [ ] 梯度下降训练（可视化迭代过程）
- [ ] 正规方程求解
- [ ] 拟合结果可视化（散点图+拟合线）
- [ ] Loss曲线实时更新
- [ ] 参数对比实验

**实现文件**:
- [ ] `backend/experiments/ml/linear_regression.py`
- [ ] `backend/experiments/ml/linear_regression.ipynb`
- [ ] 前端可视化组件

#### 3.2 逻辑回归实验 (Day 7)

**基于知识点**: `02_线性模型/02_逻辑回归.md`

**实验功能**:
- [ ] 二分类数据生成
- [ ] 逻辑回归训练
- [ ] 决策边界可视化
- [ ] 概率预测展示
- [ ] 混淆矩阵

#### 3.3 决策树实验 (Day 8-9)

**基于知识点**: `03_树模型/01_决策树.md`

**实验功能**:
- [ ] 分类数据生成
- [ ] 决策树训练（ID3/C4.5/CART）
- [ ] 树结构可视化
- [ ] 决策路径追踪
- [ ] 特征重要性分析

#### 3.4 K-Means实验 (Day 10，可选)

**基于知识点**: `04_其他算法/04_KMeans聚类.md`

**实验功能**:
- [ ] 聚类数据生成
- [ ] K-Means训练
- [ ] 聚类过程动画
- [ ] 中心点追踪
- [ ] 轮廓系数评估

---

## 🛠️ 技术实现方案

### LLM Prompt设计

#### 基础概念生成Prompt

```python
CONCEPT_PROMPT_TEMPLATE = """你是一位机器学习专家，请生成关于「{topic}」的教学文档。

参考资料：李航《统计学习方法》{chapter}

文档结构要求：
1. 概述（200字以内）
2. 核心概念详解
3. 重要性和应用场景
4. 与其他概念的关系
5. 学习建议

格式要求：
- 使用Markdown格式
- 适合初学者阅读
- 包含实际案例
- 语言简洁清晰

请生成完整文档："""
```

#### 算法文档生成Prompt

```python
ALGORITHM_PROMPT_TEMPLATE = """你是一位机器学习专家，请生成关于「{algorithm}」算法的完整教学文档。

参考资料：李航《统计学习方法》{chapter}

文档结构要求：
1. 算法概述
2. 数学原理和推导
   - 使用LaTeX公式
   - 详细推导过程
3. 算法步骤（伪代码）
4. Python实现
   - 完整代码
   - 详细注释
5. 参数说明
6. 优缺点分析
7. 应用场景
8. 实践建议

格式要求：
- 使用Markdown格式
- 数学公式用$$...$$包裹
- 代码用```python包裹
- 包含可视化示例

请生成完整文档："""
```

### 知识库目录结构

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
├── 03_树模型/
│   ├── 01_决策树.md
│   ├── 02_随机森林.md
│   └── 03_梯度提升树.md
├── 04_其他算法/
│   ├── 01_KNN.md
│   ├── 02_朴素贝叶斯.md
│   ├── 03_SVM.md
│   └── 04_KMeans聚类.md
└── README.md  # ML模块总览
```

---

## 📅 详细时间表

### Week 3

**Day 1: 基础概念文档生成（上）**
- [ ] 开发知识生成API
- [ ] 生成"什么是机器学习"文档
- [ ] 生成"监督学习"文档
- [ ] 生成"无监督学习"文档

**Day 2: 基础概念文档生成（下）**
- [ ] 生成"强化学习简介"文档
- [ ] 生成"模型评估指标"文档
- [ ] 生成"训练集测试集验证集"文档
- [ ] 完善知识生成工具

**Day 3: 线性模型文档生成**
- [ ] 生成"线性回归"文档
- [ ] 生成"逻辑回归"文档
- [ ] 生成"正则化"文档
- [ ] 文档质量审核和优化

**Day 4: 树模型文档生成**
- [ ] 生成"决策树"文档
- [ ] 生成"随机森林"文档
- [ ] 生成"梯度提升树"文档
- [ ] 整理知识库目录结构

### Week 4

**Day 5-6: 线性回归实验**
- [ ] 后端实验模板开发
- [ ] 前端可视化组件
- [ ] 集成测试

**Day 7: 逻辑回归实验**
- [ ] 后端实验模板开发
- [ ] 前端可视化组件

**Day 8-9: 决策树实验**
- [ ] 后端实验模板开发
- [ ] 树形图可视化
- [ ] 集成测试

**Day 10: K-Means实验（可选）**
- [ ] 后端实验模板开发
- [ ] 聚类可视化

**Day 11-12: 测试和优化**
- [ ] 完整流程测试
- [ ] 文档质量审核
- [ ] Bug修复
- [ ] 性能优化

**Day 13-14: 文档完善和总结**
- [ ] 补充遗漏的文档
- [ ] 编写用户使用指南
- [ ] 项目文档更新
- [ ] Phase 2总结报告

---

## ✅ 验收标准

### 知识库完整性

- [ ] 基础概念模块：6篇文档全部完成
- [ ] 线性模型模块：3篇文档全部完成
- [ ] 树模型模块：3篇文档全部完成
- [ ] 每篇文档包含：原理、公式、代码、案例
- [ ] 文档格式规范，Markdown渲染正确

### 实验功能

- [ ] 至少完成2个核心实验（线性回归、决策树）
- [ ] 实验可正常运行，结果正确
- [ ] 可视化清晰美观
- [ ] 参数可调节且生效

### 工具完善性

- [ ] 知识生成API可用
- [ ] 生成的文档质量高
- [ ] 文档保存到数据库和文件系统
- [ ] 向量化存储支持语义搜索

### 用户体验

- [ ] 知识库Tab可正常浏览文档
- [ ] Markdown渲染正确（公式、代码、图表）
- [ ] 实验Tab可创建和运行实验
- [ ] 操作流程顺畅

---

## 🎯 核心优先级

### P0 - 必须完成

1. **基础概念文档**（6篇）
2. **线性回归文档+实验**
3. **决策树文档+实验**
4. **知识生成工具**

### P1 - 建议完成

1. **逻辑回归文档+实验**
2. **随机森林文档**
3. **K-Means文档+实验**

### P2 - 可选

1. **其他算法文档**
2. **前端知识管理界面**
3. **文档版本管理**

---

## 📝 开发日志

### 2026-03-27
- ✅ 完成Phase 2修订计划
- ✅ 明确"知识先行"的开发策略
- ✅ 设计LLM知识生成方案
- 🚧 准备开始知识库内容生成

---

*本文档将持续更新开发进度...*
