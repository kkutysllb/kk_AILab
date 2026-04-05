# Few-Shot Learning

## 1. 概述

Few-Shot Learning（少样本学习）是机器学习领域中一种极具挑战性的范式，其核心目标是使模型能够仅通过极少量（通常为1到5个）的标注样本就能快速学习和识别新类别。这一能力的实现与人类的学习方式高度相似——人类往往能够从少数几个示例中抽象出概念的本质特征，从而识别出从未见过的同类事物。

在传统机器学习中，训练一个有效的分类器通常需要成千上万条标注数据。这种数据依赖性不仅带来了高昂的标注成本，更在许多实际场景中构成了根本性的限制：医疗影像中某些罕见病变的样本极为稀少；自动驾驶场景中特殊天气或突发状况的数据难以大量获取；多语言NLP任务中某些低资源语言缺乏足够的语料库。Few-Shot Learning正是为解决这些问题而诞生的。

近年来，随着大型语言模型（LLM）的迅猛发展，Few-Shot Learning的重要性进一步凸显。在Prompt Engineering中，通过精心设计的Few-Shot示例引导模型理解任务意图已成为标准实践；在AI Agent的开发中，Few-Shot Learning能力使智能体能够在动态环境中快速适应新任务。可以说，Few-Shot Learning不仅是机器学习理论的重要组成部分，更是连接传统ML与现代LLM/AI Agent的关键桥梁。

## 2. 基本概念

### 2.1 N-Way K-Shot 分类问题

Few-Shot Learning的标准评估框架是 **N-Way K-Shot** 分类问题：

- **N-Way**：在测试阶段，模型需要从 N 个不同的类别中识别样本
- **K-Shot**：每个类别仅提供 K 个标注样本作为参考（通常 K ≤ 5）

例如，5-Way 1-Shot 表示从5个类别中识别样本，每个类别仅有1个标注样本。这一设定清晰地量化了模型面临的挑战程度。

### 2.2 支持集与查询集

- **支持集（Support Set）**：训练或测试时提供的少量标注样本，模型可以据此"记住"每个类别的特征
- **查询集（Query Set）**：需要模型进行预测的无标签样本，模型根据其与支持集样本的相似性进行分类

### 2.3 元学习（Meta-Learning）范式

Few-Shot Learning的主流方法基于 **元学习** 思想。元学习的核心思想是"学会学习"（Learning to Learn）——模型不在单一任务上训练，而是在多个任务组成的元训练集上学习一种**快速适应新任务的能力**。

形式化地，假设有一个任务分布 $p(T)$，元学习的目标是找到一个模型参数 $\theta$，使得对于从 $p(T)$ 中采样的新任务 $T_i$，模型能够快速地通过少量样本进行微调：

$$\theta^* = \arg\max_\theta \mathbb{E}_{T_i \sim p(T)} [ \mathcal{L}_{T_i}(f_\theta) ]$$

其中 $f_\theta$ 是由 $\theta$ 参数化的模型，$\mathcal{L}_{T_i}$ 是任务 $T_i$ 的损失函数。

### 2.4 迁移学习中的Few-Shot

在深度学习时代，**迁移学习**是实现Few-Shot Learning的另一重要途径。其基本流程是：首先在大规模基础数据集上预训练模型学习通用特征表示，然后在少样本的新任务上进行微调或直接使用预训练特征进行分类。这种方法的关键假设是：所学到的特征具有足够的通用性和可迁移性。

## 3. 核心内容

### 3.1 三种主流方法

#### 3.1.1 基于度量学习的方法（Metric-Based）

度量学习方法的核心思想是：将样本映射到嵌入空间，使相似样本的距离接近，不同类别的样本距离遥远。对于新类别的查询样本，通过计算其与支持集中各类别样本的距离来进行分类。

**Prototypical Networks** 是该类别的经典代表。其核心步骤如下：

1. **原型计算**：对每个类别 $c$，使用支持集样本的嵌入均值作为该类的原型（Prototype）：
$$p_c = \frac{1}{|S_c|} \sum_{(x_i, y_i) \in S_c} f_\phi(x_i)$$
其中 $S_c$ 是类别 $c$ 的支持集，$f_\phi$ 是嵌入函数。

2. **距离度量与分类**：使用欧氏距离（或余弦相似度）计算查询样本 $x$ 与各类原型的距离，通过softmax得到分类概率：
$$P(y=c|x) = \frac{\exp(-d(f_\phi(x), p_c))}{\sum_{c'} \exp(-d(f_\phi(x), p_{c'}))}$$

这种方法的直观理解是：每个类别的少量样本共同"勾勒"出该类在特征空间中的中心位置，查询样本只需找到最近的类别中心。

#### 3.1.2 基于优化/模型无关元学习的方法（Optimization-Based / MAML）

**Model-Agnostic Meta-Learning (MAML)** 是该类别的开创性工作。MAML不学习一个固定的特征表示，而是学习一组**良好的初始化参数**，使得模型能够通过少量梯度步骤快速适应新任务。

MAML的优化目标可以表示为：

$$\theta^* = \arg\min_\theta \sum_{T_i} \mathcal{L}_{T_i}(f_{\theta_i'})$$

其中，更新后的参数 $\theta_i'$ 通过在任务 $T_i$ 的支持集上进行一次或多次梯度下降获得：

$$\theta_i' = \theta - \alpha \nabla_\theta \mathcal{L}_{T_i}(f_\theta)$$

MAML的关键洞察是：我们优化的是模型的**初始参数**，使得从这一点出发，模型能够高效地学习新任务。这就像教育的目标不是教会学生解答特定题目，而是培养学生快速理解新问题的能力。

#### 3.1.3 基于记忆增强的方法（Memory-Augmented）

这类方法通过**外部记忆模块**来弥补少样本情况下的信息不足。Neural Turing Machine (NTM) 和 Memory-Augmented Neural Networks (MANN) 是代表性工作。

其核心思想是：当遇到新样本时，模型将信息写入记忆网络；当需要做决策时，模型从记忆网络中检索相关信息来辅助当前任务。记忆机制使模型能够跨任务累积和利用知识。

### 3.2 大模型时代的Few-Shot Learning

随着GPT系列、Claude、LLaMA等大型语言模型的崛起，Few-Shot Learning在LLM场景中呈现出独特的形式——**In-Context Learning (ICL)**。

在ICL中，模型不需要参数更新，而是通过在Prompt中提供少量输入-输出示例，让模型"理解"任务模式。这种能力可能源于预训练过程中模型学习到的文本模式和推理能力。

ICL的有效性受到多种因素影响：

- **示例数量与排列顺序**：更多的示例通常带来更好的性能，但存在边际效益递减
- **示例的选择与格式**：选择具有代表性的示例、设计清晰的格式至关重要
- **标签的语义信息**：LLM能够利用标签的语义信息，这使得在开放域任务中即使标签无意义也能工作

## 4. 代码示例

以下是一个使用PyTorch实现的Prototypical Networks简化版本：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class EmbeddingNetwork(nn.Module):
    """特征嵌入网络"""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.encoder(x)

class PrototypicalNetwork(nn.Module):
    """Prototypical Networks for Few-Shot Learning"""
    def __init__(self, input_dim, hidden_dim, embedding_dim):
        super().__init__()
        self.embedding = EmbeddingNetwork(input_dim, hidden_dim, embedding_dim)
    
    def get_prototypes(self, support_embeddings, support_labels, num_classes):
        """计算各类别的原型"""
        prototypes = torch.zeros(num_classes, self.embedding.embedding_dim)
        for c in range(num_classes):
            mask = (support_labels == c)
            if mask.sum() > 0:
                prototypes[c] = support_embeddings[mask].mean(dim=0)
        return prototypes
    
    def forward(self, support_x, support_y, query_x, num_classes):
        """
        Args:
            support_x: 支持集特征 [N_support, input_dim]
            support_y: 支持集标签 [N_support]
            query_x: 查询集特征 [N_query, input_dim]
            num_classes: 类别数 N
        Returns:
            query_logits: 查询集的分类logits [N_query, num_classes]
        """
        # 1. 编码支持集和查询集
        support_embeddings = self.embedding(support_x)
        query_embeddings = self.embedding(query_x)
        
        # 2. 计算各类原型
        prototypes = self.get_prototypes(support_embeddings, support_y, num_classes)
        
        # 3. 计算查询样本到各类原型的距离
        distances = torch.cdist(query_embeddings, prototypes, p=2)
        
        # 4. 通过负距离的softmax得到分类概率
        query_logits = -distances
        
        return query_logits

def episodic_training(model, optimizer, episodes, num_classes, support_shot, query_shot):
    """回合训练：一个回合包含一个N-way K-shot任务"""
    model.train()
    total_loss = 0
    total_acc = 0
    
    for episode in range(episodes):
        # 模拟采样一个任务（实际中需要从数据集中正确采样）
        # 这里假设已经准备好了support和query数据
        support_x, support_y = ...  # [N*K, feature_dim], [N*K]
        query_x, query_y = ...      # [Q, feature_dim], [Q]
        
        # 前向传播
        logits = model(support_x, support_y, query_x, num_classes)
        
        # 计算损失（交叉熵）
        loss = F.cross_entropy(logits, query_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        preds = logits.argmax(dim=1)
        acc = (preds == query_y).float().mean()
        
        total_loss += loss.item()
        total_acc += acc.item()
    
    return total_loss / episodes, total_acc / episodes

# Few-Shot推理示例
def few_shot_inference(model, support_x, support_y, query_x, num_classes):
    """在新任务上进行Few-Shot推断"""
    model.eval()
    with torch.no_grad():
        logits = model(support_x, support_y, query_x, num_classes)
        predictions = logits.argmax(dim=1)
    return predictions
```

以下是基于OpenAI API的Few-Shot Prompt示例：

```python
from openai import OpenAI

client = OpenAI(api_key="your-api-key")

def few_shot_classification(text_to_classify):
    """使用Few-Shot Prompt进行文本分类"""
    
    prompt = """请根据以下示例，将用户输入的文本分类为'正面'、'负面'或'中性'。

示例1：
输入：这家餐厅的服务态度非常好，菜品也很美味
分类：正面

示例2：
输入：等了整整两个小时菜才上，味道还很一般
分类：负面

示例3：
输入：今天天气晴朗，适合外出活动
分类：中性

现在请对以下文本进行分类：
输入：{text}
分类：""".format(text=text_to_classify)
    
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    
    return response.choices[0].message.content.strip()

# 使用示例
result = few_shot_classification("这部电影剧情拖沓，毫无亮点")
print(f"分类结果：{result}")  # 输出：负面
```

## 5. 实际应用

Few-Shot Learning在众多实际场景中发挥着重要作用：

**医疗诊断与医学影像分析**：在医学领域，许多疾病（尤其是罕见病）的影像数据极为稀缺。Few-Shot Learning使AI系统能够从极少的病例样本中学习诊断能力。例如，在X光或CT影像中检测罕见病变，传统深度学习需要数千张标注图像，而Few-Shot方法可以显著降低这一需求，同时保持可接受的诊断准确率。

**自然语言处理任务适配**：大型语言模型通过Few-Shot Prompt可以快速适配各类NLP任务，包括情感分析、实体识别、文本摘要、问答系统等。这使得无需为每个任务进行完整的模型微调，就能实现高性能的任务执行，大大降低了AI系统的开发和部署成本。

**推荐系统的冷启动问题**：当新用户注册或新商品上架时，系统缺乏历史交互数据。Few-Shot Learning可以帮助系统仅根据用户或商品的少量信息（如基本信息、初始行为）快速构建初步的用户/物品表示，从而缓解冷启动困境。

**自动驾驶的罕见场景处理**：自动驾驶系统需要应对各种复杂的交通场景，但某些危险场景（如交通事故、极端天气）的真实数据极其稀少。通过Few-Shot Learning，系统可以学习从少量合成或仿真数据中提取关键特征，增强对罕见场景的识别和应对能力。

**AI Agent的动态任务适应**：在AI Agent开发中，智能体经常面临需要快速学习新技能或适应新环境的场景。Few-Shot Learning能力使Agent能够通过观察少量演示或接收少量指令即可习得新任务，这对于构建通用人工智能系统至关重要。

## 6. 小结

Few-Shot Learning作为机器学习领域的重要研究方向，通过使模型具备"从少量样本中快速学习"的能力，极大地拓展了AI技术的应用边界。本文档系统介绍了以下核心要点：

1. **问题定义**：N-Way K-Shot分类框架清晰量化了Few-Shot Learning的挑战，区分了支持集与查询集的不同作用。

2. **方法体系**：主流方法包括基于度量学习的方法（如Prototypical Networks）、基于优化的方法（如MAML）和基于记忆增强的方法，它们从不同角度解决了Few-Shot学习问题。

3. **大模型融合**：在LLM/AI Agent时代，Few-Shot Learning与In-Context Learning深度融合，成为Prompt Engineering的核心技术之一。

4. **实践要点**：有效的Few-Shot Learning需要精心设计特征表示、选择合适的度量方式，并在元训练阶段模拟真实的Few-Shot场景。

随着模型规模和训练技术的持续进步，Few-Shot Learning将继续发展，为构建更加通用、高效的人工智能系统提供关键技术支撑。对于从业者而言，理解并掌握Few-Shot Learning的原理与实践，将有助于在数据稀缺的现实场景中有效部署AI解决方案。