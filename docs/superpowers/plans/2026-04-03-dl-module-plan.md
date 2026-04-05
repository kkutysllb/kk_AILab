# Deep Learning Module Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建完整的深度学习模块，包括知识点讲解、知识库、交互实验和结果分析四大功能

**Architecture:** DL 模块遵循 ML 模块的相同架构模式：
- 知识文档：Markdown 文件存储在 `backend/knowledge/dl/`
- 实验模板：JSON 配置在 `backend/config/dl_templates.json`
- 运行服务：`backend/app/services/dl_runner.py`
- API 路由：`backend/app/api/dl.py`
- 前端页面：`frontend/src/pages/dl/index.tsx` → `ModulePage`

**Tech Stack:** PyTorch (神经网络), Python, FastAPI, React, TypeScript

---

## File Structure

```
backend/
├── knowledge/dl/                    # DL 知识文档 (~50+ 篇)
│   ├── 01_基础概念/
│   │   ├── 01_神经网络概述.md
│   │   ├── 02_激活函数.md
│   │   └── 03_反向传播.md
│   ├── 02_基础结构/
│   │   ├── 01_神经元.md
│   │   ├── 02_多层感知机.md
│   │   ├── 03_卷积层.md
│   │   ├── 04_注意力机制.md
│   │   └── 05_残差连接.md
│   ├── 03_损失函数/
│   │   ├── 01_MSE损失.md
│   │   ├── 02_交叉熵损失.md
│   │   └── 03_其他常用损失.md
│   ├── 04_优化器/
│   │   ├── 01_SGD优化器.md
│   │   ├── 02_Adam优化器.md
│   │   └── 03_其他优化器.md
│   ├── 05_经典模型/
│   │   ├── 01_LeNet.md
│   │   ├── 02_AlexNet.md
│   │   ├── 03_VGGNet.md
│   │   └── 04_ResNet.md
│   ├── 06_序列模型/
│   │   ├── 01_RNN基础.md
│   │   ├── 02_LSTM和GRU.md
│   │   └── 03_Seq2Seq.md
│   ├── 07_注意力模型/
│   │   ├── 01_注意力机制详解.md
│   │   ├── 02_Transformer架构.md
│   │   ├── 03_BERT模型.md
│   │   └── 04_GPT模型.md
│   ├── 08_生成模型/
│   │   ├── 01_GAN原理.md
│   │   └── 02_扩散模型DDPM.md
│   └── math/                         # 数学基础
│       ├── 01_矩阵微积分/
│       └── 02_概率与信息论/
├── config/
│   └── dl_templates.json            # DL 实验模板配置 (~22 个模板)
└── app/
    ├── api/
    │   └── dl.py                    # DL API 路由
    └── services/
        └── dl_runner.py             # DL 算法运行服务

frontend/src/
├── pages/dl/index.tsx               # DL 页面入口
└── api/dl/template.ts              # (可选) DL API 调用封装
```

---

## Knowledge Document Topics

### 基础工具 (Basic Tools) - 知识讲解 + 知识库

| 分类 | 文档 |
|------|------|
| 神经元 | 神经元模型、激活函数 |
| 多层感知机 | MLP 结构、表达能力、逼近定理 |
| 卷积 | 卷积运算、池化层、Padding、空洞卷积 |
| 注意力 | Self-Attention、Multi-Head Attention、位置编码 |
| 残差 | Skip Connection、ResNet 设计思想 |
| 损失函数 | MSE、Cross-Entropy、Focal Loss、Contrastive Loss |
| 优化器 | SGD、Momentum、Adam、AdamW、LAMB |

### 模型算法 (Model Algorithms) - 交互实验

| 分类 | 模板 | 模板ID |
|------|------|--------|
| **FNN** | 前馈神经网络 | dl-01 |
| **CNN** | 卷积神经网络 (LeNet/AlexNet) | dl-02 |
| **CNN** | VGGNet | dl-03 |
| **CNN** | ResNet (残差网络) | dl-04 |
| **RNN** | 基础 RNN + BPTT | dl-05 |
| **RNN** | LSTM / GRU | dl-06 |
| **RNN** | Seq2Seq + Attention | dl-07 |
| **Transformer** | Transformer 架构 | dl-08 |
| **Transformer** | BERT 预训练 | dl-09 |
| **Transformer** | GPT 因果语言模型 | dl-10 |
| **GAN** | DCGAN / WGAN | dl-11 |
| **Diffusion** | DDPM 扩散模型 | dl-12 |
| **优化器** | SGD vs Adam 对比 | dl-13 |
| **优化器** | 学习率调度 | dl-14 |
| **正则化** | Dropout / BatchNorm | dl-15 |

---

## Task Decomposition

### Phase 1: Knowledge Documents (知识文档)

#### Task 1: Create DL Knowledge Directory Structure

**Files:**
- Create: `backend/knowledge/dl/00_README.md`
- Create: `backend/knowledge/dl/01_基础概念/`
- Create: `backend/knowledge/dl/02_基础结构/`
- Create: `backend/knowledge/dl/03_损失函数/`
- Create: `backend/knowledge/dl/04_优化器/`
- Create: `backend/knowledge/dl/05_经典模型/`
- Create: `backend/knowledge/dl/06_序列模型/`
- Create: `backend/knowledge/dl/07_注意力模型/`
- Create: `backend/knowledge/dl/08_生成模型/`
- Create: `backend/knowledge/dl/math/`

#### Task 2: Basic Concepts Documents (基础概念)

**Files:**
- Create: `backend/knowledge/dl/01_基础概念/01_神经网络概述.md`
- Create: `backend/knowledge/dl/01_基础概念/02_激活函数.md`
- Create: `backend/knowledge/dl/01_基础概念/03_反向传播与梯度计算.md`
- Create: `backend/knowledge/dl/01_基础概念/04_权重初始化.md`
- Create: `backend/knowledge/dl/01_基础概念/05_梯度消失与爆炸.md`

#### Task 3: Basic Structures Documents (基础结构)

**Files:**
- Create: `backend/knowledge/dl/02_基础结构/01_神经元与感知机.md`
- Create: `backend/knowledge/dl/02_基础结构/02_多层感知机MLP.md`
- Create: `backend/knowledge/dl/02_基础结构/03_卷积神经网络CNN.md`
- Create: `backend/knowledge/dl/02_基础结构/04_池化层与采样.md`
- Create: `backend/knowledge/dl/02_基础结构/05_注意力机制详解.md`
- Create: `backend/knowledge/dl/02_基础结构/06_残差连接与ResNet.md`

#### Task 4: Loss Functions Documents (损失函数)

**Files:**
- Create: `backend/knowledge/dl/03_损失函数/01_均方误差损失MSE.md`
- Create: `backend/knowledge/dl/03_损失函数/02_交叉熵损失Cross-Entropy.md`
- Create: `backend/knowledge/dl/03_损失函数/03_BCE与Softmax.md`
- Create: `backend/knowledge/dl/03_损失函数/04_FocalLoss与平衡损失.md`
- Create: `backend/knowledge/dl/03_损失函数/05_对比损失ContrastiveLoss.md`

#### Task 5: Optimizers Documents (优化器)

**Files:**
- Create: `backend/knowledge/dl/04_优化器/01_梯度下降与SGD.md`
- Create: `backend/knowledge/dl/04_优化器/02_Momentum与Nesterov.md`
- Create: `backend/knowledge/dl/04_优化器/03_Adam优化器.md`
- Create: `backend/knowledge/dl/04_优化器/04_AdamW与权重衰减.md`
- Create: `backend/knowledge/dl/04_优化器/05_LAMB与其他优化器.md`
- Create: `backend/knowledge/dl/04_优化器/06_学习率调度.md`

#### Task 6: Classic Models Documents (经典模型)

**Files:**
- Create: `backend/knowledge/dl/05_经典模型/01_LeNet与MNIST.md`
- Create: `backend/knowledge/dl/05_经典模型/02_AlexNet与ImageNet突破.md`
- Create: `backend/knowledge/dl/05_经典模型/03_VGGNet与网络加深.md`
- Create: `backend/knowledge/dl/05_经典模型/04_GoogLeNet与Inception.md`
- Create: `backend/knowledge/dl/05_经典模型/05_ResNet与残差学习.md`
- Create: `backend/knowledge/dl/05_经典模型/06_DenseNet与密集连接.md`
- Create: `backend/knowledge/dl/05_经典模型/07_EfficientNet与AutoML.md`

#### Task 7: Sequence Models Documents (序列模型)

**Files:**
- Create: `backend/knowledge/dl/06_序列模型/01_RNN循环神经网络.md`
- Create: `backend/knowledge/dl/06_序列模型/02_LSTM长短期记忆网络.md`
- Create: `backend/knowledge/dl/06_序列模型/03_GRU门控循环单元.md`
- Create: `backend/knowledge/dl/06_序列模型/04_Seq2Seq编码器解码器.md`
- Create: `backend/knowledge/dl/06_序列模型/05_束搜索与BLEU评分.md`

#### Task 8: Attention Models Documents (注意力模型)

**Files:**
- Create: `backend/knowledge/dl/07_注意力模型/01_注意力机制详解.md`
- Create: `backend/knowledge/dl/07_注意力模型/02_Self-Attention自注意力.md`
- Create: `backend/knowledge/dl/07_注意力模型/03_Transformer架构详解.md`
- Create: `backend/knowledge/dl/07_注意力模型/04_PositionalEncoding位置编码.md`
- Create: `backend/knowledge/dl/07_注意力模型/05_BERT预训练模型.md`
- Create: `backend/knowledge/dl/07_注意力模型/06_GPT因果语言模型.md`
- Create: `backend/knowledge/dl/07_注意力模型/07_GPT-2与GPT-3规模效应.md`

#### Task 9: Generative Models Documents (生成模型)

**Files:**
- Create: `backend/knowledge/dl/08_生成模型/01_GAN生成对抗网络原理.md`
- Create: `backend/knowledge/dl/08_生成模型/02_DCGAN与WGAN.md`
- Create: `backend/knowledge/dl/08_生成模型/03_Conditional_GAN条件生成.md`
- Create: `backend/knowledge/dl/08_生成模型/04_扩散模型DDPM原理.md`
- Create: `backend/knowledge/dl/08_生成模型/05_DDIM与加速采样.md`
- Create: `backend/knowledge/dl/08_生成模型/06_Stable_Diffusion架构.md`

---

### Phase 2: Experiment Templates & Backend Services

#### Task 10: Create DL Templates Configuration

**Files:**
- Create: `backend/config/dl_templates.json`

Template structure (following ml_templates.json pattern):

```json
{
  "templates": [
    {
      "id": "dl-01",
      "name": "多层感知机 (MLP)",
      "category": "basic",
      "subCategory": "mlp",
      "algorithm": "mlp",
      "purpose": "理解多层感知机结构、前向传播、反向传播原理",
      "dataset": {
        "name": "MNIST",
        "description": "手写数字识别数据集 (28x28灰度图)",
        "source": "torchvision.datasets.MNIST",
        "autoLoad": true,
        "features": ["784维像素值", "10分类标签"]
      },
      "defaultParams": {
        "hidden_dims": [256, 128],
        "activation": "relu",
        "lr": 0.001,
        "epochs": 10,
        "batch_size": 64
      },
      "difficulty": "入门"
    },
    // ... more templates
  ]
}
```

#### Task 11: Create DL Runner Service

**Files:**
- Create: `backend/app/services/dl_runner.py`

Core functions to implement:
- `run_mlp(config)` - 多层感知机
- `run_cnn(config)` - 卷积神经网络
- `run_lstm(config)` - LSTM/GRU
- `run_transformer(config)` - Transformer
- `run_gan(config)` - GAN
- `run_diffusion(config)` - DDPM
- `run_optimizer_comparison(config)` - 优化器对比

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# Example: MLP run
def run_mlp(config: dict) -> dict:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.get('batch_size', 64), shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False)

    # Build MLP model
    hidden_dims = config.get('hidden_dims', [256, 128])
    layers = []
    in_dim = 784
    for h_dim in hidden_dims:
        layers.extend([
            nn.Linear(in_dim, h_dim),
            nn.ReLU()
        ])
        in_dim = h_dim
    layers.append(nn.Linear(in_dim, 10))
    model = nn.Sequential(*layers).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get('lr', 0.001))

    # Train
    for epoch in range(config.get('epochs', 10)):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.view(-1, 784).to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.view(-1, 784).to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = correct / total

    return {
        "metrics": {
            "accuracy": accuracy,
            "final_loss": loss.item()
        },
        "model_info": {
            "total_params": sum(p.numel() for p in model.parameters()),
            "device": str(device)
        }
    }
```

#### Task 12: Create DL API Routes

**Files:**
- Create: `backend/app/api/dl.py`

Following the same pattern as `backend/app/api/ml.py`:
- `GET /dl/templates` - 获取所有模板
- `GET /dl/templates/{template_id}` - 获取单个模板
- `POST /dl/run-template/{template_id}` - 运行模板实验

```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.models.database import get_db
from app.models.db import Experiment, User
from app.core.auth import get_current_user
from app.core.response import success_response
from app.services.dl_runner import run_dl_algorithm
import json
from pathlib import Path
from typing import Optional, Dict, Any

router = APIRouter()
MODULE = "dl"

def load_dl_templates():
    config_path = Path(__file__).parent.parent.parent / "config" / "dl_templates.json"
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

@router.get("/templates")
async def get_templates():
    templates_data = load_dl_templates()
    return success_response(templates_data["templates"])

@router.get("/templates/{template_id}")
async def get_template(template_id: str):
    templates_data = load_dl_templates()
    for t in templates_data.get("templates", []):
        if t.get("id") == template_id:
            return success_response(t)
    raise HTTPException(status_code=404, detail="模板不存在")

@router.post("/run-template/{template_id}")
async def run_template(
    template_id: str,
    params: Optional[Dict[str, Any]] = None,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    templates_data = load_dl_templates()
    template = None
    for t in templates_data.get("templates", []):
        if t.get("id") == template_id:
            template = t
            break
    if not template:
        raise HTTPException(status_code=404, detail="模板不存在")

    exp = Experiment(
        module=MODULE,
        name=template.get("name", f"DL模板实验-{template_id}"),
        description=template.get("description", ""),
        execution_mode=template.get("execution_mode", "python"),
        config={**template.get("config", {}), **(params or {})},
        status="pending",
        owner_id=current_user.id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    # Run the DL algorithm
    result = run_dl_algorithm(template.get("algorithm", ""), params or {})

    exp.status = "done"
    exp.completed_at = datetime.utcnow()
    if result:
        exp.metrics = result.get("metrics")
        exp.config = {**(exp.config or {}), "result": result}
    db.commit()
    db.refresh(exp)

    return success_response(data={
        "id": exp.id,
        "status": exp.status,
        "metrics": exp.metrics,
        "result": result,
    })
```

---

### Phase 3: Frontend Integration

#### Task 13: Create DL API Service

**Files:**
- Create: `frontend/src/api/dl/template.ts`

```typescript
import api from '../';
import type { ExperimentTemplate, ExperimentResult } from '../../types/ml';

export const dlTemplateApi = {
  getTemplates: () => {
    return api.get<{ code: number; data: ExperimentTemplate[] }>('/dl/templates');
  },
  getTemplate: (templateId: string) => {
    return api.get<{ code: number; data: ExperimentTemplate }>(`/dl/templates/${templateId}`);
  },
  runTemplate: (templateId: string, params?: Record<string, any>) => {
    return api.post<{
      experiment_id: string;
      status: string;
      results: ExperimentResult;
    }>(`/dl/run-template/${templateId}`, params);
  },
};
```

#### Task 14: Verify DL Page Integration

**Files:**
- Verify: `frontend/src/pages/dl/index.tsx` (should already exist as ModulePage wrapper)
- Verify: `frontend/src/pages/dl/index.tsx` uses `color="#52c41a"`

The frontend already uses `ModulePage` component for DL, which handles all 4 tabs automatically once the backend API is set up.

---

## Implementation Order

1. **Phase 1 (Tasks 1-9):** Create knowledge documents - this is content-heavy but straightforward
2. **Phase 2 (Tasks 10-12):** Create templates + backend runner + API routes
3. **Phase 3 (Task 13-14):** Frontend integration

**Key dependencies:**
- Tasks 10-12 must complete before Tasks 13-14 can be tested
- Task 14 (frontend) should work automatically once backend is complete
- Knowledge documents (Phase 1) can be done in parallel with Phase 2

---

## Technical Notes

- **PyTorch over TensorFlow**: PyTorch is more commonly used in education/research
- **MNIST/CIFAR-10 as default datasets**: Auto-download via torchvision
- **CPU-friendly defaults**: DL experiments can be slow on CPU, consider smaller models/fewer epochs
- **Model size reporting**: Return total parameter count in results
- **GPU detection**: Use CUDA if available, fallback to CPU

## Verification

After implementation, verify:
1. GET `/api/dl/templates` returns 15+ templates
2. POST `/api/dl/run-template/dl-01` runs MLP and returns accuracy
3. Frontend at `/dl` shows 4 tabs: 知识点讲解, 知识库, 交互实验, 结果分析
4. Clicking "运行实验" in 交互实验 creates an experiment record
5. Running a DL experiment → switch to 结果分析 → select experiment → see metrics
