# 束搜索与BLEU评分

---

## 1. 概述

在序列生成任务（如机器翻译、文本生成）中，我们需要在给定输入序列的情况下，从所有可能的输出序列中选择"最佳"的序列。这涉及到两个核心问题：

1. **如何找到最佳序列**：解码策略（Greedy Search、Beam Search）
2. **如何评估生成质量**：评估指标（BLEU、ROUGE、METEOR 等）

本章将详细介绍束搜索（Beam Search）算法和 BLEU 评分的基本原理、实现方法及其局限性。

---

## 2. Greedy Decoding 的局限性

### 2.1 Greedy Search 的工作原理

Greedy Decoding（贪心解码）在每个时间步选择概率最高的词：

$$
\hat{y}_t = \arg\max_{y_t} P(y_t | y_{<t}, x)
$$

```python
def greedy_decode(model, src, max_len, start_token, end_token, device):
    """贪心解码"""
    model.eval()
    with torch.no_grad():
        # 编码源序列
        _, hidden, cell = model.encoder(src)

        # 第一个输入是开始 token
        decoder_input = torch.tensor([start_token]).to(device)
        generated = [start_token]

        for _ in range(max_len):
            output, hidden, cell = model.decoder(decoder_input, hidden, cell)

            # 选择概率最高的 token
            pred_token = output.argmax(1).item()

            if pred_token == end_token:
                break

            generated.append(pred_token)
            decoder_input = torch.tensor([pred_token]).to(device)

        return generated
```

### 2.2 Greedy Search 的问题

Greedy Search 的核心问题是**局部最优不等于全局最优**：

```
示例：机器翻译任务

输入: "The cat is sitting on the mat"

Greedy 解码:
  Step 1: "猫" (p=0.9) ✓ 正确
  Step 2: "在" (p=0.95) ✓ 正确
  Step 3: "坐" (p=0.6) ✗ 错误！应该是"坐在"
  Step 4: "垫子" (p=0.7) ✓
  Result: "猫 在 坐 垫子" ❌ 语义不通

更好的序列:
  "猫" (p=0.9) → "在" (p=0.95) → "桌子" (p=0.4) → "上" (p=0.98) → "垫子" (p=0.6)
  Result: "猫 在 桌子 上 垫子" ✓ 自然流畅

问题: Greedy 在 Step 3 选择"坐"(0.6) 而非"桌子"(0.4)，
      导致后续所有可能的序列都被错过了
```

这个例子说明：**当前步的最佳选择可能导致未来步的错误**。

### 2.3 Exhaustive Search 的不可行性

理论上可以枚举所有可能的序列并选择最佳的，但这在计算上是不可行的。对于词汇表大小为 $V=10000$、序列长度为 $T=20$ 的情况，搜索空间是 $V^T = 10000^{20}$，这是一个天文数字。

---

## 3. Beam Search 算法

### 3.1 Beam Search 核心思想

Beam Search 是 Greedy Search 和 Exhaustive Search 之间的折中方案。它在每个时间步保留 $k$ 个最可能的候选序列，其中 $k$ 被称为 **beam width**（束宽）。

```
Beam Search 示意图 (k=3)：

时间步 1：                      时间步 2：
┌─────────────────┐            ┌─────────────────┐
│ "猫"    p=0.30  │ ──┐        │ "猫 在"   p=0.20 │
│ "狗"    p=0.25  │   │        │ "猫 坐"   p=0.18 │
│ "桌子"  p=0.15  │   │        │ "狗 在"   p=0.15 │
│ "椅子"  p=0.10  │   │        │ "桌子 上" p=0.12 │
│ ...             │   │        │ ...             │
└─────────────────┘   │        └─────────────────┘
                      │
        ┌─────────────┼─────────────┐
        │ 保留 top-3  │             │
        └─────────────┴─────────────┘

时间步 3：
┌─────────────────┐
│ "猫 在 桌子" p=0.16 ✓
│ "猫 坐 垫子" p=0.14 ✓
│ "狗 在 房间" p=0.12 ✓
│ ...             │
└─────────────────┘
```

### 3.2 Beam Search 算法步骤

**算法流程：**

1. **初始化**：从开始 token 出发，保留 top-$k$ 个初始候选
2. **扩展**：对每个候选序列，生成所有可能的下一个词
3. **评分**：计算累积对数概率 $\log P(y_1, ..., y_t | x) = \sum_{i=1}^t \log P(y_i | y_{<i}, x)$
4. **剪枝**：从所有候选中选择 top-$k$ 个
5. **终止**：当所有候选都以 end token 结尾，或达到最大长度

**为什么使用对数概率？**
- 概率连乘会变得非常小，导致数值下溢
- $\log(a \cdot b) = \log a + \log b$，使用对数可以避免连乘
- 对数概率的加法在数值上更稳定

### 3.3 Beam Search 代码实现

```python
def beam_search(model, src, max_len, start_token, end_token, device, beam_width=5, length_penalty=0.6):
    """
    Beam Search 解码

    Args:
        model: Seq2Seq 模型
        src: 源序列 (1, src_len)
        start_token: 开始 token 的 ID
        end_token: 结束 token 的 ID
        beam_width: 束宽 k
        length_penalty: 长度惩罚因子（惩罚过短序列）
    """
    model.eval()

    with torch.no_grad():
        # 编码
        _, encoder_hidden, encoder_cell = model.encoder(src)

        # 初始化：每个 beam 包含 (序列, 累积对数概率, hidden, cell)
        # 从 start_token 开始
        beams = [
            (
                torch.tensor([start_token]).to(device),
                0.0,
                encoder_hidden,
                encoder_cell
            )
        ]

        completed_sequences = []
        num_layers = encoder_hidden.size(0)
        hidden_dim = encoder_hidden.size(-1)

        for step in range(max_len):
            all_candidates = []

            for seq, score, hidden, cell in beams:
                # 如果当前序列已经以 end_token 结尾，加入已完成序列
                if seq[-1].item() == end_token:
                    # 应用长度惩罚
                    length = len(seq) - 1  # 不计 start_token
                    penalized_score = score / (length ** length_penalty)
                    completed_sequences.append((seq, penalized_score))
                    continue

                # 解码一步
                decoder_input = seq[-1].unsqueeze(0)
                output, new_hidden, new_cell = model.decoder(decoder_input, hidden, cell)

                # 转换为对数概率
                log_probs = torch.log_softmax(output.squeeze(1), dim=-1)

                # 获取 top-k 候选
                topk_log_probs, topk_ids = log_probs.topk(beam_width)

                for i in range(beam_width):
                    new_seq = torch.cat([seq, topk_ids[0, i:i+1].unsqueeze(0)], dim=0)
                    new_score = score + topk_log_probs[0, i].item()

                    all_candidates.append((
                        new_seq,
                        new_score,
                        new_hidden.clone(),
                        new_cell.clone()
                    ))

            # 按累积分数排序，选择 top-k
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beams = all_candidates[:beam_width]

            # 如果所有 beam 都完成，停止
            if not beams:
                break

        # 合并完成的序列和未完成的序列
        for seq, score in beams:
            length = len(seq) - 1
            penalized_score = score / (length ** length_penalty)
            completed_sequences.append((seq, penalized_score))

        # 按分数排序，返回最佳序列
        completed_sequences.sort(key=lambda x: x[1], reverse=True)

        return completed_sequences[0][0]

# 使用示例
src = torch.randint(0, 10000, (1, 30)).to(device)
best_sequence = beam_search(
    model, src, max_len=50,
    start_token=0, end_token=1,
    device=device, beam_width=5
)
print(f"生成的序列: {best_sequence}")
```

### 3.4 长度惩罚

Beam Search 倾向于生成过短的序列，因为短序列的累积对数概率通常比长序列更高（概率小于1，连乘次数越多积越小）。

**长度惩罚**（Length Penalty）通过除以序列长度的幂来平衡：

$$
\text{score}_{penalized} = \frac{\log P}{L^\alpha}
$$

其中 $L$ 是序列长度，$\alpha$ 是惩罚因子（通常为 0.6-0.7）。

---

## 4. BLEU 评分

### 4.1 BLEU 概述

BLEU（Bilingual Evaluation Understudy）是一种用于评估机器翻译质量的指标，由 IBM 在 2002 年提出。BLEU 通过比较候选译文和参考译文中 n-gram 的重叠程度来评估翻译质量。

BLEU 的核心思想是：**好的翻译应该在 n-gram 级别与参考译文有高度重叠**。

### 4.2 BLEU 公式

BLEU 的基本公式是 **N-gram 精确度**（Modified N-gram Precision）：

$$
\text{BLEU} = \text{BP} \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)
$$

其中：
- $p_n$ 是 n-gram 精确度（通常 N=4）
- $w_n = \frac{1}{N}$ 是各 n-gram 的权重（均匀权重）
- $\text{BP}$ 是**简短惩罚**（Brevity Penalty）

**简短惩罚（Brevity Penalty）：**

$$
\text{BP} = \begin{cases}
1 & \text{if } c > r \\
e^{(1 - r/c)} & \text{if } c \leq r
\end{cases}
$$

其中 $c$ 是候选译文的长度，$r$ 是参考译文的长度。

### 4.3 Modified N-gram Precision

传统的 n-gram 精确度存在一个问题：候选译文中的重复词会导致精确度虚高。

**示例：**

```
候选: "the the the the the the"
参考: "The cat is on the mat"

传统精确度: 6个 "the" / 6个词 = 100% ❌ 虚高！

修正后的精确度:
  "the" 出现 6 次，在参考中出现 2 次 → 计数 2
  精确度 = 2 / 6 = 33.3% ✓ 合理
```

**Modified N-gram Precision 计算步骤：**

1. 对候选译文中的每个 n-gram，统计其在参考译文中出现的最大次数
2. 对每个 n-gram，取候选中的次数和参考中最大次数的最小值
3. 累加所有 n-gram 的计数，除以候选译文中所有 n-gram 的总数

```python
import numpy as np
from collections import Counter

def modified_ngram_precision(candidate, reference, n):
    """
    计算修正后的 n-gram 精确度

    Args:
        candidate: 候选译文的词列表
        reference: 参考译文的词列表
        n: n-gram 的 n 值
    """
    # 生成 n-gram
    def get_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    candidate_ngrams = Counter(get_ngrams(candidate, n))
    reference_ngrams = Counter(get_ngrams(reference, n))

    # 对每个 candidate n-gram，取其在 reference 中出现的最大次数
    clipped_counter = {}
    for ngram, count in candidate_ngrams.items():
        clipped_counter[ngram] = min(count, reference_ngrams.get(ngram, 0))

    # 计算精确度
    if len(candidate_ngrams) == 0:
        return 0.0

    clipped_sum = sum(clipped_counter.values())
    total_count = sum(candidate_ngrams.values())

    return clipped_sum / total_count if total_count > 0 else 0.0

def bleu_score(candidate, reference, max_n=4, weights=None):
    """
    计算 BLEU 分数

    Args:
        candidate: 候选译文的词列表
        reference: 参考译文的词列表
        max_n: 最大的 n-gram 阶数
        weights: 各阶 n-gram 的权重列表
    """
    if weights is None:
        weights = [1 / max_n] * max_n

    # 计算各阶 n-gram 精确度
    precisions = []
    for n in range(1, max_n + 1):
        p_n = modified_ngram_precision(candidate, reference, n)
        precisions.append(p_n)

    # 处理零精确度情况
    if any(p == 0 for p in precisions):
        return 0.0

    # 计算几何平均精确度
    log_precisions = [np.log(p) for p in precisions]
    avg_log_precision = sum(w * lp for w, lp in zip(weights, log_precisions))

    # 计算简短惩罚
    c = len(candidate)
    r = len(reference)

    if c > r:
        bp = 1.0
    else:
        bp = np.exp(1 - r / c)

    # 计算 BLEU
    bleu = bp * np.exp(avg_log_precision)

    return bleu

# 示例
candidate = ["The", "cat", "is", "on", "the", "mat"]
reference = ["The", "cat", "is", "on", "the", "mat"]

score = bleu_score(candidate, reference)
print(f"BLEU score: {score:.4f}")  # 应该是 1.0 (完全匹配)

# 示例2：部分匹配
candidate2 = ["The", "cat", "sat", "on", "the", "mat"]
score2 = bleu_score(candidate2, reference)
print(f"BLEU score (partial): {score2:.4f}")
```

---

## 5. BLEU 的 n-gram 示例

### 5.1 不同阶数的 n-gram

```
句子: "The cat is on the mat"

1-gram (unigram): "The", "cat", "is", "on", "the", "mat"
2-gram (bigram):  "The cat", "cat is", "is on", "on the", "the mat"
3-gram (trigram): "The cat is", "cat is on", "is on the", "on the mat"
4-gram (4-gram):  "The cat is on", "cat is on the", "is on the mat"
```

### 5.2 BLEU 计算实例

```python
# 详细 BLEU 计算示例

candidate = ["It", "is", "a", "guide", "to", "action", "which"]
reference = ["It", "is", "a", "guide", "to", "action", "which", "that"]

print("Candidate:", " ".join(candidate))
print("Reference:", " ".join(reference))

# 1-gram precision
p1 = modified_ngram_precision(candidate, reference, 1)
print(f"\n1-gram precision: {p1:.4f}")

# 2-gram precision
p2 = modified_ngram_precision(candidate, reference, 2)
print(f"2-gram precision: {p2:.4f}")

# BLEU with N=2
bleu = bleu_score(candidate, reference, max_n=2)
print(f"\nBLEU-2: {bleu:.4f}")

# BLEU with N=4
bleu4 = bleu_score(candidate, reference, max_n=4)
print(f"BLEU-4: {bleu4:.4f}")
```

---

## 6. BLEU 的局限性

### 6.1 BLEU 的问题

| 问题 | 说明 |
|------|------|
| **语义敏感性** | BLEU 只关注 n-gram 重叠，不理解语义。可能拒绝语义正确但措辞不同的翻译。 |
| **短句偏见** | 短译文可能获得较高的 BLEU 分数，因为匹配概率更高。 |
| **缺乏流畅性评估** | 即使生成的句子不流畅，只要 n-gram 重叠度高，分数也会高。 |
| **只看参考译文** | BLEU 假设只有一个"正确"翻译，忽略了翻译的多样性。 |

### 6.2 BLEU 的替代指标

| 指标 | 说明 |
|------|------|
| **ROUGE** | 主要用于文本摘要，评估召回率 |
| **METEOR** | 考虑词干匹配、同义词等，比 BLEU 更接近人类评估 |
| **CIDEr** | 专门用于图像描述，基于 TF-IDF 加权 |
| **BERTScore** | 基于预训练语言模型，评估语义相似度 |

### 6.3 实际应用中的建议

```python
# 实际应用中通常使用多个评估指标

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# NLTK 的 BLEU 实现
def evaluate_translation(candidate, references):
    """
    使用多个指标评估翻译

    Args:
        candidate: 候选译文
        references: 参考译文列表（通常有多个）
    """
    # BLEU
    smoothing = SmoothingFunction().method1
    bleu = sentence_bleu(references, candidate, smoothing_function=smoothing)

    # 还可以添加其他评估指标...

    return {
        'bleu': bleu,
        # 'rouge': rouge_score(candidate, references),
        # 'meteor': meteor_score(candidate, references),
    }
```

---

## 7. 小结

**束搜索（Beam Search）：**
- 在 Greedy Search 和 Exhaustive Search 之间取得平衡
- 通过维护 $k$ 个最佳候选序列，避免陷入局部最优
- 使用对数概率避免数值下溢
- 长度惩罚解决短序列偏好问题

**BLEU 评分：**
- 通过 n-gram 重叠度评估序列生成质量
- 简短惩罚（BP）防止系统倾向于生成过短序列
- 计算公式：$\text{BLEU} = \text{BP} \cdot \exp(\sum w_n \log p_n)$
- 优点：计算高效、与人类判断有一定相关性
- 缺点：不理解语义、对措辞变化敏感

在实际应用中，通常会结合使用多种评估指标来全面评估生成序列的质量。
