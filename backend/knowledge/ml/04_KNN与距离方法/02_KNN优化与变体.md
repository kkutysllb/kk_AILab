# KNN 优化与变体：机器学习知识文档

## 目录
1. [暴力搜索的复杂度问题](#1-暴力搜索的复杂度问题)
2. [KD 树（K-Dimensional Tree）](#2-kd-树k-dimensional-tree)
3. [Ball 树](#3-ball-树)
4. [近似最近邻（ANN）](#4-近似最近邻ann)
5. [半径近邻（Radius Neighbors）](#5-半径近邻radius-neighbors)
6. [距离加权 KNN 的数学推导](#6-距离加权-knn-的数学推导)
7. [在推荐系统中的应用（协同过滤）](#7-在推荐系统中的应用协同过滤)
8. [Python 实现](#8-python-实现)

---

## 1. 暴力搜索的复杂度问题

### 1.1 暴力搜索算法

K近邻（K-Nearest Neighbors, KNN）的基本思想是：对于给定的查询点 $\mathbf{q}$，在训练集中找到距离 $\mathbf{q}$ 最近的 $K$ 个点，并通过这 $K$ 个点的标签进行投票来决定 $\mathbf{q}$ 的类别或通过平均值预测其数值。

**距离度量**：通常使用欧氏距离
$$d(\mathbf{x}, \mathbf{y}) = \|\mathbf{x} - \mathbf{y}\|_2 = \sqrt{\sum_{i=1}^{d}(x_i - y_i)^2}$$

### 1.2 时间复杂度分析

| 操作 | 时间复杂度 | 说明 |
|------|-----------|------|
| 单次查询 | $O(nd)$ | $n$：样本数，$d$：特征维度 |
| $K$ 个近邻排序 | $O(n \log n)$ 或 $O(n)$ | 使用堆排序或部分排序 |
| 构建索引 | $O(1)$ | 无需预处理 |

**总查询复杂度**：
$$T_{\text{brute}}(n, d) = O(nd)$$

### 1.3 维度灾难

随着维度 $d$ 增加，暴力搜索的效率急剧下降：

$$\text{相对查询面积}} \propto \frac{1}{d}$$

在高维空间中：
- 所有点之间的距离趋于相近（距离方差减小）
- "距离"的概念失去区分度
- 查询效率不再随维度对数化

---

## 2. KD 树（K-Dimensional Tree）

### 2.1 基本思想

KD树是一种对 $d$ 维空间中的点进行划分的二叉树结构，通过递归地沿某个维度划分空间，将点集合组织成便于快速查询的结构。

### 2.2 构建过程

**算法：KD树构建**

```
输入：点集 P = {p₁, p₂, ..., pₙ}，当前深度 depth
输出：KD树节点

1. 如果 |P| = 0，返回空
2. 如果 |P| = 1，创建叶子节点
3. 选择划分维度：
   split_dim = depth mod d
4. 选择划分点（中位数）：
   p_star = median(P, split_dim)
5. 创建节点 node，node.point = p_star
6. 递归构建左子树：
   P_left = {p ∈ P | p[split_dim] < p_star[split_dim]}
   node.left = build_kdtree(P_left, depth + 1)
7. 递归构建右子树：
   P_right = {p ∈ P | p[split_dim] ≥ p_star[split_dim]}
   node.right = build_kdtree(P_right, depth + 1)
8. 返回 node
```

**时间复杂度分析**：

| 操作 | 时间复杂度 |
|------|-----------|
| 划分维度选择 | $O(1)$ |
| 中位数查找 | $O(n)$ |
| 递归构建 | $2T(n/2) + O(n)$ |

使用线性时间选择算法（中位数）：

$$T(n) = T(n/2) + O(n) = O(n)$$

因此，总构建时间：
$$\boxed{T_{\text{build}}(n) = O(n \log n)}$$

### 2.3 查询过程（回溯搜索）

**算法：KNN查询**

```
输入：KD树根节点，查询点 q，目标近邻数 K
输出：K个最近邻

1. 初始化优先队列 best_list（按距离从小到大排序）
2. 从根节点开始，沿着树的路径下降到叶子节点
3. 将路径上的所有点加入 best_list
4. 回溯搜索：
   while 栈不为空：
       node = 栈弹出
       计算查询点到 node.point 的距离 dist
       更新 best_list
       
       // 计算到超平面的距离，决定是否搜索另一侧
       plane_dist = |q[split_dim] - node.point[split_dim]|
       
       // 剪枝条件
       if best_list.size < K OR plane_dist < best_list.max_distance:
           if plane_dist < best_list.max_distance:
               // 搜索平面另一侧的子树
               search subtree opposite to q
```

### 2.4 时间复杂度分析

**最优情况**（低维空间，均匀分布）：
$$T_{\text{query}}^{\text{avg}}(n, d) = O(\log n)$$

**最坏情况**（高维或数据分布不均）：
$$T_{\text{query}}^{\text{worst}}(n, d) = O(n)$$

### 2.5 高维失效问题

KD树在高维（$d > 20$）情况下性能退化严重，原因：

1. **树的深度增加**：维度越高，树的深度接近 $O(n)$
2. **剪枝效率降低**：需要搜索的分支增加
3. **维度灾难**：空间划分效果减弱

$$\text{查询效率}} \approx O(n^{1 - 1/d}) \xrightarrow{d \to \infty} O(n)$$

---

## 3. Ball 树

### 3.1 基本思想

Ball树通过使用超球体（而非KD树的超矩形）来划分空间，每个节点对应一个包含其子集所有点的最小超球体。

### 3.2 与KD树的对比

| 特性 | KD树 | Ball树 |
|------|------|--------|
| 划分形状 | 超矩形（axis-aligned hyper-rectangle） | 超球体（hypersphere） |
| 维度选择 | 固定维度循环 | 通常选择最大方差维度 |
| 高维表现 | 差（$d > 20$） | 相对较好 |
| 边界复杂度 | 简单 | 复杂 |
| 距离计算 | 只需比较单个维度 | 需要计算球心距离 |

### 3.3 Ball树构建算法

```
输入：点集 P，节点容量阈值 m
输出：Ball树节点

1. 如果 |P| ≤ m：
   创建叶子节点，包含所有点
   返回 node

2. 选择划分中心：
   centroid = mean(P)
   
3. 选择划分维度（最大方差方向）：
   split_dim = argmax var(P[:, dim])
   
4. 沿垂直于 split_dim 的超平面划分：
   - 选择距离 centroid 最远的点 a
   - 选择距离 a 最远的点 b
   - 将 P 中所有点分配给 a 或 b（距离更近者）
   
5. 创建节点：
   node.center = centroid
   node.radius = max_distance(centroid, P)
   node.left = build_balltree(P_a)
   node.right = build_balltree(P_b)
```

### 3.4 查询过程

**下界距离计算**：

对于查询点 $\mathbf{q}$ 和球节点 $B$（球心 $\mathbf{c}$，半径 $r$）：

$$d_{\text{lower}}(\mathbf{q}, B) = \max(0, \|\mathbf{q} - \mathbf{c}\| - r)$$

这个下界用于剪枝：如果下界距离已经大于当前第 $K$ 远距离，则无需搜索该子树。

### 3.5 时间复杂度

| 操作 | 时间复杂度 |
|------|-----------|
| 构建 | $O(n \log n)$ |
| 查询（平均） | $O(c \cdot \log n)$ |
| 查询（最坏） | $O(n)$ |

其中 $c$ 是访问的节点数，在低维时接近常数。

### 3.6 高维优势

Ball树在高维空间的性能优于KD树，因为：

- 球形边界更紧凑，减少了需要访问的无效区域
- 划分基于数据分布而非固定维度
- 可以使用更好的剪枝策略

---

## 4. 近似最近邻（ANN）

### 4.1 思想背景

在高维空间中（$d > 100$），精确的最近邻搜索变得不可行（复杂度接近 $O(n)$）。近似最近邻（Approximate Nearest Neighbor, ANN）通过允许一定的误差来换取显著的性能提升。

**精度-速度权衡**：
$$\text{Speedup} \propto \frac{1}{\epsilon^d}$$
其中 $\epsilon$ 是允许的近似误差。

### 4.2 局部敏感哈希（LSH）

#### 4.2.1 基本原理

LSH的核心思想：将相似的点哈希到相同的桶中。

**$L_p$ 范数空间中的LSH**：

对于欧氏距离，使用随机超平面哈希：

$$h(\mathbf{v}) = \left\lfloor \frac{\mathbf{a} \cdot \mathbf{v} + b}{w} \right\rfloor$$

其中：
- $\mathbf{a}$：$d$ 维随机向量，元素服从正态分布 $N(0,1)$
- $b$：均匀分布的随机偏移量 $[0, w)$
- $w$：桶宽参数

**性质**：对于两个点 $\mathbf{p}$ 和 $\mathbf{q}$，
$$P[h(\mathbf{p}) = h(\mathbf{q})] \approx f(\|\mathbf{p} - \mathbf{q}\|)$$

#### 4.2.2 多哈希表增强

为提高召回率，使用 $L$ 个哈希函数组成哈希表族：

```
查询过程：
1. 计算 q 的 L 个哈希值
2. 检索所有对应桶中的点
3. 返回桶中所有点（可能重复）
4. 对结果进行精确距离排序
5. 返回前 K 个
```

**参数选择**：
- $L$：哈希表数量（召回率 ↑，内存 ↑）
- $k$：每个哈希函数使用的投影数（精度 ↑，查询时间 ↑）

### 4.3 常用ANN工具

#### 4.3.1 FAISS（Facebook AI Similarity Search）

**核心算法**：

1. **IVF（Inverted File Index）**：倒排索引
   - 先用聚类（如K-means）将空间划分为 $n_{clusters}$ 个区域
   - 每个区域维护其包含的点的列表
   - 查询时只搜索最近的几个区域

2. **PQ（Product Quantization）**：乘积量化
   - 将高维向量分割成 $m$ 个子向量
   - 对每个子空间独立进行K-means聚类（$k^*$ 个簇）
   - 用簇中心ID近似表示原始向量
   - 存储空间从 $nd$ 降到 $n \cdot m \cdot \log_2(k^*)$ bits

**复杂度**：
$$T_{\text{FAISS}} = O(\underbrace{n_{\text{probe}} \cdot k}_{\text{搜索候选区域}} + \underbrace{n_{candidate} \cdot m}_{\text{距离计算}})$$

#### 4.3.2 Annoy（Approximate Nearest Neighbors Oh Yeah）

**核心思想**：使用二叉树森林进行空间划分

```
构建过程：
1. 随机选择两个点 a, b
2. 找到所有点中垂直于 (a, b) 连线的最大投影距离点
3. 以该投影线为界划分空间
4. 递归划分，直到叶子节点包含 ≤ 叶大小 个点
5. 重复构建多棵树形成森林
```

**特点**：
- 静态索引构建，可持久化到磁盘
- 适合内存受限场景
- Trees数量越多，精度越高

#### 4.3.3 其他工具对比

| 工具 | 核心算法 | 适用场景 | 优点 | 缺点 |
|------|---------|---------|------|------|
| FAISS | IVF+PQ | 超大规模向量 | 工业级性能 | 复杂调参 |
| Annoy | 随机森林 | 磁盘持久化 | 轻量、易用 | 精度一般 |
| ScaNN | anisotropic PQ | 高精度需求 | 业界领先精度 | 闭源 |
| HNSW | 图索引 | 综合场景 | 极佳性能 | 内存占用高 |

---

## 5. 半径近邻（Radius Neighbors）

### 5.1 定义

半径近邻是一种变体，定义为在给定半径 $r$ 内的所有近邻：

$$\mathcal{N}_r(\mathbf{q}) = \{\mathbf{x}_i \in \mathcal{D} \mid d(\mathbf{x}_i, \mathbf{q}) \leq r\}$$

### 5.2 决策函数

**分类**：
$$\hat{y} = \text{mode}\{y_i \mid \mathbf{x}_i \in \mathcal{N}_r(\mathbf{q})\}$$

如果 $\mathcal{N}_r(\mathbf{q}) = \emptyset$，则返回 `None` 或默认类别。

**回归**：
$$\hat{y} = \frac{1}{|\mathcal{N}_r(\mathbf{q})|} \sum_{\mathbf{x}_i \in \mathcal{N}_r(\mathbf{q})} y_i$$

### 5.3 与KNN的关系

| 特性 | KNN | Radius Neighbors |
|------|-----|------------------|
| 近邻数量 | 固定 $K$ | 可变（取决于数据分布） |
| 决策边界 | 自适应 | 固定半径 |
| 稀疏区域敏感度 | 低 | 高 |
| 异常值处理 | 依赖 $K$ | 依赖 $r$ |

### 5.4 参数选择

**半径 $r$ 的选择**：

1. **数据驱动方法**：基于训练集的距离分布
   $$r = \bar{d} + k \cdot \sigma_d$$
   其中 $\bar{d}$ 是平均近邻距离，$\sigma_d$ 是标准差

2. **交叉验证**：在验证集上优化 $r$

---

## 6. 距离加权 KNN 的数学推导

### 6.1 问题背景

标准KNN对所有近邻使用相同的权重，可能导致噪声影响。距离加权KNN通过距离的倒数作为权重来缓解这个问题。

### 6.2 距离反比加权

**权重定义**：
$$w_i = \frac{1}{d(\mathbf{x}_i, \mathbf{q})^p}$$

其中 $p$ 是权重指数，通常 $p = 2$ 或 $p$ 通过交叉验证选择。

### 6.3 加权投票（分类）

**加权投票公式**：
$$\hat{y} = \arg\max_{c \in \mathcal{C}} \sum_{\mathbf{x}_i \in \mathcal{N}_K(\mathbf{q})} w_i \cdot \mathbb{1}[y_i = c]$$

其中 $\mathbb{1}[\cdot]$ 是指示函数。

**归一化形式**：
$$\hat{P}(y = c \mid \mathbf{q}) = \frac{\sum_{\mathbf{x}_i \in \mathcal{N}_K(\mathbf{q})} w_i \cdot \mathbb{1}[y_i = c]}{\sum_{\mathbf{x}_i \in \mathcal{N}_K(\mathbf{q})} w_i}$$

### 6.4 加权平均（回归）

**预测值**：
$$\hat{y} = \frac{\sum_{i=1}^{K} w_i \cdot y_i}{\sum_{i=1}^{K} w_i} = \frac{\sum_{i=1}^{K} \frac{y_i}{d_i^p}}{\sum_{i=1}^{K} \frac{1}{d_i^p}}$$

### 6.5 核平滑加权

更一般地，使用核函数进行加权：

$$w_i = K\left(\frac{d(\mathbf{x}_i, \mathbf{q})}{h}\right)$$

常见核函数：

| 核函数 | 公式 | 带宽参数 |
|--------|------|---------|
| 均匀核 | $K(u) = 0.5$ if $|u| \leq 1$ | $h$ |
| 三角核 | $K(u) = (1 - |u|)$ if $|u| \leq 1$ | $h$ |
| Epanechnikov | $K(u) = 0.75(1-u^2)$ if $|u| \leq 1$ | $h$ |
| 高斯核 | $K(u) = \frac{1}{\sqrt{2\pi}} e^{-\frac{1}{2}u^2}$ | $\sigma$ |

### 6.6 理论性质

**一致性证明（回归情形）**：

设真实函数 $f(\mathbf{x}) = E[Y \mid X = \mathbf{x}]$，则距离加权KNN估计为：

$$\hat{f}_n(\mathbf{q}) = \frac{\sum_{i=1}^{n} K\left(\frac{d(\mathbf{x}_i, \mathbf{q})}{h_n}\right) Y_i}{\sum_{i=1}^{n} K\left(\frac{d(\mathbf{x}_i, \mathbf{q})}{h_n}\right)}$$

在正则条件下：
- $h_n \to 0$ 当 $n \to \infty$
- $n h_n^d \to \infty$ 当 $n \to \infty$

则 $\hat{f}_n(\mathbf{q}) \to f(\mathbf{q})$（依概率收敛）

---

## 7. 在推荐系统中的应用（协同过滤）

### 7.1 问题定义

在推荐系统中，KNN用于**协同过滤**：

- **用户-物品评分矩阵** $\mathbf{R} \in \mathbb{R}^{m \times n}$
- 目标是预测用户 $u$ 对物品 $i$ 的评分 $\hat{r}_{ui}$

### 7.2 基于用户的协同过滤

**核心思想**：找到与目标用户 $u$ 最相似的 $K$ 个用户，利用他们的评分来预测。

**相似度度量**：

1. **余弦相似度**：
$$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{r}_u \cdot \mathbf{r}_v}{\|\mathbf{r}_u\| \|\mathbf{r}_v\|}$$

2. **皮尔逊相关系数**（中心化余弦）：
$$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\sum_{i \in I_{uv}}(r_{ui} - \bar{r}_u)(r_{vi} - \bar{r}_v)}{\sqrt{\sum_{i \in I_{uv}}(r_{ui} - \bar{r}_u)^2} \sqrt{\sum_{i \in I_{uv}}(r_{vi} - \bar{r}_v)^2}}$$

其中 $I_{uv}$ 是用户 $u$ 和 $v$ 共同评分的物品集合。

**预测公式**（带均值中心化）：
$$\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in \mathcal{N}_K(u)} \text{sim}(u, v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in \mathcal{N}_K(u)} |\text{sim}(u, v)|}$$

### 7.3 基于物品的协同过滤

**核心思想**：找到与目标物品 $i$ 最相似的 $K$ 个物品。

$$\hat{r}_{ui} = \frac{\sum_{j \in \mathcal{N}_K(i)} \text{sim}(i, j) \cdot r_{uj}}{\sum_{j \in \mathcal{N}_K(i)} |\text{sim}(i, j)|}$$

**计算复杂度**：

| 方法 | 预处理复杂度 | 查询复杂度 |
|------|------------|-----------|
| 用户-based | $O(m^2n)$ 预计算相似度 | $O(K)$ |
| 物品-based | $O(mn^2)$ 预计算相似度 | $O(K)$ |

### 7.4 实际应用案例

**Netflix Prize 方案中的KNN应用**：

1. **特征工程**：结合用户/物品属性
2. **层级KNN**：先聚类再在簇内搜索
3. **混合方法**：KNN + 矩阵分解（SVD）

### 7.5 优化策略

1. **降维**：使用SVD/NMF预处理评分矩阵
2. **稀疏化**：只存储top-K相似度
3. **增量更新**：对于新评分，只更新相关相似度

---

## 8. Python 实现

### 8.1 KD树手动实现

```python
import numpy as np
from collections import deque
from typing import List, Tuple, Optional

class KDNode:
    """KD树节点"""
    def __init__(self, point: np.ndarray, left=None, right=None, axis: int = 0):
        self.point = point
        self.left = left
        self.right = right
        self.axis = axis

class KDTree:
    """
    KD树实现
    时间复杂度：
        构建: O(n log² n) 或 O(n log n)（使用线性中位数查找）
        查询: O(log n)（平均），O(n)（最坏）
    """
    
    def __init__(self, points: np.ndarray):
        """
        参数:
            points: shape (n, d) 的数据点数组
        """
        self.n, self.d = points.shape
        self.root = self._build(points, depth=0)
    
    def _build(self, points: np.ndarray, depth: int) -> Optional[KDNode]:
        """递归构建KD树"""
        if len(points) == 0:
            return None
        
        # 选择划分维度（循环选择）
        axis = depth % self.d
        
        # 使用中位数划分（排序方法，时间复杂度 O(n log n)）
        sorted_indices = np.argsort(points[:, axis])
        median_idx = len(points) // 2
        
        left_indices = sorted_indices[:median_idx]
        right_indices = sorted_indices[median_idx:]
        
        # 划分点
        median_point = points[sorted_indices[median_idx]]
        
        # 递归构建子树
        left_subtree = self._build(points[left_indices], depth + 1)
        right_subtree = self._build(points[right_indices], depth + 1)
        
        return KDNode(median_point, left_subtree, right_subtree, axis)
    
    def query(self, point: np.ndarray, k: int = 1) -> Tuple[List[np.ndarray], List[float]]:
        """
        查询K个最近邻
        
        参数:
            point: 查询点 shape (d,)
            k: 近邻数量
            
        返回:
            (最近邻点列表, 对应距离列表)
        """
        # 优先队列：存储 (距离, 节点)
        candidates = []  # 用于存储候选近邻
        
        # 第一步：下降到叶子节点
        path = []
        node = self.root
        while node is not None:
            path.append(node)
            if point[node.axis] < node.point[node.axis]:
                node = node.left
            else:
                node = node.right
        
        # 收集路径上的点作为初始候选
        for node in path:
            dist = np.linalg.norm(point - node.point)
            candidates.append((dist, node.point))
        
        # 第二步：回溯搜索
        while path:
            node = path.pop()
            
            # 检查是否需要搜索另一侧子树
            axis_dist = abs(point[node.axis] - node.point[node.axis])
            
            # 计算当前节点到超平面的距离
            # 如果这个距离小于当前第k个最近距离，需要搜索另一侧
            if len(candidates) >= k:
                candidates.sort(key=lambda x: x[0])
                kth_dist = candidates[k-1][0]
                
                if axis_dist < kth_dist:
                    # 搜索另一侧子树
                    other_child = node.right if (point[node.axis] < node.point[node.axis]) else node.left
                    if other_child is not None:
                        self._search_subtree(other_child, point, candidates, k)
        
        # 排序并返回top-k
        candidates.sort(key=lambda x: x[0])
        nearest_points = [c[1] for c in candidates[:k]]
        distances = [c[0] for c in candidates[:k]]
        
        return nearest_points, distances
    
    def _search_subtree(self, node: KDNode, point: np.ndarray, 
                        candidates: List, k: int):
        """递归搜索子树"""
        if node is None:
            return
        
        # 计算距离
        dist = np.linalg.norm(point - node.point)
        candidates.append((dist, node.point))
        
        # 决定搜索顺序（优先搜索更近的子树）
        if point[node.axis] < node.point[node.axis]:
            first, second = node.left, node.right
        else:
            first, second = node.right, node.left
        
        # 递归搜索
        if first is not None:
            self._search_subtree(first, point, candidates, k)
        
        if second is not None:
            self._search_subtree(second, point, candidates, k)


def knn_classify(tree: KDTree, query_point: np.ndarray, 
                 labels: np.ndarray, train_points: np.ndarray, k: int = 5):
    """
    使用KD树进行KNN分类
    
    参数:
        tree: KD树实例
        query_point: 查询点
        labels: 训练数据标签
        train_points: 训练数据点
        k: 近邻数量
        
    返回:
        预测类别
    """
    nearest_points, _ = tree.query(query_point, k)
    
    # 找到对应的标签
    nearest_labels = []
    for point in nearest_points:
        idx = np.where(np.all(train_points == point, axis=1))[0][0]
        nearest_labels.append(labels[idx])
    
    # 投票
    from collections import Counter
    vote_result = Counter(nearest_labels)
    return vote_result.most_common(1)[0][0]


# 测试代码
if __name__ == "__main__":
    # 生成测试数据
    np.random.seed(42)
    train_data = np.random.randn(1000, 3)
    train_labels = np.random.randint(0, 3, 1000)
    
    # 构建KD树
    kdtree = KDTree(train_data)
    
    # 查询
    query_point = np.array([0.5, 0.5, 0.5])
    neighbors, distances = kdtree.query(query_point, k=5)
    
    print(f"查询点: {query_point}")
    print(f"找到 {len(neighbors)} 个最近邻")
    print(f"距离: {distances}")
```

### 8.2 sklearn KDTree 和 BallTree 使用

```python
import numpy as np
from sklearn.neighbors import KDTree, BallTree, NearestNeighbors
from sklearn.datasets import make_classification
import time

# 生成测试数据
np.random.seed(42)
X_train, y_train = make_classification(
    n_samples=10000, n_features=128, n_informative=64,
    n_redundant=32, n_classes=5, random_state=42
)
X_test, y_test = make_classification(
    n_samples=100, n_features=128, n_informative=64,
    n_redundant=32, n_classes=5, random_state=43
)

print(f"训练集形状: {X_train.shape}")
print(f"测试集形状: {X_test.shape}")

# ============== KD树 ==============
print("\n" + "="*50)
print("KD树性能测试")
print("="*50)

# 构建KD树
kd_tree = KDTree(X_train, leaf_size=40)

# 查询性能
k = 10
start_time = time.time()
distances_kd, indices_kd = kd_tree.query(X_test, k=k)
kd_time = time.time() - start_time

print(f"KD树查询时间: {kd_time:.4f}秒")
print(f"查询结果形状: 距离={dist