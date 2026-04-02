# 参数估计的机器学习数学知识文档

---

## 目录

1. [引言](#1-引言)
2. [最大似然估计（MLE）](#2-最大似然估计mle)
3. [最大后验估计（MAP）](#3-最大后验估计map)
4. [MLE 与 MAP 的关系](#4-mle-与-map-的关系)
5. [偏差-方差权衡](#5-偏差-方差权衡)
6. [在机器学习中的应用](#6-在机器学习中的应用)
7. [Python 实现](#7-python-实现)
8. [总结](#8-总结)

---

## 1. 引言

参数估计是统计学和机器学习的核心问题之一。给定观测数据 $\mathcal{D} = \{x_1, x_2, \ldots, x_n\}$，我们希望估计潜在的概率分布 $p(x|\theta)$ 中的参数 $\theta$。

### 1.1 问题形式化

设 $X_1, X_2, \ldots, X_n$ 是来自某个概率分布的独立同分布（i.i.d.）样本，我们希望估计参数 $\theta$：

$$
\mathcal{D} = \{x_1, x_2, \ldots, x_n\} \sim p(x|\theta)
$$

参数估计的核心思想是：**找到最能解释观测数据的参数值**。

---

## 2. 最大似然估计（MLE）

### 2.1 核心思想

最大似然估计的核心思想是：**选择使观测数据出现概率最大的参数值**。

### 2.2 数学定义

给定观测数据 $\mathcal{D}$，似然函数定义为：

$$
\mathcal{L}(\theta | \mathcal{D}) = p(\mathcal{D} | \theta) = \prod_{i=1}^{n} p(x_i | \theta)
$$

> **注意**：似然函数是参数的函数，而非数据的函数。

最大似然估计为：

$$
\hat{\theta}_{\text{MLE}} = \arg\max_{\theta} \mathcal{L}(\theta | \mathcal{D})
$$

为便于计算，通常使用对数似然（log-likelihood）：

$$
\ell(\theta | \mathcal{D}) = \log \mathcal{L}(\theta | \mathcal{D}) = \sum_{i=1}^{n} \log p(x_i | \theta)
$$

因此：

$$
\hat{\theta}_{\text{MLE}} = \arg\max_{\theta} \ell(\theta | \mathcal{D})
$$

### 2.3 一阶导数条件

对 $\ell(\theta | \mathcal{D})$ 求导并设为零：

$$
\frac{\partial \ell(\theta | \mathcal{D})}{\partial \theta} = 0
$$

这称为**得分函数（score function）**：

$$
s(\theta) = \frac{\partial \log p(\mathcal{D}|\theta)}{\partial \theta} = 0
$$

### 2.4 示例：高斯分布的参数估计

假设数据来自高斯分布 $x_i \sim \mathcal{N}(\mu, \sigma^2)$，其中 $\theta = (\mu, \sigma^2)$。

**似然函数**：

$$
p(x_i | \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)
$$

**对数似然**：

$$
\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi) - \frac{n}{2}\log(\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(x_i - \mu)^2
$$

**对 $\mu$ 求导**：

$$
\frac{\partial \ell}{\partial \mu} = \frac{1}{\sigma^2}\sum_{i=1}^{n}(x_i - \mu) = 0
$$

解得：

$$
\hat{\mu}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n} x_i = \bar{x}
$$

**对 $\sigma^2$ 求导**：

$$
\frac{\partial \ell}{\partial \sigma^2} = -\frac{n}{2\sigma^2} + \frac{1}{2(\sigma^2)^2}\sum_{i=1}^{n}(x_i - \mu)^2 = 0
$$

解得：

$$
\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2
$$

### 2.5 MLE 的性质

| 性质 | 描述 |
|------|------|
| **一致性** | 当样本量 $n \to \infty$ 时，$\hat{\theta}_{\text{MLE}} \to \theta^*$ |
| **渐近正态性** | $\sqrt{n}(\hat{\theta}_{\text{MLE}} - \theta^*) \xrightarrow{d} \mathcal{N}(0, I(\theta)^{-1})$ |
| **渐近有效性** | 在正则条件下，MLE 达到 Cramér-Rao 下界 |
| **不变性** | 若 $\hat{\theta}$ 是 $\theta$ 的 MLE，则 $g(\hat{\theta})$ 是 $g(\theta)$ 的 MLE |

其中 $I(\theta)$ 是 Fisher 信息矩阵：

$$
I(\theta) = \mathbb{E}\left[\left(\frac{\partial \log p(x|\theta)}{\partial \theta}\right)\left(\frac{\partial \log p(x|\theta)}{\partial \theta}\right)^T\right] = -\mathbb{E}\left[\frac{\partial^2 \log p(x|\theta)}{\partial \theta \partial \theta^T}\right]
$$

---

## 3. 最大后验估计（MAP）

### 3.1 核心思想

最大后验估计融合了**似然函数**和**先验分布**的信息：

$$
\underbrace{p(\theta | \mathcal{D})}_{\text{后验}} \propto \underbrace{p(\mathcal{D} | \theta)}_{\text{似然}} \cdot \underbrace{p(\theta)}_{\text{先验}}
$$

### 3.2 数学定义

根据贝叶斯定理：

$$
p(\theta | \mathcal{D}) = \frac{p(\mathcal{D} | \theta) p(\theta)}{p(\mathcal{D})}
$$

MAP 估计为：

$$
\hat{\theta}_{\text{MAP}} = \arg\max_{\theta} p(\theta | \mathcal{D}) = \arg\max_{\theta} p(\mathcal{D} | \theta) p(\theta)
$$

等价于：

$$
\hat{\theta}_{\text{MAP}} = \arg\max_{\theta} \left[ \log p(\mathcal{D} | \theta) + \log p(\theta) \right]
$$

### 3.3 MAP vs MLE 的区别

| 方面 | MLE | MAP |
|------|-----|-----|
| **公式** | $\arg\max_\theta p(\mathcal{D}\|\theta)$ | $\arg\max_\theta p(\theta\|\mathcal{D}) \propto p(\mathcal{D}\|\theta)p(\theta)$ |
| **先验信息** | 不使用 | 使用 |
| **频率派视角** | ✅ | ❌（部分使用贝叶斯思想） |
| **贝叶斯视角** | 相当于使用均匀先验 | 是后验分布的峰值点 |

### 3.4 示例：高斯分布的 MAP 估计

假设 $\mu$ 的先验分布为高斯分布：

$$
p(\mu) = \mathcal{N}(\mu_0, \sigma_0^2) = \frac{1}{\sqrt{2\pi\sigma_0^2}} \exp\left(-\frac{(\mu - \mu_0)^2}{2\sigma_0^2}\right)
$$

数据似然为：

$$
p(\mathcal{D} | \mu) = \prod_{i=1}^{n} \mathcal{N}(x_i | \mu, \sigma^2)
$$

**后验分布**（忽略归一化常数）：

$$
\log p(\mu | \mathcal{D}) \propto -\frac{1}{2\sigma^2}\sum_{i=1}^{n}(x_i - \mu)^2 - \frac{1}{2\sigma_0^2}(\mu - \mu_0)^2 + \text{const}
$$

对 $\mu$ 求导并设为零：

$$
\frac{\partial}{\partial \mu} \log p(\mu | \mathcal{D}) = \frac{1}{\sigma^2}\sum_{i=1}^{n}(x_i - \mu) - \frac{1}{\sigma_0^2}(\mu - \mu_0) = 0
$$

解得：

$$
\hat{\mu}_{\text{MAP}} = \frac{\frac{n}{\sigma^2}\bar{x} + \frac{1}{\sigma_0^2}\mu_0}{\frac{n}{\sigma^2} + \frac{1}{\sigma_0^2}} = \frac{n\sigma_0^2}{n\sigma_0^2 + \sigma^2}\bar{x} + \frac{\sigma^2}{n\sigma_0^2 + \sigma^2}\mu_0
$$

**物理解释**：MAP 估计是样本均值 $\bar{x}$ 和先验均值 $\mu_0$ 的加权平均，权重取决于样本量 $n$ 和先验/似然的方差比。

### 3.5 MAP 与正则化的关系

MAP 估计中的先验分布对应于正则化项：

| 先验分布 $p(\theta)$ | 对应正则化 | 目标函数 |
|---------------------|-----------|---------|
| 高斯 $\mathcal{N}(0, \sigma^2)$ | $L_2$ 正则化 | $\ell(\theta) + \frac{\lambda}{2}\|\theta\|_2^2$ |
| 拉普拉斯 $\text{Laplace}(0, b)$ | $L_1$ 正则化 | $\ell(\theta) + \lambda\|\theta\|_1$ |
| 均匀分布 | 无正则化 | MLE |

---

## 4. MLE 与 MAP 的关系

### 4.1 数学关系

从数学上，MLE 和 MAP 的关系可以表示为：

$$
\hat{\theta}_{\text{MAP}} = \arg\max_\theta \underbrace{\log p(\mathcal{D}|\theta)}_{\text{MLE 目标}} + \underbrace{\log p(\theta)}_{\text{先验贡献}}
$$

当先验 $p(\theta)$ 是均匀分布时：

$$
p(\theta) \propto 1 \implies \log p(\theta) = \text{const} \implies \hat{\theta}_{\text{MAP}} = \hat{\theta}_{\text{MLE}}
$$

### 4.2 贝叶斯层次视角

完整的贝叶斯推断不只估计点，而是计算完整的后验分布：

$$
p(\theta | \mathcal{D}) = \frac{p(\mathcal{D}|\theta)p(\theta)}{p(\mathcal{D})}
$$

预测分布为：

$$
p(x_{\text{new}} | \mathcal{D}) = \int p(x_{\text{new}} | \theta) p(\theta | \mathcal{D}) \, d\theta
$$

MAP 只是后验分布的峰值点，丢弃了后验的不确定性信息。

### 4.3 对比总结表

| 特性 | MLE | MAP | 完整贝叶斯 |
|------|-----|-----|-----------|
| **输出** | 点估计 $\hat{\theta}$ | 点估计 $\hat{\theta}$ | 后验分布 $p(\theta\|\mathcal{D})$ |
| **计算复杂度** | 低 | 低 | 高（需要积分） |
| **先验信息** | ❌ | ✅ | ✅ |
| **不确定性量化** | ❌ | ❌ | ✅ |
| **大样本表现** | 最优 | 趋近 MLE | 最优 |
| **小样本表现** | 可能过拟合 | 抗过拟合 | 最优 |

### 4.4 MLE 的局限性

1. **过拟合风险**：当样本量小时，MLE 可能过拟合
2. **零概率问题**：若观测到训练集中未出现的值，似然为零
3. **无先验信息**：无法融入领域知识

### 4.5 MAP 的优势与局限

**优势**：
- 自然地融入先验知识
- 提供正则化效果，防止过拟合
- 计算代价与 MLE 相当

**局限**：
- 只输出单一点估计，忽略后验不确定性
- 先验选择可能影响结果
- 不是真正的贝叶斯方法

---

## 5. 偏差-方差权衡

### 5.1 理论基础

设真实参数为 $\theta^*$，估计量为 $\hat{\theta}$。估计量的**均方误差（MSE）**为：

$$
\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta^*)^2]
$$

MSE 可以分解为：

$$
\text{MSE}(\hat{\theta}) = \underbrace{\mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2]}_{\text{方差}} + \underbrace{(\mathbb{E}[\hat{\theta}] - \theta^*)^2}_{\text{偏差}^2}
$$

即：

$$
\text{MSE} = \text{Var}(\hat{\theta}) + \text{Bias}^2(\hat{\theta})
$$

### 5.2 推导过程

$$
\begin{aligned}
\text{MSE} &= \mathbb{E}[(\hat{\theta} - \theta^*)^2] \\
&= \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}] + \mathbb{E}[\hat{\theta}] - \theta^*)^2] \\
&= \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2] + 2(\mathbb{E}[\hat{\theta}] - \theta^*)\mathbb{E}[\hat{\theta} - \mathbb{E}[\hat{\theta}]] + (\mathbb{E}[\hat{\theta}] - \theta^*)^2 \\
&= \text{Var}(\hat{\theta}) + 0 + \text{Bias}^2(\hat{\theta})
\end{aligned}
$$

### 5.3 MLE 的偏差-方差分析

对于高斯分布方差的 MLE 估计：

$$
\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2
$$

- **偏差**：$\text{Bias}(\hat{\sigma}^2_{\text{MLE}}) = -\frac{\sigma^2}{n}$（负偏，有偏估计）
- **方差**：$\text{Var}(\hat{\sigma}^2_{\text{MLE}}) = \frac{2(n-1)\sigma^4}{n^2}$

**无偏版本**：

$$
\tilde{\sigma}^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2
$$

- **偏差**：$\text{Bias}(\tilde{\sigma}^2) = 0$（无偏）
- **方差**：$\text{Var}(\tilde{\sigma}^2) = \frac{2\sigma^4}{n-1}$（更大方差）

### 5.4 MAP 的偏差-方差权衡

MAP 估计由于引入先验，通常会引入一定的偏差，但可能降低方差。

以高斯先验下的均值估计为例：

$$
\hat{\mu}_{\text{MAP}} = \frac{n\sigma_0^2}{n\sigma_0^2 + \sigma^2}\bar{x} + \frac{\sigma^2}{n\sigma_0^2 + \sigma^2}\mu_0
$$

- 当 $n \to \infty$ 时，$\hat{\mu}_{\text{MAP}} \to \bar{x}$（MLE，无偏）
- 当 $n$ 小时，$\hat{\mu}_{\text{MAP}}$ 被拉向先验均值 $\mu_0$（有偏但方差小）

### 5.5 偏差-方差权衡图示

```
                    MSE
                     │
                     │           ╭─────────────╮
                     │          ╱               ╲
                     │         ╱                 ╲
                     │        ╱                   ╲
                     │       ╱                     ╲
                     │      ╱                       ╲
                     │     ╱                         ╲
                     │    ╱                           ╲
                     │   ╱                             ╲
                     │  ╱                               ╲
                     │ ╱                                 ╲
                     │╱                                   ╲
                     └─────────────────────────────────────────
                          ←低偏差      最优点      高偏差→
                                     ←————方差→

                     方差↑                              方差↓
                     偏差↓                              偏差↑
```

### 5.6 机器学习中的偏差-方差

在预测任务中，任意函数 $\hat{f}$ 的 MSE 为：

$$
\mathbb{E}[(y - \hat{f}(x))^2] = \text{Bias}^2(\hat{f}) + \text{Var}(\hat{f}) + \sigma^2
$$

其中 $\sigma^2$ 是不可约误差。

| 模型复杂度 | 偏差 | 方差 | 过拟合/欠拟合 |
|-----------|------|------|--------------|
| 低（强正则化） | 高 | 低 | 欠拟合 |
| 中等 | 中 | 中 | 平衡 |
| 高（无正则化） | 低 | 高 | 过拟合 |

---

## 6. 在机器学习中的应用

### 6.1 逻辑回归

#### 6.1.1 模型定义

逻辑回归假设：

$$
P(y=1|x) = \sigma(w^T x + b) = \frac{1}{1 + \exp(-(w^T x + b))}
$$

其中 $\sigma(z) = \frac{1}{1 + e^{-z}}$ 是 sigmoid 函数。

#### 6.1.2 MLE 推导

对于二分类问题，似然函数为：

$$
p(\mathcal{D} | w, b) = \prod_{i=1}^{n} \sigma(z_i)^{y_i} (1 - \sigma(z_i))^{1-y_i}
$$

其中 $z_i = w^T x_i + b$。

**对数似然**：

$$
\ell(w, b) = \sum_{i=1}^{n} \left[ y_i \log \sigma(z_i) + (1-y_i)\log(1-\sigma(z_i)) \right]
$$

化简后：

$$
\ell(w, b) = \sum_{i=1}^{n} \left[ y_i z_i - \log(1 + \exp(z_i)) \right]
$$

**对 $w$ 求梯度**：

$$
\frac{\partial \ell}{\partial w} = \sum_{i=1}^{n} (y_i - \sigma(z_i)) x_i
$$

**对 $b$ 求梯度**：

$$
\frac{\partial \ell}{\partial b} = \sum_{i=1}^{n} (y_i - \sigma(z_i))
$$

#### 6.1.3 MAP 推导（带正则化）

假设权重 $w$ 的先验为高斯分布：

$$
p(w) = \mathcal{N}(0, \frac{1}{\lambda} I) \propto \exp\left(-\frac{\lambda}{2}\|w\|^2\right)
$$

**后验对数似然**：

$$
\log p(w, b | \mathcal{D}) \propto \ell(w, b) - \frac{\lambda}{2}\|w\|^2
$$

这等价于在 MLE 目标上添加 $L_2$ 正则化：

$$
\mathcal{L}_{\text{MAP}} = -\sum_{i=1}^{n} \left[ y_i \log \sigma(z_i) + (1-y_i)\log(1-\sigma(z_i)) \right] + \frac{\lambda}{2}\|w\|^2
$$

### 6.2 神经网络训练

#### 6.2.1 神经网络作为概率模型

神经网络可以视为参数化函数 $f_\theta(x)$，用于参数化概率分布：

- **判别模型**：$p(y|x) = \text{Softmax}(f_\theta(x))$
- **生成模型**：$p(x) = \mathcal{N}(f_\theta(x), \sigma^2 I)$

#### 6.2.2 MLE 在神经网络中的角色

神经网络训练通常是最小化负对数似然（NLL）：

$$
\mathcal{L}_{\text{NLL}}(\theta) = -\sum_{i=1}^{n} \log p(y_i | x_i, \theta)
$$

对于分类问题（softmax 输出）：

$$
\mathcal{L}_{\text{NLL}}(\theta) = -\sum_{i=1}^{n} \sum_{k=1}^{K} y_{ik} \log \hat{y}_{ik}
$$

这正是**交叉熵损失函数**。

#### 6.2.3 MAP 在神经网络中的应用

MAP 估计在神经网络中体现为**权重正则化**：

| 正则化方法 | 对应先验 | 效果 |
|-----------|---------|------|
| $L_2$ 正则化 | 高斯先验 | 权重收缩到零附近 |
| $L_1$ 正则化 | 拉普拉斯先验 | 稀疏权重 |
| Dropout | 近似贝叶斯推断 | 集成平均 |
| Batch Normalization | 隐式先验 | 稳定训练 |

#### 6.2.4 完整贝叶斯神经网络

完整贝叶斯方法对权重求后验分布：

$$
p(\theta | \mathcal{D}) = \frac{1}{Z} \prod_{i=1}^{n} p(y_i | x_i, \theta) p(\theta)
$$

预测分布：

$$
p(y_{\text{new}} | x_{\text{new}}, \mathcal{D}) = \int p(y_{\text{new}} | x_{\text{new}}, \theta) p(\theta | \mathcal{D}) \, d\theta
$$

由于后验 $p(\theta|\mathcal{D})$ 通常不可解，常用近似方法：
- **变分推断（Variational Inference）**
- **马尔可夫链蒙特卡洛（MCMC）**
- **蒙特卡洛 Dropout**

### 6.3 其他应用场景

| 应用 | MLE/MAP 角色 |
|------|------------|
| **高斯混合模型（GMM）** | EM 算法是 MLE 的迭代优化 |
| **隐马尔可夫模型（HMM）** | Baum-Welch 算法是 MLE |
| **主题模型（LDA）** | 变分 EM 是 MAP 估计 |
| **变分自编码器（VAE）** | 证据下界（ELBO）是最小化 NLL + KL 正则 |

---

## 7. Python 实现

### 7.1 MLE 实现：高斯分布参数估计

```python
import numpy as np
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class GaussianMLE:
    """高斯分布的最大似然估计"""
    
    def __init__(self):
        self.mu_hat = None
        self.sigma_hat = None
    
    def fit(self, data):
        """
        估计高斯分布的参数
        
        Parameters:
        -----------
        data : array-like
            观测数据
        
        Returns:
        --------
        dict : 包含估计参数的字典
        """
        n = len(data)
        x = np.array(data)
        
        # MLE 估计
        self.mu_hat = np.mean(x)
        self.sigma_hat = np.sqrt(np.sum((x - self.mu_hat)**2) / n)
        
        return {'mu': self.mu_hat, 'sigma': self.sigma_hat}
    
    def log_likelihood(self, mu, sigma, data):
        """计算对数似然"""
        x = np.array(data)
        n = len(x)
        return -n/2 * np.log(2*np.pi) - n*np.log(sigma) - np.sum((x - mu)**2) / (2*sigma**2)
    
    def plot_fit(self, data, save_path=None):
        """可视化拟合结果"""
        x = np.array(data)
        x_range = np.linspace(x.min() - 3*self.sigma_hat, x.max() + 3*self.sigma_hat, 200)
        
        plt.figure(figsize=(10, 6))
        plt.hist(x, bins=30, density=True, alpha=0.7, color='steelblue', label='Data Histogram')
        plt.plot(x_range, stats.norm.pdf(x_range, self.mu_hat, self.sigma_hat), 
                 'r-', lw=2, label=f'MLE Fit: $\\mu$={self.mu_hat:.2f}, $\\sigma$={self.sigma_hat:.2f}')
        plt.xlabel('x')
        plt.ylabel('Probability Density')
        plt.title('Gaussian MLE Fitting')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

# 示例使用
if __name__ == "__main__":
    np.random.seed(42)
    true_mu, true_sigma = 5.0, 2.0
    data = np.random.normal(true_mu, true_sigma, 1000)
    
    mle = GaussianMLE()
    params = mle.fit(data)
    print(f"MLE Parameters:")
    print(f"  Estimated μ: {params['mu']:.4f} (True: {true_mu})")
    print(f"  Estimated σ: {params['sigma']:.4f} (True: {true_sigma})")
    
    # 可视化
    mle.plot_fit(data)
```

### 7.2 MAP 实现：高斯先验下的线性回归

```python
import numpy as np
from scipy import stats
from scipy.optimize import minimize

class BayesianLinearRegression:
    """带高斯先验的线性回归（MAP估计）"""
    
    def __init__(self, alpha=1.0, beta=1.0):
        """
        Parameters:
        -----------
        alpha : float
            先验精度（方差的倒数）
        beta : float
            似然精度
        """
        self.alpha = alpha  # 先验精度
        self.beta = beta    # 似然精度
        self.w_map = None
        
    def fit_mle(self, X, y):
        """最大似然估计"""
        # 添加偏置项
        X_b = np.c_[np.ones(X.shape[0]), X]
        
        # MLE: (X^T X)^{-1} X^T y
        self.w_mle = np.linalg.lstsq(X_b, y, rcond=None)[0]
        return self.w_mle
    
    def fit_map(self, X, y):
        """最大后验估计"""
        n, d = X.shape
        X_b = np.c_[np.ones(n), X]
        
        # MAP: (X^T X + (alpha/beta) I)^{-1} X^T y
        # 精确解
        precision = self.beta * X_b.T @ X_b + self.alpha * np.eye(d + 1)
        covariance = np.linalg.inv(precision)
        self.w_map_mean = self.beta * covariance @ X_b.T @ y
        
        self.w_map = self.w_map_mean
        self.posterior_cov = covariance
        
        return self.w_map
    
    def fit_map_optimize(self, X, y):
        """通过优化求解 MAP（适用于复杂模型）"""
        n, d = X.shape
        X_b = np.c_[np.ones(n), X]
        
        def neg_log_posterior(w):
            """负对数后验"""
            w = w.reshape(-1, 1)
            residuals = y.reshape(-1, 1) - X_b @ w
            nll = 0.5 * self.beta * np.sum(residuals**2) + 0.5