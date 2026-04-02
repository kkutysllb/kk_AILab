"""
补充生成机器学习数学基础知识库
参考 https://datawhalechina.github.io/math-for-ai/
新增：解析几何、矩阵分解补充、应用数学（线性回归/PCA/GMM/SVM）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 禁用向量化（避免 Chroma 下载 ONNX 模型阻塞生成）
from unittest.mock import MagicMock
import app.services.knowledge_generator as _kg_module
_kg_module.vector_store = MagicMock()

from app.models.database import SessionLocal
from app.services.knowledge_generator import knowledge_generator

SUPPLEMENT_DOCS = [
    # ── 解析几何（Analytic Geometry）──────────────────────────────────────────
    {
        "title": "内积与向量长度",
        "file_path": "math/08_analytic_geometry/01_内积与向量长度.md",
        "tags": ["解析几何", "内积", "向量长度", "范数"],
        "difficulty": "intermediate",
        "prompt": r"""参考《Mathematics for Machine Learning》第3章解析几何，生成一篇关于内积与向量长度的机器学习数学知识文档。

内容要求：
1. 内积的公理化定义（双线性、对称性、正定性）
2. 欧氏内积（点积）：$\langle x, y \rangle = x^\top y = \sum_i x_i y_i$
3. 向量长度（范数）：$\|x\| = \sqrt{\langle x, x \rangle}$
4. 距离度量：$d(x, y) = \|x - y\|$
5. Cauchy-Schwarz 不等式：$|\langle x, y \rangle| \leq \|x\| \cdot \|y\|$
6. 函数内积：$\langle f, g \rangle = \int f(x)g(x)dx$（与核方法的联系）
7. 在机器学习中的应用（余弦相似度、SVM 核函数）
8. Python 实现（NumPy 计算内积、距离）

要求：严格数学定义（LaTeX 公式 $...$ 和 $$...$$）、几何直觉、代码示例"""
    },
    {
        "title": "向量角度与正交性",
        "file_path": "math/08_analytic_geometry/02_向量角度与正交性.md",
        "tags": ["解析几何", "正交", "角度", "余弦相似度"],
        "difficulty": "intermediate",
        "prompt": r"""参考《Mathematics for Machine Learning》第3章，生成一篇关于向量角度与正交性的机器学习数学知识文档。

内容要求：
1. 向量夹角：$\cos\theta = \frac{\langle x, y \rangle}{\|x\| \cdot \|y\|}$
2. 正交性定义：$\langle x, y \rangle = 0$
3. 正交基与标准正交基（ONB）
4. Gram-Schmidt 正交化过程（逐步推导）
5. 正交矩阵的性质：$A^\top A = I$，$\det(A) = \pm 1$
6. 在机器学习中的应用（余弦相似度、QR 分解、PCA）
7. Python 实现（Gram-Schmidt、正交性验证）

要求：详细推导（LaTeX）、几何可视化说明、代码示例"""
    },
    {
        "title": "正交投影",
        "file_path": "math/08_analytic_geometry/03_正交投影.md",
        "tags": ["解析几何", "正交投影", "最小二乘", "子空间"],
        "difficulty": "intermediate",
        "prompt": r"""参考《Mathematics for Machine Learning》第3章，生成一篇关于正交投影的机器学习数学知识文档。

内容要求：
1. 向量在直线上的投影：$\pi_U(x) = \frac{\langle x, b \rangle}{\langle b, b \rangle} b$
2. 向量在子空间上的投影：投影矩阵 $P = B(B^\top B)^{-1}B^\top$
3. 投影矩阵的性质：$P^2 = P$，$P^\top = P$
4. 正交补与分解：$x = \pi_U(x) + (x - \pi_U(x))$
5. 与最小二乘的联系：$\hat{x} = (A^\top A)^{-1}A^\top b$
6. 在机器学习中的应用（线性回归、PCA、降维）
7. Python 实现（投影矩阵计算、最小二乘求解）

要求：几何直觉（LaTeX）、推导过程、代码示例"""
    },
    {
        "title": "仿射空间与仿射映射",
        "file_path": "math/08_analytic_geometry/04_仿射空间.md",
        "tags": ["解析几何", "仿射空间", "仿射映射", "超平面"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第3章，生成一篇关于仿射空间与仿射映射的机器学习数学知识文档。

内容要求：
1. 仿射空间的定义（线性子空间的平移）
2. 仿射子空间：$L = x_0 + U$（点 + 方向子空间）
3. 超平面：$\{x : w^\top x = b\}$
4. 仿射映射：$\phi(x) = Ax + b$
5. 仿射映射的性质与复合
6. 在机器学习中的应用（SVM 超平面、神经网络层、数据增强）
7. Python 实现

要求：清晰定义（LaTeX）、与线性空间对比、代码示例"""
    },

    # ── 矩阵分解补充 ──────────────────────────────────────────────────────────
    {
        "title": "行列式与矩阵的迹",
        "file_path": "math/09_matrix_decomposition/01_行列式与迹.md",
        "tags": ["矩阵分解", "行列式", "迹", "线性代数"],
        "difficulty": "intermediate",
        "prompt": r"""参考《Mathematics for Machine Learning》第4章矩阵分解，生成一篇关于行列式与矩阵的迹的机器学习数学知识文档。

内容要求：
1. 行列式的定义（Leibniz 公式）与几何意义（体积缩放因子）
2. 行列式的性质：$\det(AB) = \det(A)\det(B)$，$\det(A^\top) = \det(A)$
3. 行列式与可逆性：$\det(A) \neq 0 \Leftrightarrow A$ 可逆
4. 矩阵的迹：$\text{tr}(A) = \sum_i A_{ii}$
5. 迹的性质：$\text{tr}(AB) = \text{tr}(BA)$，$\text{tr}(A) = \sum_i \lambda_i$
6. 行列式与特征值：$\det(A) = \prod_i \lambda_i$
7. 在机器学习中的应用（协方差矩阵、正则化、信息几何）
8. Python 实现（NumPy 计算行列式、迹）

要求：严格定义（LaTeX）、几何直觉、代码示例"""
    },
    {
        "title": "Cholesky 分解",
        "file_path": "math/09_matrix_decomposition/02_Cholesky分解.md",
        "tags": ["矩阵分解", "Cholesky", "正定矩阵", "数值计算"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第4章，生成一篇关于 Cholesky 分解的机器学习数学知识文档。

内容要求：
1. 正定矩阵的定义与性质：$x^\top A x > 0$
2. Cholesky 分解定理：$A = LL^\top$（$L$ 为下三角矩阵）
3. Cholesky 分解的算法推导
4. 与 LU 分解的对比
5. 数值稳定性优势
6. 在机器学习中的应用：
   - 高斯过程（协方差矩阵分解）
   - 多元正态分布采样
   - 线性方程组求解（比 LU 快 2 倍）
7. Python 实现（NumPy/SciPy Cholesky）

要求：算法推导（LaTeX）、应用场景、代码示例"""
    },
    {
        "title": "矩阵近似与低秩分解",
        "file_path": "math/09_matrix_decomposition/03_矩阵近似与低秩分解.md",
        "tags": ["矩阵分解", "低秩近似", "截断SVD", "矩阵压缩"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第4章，生成一篇关于矩阵近似与低秩分解的机器学习数学知识文档。

内容要求：
1. Eckart-Young 定理：最优低秩近似由截断 SVD 给出
   $$\hat{A}_k = \sum_{i=1}^k \sigma_i u_i v_i^\top$$
2. Frobenius 范数下的近似误差：$\|A - \hat{A}_k\|_F^2 = \sum_{i=k+1}^r \sigma_i^2$
3. 谱范数下的近似误差：$\|A - \hat{A}_k\|_2 = \sigma_{k+1}$
4. 矩阵秩与信息压缩
5. 在机器学习中的应用：
   - 图像压缩（SVD 压缩）
   - 推荐系统（矩阵分解）
   - 降维（PCA 与截断 SVD 的关系）
   - 自然语言处理（LSA）
6. Python 实现（图像压缩示例、推荐系统示例）

要求：定理证明思路（LaTeX）、丰富应用、代码示例"""
    },

    # ── 应用数学：线性回归 ────────────────────────────────────────────────────
    {
        "title": "线性回归的数学原理",
        "file_path": "math/10_applications/01_线性回归数学.md",
        "tags": ["应用数学", "线性回归", "最小二乘", "贝叶斯线性回归"],
        "difficulty": "intermediate",
        "prompt": r"""参考《Mathematics for Machine Learning》第9章线性回归，生成一篇关于线性回归数学原理的知识文档。

内容要求：
1. 问题形式化：$y = \phi(x)^\top \theta + \epsilon$，$\epsilon \sim \mathcal{N}(0, \sigma^2)$
2. 最大似然估计（MLE）推导最小二乘：
   $$\hat{\theta}_{MLE} = (\Phi^\top \Phi)^{-1} \Phi^\top y$$
3. 几何解释：正交投影到列空间
4. 贝叶斯线性回归：
   - 先验：$\theta \sim \mathcal{N}(0, b^2 I)$
   - 后验：$p(\theta | X, y) \propto p(y | X, \theta) p(\theta)$
   - 后验均值与 Ridge 回归的等价性
5. 偏差-方差分解
6. 正则化的概率解释（L2 = 高斯先验，L1 = Laplace 先验）
7. Python 实现（从零推导 + sklearn 对比）

要求：完整数学推导（LaTeX）、几何直觉、代码示例"""
    },
    {
        "title": "主成分分析（PCA）的数学原理",
        "file_path": "math/10_applications/02_PCA数学原理.md",
        "tags": ["应用数学", "PCA", "降维", "特征值分解"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第10章 PCA，生成一篇关于主成分分析数学原理的知识文档。

内容要求：
1. 问题设置：在低维子空间中最大化方差
2. 最大方差视角：
   - 数据中心化：$\tilde{X} = X - \bar{x}$
   - 协方差矩阵：$S = \frac{1}{n}\tilde{X}^\top \tilde{X}$
   - 最大化投影方差 $\Rightarrow$ 求协方差矩阵最大特征向量
3. 最小重构误差视角：
   - 投影误差 = 被丢弃特征值之和
   - 两种视角的等价性证明
4. 算法步骤（完整推导）
5. 高维 PCA（$n \ll d$ 时的技巧）
6. 潜变量视角（概率 PCA）
7. 与 SVD 的关系：$X = U\Sigma V^\top$，主成分 = $V$ 的列
8. Python 实现（从零实现 + sklearn 对比 + 可视化）

要求：完整推导（LaTeX）、多视角理解、代码示例"""
    },
    {
        "title": "高斯混合模型与 EM 算法",
        "file_path": "math/10_applications/03_GMM与EM算法.md",
        "tags": ["应用数学", "GMM", "EM算法", "密度估计"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第11章密度估计，生成一篇关于高斯混合模型与 EM 算法的知识文档。

内容要求：
1. 高斯混合模型（GMM）：
   $$p(x) = \sum_{k=1}^K \pi_k \mathcal{N}(x | \mu_k, \Sigma_k)$$
2. 最大似然估计的困难（对数似然含求和）
3. EM 算法框架：
   - E 步（期望步）：计算后验 $r_{nk} = p(z_k | x_n, \theta)$
   - M 步（最大化步）：更新参数 $\pi_k, \mu_k, \Sigma_k$
4. EM 算法的收敛性（ELBO 单调不减）
5. 潜变量视角与 Jensen 不等式
6. GMM vs K-means（软分配 vs 硬分配）
7. 在机器学习中的应用（聚类、密度估计、异常检测）
8. Python 实现（从零实现 EM + sklearn 对比）

要求：完整推导（LaTeX）、算法步骤清晰、代码示例"""
    },
    {
        "title": "支持向量机（SVM）的数学原理",
        "file_path": "math/10_applications/04_SVM数学原理.md",
        "tags": ["应用数学", "SVM", "支持向量机", "对偶问题"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第12章 SVM，生成一篇关于支持向量机数学原理的知识文档。

内容要求：
1. 分离超平面：$w^\top x + b = 0$，函数间隔与几何间隔
2. 硬间隔 SVM（原始问题）：
   $$\min_{w,b} \frac{1}{2}\|w\|^2 \quad \text{s.t.} \quad y_i(w^\top x_i + b) \geq 1$$
3. 拉格朗日对偶问题推导：
   $$\max_\alpha \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j x_i^\top x_j$$
4. KKT 条件与支持向量
5. 软间隔 SVM（松弛变量 $\xi_i$）
6. 核技巧：将 $x_i^\top x_j$ 替换为 $k(x_i, x_j)$
7. 常用核函数（线性、多项式、RBF）
8. 数值求解（SMO 算法简介）
9. Python 实现（sklearn SVM + 决策边界可视化）

要求：完整推导（LaTeX）、对偶理论、代码示例"""
    },

    # ── 向量微积分补充 ────────────────────────────────────────────────────────
    {
        "title": "雅可比矩阵与海塞矩阵",
        "file_path": "math/01_calculus/06_雅可比矩阵与海塞矩阵.md",
        "tags": ["高等数学", "雅可比矩阵", "海塞矩阵", "二阶导数"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第5章向量微积分，生成一篇关于雅可比矩阵与海塞矩阵的知识文档。

内容要求：
1. 向量值函数的导数：雅可比矩阵
   $$J = \frac{\partial f}{\partial x} = \begin{pmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{pmatrix}$$
2. 雅可比矩阵的链式法则（矩阵形式）
3. 海塞矩阵（二阶偏导数矩阵）：
   $$H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$$
4. 海塞矩阵与函数凸性（正定 $\Rightarrow$ 严格凸）
5. 在机器学习中的应用：
   - 反向传播中的雅可比矩阵
   - 牛顿法中的海塞矩阵
   - 二阶优化方法
6. 自动微分（前向模式 vs 反向模式）
7. Python 实现（JAX/PyTorch 自动微分）

要求：矩阵推导（LaTeX）、计算图说明、代码示例"""
    },
    {
        "title": "矩阵微积分",
        "file_path": "math/01_calculus/07_矩阵微积分.md",
        "tags": ["高等数学", "矩阵微积分", "矩阵求导", "迹技巧"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第5章，生成一篇关于矩阵微积分的知识文档。

内容要求：
1. 标量对向量求导：$\frac{\partial f}{\partial x}$（梯度向量）
2. 标量对矩阵求导：$\frac{\partial f}{\partial A}$（梯度矩阵）
3. 常用矩阵求导公式：
   - $\frac{\partial}{\partial x}(x^\top a) = a$
   - $\frac{\partial}{\partial x}(x^\top Ax) = (A + A^\top)x$
   - $\frac{\partial}{\partial A}\text{tr}(AB) = B^\top$
   - $\frac{\partial}{\partial A}\ln\det(A) = A^{-\top}$
4. 迹技巧（trace trick）
5. 布局约定（分子布局 vs 分母布局）
6. 在机器学习中的应用：
   - 线性回归梯度推导
   - 神经网络权重梯度
   - 高斯分布参数梯度
7. Python 实现（符号计算 + 数值验证）

要求：公式推导（LaTeX）、布局说明、代码示例"""
    },

    # ── 概率统计补充 ──────────────────────────────────────────────────────────
    {
        "title": "指数族分布",
        "file_path": "math/03_probability/08_指数族分布.md",
        "tags": ["概率论", "指数族", "充分统计量", "自然参数"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第6章，生成一篇关于指数族分布的知识文档。

内容要求：
1. 指数族的标准形式：
   $$p(x | \eta) = h(x) \exp(\eta^\top T(x) - A(\eta))$$
2. 自然参数 $\eta$、充分统计量 $T(x)$、对数配分函数 $A(\eta)$
3. 常见分布的指数族形式：
   - 高斯分布
   - 伯努利分布
   - 泊松分布
   - Beta 分布
4. 矩与对数配分函数的关系：$\mathbb{E}[T(x)] = \nabla_\eta A(\eta)$
5. 共轭先验的统一框架
6. 在机器学习中的应用（GLM、变分推断、自然梯度）
7. Python 实现

要求：统一框架（LaTeX）、多分布对比、代码示例"""
    },
    {
        "title": "变量变换与概率密度变换",
        "file_path": "math/03_probability/09_变量变换.md",
        "tags": ["概率论", "变量变换", "雅可比行列式", "归一化流"],
        "difficulty": "advanced",
        "prompt": r"""参考《Mathematics for Machine Learning》第6章，生成一篇关于变量变换与概率密度变换的知识文档。

内容要求：
1. 单变量变换：$p_y(y) = p_x(g^{-1}(y)) \left|\frac{dg^{-1}}{dy}\right|$
2. 多变量变换（雅可比行列式）：
   $$p_y(y) = p_x(g^{-1}(y)) \left|\det\left(\frac{\partial g^{-1}}{\partial y}\right)\right|$$
3. 常见变换：对数变换、Box-Cox 变换
4. 逆变换采样（Inverse CDF Sampling）
5. 重参数化技巧（Reparameterization Trick）：VAE 中的应用
6. 归一化流（Normalizing Flows）简介
7. 在机器学习中的应用（生成模型、变分推断）
8. Python 实现

要求：推导清晰（LaTeX）、应用前沿、代码示例"""
    },
]


def generate_supplement_docs():
    db = SessionLocal()

    print("=" * 80)
    print("补充生成机器学习数学基础知识库（参考 math-for-ai）")
    print(f"总计 {len(SUPPLEMENT_DOCS)} 篇文档")
    print("=" * 80)

    success_count = 0
    failed_docs = []

    try:
        for i, doc_config in enumerate(SUPPLEMENT_DOCS, 1):
            print(f"\n[{i}/{len(SUPPLEMENT_DOCS)}] 生成: {doc_config['title']}")
            print(f"文件路径: {doc_config['file_path']}")

            # 断点续传：跳过已存在的文件
            from pathlib import Path
            full_path = Path(f"knowledge/ml/{doc_config['file_path']}")
            if full_path.exists():
                print(f"⏭️  已存在，跳过")
                success_count += 1
                continue

            try:
                messages = [{"role": "user", "content": doc_config["prompt"]}]
                content = knowledge_generator.llm.chat(
                    messages,
                    temperature=0.7,
                    max_tokens=6144,
                    enable_search=True
                )
                content = knowledge_generator._clean_llm_output(content)

                result = knowledge_generator.save_knowledge_doc(
                    db=db,
                    module="ml",
                    file_path=doc_config["file_path"],
                    content=content,
                    metadata={
                        'title': doc_config["title"],
                        'category': 'concept',
                        'tags': doc_config["tags"],
                        'difficulty': doc_config.get('difficulty', 'intermediate')
                    }
                )

                print(f"✅ 成功生成: {result['file_path']}")
                success_count += 1

            except Exception as e:
                print(f"❌ 失败: {str(e)}")
                failed_docs.append(doc_config['title'])

    finally:
        db.close()

    print("\n" + "=" * 80)
    print("生成完成！")
    print(f"成功: {success_count}/{len(SUPPLEMENT_DOCS)}")
    if failed_docs:
        print(f"失败 {len(failed_docs)} 篇:")
        for t in failed_docs:
            print(f"  - {t}")
    print("=" * 80)


if __name__ == "__main__":
    generate_supplement_docs()
