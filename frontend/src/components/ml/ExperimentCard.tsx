import React, { useState } from 'react';
import { Card, Tag, Button, Tooltip, message, Modal } from 'antd';
import { PlayCircleOutlined, EyeOutlined, CheckCircleOutlined, CodeOutlined } from '@ant-design/icons';
import CodeBlock from './CodeBlock';
import type { ExperimentTemplate } from '../../types/ml';
import { templateApi } from '../../api/ml/template';

const { Meta } = Card;

interface ExperimentCardProps {
  template: ExperimentTemplate;
  onRun?: (templateId: string, results: any) => void;
  onDetail?: (template: ExperimentTemplate) => void;
}

const categoryColors: Record<string, string> = {
  supervised: 'blue',
  unsupervised: 'green',
  evaluation: 'orange',
  pgm: 'purple',
};

const categoryLabels: Record<string, string> = {
  supervised: '监督学习',
  unsupervised: '无监督学习',
  evaluation: '模型评估',
  pgm: '概率图模型',
};

const defaultCode: Record<string, string> = {
  linear_regression: `from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

# 生成数据
X, y = make_regression(n_samples=1000, n_features=4, noise=0.1)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# 训练模型
model = LinearRegression()
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)`,

  logistic_regression: `from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=4)
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)`,

  decision_tree: `from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)`,

  random_forest: `from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

accuracy = model.score(X_test, y_test)`,

  svm: `from sklearn.svm import SVC
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500)
model = SVC(kernel='rbf')
model.fit(X, y)`,

  knn: `from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X, y)`,

  naive_bayes: `from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000)
model = GaussianNB()
model.fit(X, y)`,

  kmeans: `from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=500, centers=4)
model = KMeans(n_clusters=4)
labels = model.fit_predict(X)`,

  pca: `from sklearn.decomposition import PCA
from sklearn.datasets import make_classification

X, _ = make_classification(n_samples=500, n_features=10)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)`,

  dbscan: `from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=500)
model = DBSCAN(eps=0.5, min_samples=5)
labels = model.fit_predict(X)`,

  cross_validation: `from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

model = RandomForestClassifier(n_estimators=100)
scores = cross_val_score(model, X, y, cv=5)`,

  roc_curve: `from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.metrics import roc_curve, auc

X, y = make_classification(n_samples=1000)
model = LogisticRegression()
model.fit(X, y)
y_prob = model.predict_proba(X)[:, 1]
fpr, tpr, _ = roc_curve(y, y_prob)
roc_auc = auc(fpr, tpr)`,

  learning_curve: `from sklearn.model_selection import learning_curve
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000)
model = LogisticRegression(max_iter=1000)
train_sizes, train_scores, test_scores = learning_curve(
    model, X, y, train_sizes=[0.1, 0.3, 0.5, 0.7, 1.0]
)`,

  bayesian_network: `from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# 定义模型结构
model = BayesianNetwork([
    ('D', 'I'), ('I', 'G'), ('D', 'S'), ('G', 'L')
])

# 添加条件概率表...
model.add_cpds(d_cpd, i_cpd, g_cpd, s_cpd, l_cpd)

# 推理
inference = VariableElimination(model)
result = inference.query(variables=['L'], evidence={'D': 'high'})`,

  hmm: `import numpy as np

# HMM 参数
pi = np.array([0.6, 0.4])  # 初始概率
A = np.array([[0.7, 0.3], [0.4, 0.6]])  # 转移矩阵
B = np.array([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])  # 发射矩阵

# 前向算法
def forward(obs_seq, pi, A, B):
    alpha = np.zeros((len(obs_seq), len(pi)))
    alpha[0] = pi * B[:, obs_seq[0]]
    # ...
    return alpha

# 维特比解码
def viterbi(obs_seq, pi, A, B):
    # ...`,

  markov_chain: `import numpy as np

# AR(1) 过程: X_t = mu + phi * X_{t-1} + epsilon
mu, phi, sigma = 0.0, 0.9, 1.0
states = [0.0]
for _ in range(1000):
    epsilon = np.random.normal(0, sigma)
    states.append(mu + phi * states[-1] + epsilon)`,
};

const ExperimentCard: React.FC<ExperimentCardProps> = ({
  template,
  onRun,
  onDetail,
}) => {
  const [loading, setLoading] = useState(false);
  const [codeModalVisible, setCodeModalVisible] = useState(false);
  const code = template.code || defaultCode[template.algorithm] || '# 暂无代码';

  const handleRun = async () => {
    setLoading(true);
    try {
      const response = await templateApi.runTemplate(template.id);
      message.success('实验运行成功');
      onRun?.(template.id, response.data.results);
    } catch (error: any) {
      message.error(error.response?.data?.message || '运行失败');
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card
      hoverable
      style={{
        height: '100%',
        background: '#1f2937',
        border: '1px solid #374151',
      }}
      styles={{
        body: { background: '#1f2937' },
        actions: { background: '#1f2937', marginTop: 0, borderTop: '1px solid #374151' },
      }}
      actions={[
        <Button
          type="primary"
          icon={<PlayCircleOutlined />}
          loading={loading}
          onClick={handleRun}
          style={{ background: '#3b82f6', borderColor: '#3b82f6' }}
        >
          运行实验
        </Button>,
        <Button
          icon={<EyeOutlined />}
          onClick={() => onDetail?.(template)}
          style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
        >
          查看详情
        </Button>,
      ]}
    >
      <Meta
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <span style={{ color: '#f9fafb', fontSize: 14, fontWeight: 600 }}>{template.name}</span>
            <Tag style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}>
              {categoryLabels[template.category]}
            </Tag>
          </div>
        }
        description={
          <div style={{ marginTop: 12 }}>
            <div style={{ marginBottom: 8 }}>
              <strong style={{ fontSize: 12, color: '#9ca3af' }}>实验目的</strong>
              <p style={{ fontSize: 13, color: '#d1d5db', margin: '4px 0 8px 0' }}>
                {template.purpose}
              </p>
            </div>

            <div style={{ marginBottom: 8 }}>
              <strong style={{ fontSize: 12, color: '#9ca3af' }}>数据集</strong>
              <p style={{ fontSize: 13, color: '#d1d5db', margin: '4px 0' }}>
                {template.dataset.source}
              </p>
              <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                {template.dataset.autoLoad ? (
                  <>
                    <CheckCircleOutlined style={{ color: '#10b981', fontSize: 12 }} />
                    <span style={{ fontSize: 12, color: '#10b981' }}>自动获取</span>
                  </>
                ) : (
                  <>
                    <span style={{ fontSize: 12, color: '#f59e0b' }}>需上传</span>
                    {template.dataset.uploadRequired && (
                      <Tooltip title={template.dataset.uploadRequired}>
                        <span style={{ fontSize: 12, color: '#6b7280', marginLeft: 4 }}>?</span>
                      </Tooltip>
                    )}
                  </>
                )}
              </div>
            </div>

            <div>
              <Button
                icon={<CodeOutlined />}
                onClick={() => setCodeModalVisible(true)}
                style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
              >
                查看代码
              </Button>
            </div>

            <Modal
              title={<span style={{ color: '#f9fafb' }}>代码详情</span>}
              open={codeModalVisible}
              onCancel={() => setCodeModalVisible(false)}
              footer={null}
              width={800}
              styles={{
                body: { maxHeight: 'calc(100vh - 200px)', overflow: 'auto', background: '#1f2937' },
                header: { background: '#1f2937', borderBottom: '1px solid #374151' },
              }}
            >
              <CodeBlock code={code} />
            </Modal>
          </div>
        }
      />
    </Card>
  );
};

export default ExperimentCard;
