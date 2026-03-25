/**
 * 知识点讲解 Tab
 * 展示课程大纲、知识点导航
 */

import { useState } from 'react'
import { Card, Tree, Empty, Button, Tag } from 'antd'
import { ReadOutlined, PlayCircleOutlined } from '@ant-design/icons'
import type { TreeDataNode } from 'antd'

interface KnowledgeTabProps {
  module: string
  color: string
}

// 知识点大纲数据结构（后续从后端获取）
const getKnowledgeTree = (module: string): TreeDataNode[] => {
  const trees: Record<string, TreeDataNode[]> = {
    ml: [
      {
        title: '基础概念',
        key: 'basics',
        children: [
          { title: '什么是机器学习', key: 'what-is-ml' },
          { title: '监督学习 vs 无监督学习', key: 'supervised-vs-unsupervised' },
          { title: '模型评估指标', key: 'evaluation-metrics' },
        ],
      },
      {
        title: '线性模型',
        key: 'linear-models',
        children: [
          { title: '线性回归', key: 'linear-regression' },
          { title: '逻辑回归', key: 'logistic-regression' },
          { title: '正则化', key: 'regularization' },
        ],
      },
      {
        title: '树模型',
        key: 'tree-models',
        children: [
          { title: '决策树', key: 'decision-tree' },
          { title: '随机森林', key: 'random-forest' },
          { title: '梯度提升', key: 'gradient-boosting' },
        ],
      },
    ],
    dl: [
      {
        title: '神经网络基础',
        key: 'nn-basics',
        children: [
          { title: '感知机', key: 'perceptron' },
          { title: '多层感知机', key: 'mlp' },
          { title: '激活函数', key: 'activation-functions' },
        ],
      },
      {
        title: '卷积神经网络',
        key: 'cnn',
        children: [
          { title: '卷积操作', key: 'convolution' },
          { title: '池化层', key: 'pooling' },
          { title: '经典网络结构', key: 'classic-architectures' },
        ],
      },
    ],
    rl: [
      {
        title: '强化学习基础',
        key: 'rl-basics',
        children: [
          { title: '马尔可夫决策过程', key: 'mdp' },
          { title: '价值函数', key: 'value-functions' },
          { title: '策略梯度', key: 'policy-gradient' },
        ],
      },
    ],
    llm: [
      {
        title: '大模型基础',
        key: 'llm-basics',
        children: [
          { title: 'Transformer架构', key: 'transformer' },
          { title: '注意力机制', key: 'attention' },
          { title: '预训练与微调', key: 'pretraining-finetuning' },
        ],
      },
    ],
  }
  return trees[module] || []
}

export default function KnowledgeTab({ module, color }: KnowledgeTabProps) {
  const [selectedKey, setSelectedKey] = useState<string>()
  const [expandedKeys, setExpandedKeys] = useState<string[]>(['basics'])

  const treeData = getKnowledgeTree(module)

  const onSelect = (selectedKeys: React.Key[]) => {
    if (selectedKeys.length > 0) {
      setSelectedKey(selectedKeys[0] as string)
    }
  }

  return (
    <div style={{ display: 'flex', gap: 16 }}>
      {/* 左侧导航树 */}
      <Card style={{ width: 300, flexShrink: 0 }}>
        <h4 style={{ marginTop: 0 }}>课程大纲</h4>
        <Tree
          treeData={treeData}
          onSelect={onSelect}
          expandedKeys={expandedKeys}
          onExpand={setExpandedKeys}
          selectedKeys={selectedKey ? [selectedKey] : []}
        />
      </Card>

      {/* 右侧内容区 */}
      <Card style={{ flex: 1 }}>
        {selectedKey ? (
          <div>
            <div style={{ marginBottom: 16 }}>
              <Tag color={color}>知识点</Tag>
              <Tag>预计阅读: 15分钟</Tag>
            </div>
            <h2>{selectedKey}</h2>
            <p style={{ color: '#666' }}>
              这里将展示知识点的详细内容，包括：
            </p>
            <ul style={{ color: '#666' }}>
              <li>概念讲解</li>
              <li>数学推导</li>
              <li>代码示例</li>
              <li>可视化演示</li>
            </ul>
            <div style={{ marginTop: 24 }}>
              <Button type="primary" icon={<ReadOutlined />} style={{ marginRight: 8 }}>
                阅读详细文档
              </Button>
              <Button icon={<PlayCircleOutlined />}>
                开始相关实验
              </Button>
            </div>
          </div>
        ) : (
          <Empty description="请从左侧选择一个知识点开始学习" />
        )}
      </Card>
    </div>
  )
}
