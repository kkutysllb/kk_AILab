/**
 * RL 实验卡片
 */

import React, { useState } from 'react'
import { Card, Tag, Button, Spin, App } from 'antd'
import { PlayCircleOutlined, EyeOutlined } from '@ant-design/icons'
import type { ExperimentTemplate } from '../../types/ml'
import { rlApi } from '../../api'

interface RLExperimentCardProps {
  template: ExperimentTemplate
  onRun: (templateId: string, results: any) => void
  onDetail: (template: ExperimentTemplate) => void
}

const categoryLabels: Record<string, string> = {
  foundation: '基础概念',
  planning: 'MDP/动态规划',
  value_based: '基于价值',
  policy_based: '基于策略',
  advanced: '高级策略',
  environments: '经典环境',
}

const categoryColors: Record<string, string> = {
  foundation: '#10b981',
  planning: '#3b82f6',
  value_based: '#f59e0b',
  policy_based: '#8b5cf6',
  advanced: '#ef4444',
  environments: '#06b6d4',
}

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
}

const RLExperimentCard: React.FC<RLExperimentCardProps> = ({
  template,
  onRun,
  onDetail,
}) => {
  const { message: msg } = App.useApp()
  const [loading, setLoading] = useState(false)

  const handleRun = async () => {
    setLoading(true)
    try {
      const res = await rlApi.runTemplate(template.id)
      msg.success('实验启动成功')
      onRun(template.id, res.data)
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '启动失败')
    } finally {
      setLoading(false)
    }
  }

  return (
    <Card
      hoverable
      style={{
        background: '#1f2937',
        border: '1px solid #374151',
        height: '100%',
      }}
      styles={{ body: { height: '100%', display: 'flex', flexDirection: 'column' } }}
      actions={[
        <Button
          key="run"
          type="text"
          icon={<PlayCircleOutlined />}
          loading={loading}
          onClick={handleRun}
          style={{ color: '#06b6d4' }}
        >
          运行
        </Button>,
        <Button
          key="detail"
          type="text"
          icon={<EyeOutlined />}
          onClick={() => onDetail(template)}
          style={{ color: '#9ca3af' }}
        >
          详情
        </Button>,
      ]}
    >
      <div style={{ flex: 1 }}>
        <div style={{ display: 'flex', gap: 8, marginBottom: 12, flexWrap: 'wrap' }}>
          <Tag style={{ background: categoryColors[template.category] || '#3b82f6', border: 'none', color: '#fff' }}>
            {categoryLabels[template.category] || template.category}
          </Tag>
          <Tag style={{ background: difficultyColors[template.difficulty] + '20', color: difficultyColors[template.difficulty], borderColor: difficultyColors[template.difficulty] }}>
            {template.difficulty}
          </Tag>
        </div>

        <h3 style={{ color: '#f9fafb', marginBottom: 8, fontSize: 16 }}>{template.name}</h3>

        <p style={{ color: '#9ca3af', fontSize: 13, lineHeight: 1.6, marginBottom: 12 }}>
          {template.purpose}
        </p>

        <div style={{ color: '#6b7280', fontSize: 12 }}>
          <div>环境: {template.dataset?.name}</div>
          <div>算法: {template.algorithm}</div>
        </div>
      </div>
    </Card>
  )
}

export default RLExperimentCard