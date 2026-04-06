/**
 * RL 实验卡片
 * 与 DL ExperimentCard 保持一致风格
 */

import React, { useState } from 'react'
import { Card, Tag, Button, App } from 'antd'
import { PlayCircleOutlined, EyeOutlined, CheckCircleOutlined } from '@ant-design/icons'
import { rlTemplateApi } from '../../api/rl/template'
import type { ExperimentTemplate } from '../../types/ml'

const { Meta } = Card

const RL_COLOR = '#00ff88'

interface RLExperimentCardProps {
  template: ExperimentTemplate
  onDetail?: (template: ExperimentTemplate) => void
  onRun?: (templateId: string, results: any) => void
}

const categoryLabels: Record<string, string> = {
  foundation: '基础概念',
  planning: 'MDP/动态规划',
  value_based: '基于价值',
  policy_based: '基于策略',
  advanced: '高级策略',
  environments: '经典环境',
}

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
}

const RLExperimentCard: React.FC<RLExperimentCardProps> = ({
  template,
  onDetail,
  onRun,
}) => {
  const { message: msg } = App.useApp()
  const [loading, setLoading] = useState(false)

  const handleRun = async () => {
    setLoading(true)
    try {
      const response = await rlTemplateApi.runTemplate(template.id)
      msg.success('实验启动成功')
      onRun?.(template.id, response.data)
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
          style={{ background: RL_COLOR, borderColor: RL_COLOR }}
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
              {categoryLabels[template.category] || template.category}
            </Tag>
            {template.difficulty && (
              <Tag style={{
                background: difficultyColors[template.difficulty] + '20',
                borderColor: difficultyColors[template.difficulty],
                color: difficultyColors[template.difficulty],
              }}>
                {template.difficulty}
              </Tag>
            )}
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
              <strong style={{ fontSize: 12, color: '#9ca3af' }}>环境</strong>
              <p style={{ fontSize: 13, color: '#d1d5db', margin: '4px 0' }}>
                {template.dataset?.name || template.dataset?.description}
              </p>
              <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                <CheckCircleOutlined style={{ color: '#10b981', fontSize: 12 }} />
                <span style={{ fontSize: 12, color: '#10b981' }}>内置环境</span>
              </div>
            </div>

            <div>
              <strong style={{ fontSize: 12, color: '#9ca3af' }}>算法</strong>
              <p style={{ fontSize: 13, color: '#60a5fa', margin: '4px 0' }}>
                {template.algorithm}
              </p>
            </div>
          </div>
        }
      />
    </Card>
  )
}

export default RLExperimentCard
