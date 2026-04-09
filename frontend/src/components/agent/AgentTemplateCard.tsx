/**
 * Agent 实验卡片组件
 */

import React from 'react'
import { Card, Tag, Button, Space } from 'antd'
import { PlayCircleOutlined } from '@ant-design/icons'
import type { AgentExperimentTemplate } from '../../types'

const AGENT_COLOR = '#f59e0b'

interface AgentTemplateCardProps {
  template: AgentExperimentTemplate
  onClick?: () => void
  onRun?: () => void
  loading?: boolean
}

const categoryLabels: Record<string, string> = {
  reasoning: '推理',
  tools: '工具',
  memory: '记忆',
  planning: '规划',
}

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
}

const AgentTemplateCard: React.FC<AgentTemplateCardProps> = ({
  template,
  onClick,
  onRun,
  loading = false,
}) => {
  return (
    <Card
      hoverable
      onClick={onClick}
      style={{
        background: '#1f2937',
        borderColor: '#374151',
        borderRadius: 12,
        height: '100%',
      }}
      styles={{
        body: { padding: 16 }
      }}
    >
      {/* 标题和标签 */}
      <div style={{ marginBottom: 12 }}>
        <div style={{
          fontSize: 15,
          fontWeight: 600,
          color: '#f9fafb',
          marginBottom: 8,
          lineHeight: 1.4,
        }}>
          {template.name}
        </div>
        <Space size={4} wrap>
          <Tag
            style={{
              background: `${AGENT_COLOR}20`,
              borderColor: `${AGENT_COLOR}40`,
              color: AGENT_COLOR,
              fontSize: 11,
            }}
          >
            {categoryLabels[template.category] || template.category}
          </Tag>
          <Tag
            style={{
              background: `${difficultyColors[template.difficulty] || '#6b7280'}20`,
              borderColor: `${difficultyColors[template.difficulty] || '#6b7280'}40`,
              color: difficultyColors[template.difficulty] || '#6b7280',
              fontSize: 11,
            }}
          >
            {template.difficulty}
          </Tag>
        </Space>
      </div>

      {/* 描述 */}
      <p style={{
        fontSize: 13,
        color: '#9ca3af',
        marginBottom: 16,
        lineHeight: 1.5,
        overflow: 'hidden',
        display: '-webkit-box',
        WebkitLineClamp: 2,
        WebkitBoxOrient: 'vertical',
      }}>
        {template.purpose}
      </p>

      {/* 操作按钮 */}
      <Button
        type="primary"
        icon={<PlayCircleOutlined />}
        loading={loading}
        onClick={(e) => {
          e.stopPropagation()
          onRun?.()
        }}
        style={{
          width: '100%',
          background: AGENT_COLOR,
          borderColor: AGENT_COLOR,
        }}
      >
        运行实验
      </Button>
    </Card>
  )
}

export default AgentTemplateCard
