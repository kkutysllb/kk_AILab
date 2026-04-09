/**
 * LLM 实验结果展示组件
 * 支持多种可视化类型
 */

import React from 'react'
import { Card, Tag, Table, Empty, Spin } from 'antd'
import { LoadingOutlined } from '@ant-design/icons'

const LLM_COLOR = '#a855f7'

interface LLMExperimentResultProps {
  result: {
    metrics?: Record<string, any>
    visualization?: {
      type: string
      data: Record<string, any>
    }
    model_info?: Record<string, any>
    response?: string
    full_response?: string
    examples?: Array<{ input: string; output: string }>
    output_format?: string
    categories?: string[]
  }
  loading?: boolean
}

const LLMExperimentResult: React.FC<LLMExperimentResultProps> = ({ result, loading }) => {
  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 40 }}>
        <Spin indicator={<LoadingOutlined style={{ fontSize: 32, color: LLM_COLOR }} spin />} />
        <div style={{ marginTop: 16, color: '#9ca3af' }}>分析结果中...</div>
      </div>
    )
  }

  if (!result) {
    return <Empty description="暂无实验结果" />
  }

  const { metrics, visualization, model_info, response, full_response } = result

  // 根据 visualization type 渲染不同的展示
  const renderVisualization = () => {
    if (!visualization) return null

    switch (visualization.type) {
      case 'chat_history':
        return renderChatHistory(visualization.data)
      case 'fewshot_examples':
        return renderFewshotExamples(visualization.data)
      default:
        return renderDefaultResponse(response || full_response)
    }
  }

  // Chat History 可视化
  const renderChatHistory = (data: Record<string, any>) => {
    const messages = data.messages || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>对话历史</h4>
        {messages.map((msg: any, index: number) => (
          <Card
            key={index}
            style={{
              background: msg.role === 'user' ? '#1f2937' : '#111827',
              borderColor: msg.role === 'user' ? LLM_COLOR : '#374151',
              marginBottom: 8,
            }}
          >
            <Tag color={msg.role === 'user' ? LLM_COLOR : 'blue'}>
              {msg.role === 'user' ? '用户' : '助手'}
            </Tag>
            <div style={{ color: '#e5e7eb', marginTop: 8, whiteSpace: 'pre-wrap' }}>
              {msg.content}
            </div>
          </Card>
        ))}
        {data.summary && (
          <Card style={{ background: '#1f2937', borderColor: '#10b981', marginTop: 12 }}>
            <h5 style={{ color: '#10b981' }}>对话总结</h5>
            <p style={{ color: '#e5e7eb' }}>{data.summary}</p>
          </Card>
        )}
      </div>
    )
  }

  // Few-shot Examples 可视化
  const renderFewshotExamples = (data: Record<string, any>) => {
    const examples = data.examples || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>少样本示例</h4>
        {examples.map((ex: any, index: number) => (
          <Card
            key={index}
            style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 8 }}
          >
            <div style={{ marginBottom: 8 }}>
              <Tag color="blue">输入</Tag>
              <div style={{ color: '#e5e7eb' }}>{ex.input}</div>
            </div>
            <div>
              <Tag color="green">输出</Tag>
              <div style={{ color: '#e5e7eb' }}>{ex.output}</div>
            </div>
          </Card>
        ))}
      </div>
    )
  }

  // 默认响应展示
  const renderDefaultResponse = (responseText?: string) => {
    if (!responseText) return null
    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>模型响应</h4>
        <Card style={{ background: '#1f2937', borderColor: '#374151' }}>
          <pre style={{ color: '#e5e7eb', whiteSpace: 'pre-wrap', margin: 0 }}>
            {responseText}
          </pre>
        </Card>
      </div>
    )
  }

  return (
    <div style={{ maxHeight: 500, overflow: 'auto' }}>
      {/* 指标展示 */}
      {metrics && Object.keys(metrics).length > 0 && (
        <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 16 }}>
          <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>实验指标</h4>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            {Object.entries(metrics).map(([key, value]) => (
              <div key={key} style={{ minWidth: 100 }}>
                <div style={{ color: '#6b7280', fontSize: 12 }}>{key}</div>
                <div style={{ color: LLM_COLOR, fontSize: 18, fontWeight: 600 }}>
                  {typeof value === 'number' ? value.toFixed(2) : String(value)}
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* 可视化结果 */}
      {renderVisualization()}

      {/* 模型信息 */}
      {model_info && (
        <Card style={{ background: '#1f2937', borderColor: '#374151', marginTop: 16 }}>
          <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>模型信息</h4>
          <div style={{ color: '#9ca3af', fontSize: 13 }}>
            {Object.entries(model_info).map(([key, value]) => (
              <div key={key} style={{ marginBottom: 4 }}>
                <span style={{ color: '#60a5fa' }}>{key}:</span>{' '}
                {Array.isArray(value) ? value.join(', ') : String(value)}
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}

export default LLMExperimentResult
