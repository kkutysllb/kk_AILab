/**
 * Agent 实验结果展示组件
 * 支持多种可视化类型
 */

import React from 'react'
import { Card, Tag, Timeline, Steps, Table, Empty, Spin } from 'antd'
import { CheckCircleOutlined, CloseCircleOutlined, LoadingOutlined } from '@ant-design/icons'

const AGENT_COLOR = '#f59e0b'

interface AgentExperimentResultProps {
  result: {
    metrics?: Record<string, any>
    visualization?: {
      type: string
      data: Record<string, any>
    }
    model_info?: Record<string, any>
    response?: string
    steps?: Array<{
      thought?: string
      action?: string
      action_input?: string
      observation?: string
    }>
    final_answer?: string
    tool_calls?: Array<{ tool: string; status: string }>
    tool_chain?: Array<{ step: number; tool: string; input: string; output: string }>
    paths?: Array<{
      path_id: number
      steps: string[]
      conclusion: string
    }>
  }
  loading?: boolean
}

const AgentExperimentResult: React.FC<AgentExperimentResultProps> = ({ result, loading }) => {
  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: 40 }}>
        <Spin indicator={<LoadingOutlined style={{ fontSize: 32, color: AGENT_COLOR }} spin />} />
        <div style={{ marginTop: 16, color: '#9ca3af' }}>分析结果中...</div>
      </div>
    )
  }

  if (!result) {
    return <Empty description="暂无实验结果" />
  }

  const { metrics, visualization, model_info, response, steps, final_answer } = result

  // 根据 visualization type 渲染不同的展示
  const renderVisualization = () => {
    if (!visualization) return null

    switch (visualization.type) {
      case 'agent_trace':
        return renderAgentTrace(visualization.data)
      case 'tool_chain':
        return renderToolChain(visualization.data)
      case 'thought_tree':
        return renderThoughtTree(visualization.data)
      case 'task_tree':
        return renderTaskTree(visualization.data)
      case 'reflexion':
        return renderReflexion(visualization.data)
      case 'memory_retrieval':
        return renderMemoryRetrieval(visualization.data)
      case 'tool_calls':
        return renderToolCalls(visualization.data)
      default:
        return renderDefaultResponse(response)
    }
  }

  // Agent Trace (ReAct) 可视化
  const renderAgentTrace = (data: Record<string, any>) => {
    const traceSteps = data.steps || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>执行步骤</h4>
        <Timeline
          items={traceSteps.map((step: any, index: number) => ({
            color: step.observation ? 'green' : 'blue',
            children: (
              <div style={{ color: '#9ca3af' }}>
                {step.thought && (
                  <div style={{ marginBottom: 8 }}>
                    <Tag color="blue">Thought</Tag>
                    <div style={{ fontSize: 13 }}>{step.thought}</div>
                  </div>
                )}
                {step.action && (
                  <div style={{ marginBottom: 8 }}>
                    <Tag color="purple">Action</Tag>
                    <span style={{ color: AGENT_COLOR }}>{step.action}</span>
                    {step.action_input && <span> → {step.action_input}</span>}
                  </div>
                )}
                {step.observation && (
                  <div style={{ marginBottom: 8 }}>
                    <Tag color="green">Observation</Tag>
                    <div style={{ fontSize: 13 }}>{step.observation}</div>
                  </div>
                )}
              </div>
            ),
          }))}
        />
        {data.final_answer && (
          <Card style={{ background: '#1f2937', borderColor: AGENT_COLOR, marginTop: 16 }}>
            <h4 style={{ color: AGENT_COLOR }}>最终答案</h4>
            <p style={{ color: '#e5e7eb' }}>{data.final_answer}</p>
          </Card>
        )}
      </div>
    )
  }

  // Tool Chain 可视化
  const renderToolChain = (data: Record<string, any>) => {
    const chain = data.tool_chain || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>工具调用链</h4>
        <Steps
          direction="vertical"
          size="small"
          items={chain.map((item: any, index: number) => ({
            title: (
              <span style={{ color: AGENT_COLOR }}>
                {index + 1}. {item.tool}
              </span>
            ),
            description: (
              <div style={{ color: '#9ca3af', fontSize: 12 }}>
                <div>输入: {item.input}</div>
                <div>输出: {item.output}</div>
              </div>
            ),
          }))}
        />
      </div>
    )
  }

  // Thought Tree 可视化
  const renderThoughtTree = (data: Record<string, any>) => {
    const paths = data.paths || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>思维路径</h4>
        {paths.map((path: any) => (
          <Card
            key={path.path_id}
            style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 12 }}
          >
            <h5 style={{ color: AGENT_COLOR }}>路径 {path.path_id}</h5>
            <div style={{ color: '#9ca3af', fontSize: 13 }}>
              {path.steps?.map((step: string, i: number) => (
                <div key={i} style={{ marginBottom: 4 }}>• {step}</div>
              ))}
              {path.conclusion && (
                <div style={{ marginTop: 8, color: '#10b981' }}>
                  结论: {path.conclusion}
                </div>
              )}
            </div>
          </Card>
        ))}
      </div>
    )
  }

  // Task Tree 可视化
  const renderTaskTree = (data: Record<string, any>) => {
    const taskSteps = data.steps || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>任务分解</h4>
        <Steps
          direction="vertical"
          size="small"
          current={taskSteps.length - 1}
          items={taskSteps.map((step: string, index: number) => ({
            title: (
              <span style={{ color: '#e5e7eb' }}>
                步骤 {index + 1}
              </span>
            ),
            description: (
              <span style={{ color: '#9ca3af' }}>{step}</span>
            ),
          }))}
        />
      </div>
    )
  }

  // Reflexion 可视化
  const renderReflexion = (data: Record<string, any>) => {
    return (
      <div>
        <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 12 }}>
          <h5 style={{ color: '#9ca3af' }}>初始回答</h5>
          <p style={{ color: '#e5e7eb' }}>{data.initial_response}</p>
        </Card>
        <Card style={{ background: '#1f2937', borderColor: AGENT_COLOR, marginBottom: 12 }}>
          <h5 style={{ color: AGENT_COLOR }}>反思与改进</h5>
          <p style={{ color: '#e5e7eb' }}>{data.reflected_response}</p>
        </Card>
      </div>
    )
  }

  // Memory Retrieval 可视化
  const renderMemoryRetrieval = (data: Record<string, any>) => {
    const memories = data.retrieved_memories || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>记忆检索</h4>
        <Table
          dataSource={memories.map((m: any, i: number) => ({
            key: i,
            content: m.content,
            relevance: m.relevance,
          }))}
          columns={[
            { title: '记忆内容', dataIndex: 'content', key: 'content' },
            {
              title: '相关度',
              dataIndex: 'relevance',
              key: 'relevance',
              render: (v: number) => <Tag color={v > 0.9 ? 'green' : v > 0.8 ? 'blue' : 'default'}>{v.toFixed(2)}</Tag>
            },
          ]}
          pagination={false}
          size="small"
        />
      </div>
    )
  }

  // Tool Calls 可视化
  const renderToolCalls = (data: Record<string, any>) => {
    const calls = data.tool_calls || []

    return (
      <div>
        <h4 style={{ color: '#e5e7eb', marginBottom: 16 }}>工具调用</h4>
        <Table
          dataSource={calls.map((c: any, i: number) => ({ key: i, ...c }))}
          columns={[
            { title: '工具', dataIndex: 'tool', key: 'tool' },
            {
              title: '状态',
              dataIndex: 'status',
              key: 'status',
              render: (s: string) => (
                s === 'executed' ? <CheckCircleOutlined style={{ color: '#10b981' }} /> : <CloseCircleOutlined style={{ color: '#ef4444' }} />
              ),
            },
          ]}
          pagination={false}
          size="small"
        />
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
          <pre style={{ color: '#9ca3af', whiteSpace: 'pre-wrap', margin: 0 }}>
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
                <div style={{ color: AGENT_COLOR, fontSize: 18, fontWeight: 600 }}>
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

export default AgentExperimentResult
