/**
 * Agent 自定义实验向导
 * 支持任务配置和参数设置
 */

import React, { useState } from 'react'
import { Modal, Steps, Button, Card, Input, App, Select, Slider, Tag, Space } from 'antd'
import { PlayCircleOutlined, SaveOutlined } from '@ant-design/icons'
import { agentApi } from '../../api'

const { TextArea } = Input
const AGENT_COLOR = '#f59e0b'

interface AgentCustomExperimentWizardProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

// 算法类型
const ALGORITHM_TYPES = [
  { value: 'react', label: 'ReAct 推理', category: 'reasoning' },
  { value: 'tool_use', label: '基础工具调用', category: 'tools' },
  { value: 'task_decomposition', label: '任务分解', category: 'planning' },
  { value: 'tot', label: '思维树', category: 'reasoning' },
  { value: 'multi_tool', label: '多工具组合', category: 'tools' },
  { value: 'reflexion', label: '反思与改进', category: 'planning' },
  { value: 'memory', label: '对话记忆', category: 'memory' },
  { value: 'long_term_memory', label: '长期记忆', category: 'memory' },
]

// 可用工具
const TOOL_OPTIONS = [
  { value: 'calculator', label: '计算器' },
  { value: 'search', label: '搜索' },
  { value: 'weather', label: '天气查询' },
  { value: 'wiki', label: '百科查询' },
]

const AgentCustomExperimentWizard: React.FC<AgentCustomExperimentWizardProps> = ({
  visible,
  onClose,
  onSuccess,
}) => {
  const { message: msg } = App.useApp()
  const [currentStep, setCurrentStep] = useState(0)
  const [loading, setLoading] = useState(false)

  // 基本信息
  const [expName, setExpName] = useState('')
  const [algorithm, setAlgorithm] = useState('react')

  // 任务配置
  const [task, setTask] = useState('')
  const [selectedTools, setSelectedTools] = useState<string[]>(['calculator'])
  const [maxSteps, setMaxSteps] = useState(5)

  // 参数配置
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(800)

  const steps = [
    { title: '基本信息', description: '实验名称和算法' },
    { title: '任务配置', description: '任务和工具' },
    { title: '参数设置', description: '模型参数' },
    { title: '确认运行', description: '检查并运行' },
  ]

  const handleNext = () => {
    if (currentStep === 0 && !expName.trim()) {
      msg.warning('请输入实验名称')
      return
    }
    if (currentStep === 1 && !task.trim()) {
      msg.warning('请输入任务描述')
      return
    }
    setCurrentStep(prev => Math.min(prev + 1, steps.length - 1))
  }

  const handlePrev = () => setCurrentStep(prev => Math.max(prev - 1, 0))

  const handleRun = async () => {
    setLoading(true)
    try {
      const params: Record<string, any> = {
        task,
        tools: selectedTools,
        max_steps: maxSteps,
        temperature,
        max_tokens: maxTokens,
      }

      const response = await agentApi.runTemplate(algorithm, params)
      msg.success('实验运行成功！')
      handleClose()
      onSuccess?.()
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '运行失败')
    } finally {
      setLoading(false)
    }
  }

  const handleClose = () => {
    setCurrentStep(0)
    setExpName('')
    setAlgorithm('react')
    setTask('')
    setSelectedTools(['calculator'])
    setMaxSteps(5)
    setTemperature(0.7)
    setMaxTokens(800)
    onClose()
  }

  const getAlgorithmLabel = (algo: string) => {
    return ALGORITHM_TYPES.find(a => a.value === algo)?.label || algo
  }

  const renderStepContent = () => {
    switch (currentStep) {
      case 0:
        return (
          <div space direction="vertical" style={{ width: '100%' }}>
            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                实验名称 *
              </label>
              <Input
                value={expName}
                onChange={e => setExpName(e.target.value)}
                placeholder="输入实验名称"
                style={{ background: '#1f2937', borderColor: '#374151' }}
              />
            </div>
            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                Agent 算法 *
              </label>
              <Select
                value={algorithm}
                onChange={setAlgorithm}
                style={{ width: '100%' }}
                options={ALGORITHM_TYPES}
                optionFilterProp="label"
              />
            </div>
            <div style={{ marginTop: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#9ca3af', fontSize: 12 }}>
                算法说明
              </label>
              <div style={{ fontSize: 13, color: '#6b7280' }}>
                {algorithm === 'react' && 'ReAct = Reasoning + Acting，结合推理和动作执行，通过思考-行动-观察循环解决问题'}
                {algorithm === 'tool_use' && '基础工具调用，让 Agent 直接调用外部工具完成简单任务'}
                {algorithm === 'task_decomposition' && '将复杂任务分解为简单子任务，逐步执行'}
                {algorithm === 'tot' && '思维树 (Tree of Thought)，探索多种推理路径'}
                {algorithm === 'multi_tool' && '多工具组合，链式调用多个工具完成复杂任务'}
                {algorithm === 'reflexion' && '反思与改进，执行后进行自我反思和优化'}
                {algorithm === 'memory' && '对话记忆，记住对话历史实现连续对话'}
                {algorithm === 'long_term_memory' && '长期记忆，模拟向量数据库检索'}
              </div>
            </div>
          </div>
        )

      case 1:
        return (
          <div>
            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                任务描述 *
              </label>
              <TextArea
                value={task}
                onChange={e => setTask(e.target.value)}
                placeholder="输入要完成的 Agent 任务，例如：计算 2345 * 6789 并解释结果"
                rows={4}
                style={{ background: '#1f2937', borderColor: '#374151' }}
              />
            </div>

            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                可用工具
              </label>
              <Select
                mode="multiple"
                value={selectedTools}
                onChange={setSelectedTools}
                style={{ width: '100%' }}
                options={TOOL_OPTIONS}
                placeholder="选择工具（可多选）"
              />
            </div>

            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                最大步数: {maxSteps}
              </label>
              <Slider
                min={1}
                max={10}
                step={1}
                value={maxSteps}
                onChange={setMaxSteps}
                marks={{ 1: '1', 5: '5', 10: '10' }}
              />
              <div style={{ fontSize: 12, color: '#9ca3af' }}>
                Agent 最大执行步数（适用于 ReAct、多工具等迭代算法）
              </div>
            </div>
          </div>
        )

      case 2:
        return (
          <div>
            <div style={{ marginBottom: 24 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                Temperature: {temperature.toFixed(1)}
              </label>
              <Slider
                min={0}
                max={1}
                step={0.1}
                value={temperature}
                onChange={setTemperature}
                marks={{ 0: '0', 0.5: '0.5', 1: '1' }}
              />
              <div style={{ fontSize: 12, color: '#9ca3af' }}>
                较低值更确定，较高值更有创造性
              </div>
            </div>

            <div style={{ marginBottom: 24 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                Max Tokens: {maxTokens}
              </label>
              <Slider
                min={100}
                max={2000}
                step={100}
                value={maxTokens}
                onChange={setMaxTokens}
                marks={{ 100: '100', 1000: '1000', 2000: '2000' }}
              />
              <div style={{ fontSize: 12, color: '#9ca3af' }}>
                最大输出 token 数
              </div>
            </div>
          </div>
        )

      case 3:
        return (
          <div>
            <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 16 }}>
              <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>基本信息</h4>
              <div style={{ color: '#9ca3af' }}>
                <div>名称: {expName}</div>
                <div>算法: {getAlgorithmLabel(algorithm)}</div>
              </div>
            </Card>

            <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 16 }}>
              <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>任务配置</h4>
              <div style={{ color: '#9ca3af' }}>
                <div>任务: {task || '(未输入)'}</div>
                <div>工具: {selectedTools.join(', ')}</div>
                <div>最大步数: {maxSteps}</div>
              </div>
            </Card>

            <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 16 }}>
              <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>参数配置</h4>
              <div style={{ color: '#9ca3af' }}>
                <div>Temperature: {temperature.toFixed(1)}</div>
                <div>Max Tokens: {maxTokens}</div>
              </div>
            </Card>
          </div>
        )

      default:
        return null
    }
  }

  return (
    <Modal
      title="Agent 自定义实验"
      open={visible}
      onCancel={handleClose}
      footer={[
        <Button key="cancel" onClick={handleClose}>
          取消
        </Button>,
        currentStep > 0 && (
          <Button key="prev" onClick={handlePrev}>
            上一步
          </Button>
        ),
        currentStep < steps.length - 1 ? (
          <Button key="next" type="primary" onClick={handleNext}>
            下一步
          </Button>
        ) : (
          <Button
            key="run"
            type="primary"
            icon={<PlayCircleOutlined />}
            loading={loading}
            onClick={handleRun}
            style={{ background: AGENT_COLOR, borderColor: AGENT_COLOR }}
          >
            运行实验
          </Button>
        ),
      ]}
      width={700}
    >
      <Steps
        current={currentStep}
        items={steps}
        style={{ marginBottom: 24 }}
        size="small"
      />

      <div style={{ minHeight: 300 }}>
        {renderStepContent()}
      </div>
    </Modal>
  )
}

export default AgentCustomExperimentWizard
