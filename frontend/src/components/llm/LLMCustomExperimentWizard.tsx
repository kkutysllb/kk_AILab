/**
 * LLM 自定义实验向导
 * 支持 Prompt 模板编辑和参数配置
 */

import React, { useState } from 'react'
import { Modal, Steps, Button, Card, Input, App, Select, Slider, Tag, Space } from 'antd'
import { PlayCircleOutlined, SaveOutlined } from '@ant-design/icons'
import { llmApi } from '../../api'

const { TextArea } = Input
const LLM_COLOR = '#a855f7'

interface LLMCustomExperimentWizardProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

// 默认 Prompt 模板
const DEFAULT_PROMPT = `# Prompt 模板

请根据以下输入完成任务：

输入：{{input}}

要求：
1. 简洁明了
2. 有条理
3. 准确回答
`

const EXPERIMENT_TYPES = [
  { value: 'basic_chat', label: '基础对话', category: 'chat' },
  { value: 'fewshot_chat', label: '少样本学习', category: 'prompt' },
  { value: 'cot_chat', label: '思维链推理', category: 'prompt' },
  { value: 'structured_output', label: '结构化输出', category: 'prompt' },
  { value: 'text_classification', label: '文本分类', category: 'application' },
  { value: 'summarization', label: '文本摘要', category: 'application' },
]

const LLMCustomExperimentWizard: React.FC<LLMCustomExperimentWizardProps> = ({
  visible,
  onClose,
  onSuccess,
}) => {
  const { message: msg } = App.useApp()
  const [currentStep, setCurrentStep] = useState(0)
  const [loading, setLoading] = useState(false)

  // 基本信息
  const [expName, setExpName] = useState('')
  const [expDescription, setExpDescription] = useState('')
  const [experimentType, setExperimentType] = useState('basic_chat')

  // Prompt 配置
  const [promptTemplate, setPromptTemplate] = useState(DEFAULT_PROMPT)
  const [taskInput, setTaskInput] = useState('')
  const [examples, setExamples] = useState<Array<{ input: string; output: string }>>([
    { input: '示例1', output: '输出1' },
  ])

  // 参数配置
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(500)

  const steps = [
    { title: '基本信息', description: '实验名称和类型' },
    { title: 'Prompt 配置', description: '模板和任务输入' },
    { title: '参数设置', description: '模型参数' },
    { title: '确认运行', description: '检查并运行' },
  ]

  const handleNext = () => {
    if (currentStep === 0 && !expName.trim()) {
      msg.warning('请输入实验名称')
      return
    }
    setCurrentStep(prev => Math.min(prev + 1, steps.length - 1))
  }

  const handlePrev = () => setCurrentStep(prev => Math.max(prev - 1, 0))

  const handleRun = async () => {
    setLoading(true)
    try {
      // 根据实验类型构建参数
      let params: Record<string, any> = {
        temperature,
        max_tokens: maxTokens,
      }

      switch (experimentType) {
        case 'basic_chat':
          params.user_message = taskInput
          params.system_prompt = promptTemplate
          break
        case 'fewshot_chat':
          params.task_prompt = promptTemplate
          params.examples = examples
          params.task = taskInput
          break
        case 'cot_chat':
          params.task = taskInput
          params.enable_cot = true
          break
        case 'structured_output':
          params.task = taskInput
          params.output_format = 'json'
          params.schema = { result: '输出结果' }
          break
        case 'text_classification':
          params.task = taskInput
          params.categories = ['正面', '负面', '中性']
          break
        case 'summarization':
          params.task = taskInput
          break
        default:
          params.user_message = taskInput
      }

      const response = await llmApi.runTemplate(experimentType, params)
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
    setExpDescription('')
    setExperimentType('basic_chat')
    setPromptTemplate(DEFAULT_PROMPT)
    setTaskInput('')
    setExamples([{ input: '示例1', output: '输出1' }])
    setTemperature(0.7)
    setMaxTokens(500)
    onClose()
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
                实验描述
              </label>
              <TextArea
                value={expDescription}
                onChange={e => setExpDescription(e.target.value)}
                placeholder="输入实验描述（可选）"
                rows={3}
                style={{ background: '#1f2937', borderColor: '#374151' }}
              />
            </div>
            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                实验类型 *
              </label>
              <Select
                value={experimentType}
                onChange={setExperimentType}
                style={{ width: '100%' }}
                options={EXPERIMENT_TYPES}
              />
            </div>
          </div>
        )

      case 1:
        return (
          <div>
            {experimentType === 'fewshot_chat' && (
              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                  Prompt 模板（使用 {'{{input}}'} 作为输入变量）
                </label>
                <TextArea
                  value={promptTemplate}
                  onChange={e => setPromptTemplate(e.target.value)}
                  rows={6}
                  style={{ background: '#1f2937', borderColor: '#374151' }}
                />
              </div>
            )}

            {experimentType === 'fewshot_chat' && (
              <div style={{ marginBottom: 16 }}>
                <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                  少样本示例
                </label>
                {examples.map((ex, i) => (
                  <Card
                    key={i}
                    size="small"
                    style={{ marginBottom: 8, background: '#1f2937', borderColor: '#374151' }}
                  >
                    <Space direction="vertical" style={{ width: '100%' }}>
                      <Input
                        placeholder="输入"
                        value={ex.input}
                        onChange={e => {
                          const newExamples = [...examples]
                          newExamples[i].input = e.target.value
                          setExamples(newExamples)
                        }}
                        style={{ background: '#111827', borderColor: '#374151' }}
                      />
                      <Input
                        placeholder="输出"
                        value={ex.output}
                        onChange={e => {
                          const newExamples = [...examples]
                          newExamples[i].output = e.target.value
                          setExamples(newExamples)
                        }}
                        style={{ background: '#111827', borderColor: '#374151' }}
                      />
                    </Space>
                  </Card>
                ))}
                <Button
                  type="dashed"
                  size="small"
                  onClick={() => setExamples([...examples, { input: '', output: '' }])}
                  style={{ marginTop: 8 }}
                >
                  添加示例
                </Button>
              </div>
            )}

            <div style={{ marginBottom: 16 }}>
              <label style={{ display: 'block', marginBottom: 8, color: '#e5e7eb' }}>
                任务输入 *
              </label>
              <TextArea
                value={taskInput}
                onChange={e => setTaskInput(e.target.value)}
                placeholder="输入要处理的内容"
                rows={4}
                style={{ background: '#1f2937', borderColor: '#374151' }}
              />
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
                <div>类型: {EXPERIMENT_TYPES.find(t => t.value === experimentType)?.label}</div>
                {expDescription && <div>描述: {expDescription}</div>}
              </div>
            </Card>

            <Card style={{ background: '#1f2937', borderColor: '#374151', marginBottom: 16 }}>
              <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>参数配置</h4>
              <div style={{ color: '#9ca3af' }}>
                <div>Temperature: {temperature.toFixed(1)}</div>
                <div>Max Tokens: {maxTokens}</div>
              </div>
            </Card>

            <Card style={{ background: '#1f2937', borderColor: '#374151' }}>
              <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>任务输入</h4>
              <div style={{ color: '#9ca3af', whiteSpace: 'pre-wrap' }}>
                {taskInput || '(未输入)'}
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
      title="LLM 自定义实验"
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
            style={{ background: LLM_COLOR, borderColor: LLM_COLOR }}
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

export default LLMCustomExperimentWizard
