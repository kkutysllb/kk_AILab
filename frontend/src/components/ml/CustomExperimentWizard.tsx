/**
 * 自定义实验向导
 * 步骤：基本信息 -> 数据集 -> 数据预处理 -> 代码 -> 参数 -> 确认运行
 */

import React, { useState, useRef } from 'react'
import { Modal, Steps, Button, Space, Upload, Select, Input, Card, Table, Tag, ConfigProvider, Spin, message } from 'antd'
import { InboxOutlined } from '@ant-design/icons'
import Editor, { loader } from '@monaco-editor/react'
import { API_BASE_URL } from '../../api'
import './CustomExperimentWizard.css'

// 配置 Monaco 使用 CDN
loader.config({
  paths: {
    vs: 'https://cdn.jsdelivr.net/npm/monaco-editor@0.45.0/min/vs',
  },
})

const { Dragger } = Upload
const { TextArea } = Input
const { Option } = Select

// 通用深色主题样式
const darkInputStyle: React.CSSProperties = {
  background: '#374151',
  borderColor: '#4b5563',
  color: '#f9fafb',
}

const darkSelectStyle: React.CSSProperties = {
  background: '#374151',
  borderColor: '#4b5563',
  color: '#f9fafb',
}

const darkTextAreaStyle: React.CSSProperties = {
  background: '#374151',
  borderColor: '#4b5563',
  color: '#f9fafb',
}

interface CustomExperimentWizardProps {
  visible: boolean
  onClose: () => void
  onSuccess?: (experimentId: number) => void
}

interface ExperimentConfig {
  // Step 1: 基本信息
  name: string
  description: string
  experimenter: string
  // Step 2: 数据集
  datasetPath: string
  targetColumn: string
  columns: string[]
  // Step 3: 预处理
  missingStrategy: string
  fillValue: number | null
  normalizeMethod: string
  testSize: number
  // Step 4: 代码
  code: string
}

const DEFAULT_CODE = `# 自定义机器学习实验
# 上传的数据集在当前目录，直接用原文件名加载
# 例如：上传了 USA_Housing.csv，就写 pd.read_csv('USA_Housing.csv')

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 加载数据（用你上传的文件名）
# df = pd.read_csv('你的文件名.csv')

# 示例：简单的线性回归
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"MSE: {mse}")
print(f"R2: {r2}")
`

const STEPS = [
  { title: '基本信息', key: 'basic' },
  { title: '数据集', key: 'dataset' },
  { title: '预处理', key: 'preprocess' },
  { title: '代码', key: 'code' },
  { title: '确认', key: 'confirm' },
]

const CustomExperimentWizard: React.FC<CustomExperimentWizardProps> = ({
  visible,
  onClose,
  onSuccess,
}) => {
  const antMessage = message
  const [currentStep, setCurrentStep] = useState(0)
  const [loading, setLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const pollAbortRef = useRef(false) // 轮询中断标志

  const [config, setConfig] = useState<ExperimentConfig>({
    name: '',
    description: '',
    experimenter: '',
    datasetPath: '',
    targetColumn: '',
    columns: [],
    missingStrategy: 'mean',
    fillValue: null,
    normalizeMethod: 'standard',
    testSize: 0.2,
    code: DEFAULT_CODE,
  })

  const [uploadedFile, setUploadedFile] = useState<{
    path: string
    columns: string[]
    preview: any
  } | null>(null)

  const updateConfig = (key: string, value: any) => {
    setConfig(prev => ({ ...prev, [key]: value }))
  }

  // 组件可见时重置轮询中断标志
  React.useEffect(() => {
    if (visible) {
      pollAbortRef.current = false
    }
  }, [visible])

  // 处理文件上传
  const handleFileUpload = async (file: File) => {
    setLoading(true)
    try {
      const formData = new FormData()
      formData.append('file', file)

      const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token
      const res = await fetch(`${API_BASE_URL}/ml/upload/dataset-multi`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}` },
        body: formData,
      })

      if (!res.ok) throw new Error('上传失败')

      const data = await res.json()
      console.log('Upload response:', data) // 调试

      if (data.code === 0 && data.data) {
        setUploadedFile({
          path: data.data.path,
          columns: data.data.columns,
          preview: data.data.preview,
        })
        updateConfig('datasetPath', data.data.path)
        updateConfig('columns', data.data.columns)
        antMessage.success('数据集上传成功')
      } else {
        throw new Error(data.message || '上传失败')
      }
    } catch (e: any) {
      antMessage.error(e.message || '上传失败')
      console.error('Upload error:', e)
    } finally {
      setLoading(false)
    }
    return false // 阻止默认上传
  }

  // 提交实验
  const handleSubmit = async () => {
    if (!config.name) {
      antMessage.warning('请输入实验名称')
      return
    }

    setSubmitting(true)
    try {
      const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token
      const res = await fetch(`${API_BASE_URL}/ml/custom-experiments`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          name: config.name,
          description: config.description,
          experimenter: config.experimenter,
          dataset_path: config.datasetPath,
          target_column: config.targetColumn,
          missing_strategy: config.missingStrategy,
          fill_value: config.fillValue,
          normalize_method: config.normalizeMethod,
          test_size: config.testSize,
          code: config.code,
        }),
      })

      if (!res.ok) throw new Error('提交失败')

      const data = await res.json()
      if (data.code === 0) {
        const expId = data.data.id
        antMessage.loading('实验运行中，请稍候...', 0)

        // 轮询检查实验状态
        const checkStatus = async (): Promise<boolean> => {
          try {
            const statusRes = await fetch(`${API_BASE_URL}/ml/custom-experiments/${expId}/status`, {
              headers: { Authorization: `Bearer ${token}` },
            })
            if (!statusRes.ok) return false
            const statusData = await statusRes.json()
            return statusData.data?.status === 'done'
          } catch {
            return false
          }
        }

        // 等待实验完成（最多5分钟）
        let completed = false
        for (let i = 0; i < 60; i++) {
          // 检查是否被中断
          if (pollAbortRef.current) break
          await new Promise(r => setTimeout(r, 5000)) // 每5秒检查一次
          completed = await checkStatus()
          if (completed) break
        }

        antMessage.destroy() // 关闭 loading

        if (completed) {
          antMessage.success('实验运行成功！')
          onSuccess?.(expId)
          handleClose()
        } else {
          antMessage.warning('实验仍在运行中，请稍后到结果分析页面查看')
          onSuccess?.(expId)
          handleClose()
        }
      } else {
        throw new Error(data.message || '提交失败')
      }
    } catch (e: any) {
      const errorMsg = e.message || '提交失败'
      antMessage.error(errorMsg)
    } finally {
      setSubmitting(false)
    }
  }

  // 关闭并重置
  const handleClose = () => {
    pollAbortRef.current = true // 中断轮询
    setCurrentStep(0)
    setConfig({
      name: '',
      description: '',
      experimenter: '',
      datasetPath: '',
      targetColumn: '',
      columns: [],
      missingStrategy: 'mean',
      fillValue: null,
      normalizeMethod: 'standard',
      testSize: 0.2,
      code: DEFAULT_CODE,
    })
    setUploadedFile(null)
    onClose()
  }

  // 渲染步骤内容
  const renderStepContent = () => {
    switch (currentStep) {
      case 0:
        return (
          <div className="step-content">
            <h3>基本信息</h3>
            <div className="form-item">
              <label>实验名称 *</label>
              <Input
                placeholder="输入实验名称"
                value={config.name}
                onChange={e => updateConfig('name', e.target.value)}
                style={darkInputStyle}
              />
            </div>
            <div className="form-item">
              <label>实验者</label>
              <Input
                placeholder="输入实验者名称"
                value={config.experimenter}
                onChange={e => updateConfig('experimenter', e.target.value)}
                style={darkInputStyle}
              />
            </div>
            <div className="form-item">
              <label>实验描述</label>
              <TextArea
                placeholder="输入实验描述（可选）"
                rows={3}
                value={config.description}
                onChange={e => updateConfig('description', e.target.value)}
                style={darkTextAreaStyle}
              />
            </div>
          </div>
        )

      case 1:
        return (
          <div className="step-content">
            <h3>选择数据集</h3>
            <div className="upload-section">
              {loading ? (
                <div style={{ textAlign: 'center', padding: '40px 0', background: '#374151', borderRadius: 8 }}>
                  <Spin />
                  <div style={{ marginTop: 12, color: '#9ca3af' }}>上传中...</div>
                </div>
              ) : (
                <Dragger
                  accept=".csv,.json,.xlsx,.xls"
                  showUploadList={false}
                  beforeUpload={handleFileUpload}
                >
                  <p className="ant-upload-drag-icon">
                    <InboxOutlined />
                  </p>
                  <p className="ant-upload-text">点击或拖拽上传数据集</p>
                  <p className="ant-upload-hint">支持 CSV、JSON、Excel 格式</p>
                </Dragger>
              )}
            </div>

            {uploadedFile && (
              <Card size="small" style={{ marginTop: 16 }}>
                <div className="dataset-info">
                  <Tag color="green">已上传</Tag>
                  <span>列数: {uploadedFile.columns.length}</span>
                </div>
                <Table
                  size="small"
                  dataSource={uploadedFile.columns.map((col, i) => ({
                    key: i,
                    column: col,
                  }))}
                  columns={[{ title: '列名', dataIndex: 'column', key: 'column' }]}
                  pagination={false}
                  style={{ marginTop: 8 }}
                />
              </Card>
            )}

            {uploadedFile && (
              <div className="form-item" style={{ marginTop: 16 }}>
                <label>选择目标列 *</label>
                <Select
                  placeholder="选择目标列"
                  value={config.targetColumn || undefined}
                  onChange={v => updateConfig('targetColumn', v)}
                  style={{ width: '100%', ...darkSelectStyle }}
                  styles={{ popup: { root: { background: '#374151', color: '#f9fafb' } } }}
                  className="dark-select"
                >
                  {uploadedFile.columns.map(col => (
                    <Option key={col} value={col}>{col}</Option>
                  ))}
                </Select>
              </div>
            )}
          </div>
        )

      case 2:
        return (
          <div className="step-content">
            <h3>数据预处理</h3>
            <div className="form-item">
              <label>缺失值处理</label>
              <Select
                value={config.missingStrategy}
                onChange={v => updateConfig('missingStrategy', v)}
                style={{ width: '100%', ...darkSelectStyle }}
                styles={{ popup: { root: { background: '#374151', color: '#f9fafb' } } }}
              >
                <Option value="mean">均值填充</Option>
                <Option value="median">中位数填充</Option>
                <Option value="most_frequent">众数填充</Option>
                <Option value="constant">常量填充</Option>
              </Select>
            </div>
            {config.missingStrategy === 'constant' && (
              <div className="form-item">
                <label>填充值</label>
                <Input
                  type="number"
                  value={config.fillValue ?? ''}
                  onChange={e => updateConfig('fillValue', parseFloat(e.target.value))}
                  style={darkInputStyle}
                />
              </div>
            )}
            <div className="form-item">
              <label>标准化方法</label>
              <Select
                value={config.normalizeMethod}
                onChange={v => updateConfig('normalizeMethod', v)}
                style={{ width: '100%', ...darkSelectStyle }}
                styles={{ popup: { root: { background: '#374151', color: '#f9fafb' } } }}
              >
                <Option value="standard">StandardScaler（标准化）</Option>
                <Option value="minmax">MinMaxScaler（归一化）</Option>
                <Option value="none">不处理</Option>
              </Select>
            </div>
            <div className="form-item">
              <label>测试集比例: {config.testSize}</label>
              <input
                type="range"
                min="0.1"
                max="0.5"
                step="0.05"
                value={config.testSize}
                onChange={e => updateConfig('testSize', parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
              <span>{(config.testSize * 100).toFixed(0)}%</span>
            </div>
          </div>
        )

      case 3:
        return (
          <div className="step-content">
            <h3>编写实验代码</h3>
            <p className="code-hint">
              使用 pd.read_csv('你的文件名.csv') 加载上传的数据集
            </p>
            <div className="code-editor-wrapper">
              <Editor
                height="400px"
                defaultLanguage="python"
                value={config.code}
                onChange={value => updateConfig('code', value || '')}
                theme="vs-dark"
                loading={<div style={{ color: '#9ca3af', padding: 20 }}>加载编辑器中...</div>}
                options={{
                  fontSize: 13,
                  fontFamily: "'Consolas', 'Monaco', 'Courier New', monospace",
                  minimap: { enabled: false },
                  scrollBeyondLastLine: false,
                  lineNumbers: 'on',
                  renderLineHighlight: 'line',
                  automaticLayout: true,
                  tabSize: 4,
                  padding: { top: 12, bottom: 12 },
                  wordWrap: 'on',
                }}
              />
            </div>
          </div>
        )

      case 4:
        return (
          <div className="step-content">
            <h3>确认并运行</h3>
            <Card size="small">
              <div className="summary-item">
                <span className="label">实验名称:</span>
                <span className="value">{config.name || '-'}</span>
              </div>
              <div className="summary-item">
                <span className="label">实验者:</span>
                <span className="value">{config.experimenter || '-'}</span>
              </div>
              <div className="summary-item">
                <span className="label">数据集:</span>
                <span className="value">{uploadedFile ? '已上传' : '未选择'}</span>
              </div>
              <div className="summary-item">
                <span className="label">目标列:</span>
                <span className="value">{config.targetColumn || '-'}</span>
              </div>
              <div className="summary-item">
                <span className="label">预处理:</span>
                <span className="value">
                  {config.missingStrategy === 'none' ? '不处理' : config.missingStrategy}
                  {config.normalizeMethod !== 'none' ? `, ${config.normalizeMethod}` : ''}
                </span>
              </div>
              <div className="summary-item">
                <span className="label">测试集比例:</span>
                <span className="value">{(config.testSize * 100).toFixed(0)}%</span>
              </div>
            </Card>
          </div>
        )

      default:
        return null
    }
  }

  const canNext = () => {
    switch (currentStep) {
      case 0:
        return !!config.name
      case 1:
        return !uploadedFile || !!config.targetColumn
      default:
        return true
    }
  }

  return (
    <Modal
      className="detail-modal-dark"
      title={<span style={{ color: '#f9fafb' }}>自定义实验</span>}
      open={visible}
      onCancel={handleClose}
      width={800}
      footer={
        <Space>
          {currentStep > 0 && (
            <Button onClick={() => setCurrentStep(prev => prev - 1)}>上一步</Button>
          )}
          {currentStep < STEPS.length - 1 ? (
            <Button type="primary" onClick={() => setCurrentStep(prev => prev + 1)} disabled={!canNext()}>
              下一步
            </Button>
          ) : (
            <Button type="primary" onClick={handleSubmit} loading={submitting}>
              提交实验
            </Button>
          )}
        </Space>
      }
    >
      <ConfigProvider
        theme={{
          components: {
            Select: {
              colorBgContainer: '#374151',
              colorBorder: '#4b5563',
              colorText: '#f9fafb',
              colorTextPlaceholder: '#9ca3af',
              colorBgElevated: '#374151',
              colorPrimaryHover: '#60a5fa',
              optionSelectedBg: '#3b82f6',
              optionActiveBg: '#4b5563',
            },
            Input: {
              colorBgContainer: '#374151',
              colorBorder: '#4b5563',
              colorText: '#f9fafb',
              colorTextPlaceholder: '#9ca3af',
              hoverBorderColor: '#60a5fa',
              activeBorderColor: '#60a5fa',
            },
          },
        }}
      >
        <Steps
          current={currentStep}
          items={STEPS.map(s => ({ title: s.title }))}
          style={{ marginBottom: 24 }}
        />
        {renderStepContent()}
      </ConfigProvider>
    </Modal>
  )
}

export default CustomExperimentWizard
