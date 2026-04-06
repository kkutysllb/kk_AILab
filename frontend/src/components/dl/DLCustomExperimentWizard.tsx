/**
 * DL 自定义实验向导
 * 支持 PyTorch 代码编写和执行
 */

import React, { useState } from 'react'
import { Modal, Steps, Button, Card, Input, App } from 'antd'
import { PlayCircleOutlined } from '@ant-design/icons'
import Editor, { loader } from '@monaco-editor/react'
import { API_BASE_URL } from '../../api'
import '../ml/CustomExperimentWizard.css'

// 配置 Monaco 使用 CDN
loader.config({
  paths: {
    vs: 'https://cdn.jsdelivr.net/npm/monaco-editor@0.45.0/min/vs',
  },
})

const { TextArea } = Input

interface DLCustomExperimentWizardProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

const DEFAULT_CODE = `# PyTorch 自定义深度学习实验
# device 已自动选择可用设备 (cuda/mps/cpu)
# torch, torchvision, nn, optim 等模块已导入

import torch
import torch.nn as nn

# 检查设备
print(f"Using device: {device}")
print(f"Device info: {__device_info__}")

# 示例：简单的 MLP 模型
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.layers(x)

# 创建模型并移动到设备
model = SimpleMLP().to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# 示例：使用 torchvision 加载 MNIST 数据
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 使用内置数据集
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, transform=transform, download=True
)
print(f"Dataset size: {len(train_dataset)}")
`

const DLCustomExperimentWizard: React.FC<DLCustomExperimentWizardProps> = ({
  visible,
  onClose,
  onSuccess,
}) => {
  const { message: msg } = App.useApp()
  const [currentStep, setCurrentStep] = useState(0)
  const [loading, setLoading] = useState(false)

  // 基本信息
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')

  // 代码
  const [code, setCode] = useState(DEFAULT_CODE)

  const handleNext = () => {
    if (currentStep === 0 && !name.trim()) {
      msg.warning('请输入实验名称')
      return
    }
    setCurrentStep(prev => prev + 1)
  }

  const handleBack = () => {
    setCurrentStep(prev => prev - 1)
  }

  const handleRun = async () => {
    setLoading(true)
    try {
      const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token || ''
      const res = await fetch(`${API_BASE_URL}/ml/custom-experiments`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          name: name || 'PyTorch自定义实验',
          description: description || '使用PyTorch编写的深度学习实验',
          experimenter: 'user',
          code,
        }),
      })

      const data = await res.json()
      if (data.code === 0) {
        msg.success('实验已提交，请到结果分析页面查看进度')
        handleClose()
        onSuccess?.()
      } else {
        throw new Error(data.message || '提交失败')
      }
    } catch (error: any) {
      msg.error(error.message || '提交失败')
    } finally {
      setLoading(false)
    }
  }

  const handleClose = () => {
    setCurrentStep(0)
    setName('')
    setDescription('')
    setCode(DEFAULT_CODE)
    onClose()
  }

  const stepItems = [
    { title: '基本信息' },
    { title: '代码' },
    { title: '确认' },
  ]

  const renderStepContent = () => {
    switch (currentStep) {
      case 0:
        return (
          <div>
            <div style={{ marginBottom: 16 }}>
              <label style={{ color: '#9ca3af', marginBottom: 8, display: 'block' }}>
                实验名称
              </label>
              <Input
                placeholder="输入实验名称"
                value={name}
                onChange={e => setName(e.target.value)}
                style={{ background: '#374151', borderColor: '#4b5563', color: '#f9fafb' }}
              />
            </div>
            <div style={{ marginBottom: 16 }}>
              <label style={{ color: '#9ca3af', marginBottom: 8, display: 'block' }}>
                实验描述（可选）
              </label>
              <TextArea
                placeholder="描述实验内容"
                value={description}
                onChange={e => setDescription(e.target.value)}
                rows={3}
                style={{ background: '#374151', borderColor: '#4b5563', color: '#f9fafb' }}
              />
            </div>
            <Card style={{ background: '#111827', borderColor: '#374151' }}>
              <h4 style={{ color: '#52c41a', marginBottom: 12 }}>可用变量</h4>
              <div style={{ color: '#d1d5db', fontSize: 13, lineHeight: 1.8 }}>
                <div><code style={{ color: '#f97316' }}>device</code> - 设备 (cuda/mps/cpu)</div>
                <div><code style={{ color: '#f97316' }}>torch</code> - PyTorch 模块</div>
                <div><code style={{ color: '#f97316' }}>torchvision</code> - TorchVision 模块</div>
                <div><code style={{ color: '#f97316' }}>transforms</code> - 数据预处理变换</div>
                <div><code style={{ color: '#f97316' }}>nn</code> - 神经网络模块</div>
                <div><code style={{ color: '#f97316' }}>optim</code> - 优化器模块</div>
                <div><code style={{ color: '#f97316' }}>__device_info__</code> - 设备详细信息</div>
              </div>
            </Card>
          </div>
        )
      case 1:
        return (
          <div>
            <div style={{ color: '#9ca3af', marginBottom: 12 }}>
              编辑 PyTorch 代码（Python）
            </div>
            <div style={{ height: 400, border: '1px solid #374151', borderRadius: 8, overflow: 'hidden' }}>
              <Editor
                height="100%"
                defaultLanguage="python"
                value={code}
                onChange={value => setCode(value || '')}
                theme="vs-dark"
                options={{
                  minimap: { enabled: false },
                  fontSize: 13,
                  lineNumbers: 'on',
                  scrollBeyondLastLine: false,
                  automaticLayout: true,
                  tabSize: 4,
                  wordWrap: 'on',
                }}
              />
            </div>
          </div>
        )
      case 2:
        return (
          <div>
            <Card style={{ background: '#111827', borderColor: '#374151', marginBottom: 16 }}>
              <h4 style={{ color: '#52c41a', marginBottom: 12 }}>实验信息</h4>
              <div style={{ color: '#d1d5db' }}>
                <div><strong>名称：</strong>{name || 'PyTorch自定义实验'}</div>
                <div><strong>描述：</strong>{description || 'PyTorch深度学习实验'}</div>
                <div><strong>设备：</strong>{'{type: cuda/mps/cpu}'}</div>
                <div><strong>代码行数：</strong>{code.split('\n').length} 行</div>
              </div>
            </Card>
            <Card style={{ background: '#111827', borderColor: '#374151' }}>
              <h4 style={{ color: '#f59e0b', marginBottom: 8 }}>注意事项</h4>
              <ul style={{ color: '#d1d5db', fontSize: 13, margin: 0, paddingLeft: 20 }}>
                <li>实验将在后台异步执行，请到「结果分析」页面查看进度</li>
                <li>代码中 print 的内容会在结果中显示</li>
                <li>使用 matplotlib.pyplot 可以保存图片到结果中</li>
                <li>设备自动选择：在Mac上用MPS，在NVIDIA GPU服务器上用CUDA</li>
              </ul>
            </Card>
          </div>
        )
      default:
        return null
    }
  }

  return (
    <Modal
      title={<span style={{ color: '#f9fafb' }}>PyTorch 自定义实验</span>}
      open={visible}
      onCancel={handleClose}
      width={900}
      footer={null}
      styles={{
        body: { background: '#1f2937', padding: '24px' },
        header: { background: '#1f2937', borderBottom: '1px solid #374151' },
      }}
    >
      <Steps
        current={currentStep}
        items={stepItems}
        style={{ marginBottom: 32 }}
      />

      <div style={{ minHeight: 400 }}>
        {renderStepContent()}
      </div>

      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 24, borderTop: '1px solid #374151', paddingTop: 16 }}>
        <div>
          {currentStep > 0 && (
            <Button onClick={handleBack}>上一步</Button>
          )}
        </div>
        <div style={{ display: 'flex', gap: 12 }}>
          <Button onClick={handleClose}>取消</Button>
          {currentStep < stepItems.length - 1 ? (
            <Button type="primary" onClick={handleNext}>
              下一步
            </Button>
          ) : (
            <Button
              type="primary"
              icon={<PlayCircleOutlined />}
              loading={loading}
              onClick={handleRun}
              style={{ background: '#52c41a', borderColor: '#52c41a' }}
            >
              运行实验
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}

export default DLCustomExperimentWizard
