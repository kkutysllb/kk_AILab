/**
 * RL 自定义实验向导
 * 使用 gymnasium 环境
 */

import React, { useState } from 'react'
import { Modal, Steps, Button, Card, Input, App } from 'antd'
import { PlayCircleOutlined } from '@ant-design/icons'
import Editor, { loader } from '@monaco-editor/react'
import { API_BASE_URL } from '../../api'

// 配置 Monaco 使用 CDN
loader.config({
  paths: {
    vs: 'https://cdn.jsdelivr.net/npm/monaco-editor@0.45.0/min/vs',
  },
})

const { TextArea } = Input

interface RLCustomExperimentWizardProps {
  visible: boolean
  onClose: () => void
  onSuccess?: () => void
}

const DEFAULT_CODE = `# gymnasium 自定义强化学习实验
# 可用环境: FrozenLake-v1, CartPole-v1, MountainCar-v0, LunarLander-v2, Pendulum-v1
# 可用模块: gymnasium, numpy, torch, torch.nn

import gymnasium as gym
import numpy as np
import torch

# 创建环境
env = gym.make("CartPole-v1", render_mode="rgb_array")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")

# 重置环境
state, info = env.reset()
print(f"Initial state: {state}")

# 运行几个步骤
for i in range(100):
    action = env.action_space.sample()  # 随机动作
    state, reward, terminated, truncated, info = env.step(action)
    print(f"Step {i}: reward={reward}, done={terminated or truncated}")
    if terminated or truncated:
        state, info = env.reset()

env.close()
print("Experiment completed!")
`

const RLCustomExperimentWizard: React.FC<RLCustomExperimentWizardProps> = ({
  visible,
  onClose,
  onSuccess,
}) => {
  const { message: msg } = App.useApp()
  const [currentStep, setCurrentStep] = useState(0)
  const [loading, setLoading] = useState(false)

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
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
          name: name || 'RL自定义实验',
          description: description || '使用gymnasium编写的强化学习实验',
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
              <h4 style={{ color: '#06b6d4', marginBottom: 12 }}>可用变量</h4>
              <div style={{ color: '#d1d5db', fontSize: 13, lineHeight: 1.8 }}>
                <div><code style={{ color: '#f97316' }}>gymnasium</code> - 强化学习环境</div>
                <div><code style={{ color: '#f97316' }}>numpy</code> - 数值计算</div>
                <div><code style={{ color: '#f97316' }}>torch</code> - 深度学习框架</div>
                <div><code style={{ color: '#f97316' }}>nn</code> - 神经网络模块</div>
              </div>
            </Card>
          </div>
        )
      case 1:
        return (
          <div>
            <div style={{ color: '#9ca3af', marginBottom: 12 }}>
              编辑 gymnasium 代码（Python）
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
              <h4 style={{ color: '#06b6d4', marginBottom: 12 }}>实验信息</h4>
              <div style={{ color: '#d1d5db' }}>
                <div><strong>名称：</strong>{name || 'RL自定义实验'}</div>
                <div><strong>描述：</strong>{description || 'gymnasium强化学习实验'}</div>
                <div><strong>代码行数：</strong>{code.split('\n').length} 行</div>
              </div>
            </Card>
            <Card style={{ background: '#111827', borderColor: '#374151' }}>
              <h4 style={{ color: '#f59e0b', marginBottom: 8 }}>注意事项</h4>
              <ul style={{ color: '#d1d5db', fontSize: 13, margin: 0, paddingLeft: 20 }}>
                <li>实验将在后台异步执行，请到「结果分析」页面查看进度</li>
                <li>代码中 print 的内容会在结果中显示</li>
                <li>使用 matplotlib 可以保存图片到结果中</li>
                <li>支持所有 gymnasium 环境</li>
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
      title={<span style={{ color: '#f9fafb' }}>RL 自定义实验</span>}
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
              style={{ background: '#06b6d4', borderColor: '#06b6d4' }}
            >
              运行实验
            </Button>
          )}
        </div>
      </div>
    </Modal>
  )
}

export default RLCustomExperimentWizard