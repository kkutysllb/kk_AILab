/**
 * 交互实验 Tab
 * 实验列表、新建实验、运行实验
 */

import { useState } from 'react'
import { Card, List, Button, Tag, Badge, Space, Modal, Form, Input, Select } from 'antd'
import { PlusOutlined, PlayCircleOutlined, PauseCircleOutlined, DeleteOutlined, SettingOutlined } from '@ant-design/icons'
import type { Experiment } from '../../types'

interface ExperimentsTabProps {
  module: string
  experiments: Experiment[]
  color: string
  onRefresh: () => void
}

const statusMap: Record<string, { color: string; text: string }> = {
  pending: { color: 'default', text: '待运行' },
  running: { color: 'processing', text: '运行中' },
  paused: { color: 'warning', text: '已暂停' },
  done: { color: 'success', text: '已完成' },
  failed: { color: 'error', text: '失败' },
  cancelled: { color: 'default', text: '已取消' },
}

export default function ExperimentsTab({
  module,
  experiments,
  color,
  onRefresh,
}: ExperimentsTabProps) {
  const [isModalOpen, setIsModalOpen] = useState(false)
  const [form] = Form.useForm()

  const handleCreateExperiment = async (values: any) => {
    // TODO: 调用 API 创建实验
    console.log('Create experiment:', values)
    setIsModalOpen(false)
    form.resetFields()
    onRefresh()
  }

  const handleRunExperiment = (experiment: Experiment) => {
    // TODO: 调用 API 运行实验
    console.log('Run experiment:', experiment.id)
  }

  const getAlgorithmOptions = () => {
    const options: Record<string, { value: string; label: string }[]> = {
      ml: [
        { value: 'linear_regression', label: '线性回归' },
        { value: 'logistic_regression', label: '逻辑回归' },
        { value: 'decision_tree', label: '决策树' },
        { value: 'random_forest', label: '随机森林' },
        { value: 'kmeans', label: 'K-Means聚类' },
        { value: 'svm', label: '支持向量机' },
      ],
      dl: [
        { value: 'mlp', label: '多层感知机' },
        { value: 'cnn', label: '卷积神经网络' },
        { value: 'rnn', label: '循环神经网络' },
      ],
      rl: [
        { value: 'q_learning', label: 'Q-Learning' },
        { value: 'dqn', label: 'DQN' },
        { value: 'ppo', label: 'PPO' },
      ],
      llm: [
        { value: 'text_generation', label: '文本生成' },
        { value: 'fine_tuning', label: '模型微调' },
        { value: 'rag', label: 'RAG问答' },
      ],
    }
    return options[module] || []
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column', width: '100%' }}>
      {/* 新建实验按钮 */}
      <div style={{ marginBottom: 20, flexShrink: 0 }}>
        <Button
          type="primary"
          icon={<PlusOutlined style={{ fontSize: 15 }} />}
          onClick={() => setIsModalOpen(true)}
          size="large"
          style={{ fontSize: 15, height: 44 }}
        >
          新建实验
        </Button>
      </div>

      {/* 实验列表 */}
      <div style={{ flex: 1, overflow: 'auto', minHeight: 0, width: '100%' }}>
        <List
          grid={{
            gutter: [20, 20],
            xs: 1,
            sm: 2,
            md: 2,
            lg: 3,
            xl: 4,
            xxl: 5,
          }}
          dataSource={experiments}
          renderItem={(experiment) => {
          const status = statusMap[experiment.status] || statusMap.pending
          return (
            <List.Item>
              <Card
                hoverable
                style={{
                  background: '#1f2937',
                  border: '1px solid #374151',
                  height: '100%',
                  transition: 'all 0.3s',
                }}
                styles={{ body: { padding: '24px' } }}
                actions={[
                  experiment.status === 'running' ? (
                    <Button
                      type="link"
                      icon={<PauseCircleOutlined style={{ fontSize: 15 }} />}
                      style={{ fontSize: 14 }}
                    >
                      暂停
                    </Button>
                  ) : (
                    <Button
                      type="link"
                      icon={<PlayCircleOutlined style={{ fontSize: 15 }} />}
                      onClick={() => handleRunExperiment(experiment)}
                      style={{ fontSize: 14 }}
                    >
                      运行
                    </Button>
                  ),
                  <Button
                    type="link"
                    icon={<SettingOutlined style={{ fontSize: 15 }} />}
                    style={{ fontSize: 14 }}
                  >
                    配置
                  </Button>,
                  <Button
                    type="link"
                    danger
                    icon={<DeleteOutlined style={{ fontSize: 15 }} />}
                    style={{ fontSize: 14 }}
                  >
                    删除
                  </Button>,
                ]}
              >
                <Card.Meta
                  title={
                    <Space style={{ marginBottom: 8 }}>
                      <span style={{
                        color: '#f9fafb',
                        fontSize: 16,
                        fontWeight: 600,
                      }}>
                        {experiment.name}
                      </span>
                      <Badge status={status.color as any} text={status.text} />
                    </Space>
                  }
                  description={
                    <div>
                      <p style={{
                        color: '#9ca3af',
                        marginBottom: 12,
                        fontSize: 14,
                        lineHeight: 1.6,
                        minHeight: 44,
                      }}>
                        {experiment.description || '暂无描述'}
                      </p>
                      <Space wrap>
                        <Tag color={color} style={{ fontSize: 12 }}>
                          {experiment.execution_mode || 'python'}
                        </Tag>
                        {experiment.config?.algorithm && (
                          <Tag style={{ fontSize: 12 }}>{experiment.config.algorithm}</Tag>
                        )}
                      </Space>
                    </div>
                  }
                />
              </Card>
            </List.Item>
          )
        }}
      />
      </div>

      {/* 新建实验弹窗 */}
      <Modal
        title="新建实验"
        open={isModalOpen}
        onCancel={() => setIsModalOpen(false)}
        onOk={() => form.submit()}
      >
        <Form
          form={form}
          layout="vertical"
          onFinish={handleCreateExperiment}
        >
          <Form.Item
            name="name"
            label="实验名称"
            rules={[{ required: true, message: '请输入实验名称' }]}
          >
            <Input placeholder="例如：线性回归实验" />
          </Form.Item>

          <Form.Item name="description" label="实验描述">
            <Input.TextArea rows={3} placeholder="描述实验的目的和配置..." />
          </Form.Item>

          <Form.Item
            name="algorithm"
            label="算法"
            rules={[{ required: true, message: '请选择算法' }]}
          >
            <Select
              placeholder="选择算法"
              options={getAlgorithmOptions()}
            />
          </Form.Item>

          <Form.Item
            name="execution_mode"
            label="执行模式"
            initialValue="python"
          >
            <Select
              options={[
                { value: 'python', label: 'Python函数（快速）' },
                { value: 'jupyter', label: 'Jupyter Notebook（灵活）' },
              ]}
            />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}
