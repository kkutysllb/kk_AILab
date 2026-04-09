/**
 * Agent 模块模板画廊
 * 与 LLM TemplateGallery 保持一致风格
 */

import React, { useState, useEffect } from 'react'
import { Input, Row, Col, Spin, App, Tag, Empty, Card, Button, Modal, message } from 'antd'
import { SearchOutlined, PlayCircleOutlined, PlusOutlined } from '@ant-design/icons'
import AgentTemplateCard from './AgentTemplateCard'
import AgentCustomExperimentWizard from './AgentCustomExperimentWizard'
import AgentExperimentResult from './AgentExperimentResult'
import { agentApi } from '../../api'
import type { AgentExperimentTemplate } from '../../types'

const { Search } = Input

const AGENT_COLOR = '#f59e0b'

interface CategoryConfig {
  key: string
  label: string
}

const categories: CategoryConfig[] = [
  { key: 'all', label: '全部' },
  { key: 'reasoning', label: '推理' },
  { key: 'tools', label: '工具' },
  { key: 'memory', label: '记忆' },
  { key: 'planning', label: '规划' },
]

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
}

interface AgentTemplateGalleryProps {
  onRefresh?: () => void
}

const AgentTemplateGallery: React.FC<AgentTemplateGalleryProps> = ({ onRefresh }) => {
  const [messageApi, contextHolder] = message.useMessage()
  const [templates, setTemplates] = useState<AgentExperimentTemplate[]>([])
  const [filteredTemplates, setFilteredTemplates] = useState<AgentExperimentTemplate[]>([])
  const [loading, setLoading] = useState(false)

  const [activeCategory, setActiveCategory] = useState<string>('all')
  const [searchText, setSearchText] = useState<string>('')

  const [selectedTemplate, setSelectedTemplate] = useState<AgentExperimentTemplate | null>(null)
  const [detailModalVisible, setDetailModalVisible] = useState(false)
  const [detailRunLoading, setDetailRunLoading] = useState<string | null>(null)
  const [wizardVisible, setWizardVisible] = useState(false)
  const [resultModalVisible, setResultModalVisible] = useState(false)
  const [experimentResult, setExperimentResult] = useState<any>(null)
  const [resultLoading, setResultLoading] = useState(false)

  useEffect(() => {
    loadTemplates()
  }, [])

  useEffect(() => {
    filterTemplates()
  }, [activeCategory, searchText, templates])

  const loadTemplates = async () => {
    setLoading(true)
    try {
      const response = await agentApi.getTemplates()
      const templatesData = response.data?.data || response.data || []
      setTemplates(Array.isArray(templatesData) ? templatesData : [])
    } catch (error: any) {
      messageApi.error(error.response?.data?.detail || '加载模板失败')
    } finally {
      setLoading(false)
    }
  }

  const filterTemplates = () => {
    let filtered = [...templates]

    if (activeCategory !== 'all') {
      filtered = filtered.filter(t => t.category === activeCategory)
    }

    if (searchText.trim()) {
      const search = searchText.toLowerCase().trim()
      filtered = filtered.filter(
        t =>
          t.name.toLowerCase().includes(search) ||
          t.algorithm?.toLowerCase().includes(search) ||
          t.purpose?.toLowerCase().includes(search)
      )
    }

    setFilteredTemplates(filtered)
  }

  const handleTemplateClick = (template: AgentExperimentTemplate) => {
    setSelectedTemplate(template)
    setDetailModalVisible(true)
  }

  const handleRunTemplate = async (template: AgentExperimentTemplate) => {
    setDetailRunLoading(template.id)
    setResultLoading(true)
    try {
      const response = await agentApi.runTemplate(template.id)
      const result = response.data?.data || response.data

      messageApi.success('实验运行成功！')
      setDetailModalVisible(false)

      // 显示结果
      setExperimentResult(result.result || result)
      setResultModalVisible(true)

      // 触发刷新
      onRefresh?.()

      return result
    } catch (error: any) {
      messageApi.error(error.response?.data?.detail || '运行失败')
      throw error
    } finally {
      setDetailRunLoading(null)
      setResultLoading(false)
    }
  }

  const renderCategoryTabs = () => (
    <div style={{ marginBottom: 16, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
      {categories.map(cat => (
        <Tag
          key={cat.key}
          onClick={() => setActiveCategory(cat.key)}
          style={{
            cursor: 'pointer',
            padding: '4px 12px',
            fontSize: 13,
            background: activeCategory === cat.key ? `${AGENT_COLOR}20` : '#1f2937',
            borderColor: activeCategory === cat.key ? AGENT_COLOR : '#374151',
            color: activeCategory === cat.key ? AGENT_COLOR : '#9ca3af',
          }}
        >
          {cat.label}
        </Tag>
      ))}
    </div>
  )

  const renderTemplateGrid = () => {
    if (loading) {
      return (
        <div style={{ textAlign: 'center', padding: 40 }}>
          <Spin size="large" />
        </div>
      )
    }

    if (filteredTemplates.length === 0) {
      return (
        <Empty
          description="暂无模板"
          style={{ padding: 40 }}
        />
      )
    }

    return (
      <Row gutter={[20, 20]}>
        {filteredTemplates.map(template => (
          <Col key={template.id} xs={24} sm={12} md={8} lg={6}>
            <AgentTemplateCard
              template={template}
              onClick={() => handleTemplateClick(template)}
              onRun={() => handleRunTemplate(template)}
              loading={detailRunLoading === template.id}
            />
          </Col>
        ))}
      </Row>
    )
  }

  return (
    <div style={{ height: '100%' }}>
      {contextHolder}
      {/* 搜索和分类 */}
      <div style={{ marginBottom: 20 }}>
        <Search
          placeholder="搜索模板..."
          allowClear
          value={searchText}
          onChange={e => setSearchText(e.target.value)}
          style={{ marginBottom: 12, maxWidth: 300 }}
          prefix={<SearchOutlined style={{ color: '#6b7280' }} />}
        />
        {renderCategoryTabs()}
      </div>

      {/* 模板网格 */}
      {renderTemplateGrid()}

      {/* 模板详情 Modal */}
      <Modal
        title={selectedTemplate?.name}
        open={detailModalVisible}
        onCancel={() => setDetailModalVisible(false)}
        footer={[
          <Button key="close" onClick={() => setDetailModalVisible(false)}>
            关闭
          </Button>,
          <Button
            key="run"
            type="primary"
            icon={<PlayCircleOutlined />}
            loading={detailRunLoading !== null}
            onClick={() => selectedTemplate && handleRunTemplate(selectedTemplate)}
            style={{ background: AGENT_COLOR, borderColor: AGENT_COLOR }}
          >
            运行实验
          </Button>,
        ]}
        width={600}
      >
        {selectedTemplate && (
          <div>
            <div style={{ marginBottom: 16 }}>
              <Tag color={difficultyColors[selectedTemplate.difficulty] || '#6b7280'}>
                {selectedTemplate.difficulty}
              </Tag>
              <Tag>{selectedTemplate.category}</Tag>
            </div>

            <p style={{ color: '#9ca3af', marginBottom: 16 }}>
              {selectedTemplate.purpose}
            </p>

            {selectedTemplate.defaultParams && (
              <div style={{
                background: '#1f2937',
                borderRadius: 8,
                padding: 16,
                marginTop: 16,
              }}>
                <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>默认参数</h4>
                <div style={{ fontSize: 13, color: '#9ca3af' }}>
                  {Object.entries(selectedTemplate.defaultParams).map(([key, value]) => (
                    <div key={key} style={{ marginBottom: 8, display: 'flex' }}>
                      <span style={{ minWidth: 120, color: '#60a5fa' }}>{key}:</span>
                      <span style={{ wordBreak: 'break-all' }}>
                        {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {selectedTemplate.environment && (
              <div style={{
                background: '#1f2937',
                borderRadius: 8,
                padding: 16,
                marginTop: 16,
              }}>
                <h4 style={{ color: '#e5e7eb', marginBottom: 12 }}>实验环境</h4>
                <div style={{ fontSize: 13, color: '#9ca3af' }}>
                  {Object.entries(selectedTemplate.environment).map(([key, value]) => (
                    <div key={key} style={{ marginBottom: 8, display: 'flex' }}>
                      <span style={{ minWidth: 120, color: '#60a5fa' }}>{key}:</span>
                      <span style={{ wordBreak: 'break-all' }}>
                        {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </Modal>

      {/* 自定义实验向导 */}
      <AgentCustomExperimentWizard
        visible={wizardVisible}
        onClose={() => setWizardVisible(false)}
        onSuccess={() => {
          setWizardVisible(false)
          onRefresh?.()
        }}
      />

      {/* 实验结果展示 Modal */}
      <Modal
        title="实验结果"
        open={resultModalVisible}
        onCancel={() => setResultModalVisible(false)}
        footer={[
          <Button key="close" type="primary" onClick={() => setResultModalVisible(false)}>
            关闭
          </Button>,
        ]}
        width={700}
      >
        <AgentExperimentResult result={experimentResult} loading={resultLoading} />
      </Modal>
    </div>
  )
}

export default AgentTemplateGallery
