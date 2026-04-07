/**
 * RL 模块模板画廊
 * 与 DL TemplateGallery 保持一致风格
 */

import React, { useState, useEffect } from 'react'
import { Input, Row, Col, Spin, App, Tag, Space, Empty, Card, Button, Modal } from 'antd'
import { SearchOutlined, PlayCircleOutlined, PlusOutlined } from '@ant-design/icons'
import RLExperimentCard from './RLExperimentCard'
import RLCustomExperimentWizard from './RLCustomExperimentWizard'
import { rlTemplateApi } from '../../api/rl/template'
import type { ExperimentTemplate } from '../../types/ml'

const { Search } = Input

const RL_COLOR = '#00ff88'

interface CategoryConfig {
  key: string
  label: string
}

const categories: CategoryConfig[] = [
  { key: 'all', label: '全部' },
  { key: 'foundation', label: '基础概念' },
  { key: 'planning', label: 'MDP/动态规划' },
  { key: 'value_based', label: '基于价值' },
  { key: 'policy_based', label: '基于策略' },
  { key: 'advanced', label: '高级策略' },
  { key: 'environments', label: '经典环境' },
]

const categoryLabels: Record<string, string> = {
  foundation: '基础概念',
  planning: 'MDP/动态规划',
  value_based: '基于价值',
  policy_based: '基于策略',
  advanced: '高级策略',
  environments: '经典环境',
}

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
}

interface RLTemplateGalleryProps {
  onRefresh?: () => void
}

const RLTemplateGallery: React.FC<RLTemplateGalleryProps> = ({ onRefresh }) => {
  const { message: msg } = App.useApp()
  const [templates, setTemplates] = useState<ExperimentTemplate[]>([])
  const [filteredTemplates, setFilteredTemplates] = useState<ExperimentTemplate[]>([])
  const [loading, setLoading] = useState(false)

  const [activeCategory, setActiveCategory] = useState<string>('all')
  const [searchText, setSearchText] = useState<string>('')

  const [selectedTemplate, setSelectedTemplate] = useState<ExperimentTemplate | null>(null)
  const [detailModalVisible, setDetailModalVisible] = useState(false)
  const [detailRunLoading, setDetailRunLoading] = useState<string | null>(null)
  const [wizardVisible, setWizardVisible] = useState(false)

  useEffect(() => {
    loadTemplates()
  }, [])

  useEffect(() => {
    filterTemplates()
  }, [activeCategory, searchText, templates])

  const loadTemplates = async () => {
    setLoading(true)
    try {
      const response = await rlTemplateApi.getTemplates()
      const templatesData = response.data?.data || response.data || []
      setTemplates(Array.isArray(templatesData) ? templatesData : [])
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '加载模板失败')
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

  const handleRun = async (_templateId: string, _results: any) => {
    try {
      msg.success('实验运行成功')
      await onRefresh?.()
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '运行失败')
    }
  }

  const handleRunFromDetail = async (template: ExperimentTemplate) => {
    setDetailRunLoading(template.id)
    try {
      await rlTemplateApi.runTemplate(template.id)
      msg.success('实验运行成功')
      await onRefresh?.()
      setDetailModalVisible(false)
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '运行失败')
    } finally {
      setDetailRunLoading(null)
    }
  }

  const handleDetail = (template: ExperimentTemplate) => {
    setSelectedTemplate(template)
    setDetailModalVisible(true)
  }

  const getCategoryCount = (key: string): number => {
    if (key === 'all') return templates.length
    return templates.filter(t => t.category === key).length
  }

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '60px 0' }}>
        <Spin size="large" />
        <div style={{ marginTop: 16, color: '#9ca3af' }}>加载模板中...</div>
      </div>
    )
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', overflow: 'auto' }}>
      {/* Search and Filter Section */}
      <div style={{ marginBottom: 32, display: 'flex', alignItems: 'center', gap: 16 }}>
        <Search
          placeholder="搜索实验名称或算法..."
          allowClear
          enterButton={<SearchOutlined />}
          size="large"
          value={searchText}
          onChange={e => setSearchText(e.target.value)}
          variant="borderless"
          style={{
            maxWidth: 400,
            background: '#1f2937',
            border: '1px solid #374151',
          }}
          styles={{
            input: { background: '#1f2937', color: '#f9fafb' },
          }}
        />

        <Space wrap size="middle">
          {categories.map(cat => (
            <Tag
              key={cat.key}
              style={{
                cursor: 'pointer',
                padding: '6px 16px',
                fontSize: 13,
                borderRadius: 16,
                background: activeCategory === cat.key ? RL_COLOR : '#374151',
                borderColor: activeCategory === cat.key ? RL_COLOR : '#4b5563',
                color: activeCategory === cat.key ? '#fff' : '#d1d5db',
              }}
              onClick={() => setActiveCategory(cat.key)}
            >
              {cat.label} ({getCategoryCount(cat.key)})
            </Tag>
          ))}
        </Space>
      </div>

      {/* Templates Grid */}
      {filteredTemplates.length === 0 ? (
        <Empty
          description={
            <span style={{ color: '#6b7280' }}>
              暂无可用模板
            </span>
          }
          style={{ padding: '60px 0' }}
        />
      ) : (
        <Row gutter={[20, 20]}>
          {/* 自定义实验卡片 */}
          <Col key="custom" xs={24} sm={12} md={12} lg={8} xl={6}>
            <Card
              hoverable
              style={{
                height: '100%',
                background: '#1f2937',
                border: '2px dashed #06b6d4',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                minHeight: 200,
              }}
              styles={{ body: { height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' } }}
              onClick={() => setWizardVisible(true)}
            >
              <div style={{ textAlign: 'center' }}>
                <PlusOutlined style={{ fontSize: 48, color: '#06b6d4', marginBottom: 12 }} />
                <div style={{ color: '#d1d5db', fontSize: 14 }}>创建自定义实验</div>
                <div style={{ color: '#6b7280', fontSize: 12, marginTop: 4 }}>使用 gymnasium 环境</div>
              </div>
            </Card>
          </Col>

          {filteredTemplates.map(template => (
            <Col key={template.id} xs={24} sm={12} md={12} lg={8} xl={6}>
              <RLExperimentCard
                template={template}
                onRun={handleRun}
                onDetail={handleDetail}
              />
            </Col>
          ))}
        </Row>
      )}

      {/* Detail Modal */}
      <Modal
        title={<span style={{ color: '#f9fafb' }}>{selectedTemplate?.name}</span>}
        open={detailModalVisible}
        onCancel={() => setDetailModalVisible(false)}
        footer={null}
        width={700}
        styles={{
          body: { maxHeight: 'calc(100vh - 200px)', overflow: 'auto', background: '#1f2937' },
          header: { background: '#1f2937', borderBottom: '1px solid #374151' },
        }}
      >
        {selectedTemplate && (
          <div style={{ color: '#d1d5db' }}>
            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>分类</strong>
              <div>
                <Tag>{categoryLabels[selectedTemplate.category] || selectedTemplate.category}</Tag>
                {selectedTemplate.difficulty && (
                  <Tag style={{
                    background: (difficultyColors[selectedTemplate.difficulty] || '#6b7280') + '20',
                    color: difficultyColors[selectedTemplate.difficulty] || '#6b7280',
                    borderColor: difficultyColors[selectedTemplate.difficulty] || '#6b7280'
                  }}>
                    {selectedTemplate.difficulty}
                  </Tag>
                )}
              </div>
            </div>

            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>实验目的</strong>
              <p>{selectedTemplate.purpose}</p>
            </div>

            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>数据集</strong>
              <p>{selectedTemplate.dataset?.description}</p>
            </div>

            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>默认参数</strong>
              <pre style={{ background: '#111827', padding: 12, borderRadius: 8, overflow: 'auto', fontSize: 12 }}>
                {JSON.stringify(selectedTemplate.defaultParams, null, 2)}
              </pre>
            </div>

            <div style={{ marginTop: 24, display: 'flex', gap: 12 }}>
              <Button
                type="primary"
                icon={<PlayCircleOutlined />}
                loading={detailRunLoading === selectedTemplate?.id}
                onClick={() => selectedTemplate && handleRunFromDetail(selectedTemplate)}
                style={{ background: RL_COLOR, borderColor: RL_COLOR }}
              >
                运行实验
              </Button>
              <Button onClick={() => setDetailModalVisible(false)}>
                关闭
              </Button>
            </div>
          </div>
        )}
      </Modal>

      {/* Custom Experiment Wizard */}
      <RLCustomExperimentWizard
        visible={wizardVisible}
        onClose={() => setWizardVisible(false)}
        onSuccess={() => {
          setWizardVisible(false)
          onRefresh?.()
        }}
      />
    </div>
  )
}

export default RLTemplateGallery
