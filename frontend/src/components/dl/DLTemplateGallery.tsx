/**
 * DL 模块模板画廊
 * 与 ML TemplateGallery 保持一致风格
 */

import React, { useState, useEffect } from 'react';
import { Input, Row, Col, Spin, App, Tag, Space, Empty, Card, Button, Modal } from 'antd';
import { SearchOutlined, PlayCircleOutlined, EyeOutlined, CheckCircleOutlined, PlusOutlined } from '@ant-design/icons';
import CodeBlock from '../ml/CodeBlock';
import DLCustomExperimentWizard from './DLCustomExperimentWizard';
import { dlTemplateApi } from '../../api/dl/template';
import type { ExperimentTemplate } from '../../types/ml';

const { Search } = Input;

interface CategoryConfig {
  key: string;
  label: string;
}

const categories: CategoryConfig[] = [
  { key: 'all', label: '全部' },
  { key: 'basic', label: '基础网络' },
  { key: 'sequence', label: '序列模型' },
  { key: 'nlp', label: 'NLP' },
  { key: 'generative', label: '生成模型' },
  { key: 'optimization', label: '优化技术' },
  { key: 'segmentation', label: '图像分割' },
  { key: 'metric_learning', label: '度量学习' },
];

const categoryLabels: Record<string, string> = {
  basic: '基础网络',
  sequence: '序列模型',
  nlp: 'NLP',
  generative: '生成模型',
  optimization: '优化技术',
  regularization: '正则化',
  segmentation: '图像分割',
  metric_learning: '度量学习',
};

const difficultyColors: Record<string, string> = {
  '入门': '#10b981',
  '初级': '#3b82f6',
  '中级': '#f59e0b',
  '高级': '#ef4444',
};

interface DLTemplateGalleryProps {
  onRefresh?: () => void;
}

const DLTemplateGallery: React.FC<DLTemplateGalleryProps> = ({ onRefresh }) => {
  const { message: msg } = App.useApp();
  const [templates, setTemplates] = useState<ExperimentTemplate[]>([]);
  const [filteredTemplates, setFilteredTemplates] = useState<ExperimentTemplate[]>([]);
  const [loading, setLoading] = useState(false);

  const [activeCategory, setActiveCategory] = useState<string>('all');
  const [searchText, setSearchText] = useState<string>('');

  const [selectedTemplate, setSelectedTemplate] = useState<ExperimentTemplate | null>(null);
  const [detailModalVisible, setDetailModalVisible] = useState(false);
  const [runLoading, setRunLoading] = useState<string | null>(null);
  const [codeModalVisible, setCodeModalVisible] = useState(false);
  const [wizardVisible, setWizardVisible] = useState(false);

  useEffect(() => {
    loadTemplates();
  }, []);

  useEffect(() => {
    filterTemplates();
  }, [activeCategory, searchText, templates]);

  const loadTemplates = async () => {
    setLoading(true);
    try {
      const response = await dlTemplateApi.getTemplates();
      const templatesData = response.data?.data || response.data || [];
      setTemplates(Array.isArray(templatesData) ? templatesData : []);
    } catch (error: any) {
      msg.error(error.response?.data?.message || '加载模板失败');
    } finally {
      setLoading(false);
    }
  };

  const filterTemplates = () => {
    let filtered = [...templates];

    if (activeCategory !== 'all') {
      filtered = filtered.filter(t => t.category === activeCategory);
    }

    if (searchText.trim()) {
      const search = searchText.toLowerCase().trim();
      filtered = filtered.filter(
        t =>
          t.name.toLowerCase().includes(search) ||
          t.algorithm.toLowerCase().includes(search) ||
          t.purpose.toLowerCase().includes(search)
      );
    }

    setFilteredTemplates(filtered);
  };

  const handleRun = async (template: ExperimentTemplate) => {
    setRunLoading(template.id);
    try {
      await dlTemplateApi.runTemplate(template.id);
      msg.success('实验运行成功');
      onRefresh?.();
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '运行失败');
    } finally {
      setRunLoading(null);
    }
  };

  const handleDetail = (template: ExperimentTemplate) => {
    setSelectedTemplate(template);
    setDetailModalVisible(true);
  };

  const getCategoryCount = (key: string): number => {
    if (key === 'all') return templates.length;
    return templates.filter(t => t.category === key).length;
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '60px 0' }}>
        <Spin size="large" />
        <div style={{ marginTop: 16, color: '#9ca3af' }}>加载模板中...</div>
      </div>
    );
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
                background: activeCategory === cat.key ? '#52c41a' : '#374151',
                borderColor: activeCategory === cat.key ? '#52c41a' : '#4b5563',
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
                border: '2px dashed #52c41a',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                minHeight: 200,
              }}
              styles={{ body: { height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' } }}
              onClick={() => setWizardVisible(true)}
            >
              <div style={{ textAlign: 'center' }}>
                <PlusOutlined style={{ fontSize: 48, color: '#52c41a', marginBottom: 12 }} />
                <div style={{ color: '#d1d5db', fontSize: 14 }}>创建自定义实验</div>
                <div style={{ color: '#6b7280', fontSize: 12, marginTop: 4 }}>编写 PyTorch 代码</div>
              </div>
            </Card>
          </Col>

          {filteredTemplates.map(template => (
            <Col key={template.id} xs={24} sm={12} md={12} lg={8} xl={6}>
              <Card
                hoverable
                style={{
                  height: '100%',
                  background: '#1f2937',
                  border: '1px solid #374151',
                }}
                styles={{
                  body: { background: '#1f2937' },
                  actions: { background: '#1f2937', marginTop: 0, borderTop: '1px solid #374151' },
                }}
                actions={[
                  <Button
                    type="primary"
                    icon={<PlayCircleOutlined />}
                    loading={runLoading === template.id}
                    onClick={() => handleRun(template)}
                    style={{ background: '#52c41a', borderColor: '#52c41a' }}
                  >
                    运行实验
                  </Button>,
                  <Button
                    icon={<EyeOutlined />}
                    onClick={() => handleDetail(template)}
                    style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
                  >
                    查看详情
                  </Button>,
                ]}
              >
                <Card.Meta
                  title={
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      <span style={{ color: '#f9fafb', fontSize: 14, fontWeight: 600 }}>{template.name}</span>
                      <Tag style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}>
                        {categoryLabels[template.category] || template.category}
                      </Tag>
                      <Tag style={{
                        background: difficultyColors[template.difficulty] + '20',
                        borderColor: difficultyColors[template.difficulty],
                        color: difficultyColors[template.difficulty],
                      }}>
                        {template.difficulty}
                      </Tag>
                    </div>
                  }
                  description={
                    <div style={{ marginTop: 12 }}>
                      <div style={{ marginBottom: 8 }}>
                        <strong style={{ fontSize: 12, color: '#9ca3af' }}>实验目的</strong>
                        <p style={{ fontSize: 13, color: '#d1d5db', margin: '4px 0 8px 0' }}>
                          {template.purpose}
                        </p>
                      </div>

                      <div style={{ marginBottom: 8 }}>
                        <strong style={{ fontSize: 12, color: '#9ca3af' }}>数据集</strong>
                        <p style={{ fontSize: 13, color: '#d1d5db', margin: '4px 0' }}>
                          {template.dataset.source}
                        </p>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                          {template.dataset.autoLoad ? (
                            <>
                              <CheckCircleOutlined style={{ color: '#10b981', fontSize: 12 }} />
                              <span style={{ fontSize: 12, color: '#10b981' }}>自动获取</span>
                            </>
                          ) : (
                            <>
                              <span style={{ fontSize: 12, color: '#f59e0b' }}>需上传</span>
                            </>
                          )}
                        </div>
                      </div>

                      <div>
                        <strong style={{ fontSize: 12, color: '#9ca3af' }}>算法</strong>
                        <p style={{ fontSize: 13, color: '#60a5fa', margin: '4px 0' }}>
                          {template.algorithm}
                        </p>
                      </div>
                    </div>
                  }
                />
              </Card>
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
                <Tag style={{ background: difficultyColors[selectedTemplate.difficulty] + '20', color: difficultyColors[selectedTemplate.difficulty], borderColor: difficultyColors[selectedTemplate.difficulty] }}>
                  {selectedTemplate.difficulty}
                </Tag>
              </div>
            </div>

            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>实验目的</strong>
              <p>{selectedTemplate.purpose}</p>
            </div>

            <div style={{ marginBottom: 16 }}>
              <strong style={{ color: '#9ca3af' }}>数据集</strong>
              <p>{selectedTemplate.dataset.description}</p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                {selectedTemplate.dataset.features?.map((f, i) => (
                  <Tag key={i}>{f}</Tag>
                ))}
              </div>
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
                loading={runLoading === selectedTemplate.id}
                onClick={() => {
                  handleRun(selectedTemplate);
                  setDetailModalVisible(false);
                }}
                style={{ background: '#52c41a', borderColor: '#52c41a' }}
              >
                运行实验
              </Button>
              <Button
                onClick={() => setDetailModalVisible(false)}
              >
                关闭
              </Button>
            </div>
          </div>
        )}
      </Modal>

      {/* Code Modal */}
      <Modal
        title={<span style={{ color: '#f9fafb' }}>代码详情</span>}
        open={codeModalVisible}
        onCancel={() => setCodeModalVisible(false)}
        footer={null}
        width={800}
        styles={{
          body: { maxHeight: 'calc(100vh - 200px)', overflow: 'auto', background: '#1f2937' },
          header: { background: '#1f2937', borderBottom: '1px solid #374151' },
        }}
      >
        <CodeBlock code={selectedTemplate?.code || '# 暂无代码'} />
      </Modal>

      {/* Custom Experiment Wizard */}
      <DLCustomExperimentWizard
        visible={wizardVisible}
        onClose={() => setWizardVisible(false)}
        onSuccess={() => {
          setWizardVisible(false);
          onRefresh?.();
        }}
      />
    </div>
  );
};

export default DLTemplateGallery;
