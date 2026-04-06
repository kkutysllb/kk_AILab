import React, { useState, useEffect } from 'react';
import { Input, Row, Col, Spin, App, Tag, Space, Empty, Card, Button } from 'antd';
import { SearchOutlined, PlusOutlined } from '@ant-design/icons';
import ExperimentCard from './ExperimentCard';
import DetailModal from './DetailModal';
import RunDrawer from './RunDrawer';
import CustomExperimentWizard from './CustomExperimentWizard';
import { templateApi } from '../../api/ml/template';
import type { ExperimentTemplate, ExperimentResult } from '../../types/ml';

import './TemplateGallery.css';

const { Search } = Input;

interface CategoryConfig {
  key: string;
  label: string;
}

const categories: CategoryConfig[] = [
  { key: 'all', label: '全部' },
  { key: 'supervised', label: '监督学习' },
  { key: 'unsupervised', label: '无监督学习' },
  { key: 'evaluation', label: '模型评估' },
  { key: 'pgm', label: '概率图模型' },
];

const categoryColors: Record<string, string> = {
  all: 'default',
  supervised: 'blue',
  unsupervised: 'green',
  evaluation: 'orange',
  pgm: 'purple',
};

interface TemplateGalleryProps {
  onRefresh?: () => void;
}

const TemplateGallery: React.FC<TemplateGalleryProps> = ({ onRefresh }) => {
  const { message } = App.useApp();
  const [templates, setTemplates] = useState<ExperimentTemplate[]>([]);
  const [filteredTemplates, setFilteredTemplates] = useState<ExperimentTemplate[]>([]);
  const [loading, setLoading] = useState(false);

  const [activeCategory, setActiveCategory] = useState<string>('all');
  const [searchText, setSearchText] = useState<string>('');

  const [selectedTemplate, setSelectedTemplate] = useState<ExperimentTemplate | null>(null);
  const [detailModalVisible, setDetailModalVisible] = useState(false);
  const [runDrawerVisible, setRunDrawerVisible] = useState(false);
  const [experimentResult, setExperimentResult] = useState<ExperimentResult | null>(null);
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
      const response = await templateApi.getTemplates();
      // API 返回格式: {code: 200, data: [...]}
      const templatesData = response.data?.data || response.data || [];
      setTemplates(Array.isArray(templatesData) ? templatesData : []);
    } catch (error: any) {
      message.error(error.response?.data?.message || '加载模板失败');
    } finally {
      setLoading(false);
    }
  };

  const filterTemplates = () => {
    let filtered = [...templates];

    // Filter by category
    if (activeCategory !== 'all') {
      filtered = filtered.filter(t => t.category === activeCategory);
    }

    // Filter by search text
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

  // 运行实验并显示结果
  const handleRun = (templateId: string, results: ExperimentResult) => {
    const template = templates.find(t => t.id === templateId);
    if (template) {
      setSelectedTemplate(template);
      setExperimentResult(results);
      setRunDrawerVisible(true);
      // 刷新实验列表，以便在结果分析页面能看到新实验
      onRefresh?.();
    }
  };

  const handleDetail = (template: ExperimentTemplate) => {
    setSelectedTemplate(template);
    setDetailModalVisible(true);
  };

  // RunDrawer 完成时的回调（用于重试等功能）
  const handleRunComplete = (_templateId: string, _results: ExperimentResult) => {
    // 结果已在 RunDrawer 中显示，此处可做额外处理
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
          className="template-gallery-search"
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
                background: activeCategory === cat.key ? '#3b82f6' : '#374151',
                borderColor: activeCategory === cat.key ? '#3b82f6' : '#4b5563',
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
      {filteredTemplates.length === 0 && !searchText ? (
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
                border: '2px dashed #374151',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                minHeight: 200,
              }}
              styles={{ body: { height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' } }}
              onClick={() => setWizardVisible(true)}
            >
              <div style={{ textAlign: 'center' }}>
                <PlusOutlined style={{ fontSize: 48, color: '#60a5fa', marginBottom: 12 }} />
                <div style={{ color: '#d1d5db', fontSize: 14 }}>创建自定义实验</div>
                <div style={{ color: '#6b7280', fontSize: 12, marginTop: 4 }}>上传数据，编写代码</div>
              </div>
            </Card>
          </Col>

          {filteredTemplates.map(template => (
            <Col key={template.id} xs={24} sm={12} md={12} lg={8} xl={6}>
              <ExperimentCard
                template={template}
                onRun={handleRun}
                onDetail={handleDetail}
              />
            </Col>
          ))}
        </Row>
      )}

      {/* Detail Modal */}
      <DetailModal
        template={selectedTemplate}
        visible={detailModalVisible}
        onClose={() => setDetailModalVisible(false)}
      />

      {/* Run Drawer */}
      <RunDrawer
        template={selectedTemplate}
        experimentResult={experimentResult}
        visible={runDrawerVisible}
        onClose={() => setRunDrawerVisible(false)}
        onComplete={handleRunComplete}
      />

      {/* Custom Experiment Wizard */}
      <CustomExperimentWizard
        visible={wizardVisible}
        onClose={() => setWizardVisible(false)}
        onSuccess={(experimentId) => {
          // 刷新实验列表
          onRefresh?.()
          // 可以选择打开结果分析页面
        }}
      />
    </div>
  );
};

export default TemplateGallery;