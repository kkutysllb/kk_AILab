import React, { useState, useEffect, useMemo } from 'react';
import { Input, Row, Col, Spin, Empty, Tag, Space, App } from 'antd';
import { SearchOutlined } from '@ant-design/icons';
import ExperimentCard from './ExperimentCard';
import DetailModal from './DetailModal';
import RunDrawer from './RunDrawer';
import { templateApi } from '../../api/ml/template';
import { ExperimentTemplate, ExperimentResult } from '../../types/ml';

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

const TemplateGallery: React.FC = () => {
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
      setTemplates(response.data.data || response.data);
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

  const handleRun = (template: ExperimentTemplate) => {
    setSelectedTemplate(template);
    setRunDrawerVisible(true);
  };

  const handleDetail = (template: ExperimentTemplate) => {
    setSelectedTemplate(template);
    setDetailModalVisible(true);
  };

  const handleRunComplete = (templateId: string, results: ExperimentResult) => {
    setExperimentResult(results);
    message.success('实验运行成功');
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
    <div style={{ padding: 0 }}>
      {/* Search and Filter Section */}
      <div style={{ marginBottom: 24 }}>
        <Search
          placeholder="搜索实验名称或算法..."
          allowClear
          enterButton={<SearchOutlined />}
          size="large"
          value={searchText}
          onChange={e => setSearchText(e.target.value)}
          style={{ marginBottom: 16, maxWidth: 400 }}
        />

        <Space wrap size="small">
          {categories.map(cat => (
            <Tag
              key={cat.key}
              color={activeCategory === cat.key ? categoryColors[cat.key] : 'default'}
              style={{
                cursor: 'pointer',
                padding: '4px 12px',
                fontSize: 13,
                borderRadius: 6,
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
            searchText ? '未找到匹配的模板' : '暂无可用模板'
          }
          style={{ padding: '60px 0' }}
        />
      ) : (
        <Row gutter={[20, 20]}>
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
        visible={runDrawerVisible}
        onClose={() => setRunDrawerVisible(false)}
        onComplete={handleRunComplete}
      />
    </div>
  );
};

export default TemplateGallery;