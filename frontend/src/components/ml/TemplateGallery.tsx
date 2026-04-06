import React, { useState, useEffect } from 'react';
import { Input, Row, Col, Spin, App, Tag, Space, Empty, Card, Button, Drawer, Progress, Result, Statistic } from 'antd';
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
  const [pendingCustomExpId, setPendingCustomExpId] = useState<number | null>(null);

  const pollCustomExperimentStatus = (experimentId: number) => {
    setPendingCustomExpId(experimentId)
  }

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
          setWizardVisible(false)
          // 开始轮询实验状态
          pollCustomExperimentStatus(experimentId)
        }}
      />

      {/* 自定义实验结果 Drawer */}
      <CustomExperimentResultDrawer
        experimentId={pendingCustomExpId}
        visible={!!pendingCustomExpId}
        onClose={() => {
          setPendingCustomExpId(null)
          onRefresh?.()
        }}
      />
    </div>
  );
};

// 自定义实验结果展示组件
interface CustomExperimentResultDrawerProps {
  experimentId: number | null
  visible: boolean
  onClose: () => void
}

const CustomExperimentResultDrawer: React.FC<CustomExperimentResultDrawerProps> = ({
  experimentId,
  visible,
  onClose,
}) => {
  const { message: antMessage } = App.useApp()
  const [status, setStatus] = useState<'pending' | 'running' | 'done' | 'failed'>('pending')
  const [metrics, setMetrics] = useState<Record<string, number>>({})
  const [stdout, setStdout] = useState('')
  const [stderr, setStderr] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!experimentId || !visible) return

    const pollInterval = setInterval(async () => {
      try {
        const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token
        const res = await fetch(`http://localhost:8897/api/ml/custom-experiments/${experimentId}/status`, {
          headers: { Authorization: `Bearer ${token}` },
        })
        const data = await res.json()

        if (data.code === 200) {
          const expStatus = data.data.status
          setStatus(expStatus)

          if (expStatus === 'done') {
            setMetrics(data.data.metrics || {})
            setStdout(data.data.stdout || '')
            setStderr(data.data.stderr || '')
            clearInterval(pollInterval)
            antMessage.success('实验运行完成')
          } else if (expStatus === 'failed') {
            setError(data.data.error || '实验执行失败')
            clearInterval(pollInterval)
          }
        }
      } catch (e) {
        console.error('轮询状态失败', e)
      }
    }, 2000)

    return () => clearInterval(pollInterval)
  }, [experimentId, visible])

  const renderMetrics = () => {
    const entries = Object.entries(metrics)
    if (entries.length === 0) return null

    return (
      <Card size="small" style={{ background: '#1f2937', border: '1px solid #374151', marginTop: 16 }}>
        <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 12 }}>运行结果</div>
        <Row gutter={[16, 16]}>
          {entries.map(([key, value]) => (
            <Col key={key} span={12}>
              <Statistic
                title={<span style={{ color: '#6b7280', fontSize: 12 }}>{key}</span>}
                value={typeof value === 'number' ? value : 0}
                precision={typeof value === 'number' && Math.abs(Number(value)) < 100 ? 4 : 0}
                valueStyle={{ color: '#60a5fa', fontSize: 18 }}
              />
            </Col>
          ))}
        </Row>
      </Card>
    )
  }

  return (
    <Drawer
      title="自定义实验结果"
      placement="right"
      size="large"
      open={visible}
      onClose={onClose}
      styles={{ body: { padding: 24 } }}
    >
      {loading || status === 'pending' || status === 'running' ? (
        <div style={{ textAlign: 'center', padding: '60px 0' }}>
          <Spin size="large" />
          <div style={{ marginTop: 16, color: '#9ca3af' }}>
            {status === 'pending' ? '等待执行...' : '实验运行中，请稍候...'}
          </div>
          <Progress percent={status === 'running' ? 50 : 10} status="active" style={{ marginTop: 24, maxWidth: 300, margin: '24px auto 0' }} />
        </div>
      ) : status === 'failed' ? (
        <Result
          status="error"
          title="运行失败"
          subTitle={error}
        />
      ) : (
        <Result
          status="success"
          title="运行成功"
          subTitle="实验已完成，请查看结果"
          extra={
            <Space direction="vertical" style={{ width: '100%' }}>
              {renderMetrics()}
              {stdout && (
                <Card size="small" style={{ background: '#0f172a', border: '1px solid #374151', marginTop: 16 }}>
                  <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>输出</div>
                  <pre style={{ color: '#34d399', fontSize: 12, maxHeight: 200, overflow: 'auto', margin: 0 }}>
                    {stdout}
                  </pre>
                </Card>
              )}
              {stderr && (
                <Card size="small" style={{ background: '#0f172a', border: '1px solid #374151' }}>
                  <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>错误</div>
                  <pre style={{ color: '#ef4444', fontSize: 12, maxHeight: 100, overflow: 'auto', margin: 0 }}>
                    {stderr}
                  </pre>
                </Card>
              )}
            </Space>
          }
        />
      )}
    </Drawer>
  )
}

export default TemplateGallery;