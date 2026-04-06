/**
 * DL 模块实验卡片
 * 使用 DL 模板 API
 */

import React, { useState } from 'react';
import { Card, Tag, Button, Modal, App } from 'antd';
import { PlayCircleOutlined, EyeOutlined, CheckCircleOutlined } from '@ant-design/icons';
import { dlTemplateApi } from '../../api/dl/template';
import type { ExperimentTemplate } from '../../types/ml';

const { Meta } = Card;

interface DLExperimentCardProps {
  template: ExperimentTemplate;
  onDetail?: (template: ExperimentTemplate) => void;
  onRun?: (templateId: string, results: any) => void;
}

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

const DLExperimentCard: React.FC<DLExperimentCardProps> = ({
  template,
  onDetail,
  onRun,
}) => {
  const { message: msg } = App.useApp();
  const [loading, setLoading] = useState(false);
  const [codeModalVisible, setCodeModalVisible] = useState(false);

  const handleRun = async () => {
    setLoading(true);
    try {
      const response = await dlTemplateApi.runTemplate(template.id);
      onRun?.(template.id, response.data);
    } catch (error: any) {
      msg.error(error.response?.data?.detail || '运行失败');
    } finally {
      setLoading(false);
    }
  };

  return (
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
          loading={loading}
          onClick={handleRun}
          style={{ background: '#52c41a', borderColor: '#52c41a' }}
        >
          运行实验
        </Button>,
        <Button
          icon={<EyeOutlined />}
          onClick={() => onDetail?.(template)}
          style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
        >
          查看详情
        </Button>,
      ]}
    >
      <Meta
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
  );
};

export default DLExperimentCard;
