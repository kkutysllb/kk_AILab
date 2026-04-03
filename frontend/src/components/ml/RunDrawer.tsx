import React, { useState, useEffect } from 'react';
import { Drawer, Button, Spin, Result, Tag, Space, Progress, Card, Statistic, Row, Col } from 'antd';
import type { ExperimentTemplate, ExperimentResult } from '../../types/ml';
import { templateApi } from '../../api/ml/template';

interface RunDrawerProps {
  template: ExperimentTemplate | null;
  experimentResult?: ExperimentResult | null;
  visible: boolean;
  onClose: () => void;
  onComplete?: (templateId: string, results: ExperimentResult) => void;
}

const RunDrawer: React.FC<RunDrawerProps> = ({
  template,
  experimentResult,
  visible,
  onClose,
  onComplete,
}) => {
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExperimentResult | null>(experimentResult || null);

  useEffect(() => {
    if (!visible) {
      setLoading(false);
      setRunning(false);
      setError(null);
      // 不重置 result，因为可能从外部传入了 experimentResult
    }
  }, [visible]);

  // 当外部传入 experimentResult 时，更新内部 result 状态
  useEffect(() => {
    if (experimentResult) {
      setResult(experimentResult);
    }
  }, [experimentResult]);

  const handleRun = async () => {
    if (!template) return;

    setLoading(true);
    setRunning(true);
    setError(null);
    setResult(null);

    try {
      const response = await templateApi.runTemplate(template.id, template.defaultParams);
      setResult(response.data.results);
      setRunning(false);
      onComplete?.(template.id, response.data.results);
    } catch (err: any) {
      setError(err.response?.data?.message || '运行失败，请稍后重试');
      setRunning(false);
    } finally {
      setLoading(false);
    }
  };

  const renderMetrics = () => {
    if (!result) return null;

    const metrics = result.metrics || {};
    const entries = Object.entries(metrics);

    if (entries.length === 0) return null;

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
    );
  };

  const renderContent = () => {
    if (!template) return null;

    if (loading && !running) {
      return (
        <div style={{ textAlign: 'center', padding: '60px 0' }}>
          <Spin size="large" />
          <div style={{ marginTop: 16, color: '#9ca3af' }}>准备运行环境...</div>
        </div>
      );
    }

    if (running) {
      return (
        <div style={{ textAlign: 'center', padding: '60px 0' }}>
          <Spin size="large" />
          <div style={{ marginTop: 16, color: '#9ca3af' }}>实验运行中，请稍候...</div>
          <Progress percent={50} status="active" style={{ marginTop: 24, maxWidth: 300, margin: '24px auto 0' }} />
        </div>
      );
    }

    if (error) {
      return (
        <Result
          status="error"
          title="运行失败"
          subTitle={error}
          extra={
            <Button type="primary" onClick={handleRun}>
              重试
            </Button>
          }
        />
      );
    }

    if (result) {
      return (
        <Result
          status="success"
          title="运行成功"
          subTitle="实验已完成，请查看结果"
          extra={
            <Space direction="vertical" style={{ width: '100%' }}>
              {renderMetrics()}
              {result.stdout && (
                <Card size="small" style={{ background: '#0f172a', border: '1px solid #374151', marginTop: 16 }}>
                  <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>输出</div>
                  <pre style={{ color: '#34d399', fontSize: 12, maxHeight: 200, overflow: 'auto', margin: 0 }}>
                    {result.stdout}
                  </pre>
                </Card>
              )}
              {result.stderr && (
                <Card size="small" style={{ background: '#0f172a', border: '1px solid #374151' }}>
                  <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>错误</div>
                  <pre style={{ color: '#ef4444', fontSize: 12, maxHeight: 100, overflow: 'auto', margin: 0 }}>
                    {result.stderr}
                  </pre>
                </Card>
              )}
            </Space>
          }
        />
      );
    }

    return (
      <div style={{ padding: '20px 0' }}>
        <div style={{ marginBottom: 16 }}>
          <Tag color="blue">{template.name}</Tag>
          <Tag color="default">{template.difficulty}</Tag>
        </div>

        <div style={{ marginBottom: 16 }}>
          <strong style={{ fontSize: 13, display: 'block', marginBottom: 8 }}>实验目的</strong>
          <p style={{ fontSize: 14, color: '#666', lineHeight: 1.6 }}>{template.purpose}</p>
        </div>

        <div style={{ marginBottom: 16 }}>
          <strong style={{ fontSize: 13, display: 'block', marginBottom: 8 }}>数据集</strong>
          <p style={{ fontSize: 14, color: '#666' }}>{template.dataset.source}</p>
          {template.dataset.autoLoad ? (
            <Tag color="success" style={{ marginTop: 4 }}>自动获取</Tag>
          ) : (
            <Tag color="warning" style={{ marginTop: 4 }}>需上传</Tag>
          )}
        </div>

        {template.defaultParams && Object.keys(template.defaultParams).length > 0 && (
          <div style={{ marginBottom: 16 }}>
            <strong style={{ fontSize: 13, display: 'block', marginBottom: 8 }}>运行参数</strong>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {Object.entries(template.defaultParams).map(([key, value]) => (
                <Tag key={key}>{key}: {String(value)}</Tag>
              ))}
            </div>
          </div>
        )}

        {/* 如果没有外部传入的结果，显示开始运行按钮 */}
        {!experimentResult && (
          <Button
            type="primary"
            size="large"
            block
            onClick={handleRun}
            style={{ marginTop: 24 }}
          >
            开始运行
          </Button>
        )}
      </div>
    );
  };

  return (
    <Drawer
      title="运行实验"
      placement="right"
      size="large"
      open={visible}
      onClose={onClose}
      styles={{
        body: { padding: 24 },
      }}
    >
      {renderContent()}
    </Drawer>
  );
};

export default RunDrawer;