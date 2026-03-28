/**
 * 结果分析 Tab
 * 实验结果可视化、对比分析
 */

import { Card, Empty, Select, Button, Space } from 'antd'
import { DownloadOutlined, SwapOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import type { Experiment } from '../../types'

interface AnalysisTabProps {
  experiments: Experiment[]
  color: string
}

export default function AnalysisTab({
  experiments,
  color,
}: AnalysisTabProps) {
  // 已完成和失败的实验
  const completedExperiments = experiments.filter(
    (e) => e.status === 'done' || e.status === 'failed'
  )

  // 状态分布数据
  const statusData = [
    { value: experiments.filter((e) => e.status === 'done').length, name: '完成' },
    { value: experiments.filter((e) => e.status === 'running').length, name: '运行中' },
    { value: experiments.filter((e) => e.status === 'pending').length, name: '待运行' },
    { value: experiments.filter((e) => e.status === 'failed').length, name: '失败' },
  ]

  const statusChartOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'item', backgroundColor: '#1f2937', borderColor: '#374151', textStyle: { color: '#e5e7eb' } },
    series: [
      {
        type: 'pie',
        radius: '60%',
        data: statusData,
        label: { color: '#9ca3af' },
        emphasis: {
          itemStyle: {
            shadowBlur: 10,
            shadowOffsetX: 0,
            shadowColor: 'rgba(0, 0, 0, 0.5)',
          },
        },
      },
    ],
  }

  if (experiments.length === 0) {
    return (
      <div style={{
        height: 'calc(100vh - 230px)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        background: '#1f2937', border: '1px solid #374151', borderRadius: 8,
      }}>
        <Empty
          description={<span style={{ fontSize: 15, color: '#9ca3af' }}>暂无实验记录，请先创建并运行实验</span>}
          style={{ padding: '80px 0' }}
        />
      </div>
    )
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column', width: '100%' }}>
      {/* 实验选择器 */}
      <Card style={{
        marginBottom: 20,
        background: '#1f2937',
        border: '1px solid #374151',
        flexShrink: 0,
      }}>
        <Space size="middle" wrap>
          <span style={{ color: '#9ca3af', fontSize: 14, fontWeight: 500 }}>选择实验进行对比:</span>
          <Select
            mode="multiple"
            style={{ minWidth: 400 }}
            placeholder="选择要对比的实验"
            size="large"
            options={completedExperiments.map((e) => ({
              value: e.id,
              label: e.name,
            }))}
          />
          <Button
            type="primary"
            icon={<SwapOutlined style={{ fontSize: 15 }} />}
            size="large"
            style={{ fontSize: 15 }}
          >
            对比分析
          </Button>
          <Button
            icon={<DownloadOutlined style={{ fontSize: 15 }} />}
            size="large"
            style={{ fontSize: 15 }}
          >
            导出报告
          </Button>
        </Space>
      </Card>

      {/* 实验统计 */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))',
        gap: 20,
        flex: 1,
        overflow: 'auto',
        minHeight: 0,
        width: '100%',
        alignContent: 'start',
      }}>
        <Card
          title={<span style={{ fontSize: 16, fontWeight: 600 }}>实验状态分布</span>}
          style={{
            background: '#1f2937',
            border: '1px solid #374151',
          }}
        >
          <ReactECharts option={statusChartOption} style={{ height: 350 }} />
        </Card>

        <Card
          title={<span style={{ fontSize: 16, fontWeight: 600 }}>实验列表</span>}
          style={{
            background: '#1f2937',
            border: '1px solid #374151',
            maxHeight: 600,
            overflow: 'auto',
          }}
        >
          {completedExperiments.length > 0 ? (
            <div>
              {completedExperiments.map((exp) => (
                <div
                  key={exp.id}
                  style={{
                    padding: '16px 0',
                    borderBottom: '1px solid #374151',
                  }}
                >
                  <div style={{
                    fontWeight: 600,
                    color: '#f9fafb',
                    fontSize: 15,
                    marginBottom: 8,
                  }}>
                    {exp.name}
                  </div>
                  <div style={{
                    color: '#9ca3af',
                    fontSize: 13,
                    marginBottom: 8,
                  }}>
                    状态: {exp.status} | 创建:{' '}
                    {new Date(exp.created_at).toLocaleDateString()}
                  </div>
                  {exp.metrics && (
                    <div style={{ marginTop: 8 }}>
                      {Object.entries(exp.metrics).map(([key, value]) => (
                        <span
                          key={key}
                          style={{
                            marginRight: 20,
                            fontSize: 13,
                            color: color,
                            fontWeight: 500,
                          }}
                        >
                          {key}: {String(value)}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <Empty
              description={<span style={{ fontSize: 14, color: '#9ca3af' }}>暂无已完成的实验</span>}
              style={{ padding: '60px 0' }}
            />
          )}
        </Card>
      </div>
    </div>
  )
}
