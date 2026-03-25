/**
 * 结果分析 Tab
 * 实验结果可视化、对比分析
 */

import { Card, Empty, Select, Button, Space } from 'antd'
import { DownloadOutlined, SwapOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import type { Experiment } from '../../types'

interface AnalysisTabProps {
  module: string
  experiments: Experiment[]
  color: string
}

export default function AnalysisTab({
  module,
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
    tooltip: { trigger: 'item' },
    series: [
      {
        type: 'pie',
        radius: '60%',
        data: statusData,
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
      <Card>
        <Empty description="暂无实验记录，请先创建并运行实验" />
      </Card>
    )
  }

  return (
    <div>
      {/* 实验选择器 */}
      <Card style={{ marginBottom: 16 }}>
        <Space>
          <span>选择实验进行对比:</span>
          <Select
            mode="multiple"
            style={{ width: 400 }}
            placeholder="选择要对比的实验"
            options={completedExperiments.map((e) => ({
              value: e.id,
              label: e.name,
            }))}
          />
          <Button type="primary" icon={<SwapOutlined />}>
            对比分析
          </Button>
          <Button icon={<DownloadOutlined />}>导出报告</Button>
        </Space>
      </Card>

      {/* 实验统计 */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <Card title="实验状态分布">
          <ReactECharts option={statusChartOption} style={{ height: 300 }} />
        </Card>

        <Card title="实验列表">
          {completedExperiments.length > 0 ? (
            <div>
              {completedExperiments.map((exp) => (
                <div
                  key={exp.id}
                  style={{
                    padding: '12px 0',
                    borderBottom: '1px solid #f0f0f0',
                  }}
                >
                  <div style={{ fontWeight: 500 }}>{exp.name}</div>
                  <div style={{ color: '#666', fontSize: 12 }}>
                    状态: {exp.status} | 创建:{' '}
                    {new Date(exp.created_at).toLocaleDateString()}
                  </div>
                  {exp.metrics && (
                    <div style={{ marginTop: 4 }}>
                      {Object.entries(exp.metrics).map(([key, value]) => (
                        <span
                          key={key}
                          style={{
                            marginRight: 16,
                            fontSize: 12,
                            color: color,
                          }}
                        >
                          {key}: {value as string}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <Empty description="暂无已完成的实验" />
          )}
        </Card>
      </div>
    </div>
  )
}
