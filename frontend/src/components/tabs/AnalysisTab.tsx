/**
 * 结果分析 Tab
 * 单实验详细分析：指标展示、可视化图表、LLM 智能分析
 */

import { useState } from 'react'
import { Card, Empty, Select, Button, Space, Divider, Spin, Tag, message, Popconfirm, Table } from 'antd'
import { BarChartOutlined, RobotOutlined, ReloadOutlined, DeleteOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Experiment, ExperimentRunResult } from '../../types'
import { moduleApi } from '../../api'

interface AnalysisTabProps {
  module: string
  experiments: Experiment[]
  color: string
  onRefresh?: () => void
}

export default function AnalysisTab({ module, experiments, color, onRefresh }: AnalysisTabProps) {
  const [selectedExpId, setSelectedExpId] = useState<number | null>(null)
  const [expResult, setExpResult] = useState<ExperimentRunResult | null>(null)
  const [analysis, setAnalysis] = useState('')
  const [analyzing, setAnalyzing] = useState(false)
  const [loading, setLoading] = useState(false)
  const [deletingId, setDeletingId] = useState<number | null>(null)

  // 已完成的实验
  const completedExperiments = experiments.filter(e => e.status === 'done')

  // 删除实验
  const handleDeleteExperiment = async (expId: number) => {
    setDeletingId(expId)
    try {
      await moduleApi.deleteExperiment(module, expId)
      message.success('删除成功')
      if (selectedExpId === expId) {
        setSelectedExpId(null)
        setExpResult(null)
        setAnalysis('')
      }
      onRefresh?.()
    } catch (e: any) {
      message.error(e.message || '删除失败')
    } finally {
      setDeletingId(null)
    }
  }

  const handleSelectExperiment = async (expId: number) => {
    setSelectedExpId(expId)
    setExpResult(null)
    setAnalysis('')
    setLoading(true)
    try {
      const res = await moduleApi.getResults(module, expId)
      const result = res.data.data as ExperimentRunResult
      // 调试日志
      console.log('📊 [AnalysisTab] 实验结果:', result)
      console.log('📊 [AnalysisTab] analysis_data:', result.analysis_data)
      setExpResult(result)
    } catch (e: any) {
      message.error(e.message || '获取实验结果失败')
    } finally {
      setLoading(false)
    }
  }

  const handleAnalyze = async () => {
    if (!selectedExpId) return
    setAnalyzing(true)
    setAnalysis('')
    try {
      const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token
      const res = await fetch(`http://localhost:8897/api/ml/experiments/${selectedExpId}/analyze`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${token}` },
      })
      if (!res.ok) throw new Error('分析请求失败')
      const reader = res.body?.getReader()
      if (!reader) throw new Error('无法读取响应流')
      const decoder = new TextDecoder()
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        const chunk = decoder.decode(value)
        const lines = chunk.split('\n')
        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.slice(6)
            if (data === '[DONE]') break
            try {
              const json = JSON.parse(data)
              setAnalysis(prev => prev + json.content)
            } catch {}
          }
        }
      }
    } catch (e: any) {
      message.error(e.message || '分析失败')
    } finally {
      setAnalyzing(false)
    }
  }

  const selectedExp = experiments.find(e => e.id === selectedExpId)

  if (experiments.length === 0) {
    return (
      <div style={{ height: 'calc(100vh - 230px)', display: 'flex', alignItems: 'center', justifyContent: 'center', background: '#1f2937', border: '1px solid #374151', borderRadius: 8 }}>
        <Empty description={<span style={{ fontSize: 15, color: '#9ca3af' }}>暂无实验记录，请先创建并运行实验</span>} style={{ padding: '80px 0' }} />
      </div>
    )
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column' }}>
      {/* 历史实验列表 */}
      {experiments.length > 0 && (
        <Card
          title={<span style={{ fontSize: 15, fontWeight: 600, color: '#f9fafb' }}>历史实验</span>}
          style={{ marginBottom: 16, background: '#1f2937', border: '1px solid #374151', flexShrink: 0 }}
          styles={{ body: { padding: '0 16px', maxHeight: 180, overflow: 'auto' } }}
        >
          <Table
            dataSource={experiments.map(e => ({ ...e, key: e.id }))}
            size="small"
            pagination={false}
            rowClassName={() => 'dark-table-row'}
            columns={[
              {
                title: '名称',
                dataIndex: 'name',
                key: 'name',
                render: (name, record) => (
                  <a
                    onClick={() => handleSelectExperiment(record.id)}
                    style={{ color: selectedExpId === record.id ? '#60a5fa' : '#d1d5db' }}
                  >
                    {name}
                  </a>
                ),
              },
              {
                title: '算法',
                dataIndex: ['config', 'algorithm'],
                key: 'algorithm',
                render: (v) => v || '-',
              },
              {
                title: '状态',
                dataIndex: 'status',
                key: 'status',
                render: (s) => {
                  const colorMap: Record<string, string> = {
                    done: '#52c41a',
                    running: '#1890ff',
                    pending: '#faad14',
                    failed: '#ff4d4f',
                    paused: '#faad14',
                    cancelled: '#999',
                  }
                  const labelMap: Record<string, string> = {
                    done: '已完成',
                    running: '运行中',
                    pending: '等待中',
                    failed: '失败',
                    paused: '暂停',
                    cancelled: '已取消',
                  }
                  return <Tag style={{ background: colorMap[s] || '#666', border: 'none', color: '#fff' }}>{labelMap[s] || s}</Tag>
                },
              },
              {
                title: '时间',
                dataIndex: 'created_at',
                key: 'time',
                render: (t) => t ? new Date(t).toLocaleString() : '-',
              },
              {
                title: '操作',
                key: 'action',
                width: 80,
                render: (_, record) => (
                  <Popconfirm
                    title="确定删除此实验？"
                    description="删除后无法恢复"
                    onConfirm={() => handleDeleteExperiment(record.id)}
                    okText="删除"
                    cancelText="取消"
                    okButtonProps={{ danger: true }}
                  >
                    <Button
                      type="text"
                      danger
                      size="small"
                      icon={<DeleteOutlined />}
                      loading={deletingId === record.id}
                    />
                  </Popconfirm>
                ),
              },
            ]}
          />
        </Card>
      )}

      {/* 实验选择器 */}
      <Card style={{ marginBottom: 20, background: '#1f2937', border: '1px solid #374151', flexShrink: 0 }} styles={{ body: { padding: 16 } }}>
        <Space size="middle" wrap>
          <span style={{ color: '#9ca3af', fontSize: 14, fontWeight: 500 }}>选择实验:</span>
          <Select
            style={{ minWidth: 400 }}
            placeholder="选择要分析的实验"
            size="large"
            value={selectedExpId}
            onChange={handleSelectExperiment}
            options={completedExperiments.map(e => ({ value: e.id, label: `${e.name} (${e.config?.algorithm || '未知'})` }))}
          />
          <Button type="primary" icon={<RobotOutlined />} size="large" onClick={handleAnalyze} disabled={!selectedExpId || analyzing} loading={analyzing}>
            {analyzing ? 'AI 分析中...' : 'AI 智能分析'}
          </Button>
        </Space>
      </Card>

      {/* 分析内容 */}
      <div style={{ flex: 1, overflow: 'auto', minHeight: 0 }}>
        {!selectedExpId ? (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#6b7280' }}>
            <div style={{ textAlign: 'center' }}>
              <BarChartOutlined style={{ fontSize: 64, marginBottom: 16, opacity: 0.3 }} />
              <div style={{ fontSize: 15 }}>请选择一个实验进行分析</div>
            </div>
          </div>
        ) : loading ? (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%' }}>
            <Spin size="large" description="加载实验结果..." />
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, height: '100%' }}>
            {/* 左侧：实验结果 + 分析图表 */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 20, overflow: 'auto' }}>
              {/* 实验信息 */}
              <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>实验信息</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div><span style={{ color: '#9ca3af' }}>名称：</span><span style={{ color: '#f9fafb', fontWeight: 500 }}>{selectedExp?.name}</span></div>
                  <div><span style={{ color: '#9ca3af' }}>算法：</span><Tag color={color}>{selectedExp?.config?.algorithm || '未知'}</Tag></div>
                  <div><span style={{ color: '#9ca3af' }}>描述：</span><span style={{ color: '#d1d5db' }}>{selectedExp?.description || '无'}</span></div>
                  <div><span style={{ color: '#9ca3af' }}>创建时间：</span><span style={{ color: '#d1d5db' }}>{selectedExp?.created_at ? new Date(selectedExp.created_at).toLocaleString() : '未知'}</span></div>
                </div>
              </Card>

              {/* 评估指标 */}
              {expResult?.metrics && Object.keys(expResult.metrics).length > 0 && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>评估指标</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 16 }}>
                    {Object.entries(expResult.metrics).map(([key, val]) => (
                      <div key={key} style={{ background: '#111827', border: '1px solid #374151', borderRadius: 8, padding: 16, textAlign: 'center' }}>
                        <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>{key}</div>
                        <div style={{ color: '#60a5fa', fontSize: 24, fontWeight: 600 }}>{typeof val === 'number' ? val.toFixed(4) : val}</div>
                      </div>
                    ))}
                  </div>
                </Card>
              )}

              {/* 分析图表 */}
              {expResult?.analysis_data && (
                <>
                  {/* 训练集 vs 测试集对比 */}
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>训练集 vs 测试集对比</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <TrainTestComparisonChart data={expResult.analysis_data} />
                  </Card>

                  {/* 预测值 vs 真实值 */}
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>预测值 vs 真实值</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <PredictionScatterChart data={expResult.analysis_data} />
                  </Card>

                  {/* 残差分析 */}
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>残差分布</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <ResidualChart data={expResult.analysis_data} />
                  </Card>
                </>
              )}

              {/* 可视化图表 */}
              {expResult?.visualization && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>模型可视化</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <VisualizationChart vis={expResult.visualization} />
                </Card>
              )}

              {/* 模型信息 */}
              {expResult?.model_info && !expResult.model_info.stdout && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600 }}>模型信息</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {Object.entries(expResult.model_info).map(([k, v]) => (
                      <Tag key={k} style={{ background: '#374151', border: 'none', color: '#d1d5db', fontSize: 13, padding: '4px 12px' }}>
                        {k}: {String(v)}
                      </Tag>
                    ))}
                  </div>
                </Card>
              )}
            </div>

            {/* 右侧：AI 分析 */}
            <Card
              title={<Space><RobotOutlined style={{ color: '#60a5fa' }} /><span style={{ fontSize: 16, fontWeight: 600 }}>AI 智能分析</span></Space>}
              style={{ background: '#1f2937', border: '1px solid #374151', display: 'flex', flexDirection: 'column' }}
              styles={{ body: { flex: 1, overflow: 'auto', padding: 20 } }}
            >
              {!analysis && !analyzing ? (
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#6b7280', textAlign: 'center' }}>
                  <div>
                    <RobotOutlined style={{ fontSize: 48, marginBottom: 16, opacity: 0.3 }} />
                    <div style={{ fontSize: 14 }}>点击「AI 智能分析」按钮</div>
                    <div style={{ fontSize: 14 }}>获取专业的实验结果分析</div>
                  </div>
                </div>
              ) : (
                <div className="markdown-analysis" style={{ color: '#d1d5db', fontSize: 14, lineHeight: 1.8 }}>
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      h1: ({node, ...props}) => <h1 style={{ color: '#f9fafb', fontSize: 24, fontWeight: 700, marginTop: 24, marginBottom: 16, borderBottom: '2px solid #374151', paddingBottom: 8 }} {...props} />,
                      h2: ({node, ...props}) => <h2 style={{ color: '#f9fafb', fontSize: 20, fontWeight: 600, marginTop: 20, marginBottom: 12, borderBottom: '1px solid #374151', paddingBottom: 6 }} {...props} />,
                      h3: ({node, ...props}) => <h3 style={{ color: '#e5e7eb', fontSize: 18, fontWeight: 600, marginTop: 16, marginBottom: 10 }} {...props} />,
                      h4: ({node, ...props}) => <h4 style={{ color: '#e5e7eb', fontSize: 16, fontWeight: 600, marginTop: 14, marginBottom: 8 }} {...props} />,
                      p: ({node, ...props}) => <p style={{ color: '#d1d5db', marginBottom: 12, lineHeight: 1.8 }} {...props} />,
                      strong: ({node, ...props}) => <strong style={{ color: '#f9fafb', fontWeight: 600 }} {...props} />,
                      em: ({node, ...props}) => <em style={{ color: '#60a5fa', fontStyle: 'italic' }} {...props} />,
                      ul: ({node, ...props}) => <ul style={{ color: '#d1d5db', marginLeft: 24, marginBottom: 12, listStyleType: 'disc' }} {...props} />,
                      ol: ({node, ...props}) => <ol style={{ color: '#d1d5db', marginLeft: 24, marginBottom: 12, listStyleType: 'decimal' }} {...props} />,
                      li: ({node, ...props}) => <li style={{ color: '#d1d5db', marginBottom: 6, lineHeight: 1.6 }} {...props} />,
                      code: ({node, inline, ...props}: any) =>
                        inline
                          ? <code style={{ background: '#111827', color: '#34d399', padding: '2px 6px', borderRadius: 4, fontSize: 13, fontFamily: 'monospace' }} {...props} />
                          : <code style={{ display: 'block', background: '#111827', color: '#34d399', padding: 16, borderRadius: 8, fontSize: 13, fontFamily: 'monospace', overflowX: 'auto', marginBottom: 12, border: '1px solid #374151' }} {...props} />,
                      pre: ({node, ...props}) => <pre style={{ background: '#111827', padding: 0, margin: 0, borderRadius: 8 }} {...props} />,
                      blockquote: ({node, ...props}) => <blockquote style={{ borderLeft: '4px solid #60a5fa', paddingLeft: 16, marginLeft: 0, marginBottom: 12, color: '#9ca3af', fontStyle: 'italic' }} {...props} />,
                      a: ({node, ...props}) => <a style={{ color: '#60a5fa', textDecoration: 'underline' }} {...props} />,
                      hr: ({node, ...props}) => <hr style={{ border: 'none', borderTop: '1px solid #374151', margin: '20px 0' }} {...props} />,
                      table: ({node, ...props}) => <div style={{ overflowX: 'auto', marginBottom: 16 }}><table style={{ width: '100%', borderCollapse: 'collapse', border: '1px solid #374151' }} {...props} /></div>,
                      thead: ({node, ...props}) => <thead style={{ background: '#111827' }} {...props} />,
                      tbody: ({node, ...props}) => <tbody style={{ background: '#1f2937' }} {...props} />,
                      tr: ({node, ...props}) => <tr style={{ borderBottom: '1px solid #374151' }} {...props} />,
                      th: ({node, ...props}) => <th style={{ padding: '10px 12px', textAlign: 'left', color: '#f9fafb', fontWeight: 600, border: '1px solid #374151' }} {...props} />,
                      td: ({node, ...props}) => <td style={{ padding: '10px 12px', color: '#d1d5db', border: '1px solid #374151' }} {...props} />,
                    }}
                  >
                    {analysis || '分析中...'}
                  </ReactMarkdown>
                  {analyzing && <Spin style={{ marginTop: 16 }} />}
                </div>
              )}
            </Card>
          </div>
        )}
      </div>
    </div>
  )
}

// 可视化图表组件（复用 ExperimentsTab 的逻辑）
function VisualizationChart({ vis }: { vis: any }) {
  if (vis.type === 'regression') {
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'item', formatter: (p: any) => `(${p.data[0]}, ${p.data[1]})` },
      legend: { data: ['实际值', '拟合线'], textStyle: { color: '#9ca3af' } },
      grid: { left: 50, right: 20, top: 40, bottom: 40 },
      xAxis: { type: 'value', axisLine: { lineStyle: { color: '#4b5563' } }, axisLabel: { color: '#9ca3af' } },
      yAxis: { type: 'value', axisLine: { lineStyle: { color: '#4b5563' } }, axisLabel: { color: '#9ca3af' } },
      series: [
        { name: '实际值', type: 'scatter', data: vis.scatter || [], itemStyle: { color: '#60a5fa', opacity: 0.7 }, symbolSize: 6 },
        { name: '拟合线', type: 'line', data: vis.fit_line || [], lineStyle: { color: '#f97316', width: 2 }, itemStyle: { color: '#f97316' }, symbol: 'none' },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  if (vis.type === 'confusion_matrix') {
    const matrix = vis.matrix || []
    const labels = vis.labels || []
    const data: [number, number, number][] = []
    matrix.forEach((row, i) => row.forEach((val, j) => data.push([j, i, val])))
    const maxVal = Math.max(...data.map(d => d[2]), 1)
    const option = {
      backgroundColor: 'transparent',
      tooltip: { formatter: (p: any) => `${labels[p.data[1]]} → ${labels[p.data[0]]}: ${p.data[2]}` },
      grid: { left: 60, right: 20, top: 60, bottom: 60 },
      xAxis: { type: 'category', data: labels, axisLabel: { color: '#9ca3af' }, name: '预测值', nameTextStyle: { color: '#9ca3af' } },
      yAxis: { type: 'category', data: labels, axisLabel: { color: '#9ca3af' }, name: '真实值', nameTextStyle: { color: '#9ca3af' } },
      visualMap: { min: 0, max: maxVal, show: false, inRange: { color: ['#1e3a5f', '#3b82f6', '#60a5fa'] } },
      series: [{ type: 'heatmap', data, label: { show: true, color: '#fff' } }],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  if (vis.type === 'feature_importance') {
    const features = vis.features || []
    const importances = vis.importances || []
    const sorted = features.map((f, i) => ({ f, v: importances[i] })).sort((a, b) => b.v - a.v)
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      grid: { left: 80, right: 20, top: 20, bottom: 40 },
      xAxis: { type: 'value', axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'category', data: sorted.map(d => d.f), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      series: [{ type: 'bar', data: sorted.map(d => d.v), itemStyle: { color: '#34d399', borderRadius: [0, 4, 4, 0] }, label: { show: true, position: 'right', color: '#9ca3af', formatter: (p: any) => p.value.toFixed(3) } }],
    }
    return <ReactECharts option={option} style={{ height: Math.max(200, features.length * 36) }} />
  }
  if (vis.type === 'clusters') {
    const clusters = vis.clusters || []
    const centers = vis.centers || []
    const COLORS = ['#60a5fa', '#f97316', '#34d399', '#a78bfa', '#fb7185']
    const series = clusters.map((pts, i) => ({ name: `簇 ${i + 1}`, type: 'scatter', data: pts, itemStyle: { color: COLORS[i % COLORS.length], opacity: 0.75 }, symbolSize: 7 }))
    series.push({ name: '质心', type: 'scatter' as const, data: centers, itemStyle: { color: '#fbbf24' }, symbolSize: 16, symbol: 'diamond' } as any)
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'item', formatter: (p: any) => `(${p.data[0]}, ${p.data[1]})` },
      legend: { textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'value', axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'value', axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      series,
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  return <div style={{ color: '#9ca3af' }}>暂无可视化数据</div>
}

// 训练集 vs 测试集对比图表
function TrainTestComparisonChart({ data }: { data: any }) {
  if (!data?.train_metrics || !data?.test_metrics) {
    return <div style={{ color: '#9ca3af' }}>暂无对比数据</div>
  }

  const trainMetrics = data.train_metrics
  const testMetrics = data.test_metrics
  const metricNames = Object.keys(trainMetrics)

  const option = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params: any) => {
        const metric = params[0].axisValue
        const train = params[0].value
        const test = params[1].value
        return `${metric}<br/>训练集: ${train}<br/>测试集: ${test}`
      }
    },
    legend: {
      data: ['训练集', '测试集'],
      textStyle: { color: '#9ca3af' },
      top: 0
    },
    grid: { left: 60, right: 20, top: 40, bottom: 40 },
    xAxis: {
      type: 'category',
      data: metricNames,
      axisLabel: { color: '#9ca3af', rotate: 0 },
      axisLine: { lineStyle: { color: '#4b5563' } }
    },
    yAxis: {
      type: 'value',
      axisLabel: { color: '#9ca3af' },
      axisLine: { lineStyle: { color: '#4b5563' } },
      splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }
    },
    series: [
      {
        name: '训练集',
        type: 'bar',
        data: metricNames.map(k => trainMetrics[k]),
        itemStyle: { color: '#60a5fa', borderRadius: [4, 4, 0, 0] },
        label: { show: true, position: 'top', color: '#9ca3af', formatter: (p: any) => p.value.toFixed(4) }
      },
      {
        name: '测试集',
        type: 'bar',
        data: metricNames.map(k => testMetrics[k]),
        itemStyle: { color: '#34d399', borderRadius: [4, 4, 0, 0] },
        label: { show: true, position: 'top', color: '#9ca3af', formatter: (p: any) => p.value.toFixed(4) }
      }
    ]
  }

  return <ReactECharts option={option} style={{ height: 300 }} />
}

// 预测值 vs 真实值散点图
function PredictionScatterChart({ data }: { data: any }) {
  if (!data?.predictions?.test) {
    return <div style={{ color: '#9ca3af' }}>暂无预测数据</div>
  }

  const { y_true, y_pred } = data.predictions.test
  const scatterData = y_true.map((t: number, i: number) => [t, y_pred[i]])

  // 计算对角线范围
  const allValues = [...y_true, ...y_pred]
  const minVal = Math.min(...allValues)
  const maxVal = Math.max(...allValues)

  const option = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'item',
      formatter: (p: any) => `真实值: ${p.data[0]}<br/>预测值: ${p.data[1]}`
    },
    legend: {
      data: ['预测点', '理想线'],
      textStyle: { color: '#9ca3af' },
      top: 0
    },
    grid: { left: 60, right: 20, top: 40, bottom: 40 },
    xAxis: {
      type: 'value',
      name: '真实值',
      nameTextStyle: { color: '#9ca3af' },
      axisLabel: { color: '#9ca3af' },
      axisLine: { lineStyle: { color: '#4b5563' } },
      splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }
    },
    yAxis: {
      type: 'value',
      name: '预测值',
      nameTextStyle: { color: '#9ca3af' },
      axisLabel: { color: '#9ca3af' },
      axisLine: { lineStyle: { color: '#4b5563' } },
      splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }
    },
    series: [
      {
        name: '预测点',
        type: 'scatter',
        data: scatterData,
        itemStyle: { color: '#60a5fa', opacity: 0.7 },
        symbolSize: 8
      },
      {
        name: '理想线',
        type: 'line',
        data: [[minVal, minVal], [maxVal, maxVal]],
        lineStyle: { color: '#f97316', width: 2, type: 'dashed' },
        itemStyle: { color: '#f97316' },
        symbol: 'none',
        markLine: {
          silent: true,
          lineStyle: { color: '#f97316', width: 2, type: 'dashed' }
        }
      }
    ]
  }

  return <ReactECharts option={option} style={{ height: 300 }} />
}

// 残差分布图表
function ResidualChart({ data }: { data: any }) {
  if (!data?.residuals?.test) {
    return <div style={{ color: '#9ca3af' }}>暂无残差数据</div>
  }

  const testResiduals = data.residuals.test
  const trainResiduals = data.residuals.train || []

  // 计算直方图分箱
  const allResiduals = [...testResiduals, ...trainResiduals]
  const minRes = Math.min(...allResiduals)
  const maxRes = Math.max(...allResiduals)
  const binCount = 20
  const binWidth = (maxRes - minRes) / binCount

  const createHistogram = (residuals: number[]) => {
    const bins = Array(binCount).fill(0)
    residuals.forEach(r => {
      const binIndex = Math.min(Math.floor((r - minRes) / binWidth), binCount - 1)
      bins[binIndex]++
    })
    return bins
  }

  const testBins = createHistogram(testResiduals)
  const trainBins = createHistogram(trainResiduals)
  const binLabels = Array.from({ length: binCount }, (_, i) =>
    (minRes + i * binWidth).toFixed(2)
  )

  const option = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'axis',
      axisPointer: { type: 'shadow' },
      formatter: (params: any) => {
        let result = `残差区间: ${params[0].axisValue}<br/>`
        params.forEach((p: any) => {
          result += `${p.seriesName}: ${p.value}<br/>`
        })
        return result
      }
    },
    legend: {
      data: trainResiduals.length > 0 ? ['测试集', '训练集'] : ['测试集'],
      textStyle: { color: '#9ca3af' },
      top: 0
    },
    grid: { left: 60, right: 20, top: 40, bottom: 60 },
    xAxis: {
      type: 'category',
      data: binLabels,
      name: '残差值',
      nameTextStyle: { color: '#9ca3af' },
      axisLabel: { color: '#9ca3af', rotate: 45, fontSize: 10 },
      axisLine: { lineStyle: { color: '#4b5563' } }
    },
    yAxis: {
      type: 'value',
      name: '频数',
      nameTextStyle: { color: '#9ca3af' },
      axisLabel: { color: '#9ca3af' },
      axisLine: { lineStyle: { color: '#4b5563' } },
      splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }
    },
    series: [
      {
        name: '测试集',
        type: 'bar',
        data: testBins,
        itemStyle: { color: '#60a5fa', borderRadius: [4, 4, 0, 0] }
      },
      ...(trainResiduals.length > 0 ? [{
        name: '训练集',
        type: 'bar',
        data: trainBins,
        itemStyle: { color: '#34d399', borderRadius: [4, 4, 0, 0] }
      }] : [])
    ]
  }

  return <ReactECharts option={option} style={{ height: 300 }} />
}
