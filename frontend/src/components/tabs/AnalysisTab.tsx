/**
 * 结果分析 Tab
 * 单实验详细分析：指标展示、可视化图表、LLM 智能分析
 */

import { useState } from 'react'
import { Card, Empty, Select, Button, Space, Spin, Tag, message, Popconfirm } from 'antd'
import { BarChartOutlined, RobotOutlined, DeleteOutlined, DownloadOutlined } from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Experiment, ExperimentRunResult } from '../../types'
import { moduleApi, API_BASE_URL } from '../../api'
import RLAnimationPlayer from '../rl/RLAnimationPlayer'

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

  // 已完成或运行中的实验（自定义实验可能正在运行）
  const completedExperiments = experiments.filter(e => e.status === 'done' || e.status === 'running')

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

  // 下载实验结果
  const handleDownload = async () => {
    if (!selectedExpId) return
    // 获取当前选中的实验记录
    const selectedExp = completedExperiments.find(e => e.id === selectedExpId)
    if (!selectedExp) return
    try {
      const token = JSON.parse(localStorage.getItem('auth-storage') || '{}').state?.token
      const res = await fetch(`${API_BASE_URL}/ml/custom-experiments/${selectedExpId}/download`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      if (!res.ok) throw new Error('下载失败')

      // 根据实验记录生成文件名: 实验名称_实验者_results.zip
      const experimenter = selectedExp.config?.experimenter || 'kk'
      const safeName = selectedExp.name.replace(/[^a-zA-Z0-9\u4e00-\u9fa5_-]/g, '_')
      const fileName = `${safeName}_${experimenter}_results.zip`

      const blob = await res.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = fileName
      document.body.appendChild(a)
      a.click()
      window.URL.revokeObjectURL(url)
      document.body.removeChild(a)
      message.success('下载成功')
    } catch (e: any) {
      message.error(e.message || '下载失败')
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
      const res = await fetch(`${API_BASE_URL}/ml/experiments/${selectedExpId}/analyze`, {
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
            options={completedExperiments.map(e => ({
              value: e.id,
              label: `${e.name} (${e.config?.algorithm || '未知'}) ${e.status === 'running' ? '[运行中...]' : ''}`,
              disabled: e.status === 'running',
            }))}
          />
          <Popconfirm
            title="确定删除此实验？"
            description="删除后无法恢复"
            onConfirm={() => selectedExpId && handleDeleteExperiment(selectedExpId)}
            okText="删除"
            cancelText="取消"
            okButtonProps={{ danger: true }}
            disabled={!selectedExpId}
          >
            <Button
              type="text"
              danger
              size="large"
              icon={<DeleteOutlined />}
              disabled={!selectedExpId}
              loading={deletingId === selectedExpId}
            />
          </Popconfirm>
          <Button
            icon={<DownloadOutlined />}
            onClick={handleDownload}
            disabled={!selectedExpId}
            style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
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
              <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>实验信息</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div><span style={{ color: '#9ca3af' }}>名称：</span><span style={{ color: '#f9fafb', fontWeight: 500 }}>{selectedExp?.name}</span></div>
                  <div><span style={{ color: '#9ca3af' }}>算法：</span><Tag color={color}>{selectedExp?.config?.algorithm || '未知'}</Tag></div>
                  <div><span style={{ color: '#9ca3af' }}>描述：</span><span style={{ color: '#d1d5db' }}>{selectedExp?.description || '无'}</span></div>
                  <div><span style={{ color: '#9ca3af' }}>创建时间：</span><span style={{ color: '#d1d5db' }}>{selectedExp?.created_at ? new Date(selectedExp.created_at).toLocaleString() : '未知'}</span></div>
                </div>
              </Card>

              {/* 评估指标 */}
              {expResult?.metrics && Object.keys(expResult.metrics).length > 0 && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>评估指标</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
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
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>训练集 vs 测试集对比</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <TrainTestComparisonChart data={expResult.analysis_data} />
                  </Card>

                  {/* 预测值 vs 真实值 */}
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>预测值 vs 真实值</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <PredictionScatterChart data={expResult.analysis_data} />
                  </Card>

                  {/* 残差分析 */}
                  <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>残差分布</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                    <ResidualChart data={expResult.analysis_data} />
                  </Card>
                </>
              )}

              {/* 可视化图表 - 支持数组或单个对象 */}
              {expResult?.visualization && (
                <>
                  {Array.isArray(expResult.visualization)
                    ? expResult.visualization.map((vis: any, idx: number) => (
                        <Card
                          key={idx}
                          title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>
                            {vis.type === 'training_history' ? '训练曲线' :
                             vis.type === 'training_curve' ? '训练曲线' :
                             vis.type === 'loss_curve' ? '损失曲线' :
                             vis.type === 'policy_heatmap' ? '策略热力图' :
                             vis.type === 'q_table' ? 'Q 表' :
                             vis.type === 'animation' ? '动画' :
                             vis.type === 'confusion_matrix' ? '混淆矩阵' :
                             vis.type === 'roc_curve' ? 'ROC曲线' :
                             '模型可视化'}
                          </span>}
                          style={{ background: '#1f2937', border: '1px solid #374151', marginBottom: 16 }}
                        >
                          <VisualizationChart vis={vis} />
                        </Card>
                      ))
                    : <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>{(expResult.visualization.type as string) === 'training_curve' ? '训练曲线' : (expResult.visualization.type as string) === 'loss_curve' ? '损失曲线' : (expResult.visualization.type as string) === 'policy_heatmap' ? '策略热力图' : (expResult.visualization.type as string) === 'q_table' ? 'Q 表' : (expResult.visualization.type as string) === 'animation' ? '动画' : '模型可视化'}</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                        <VisualizationChart vis={expResult.visualization} />
                      </Card>
                  }
                </>
              )}

              {/* HMM: 维特比解码结果 */}
              {expResult?.visualization?.type === 'hmm_sequence' && expResult?.visualization?.state_labels && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>维特比解码结果</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <div style={{ color: '#d1d5db', fontSize: 13, lineHeight: 1.8 }}>
                    <div style={{ marginBottom: 8 }}>
                      <span style={{ color: '#9ca3af' }}>最优隐藏状态序列：</span>
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {expResult.visualization.state_labels.map((state: string, i: number) => (
                        <Tag key={i} style={{ background: '#f97316', border: 'none', color: '#fff', fontSize: 12, padding: '4px 10px' }}>
                          t{i + 1}: {state}
                        </Tag>
                      ))}
                    </div>
                  </div>
                </Card>
              )}

              {/* CRF: 序列标注结果 */}
              {expResult?.visualization?.type === 'crf_sequence' && expResult?.visualization?.sequences && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>序列标注结果</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <div style={{ maxHeight: 400, overflow: 'auto' }}>
                    {expResult.visualization.sequences.map((seq: any) => (
                      <div key={seq.sequence_id} style={{ marginBottom: 16, padding: 12, background: '#111827', borderRadius: 8 }}>
                        <div style={{ color: '#60a5fa', marginBottom: 8 }}>
                          句子 {seq.sequence_id}: {seq.sentence}
                          <span style={{ marginLeft: 12, color: seq.accuracy >= 0.8 ? '#34d399' : seq.accuracy >= 0.5 ? '#f59e0b' : '#ef4444' }}>
                            准确率: {(seq.accuracy * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {seq.words.map((w: any) => (
                            <Tag
                              key={w.position}
                              style={{
                                background: w.correct ? '#374151' : '#7f1d1d',
                                border: 'none',
                                color: w.correct ? '#d1d5db' : '#fca5a5',
                                fontSize: 12,
                                padding: '4px 8px',
                              }}
                            >
                              {w.word} [{w.true_tag}→{w.pred_tag}]
                            </Tag>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </Card>
              )}

              {/* 模型信息 */}
              {expResult?.model_info && !expResult.model_info.stdout && (
                <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>模型信息</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {Object.entries(expResult.model_info).map(([k, v]) => (
                      <Tag key={k} style={{ background: '#374151', border: 'none', color: '#d1d5db', fontSize: 13, padding: '4px 12px' }}>
                        {k}: {String(v)}
                      </Tag>
                    ))}
                  </div>
                </Card>
              )}

              {/* 自定义实验：输出结果 */}
              {expResult?.execution_mode === 'custom' && (
                <>
                  {/* 输出日志 */}
                  {expResult?.stdout && (
                    <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>输出结果</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                      <pre style={{ color: '#d1d5db', fontSize: 12, fontFamily: 'monospace', background: '#111827', padding: 12, borderRadius: 8, overflow: 'auto', maxHeight: 200, margin: 0 }}>
                        {expResult.stdout}
                      </pre>
                    </Card>
                  )}

                  {/* 错误信息 */}
                  {expResult?.stderr && (
                    <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#f87171' }}>错误信息</span>} style={{ background: '#1f2937', border: '1px solid #f87171' }}>
                      <pre style={{ color: '#f87171', fontSize: 12, fontFamily: 'monospace', background: '#111827', padding: 12, borderRadius: 8, overflow: 'auto', maxHeight: 200, margin: 0 }}>
                        {expResult.stderr}
                      </pre>
                    </Card>
                  )}

                  {/* 生成的图表 */}
                  {expResult?.images && expResult.images.length > 0 && (
                    <Card title={<span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>可视化图表</span>} style={{ background: '#1f2937', border: '1px solid #374151' }}>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                        {expResult.images.map((img: string, idx: number) => (
                          <div key={idx} style={{ background: '#111827', padding: 8, borderRadius: 8, textAlign: 'center' }}>
                            <img
                              src={`data:image/png;base64,${img}`}
                              alt={`Figure ${idx + 1}`}
                              style={{ maxWidth: '100%', height: 'auto' }}
                            />
                          </div>
                        ))}
                      </div>
                    </Card>
                  )}
                </>
              )}
            </div>

            {/* 右侧：AI 分析 */}
            <Card
              title={<Space><RobotOutlined style={{ color: '#60a5fa' }} /><span style={{ fontSize: 16, fontWeight: 600, color: '#60a5fa' }}>AI 智能分析</span></Space>}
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
    matrix.forEach((row: any, i: number) => row.forEach((val: number, j: number) => data.push([j, i, val])))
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
    const sorted = features.map((f: any, i: number) => ({ f, v: importances[i] })).sort((a: any, b: any) => b.v - a.v)
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      grid: { left: 80, right: 20, top: 20, bottom: 40 },
      xAxis: { type: 'value', axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'category', data: sorted.map((d: any) => d.f), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      series: [{ type: 'bar', data: sorted.map((d: any) => d.v), itemStyle: { color: '#34d399', borderRadius: [0, 4, 4, 0] }, label: { show: true, position: 'right', color: '#9ca3af', formatter: (p: any) => p.value.toFixed(3) } }],
    }
    return <ReactECharts option={option} style={{ height: Math.max(200, features.length * 36) }} />
  }
  if (vis.type === 'clusters') {
    const clusters = vis.clusters || []
    const centers = vis.centers || []
    const COLORS = ['#60a5fa', '#f97316', '#34d399', '#a78bfa', '#fb7185']
    const series = clusters.map((pts: any, i: number) => ({ name: `簇 ${i + 1}`, type: 'scatter', data: pts, itemStyle: { color: COLORS[i % COLORS.length], opacity: 0.75 }, symbolSize: 7 }))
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
  if (vis.type === 'pca_scatter') {
    const scatter = vis.scatter || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'item', formatter: (p: any) => `PC1: ${p.data[0]}<br/>PC2: ${p.data[1]}` },
      legend: { textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'value', name: '主成分1', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      yAxis: { type: 'value', name: '主成分2', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      series: [{ name: '样本点', type: 'scatter', data: scatter, itemStyle: { color: '#60a5fa', opacity: 0.7 }, symbolSize: 8 }],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // 深度学习训练历史曲线 (Loss & Accuracy per Epoch)
  if (vis.type === 'training_history') {
    const epochs = vis.epochs || []
    const trainLosses = vis.train_losses || []
    const trainAccs = vis.train_accs || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['训练Loss', '训练准确率'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'category', name: 'Epoch', nameTextStyle: { color: '#9ca3af' }, data: epochs.map(String), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: [
        { type: 'value', name: 'Loss', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
        { type: 'value', name: '准确率', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }, min: 0, max: 1 },
      ],
      series: [
        { name: '训练Loss', type: 'line', data: trainLosses, smooth: true, lineStyle: { color: '#ef4444', width: 2 }, itemStyle: { color: '#ef4444' }, symbol: 'circle', yAxisIndex: 0 },
        { name: '训练准确率', type: 'line', data: trainAccs, smooth: true, lineStyle: { color: '#34d399', width: 2 }, itemStyle: { color: '#34d399' }, symbol: 'circle', yAxisIndex: 1 },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // RL 训练曲线（多臂老虎机等）
  if (vis.type === 'training_curve') {
    const rewards = vis.data?.rewards || []
    const smoothed = vis.data?.smoothed || []
    const cumulative = vis.data?.cumulative || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['奖励', '滑动平均', '累积奖励'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'category', name: 'Episode', nameTextStyle: { color: '#9ca3af' }, data: rewards.map((_: any, i: number) => String(i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: [
        { type: 'value', name: '奖励', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      ],
      series: [
        { name: '奖励', type: 'line', data: rewards, smooth: true, lineStyle: { color: '#60a5fa', width: 1, opacity: 0.5 }, itemStyle: { color: '#60a5fa' }, symbol: 'none' },
        { name: '滑动平均', type: 'line', data: smoothed, smooth: true, lineStyle: { color: '#f97316', width: 2 }, itemStyle: { color: '#f97316' }, symbol: 'none' },
        { name: '累积奖励', type: 'line', data: cumulative, smooth: true, lineStyle: { color: '#34d399', width: 2 }, itemStyle: { color: '#34d399' }, symbol: 'none', yAxisIndex: 0 },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // RL 策略热力图（策略迭代、价值迭代等）
  if (vis.type === 'policy_heatmap') {
    const vGrid = vis.data?.v_grid || []
    const policyGrid = vis.data?.policy_grid || []
    const gridSize = vis.data?.grid_size || 4
    const actionLabels = ['← 左', '↓ 下', '→ 右', '↑ 上'] // 左、下、右、上

    // 价值网格热力图
    const vData: [number, number, number][] = []
    vGrid.forEach((row: number[], i: number) => {
      row.forEach((val: number, j: number) => {
        vData.push([j, gridSize - 1 - i, val])
      })
    })
    const maxV = Math.max(...vData.map(d => d[2]), 1)
    const minV = Math.min(...vData.map(d => d[2]), 0)

    // 策略网格热力图（用动作编号映射颜色）
    const pData: [number, number, number][] = []
    policyGrid.forEach((row: number[], i: number) => {
      row.forEach((action: number, j: number) => {
        pData.push([j, gridSize - 1 - i, action])
      })
    })

    const vOption = {
      backgroundColor: 'transparent',
      title: { text: '价值函数 V(s)', textStyle: { color: '#9ca3af', fontSize: 14 }, left: 'center', top: 5 },
      tooltip: { formatter: (p: any) => `状态 (${p.data[0]}, ${p.data[1]})<br/>V = ${p.data[2].toFixed(4)}` },
      grid: { left: 50, right: 20, top: 40, bottom: 30 },
      xAxis: { type: 'category', data: Array.from({ length: gridSize }, (_, i) => String(i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'category', data: Array.from({ length: gridSize }, (_, i) => String(gridSize - 1 - i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      visualMap: { min: minV, max: maxV, calculable: false, show: false, inRange: { color: ['#1e3a5f', '#3b82f6', '#60a5fa', '#34d399', '#f59e0b', '#ef4444'] } },
      series: [{ type: 'heatmap', data: vData, label: { show: true, formatter: (p: any) => p.data[2].toFixed(2), color: '#fff', fontSize: 11 }, emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 0, 0, 0.5)' } } }],
    }

    const pOption = {
      backgroundColor: 'transparent',
      title: { text: '策略 π(a|s)', textStyle: { color: '#9ca3af', fontSize: 14 }, left: 'center', top: 5 },
      tooltip: { formatter: (p: any) => `状态 (${p.data[0]}, ${p.data[1]})<br/>动作: ${actionLabels[p.data[2]] || p.data[2]}` },
      grid: { left: 50, right: 20, top: 40, bottom: 30 },
      xAxis: { type: 'category', data: Array.from({ length: gridSize }, (_, i) => String(i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'category', data: Array.from({ length: gridSize }, (_, i) => String(gridSize - 1 - i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      visualMap: { min: 0, max: 3, calculable: false, show: false, inRange: { color: ['#60a5fa', '#34d399', '#f97316', '#ef4444'] } },
      series: [{ type: 'heatmap', data: pData, label: { show: true, formatter: (p: any) => ['←', '↓', '→', '↑'][p.data[2]] || '?', color: '#fff', fontSize: 12, fontWeight: 'bold' }, emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 0, 0, 0.5)' } } }],
    }

    return (
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <ReactECharts option={vOption} style={{ height: 280 }} />
        <ReactECharts option={pOption} style={{ height: 280 }} />
      </div>
    )
  }
  // RL Q表可视化
  if (vis.type === 'q_table') {
    const qTable = vis.data?.q_table || []
    const stateLabels = vis.data?.state_labels || qTable.map((_: any, i: number) => `s${i}`)
    const actionLabels = vis.data?.action_labels || ['左', '右']
    if (qTable.length === 0) {
      return <div style={{ color: '#9ca3af' }}>暂无 Q 表数据</div>
    }
    const option = {
      backgroundColor: 'transparent',
      title: { text: 'Q 值表', textStyle: { color: '#9ca3af', fontSize: 14 }, left: 'center', top: 5 },
      tooltip: { formatter: (p: any) => `状态 ${stateLabels[p.data[0]]}<br/>动作 ${actionLabels[p.data[1]]}<br/>Q值: ${p.data[2].toFixed(4)}` },
      legend: { data: actionLabels, textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 60, right: 20, top: 40, bottom: actionLabels.length > 2 ? 60 : 40 },
      xAxis: { type: 'category', data: stateLabels, axisLabel: { color: '#9ca3af', rotate: 30 }, axisLine: { lineStyle: { color: '#4b5563' } }, name: '状态', nameTextStyle: { color: '#9ca3af' } },
      yAxis: { type: 'category', data: actionLabels, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, name: '动作', nameTextStyle: { color: '#9ca3af' } },
      visualMap: { min: Math.min(...qTable.flat()), max: Math.max(...qTable.flat()), calculable: false, show: false, inRange: { color: ['#ef4444', '#f97316', '#f59e0b', '#34d399', '#60a5fa'] } },
      series: [{ type: 'heatmap', data: qTable.map((row: number[], i: number) => row.map((q: number, j: number) => [j, i, q])).flat(), label: { show: true, formatter: (p: any) => p.data[2].toFixed(1), color: '#fff', fontSize: 10 }, emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 0, 0, 0.5)' } } }],
    }
    return <ReactECharts option={option} style={{ height: Math.max(250, qTable.length * 40) }} />
  }
  // RL 损失曲线（PPO、DDPG、TD3、SAC 等）
  if (vis.type === 'loss_curve') {
    const losses = vis.data?.losses || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['Loss'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'category', name: 'Step', nameTextStyle: { color: '#9ca3af' }, data: losses.map((_: any, i: number) => String(i)), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'value', name: 'Loss', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      series: [{ name: 'Loss', type: 'line', data: losses, smooth: true, lineStyle: { color: '#ef4444', width: 2 }, itemStyle: { color: '#ef4444' }, symbol: 'none' }],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // RL 动画（CartPole、MountainCar、LunarLander 等）
  if (vis.type === 'animation') {
    return (
      <RLAnimationPlayer frames={vis.frames} title={vis.title} />
    )
  }
  if (vis.type === 'roc_curve') {
    const fpr = vis.fpr || []
    const tpr = vis.tpr || []
    const auc = vis.auc || 0
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['ROC曲线', `AUC = ${auc.toFixed(4)}`], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'value', name: '假正率(FPR)', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      yAxis: { type: 'value', name: '真正率(TPR)', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      series: [
        { name: 'ROC曲线', type: 'line', data: fpr.map((f: number, i: number) => [f, tpr[i]]), smooth: true, lineStyle: { color: '#60a5fa', width: 2 }, itemStyle: { color: '#60a5fa' }, symbol: 'none' },
        { name: '随机猜测', type: 'line', data: [[0, 0], [1, 1]], lineStyle: { color: '#9ca3af', width: 1, type: 'dashed' }, itemStyle: { color: '#9ca3af' }, symbol: 'none' },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  if (vis.type === 'learning_curve') {
    const trainSizes = vis.train_sizes || []
    const trainScores = vis.train_scores_mean || []
    const testScores = vis.test_scores_mean || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['训练分数', '测试分数'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'category', name: '训练样本数', nameTextStyle: { color: '#9ca3af' }, data: trainSizes.map(String), axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'value', name: '分数', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } }, min: 0, max: 1 },
      series: [
        { name: '训练分数', type: 'line', data: trainScores, smooth: true, lineStyle: { color: '#60a5fa', width: 2 }, itemStyle: { color: '#60a5fa' }, symbol: 'circle' },
        { name: '测试分数', type: 'line', data: testScores, smooth: true, lineStyle: { color: '#34d399', width: 2 }, itemStyle: { color: '#34d399' }, symbol: 'circle' },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // 贝叶斯网络结构图
  if (vis.type === 'bayesian_network') {
    const nodeLabels = vis.node_labels || {}
    const structure = vis.structure || ''
    // 将结构字符串解析为边
    const edges: [string, string][] = []
    const parts = structure.split(',').map((s: string) => s.trim())
    parts.forEach((part: string) => {
      const match = part.match(/(\w+)\s*->\s*(\w+)/)
      if (match) {
        edges.push([match[1], match[2]])
      }
    })
    const nodes = [...new Set(edges.flatMap(e => e))].map(id => ({
      name: id,
      label: nodeLabels[id] || id,
    }))
    const option = {
      backgroundColor: 'transparent',
      tooltip: { formatter: (p: any) => p.data.label || p.name },
      series: [{
        type: 'graph',
        layout: 'force',
        force: { repulsion: 200, edgeLength: 120 },
        nodes: nodes.map(n => ({
          name: n.name,
          label: { show: true, formatter: n.label, color: '#d1d5db', fontSize: 12 },
          itemStyle: { color: '#60a5fa' },
        })),
        edges: edges.map(e => ({ source: e[0], target: e[1], lineStyle: { color: '#9ca3af', width: 2 } })),
        lineStyle: { curveness: 0.2 },
        symbol: 'circle',
        symbolSize: 50,
      }],
    }
    return <ReactECharts option={option} style={{ height: 350 }} />
  }
  // 隐马尔可夫模型序列图 - 展示观测序列与最优隐藏状态路径
  if (vis.type === 'hmm_sequence') {
    const observations = vis.observations || []
    const obsLabels = vis.observation_labels || []
    const bestPath = vis.best_path || []
    const stateLabels = vis.state_labels || []
    // 使用 step 折线图更清晰地展示两行序列
    const timeSteps = observations.map((_: any, i: number) => `t${i+1}`)
    const option = {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        formatter: (params: any) => {
          const idx = params[0].dataIndex
          return `时间步 ${idx + 1}<br/>观测: ${obsLabels[idx] || observations[idx]}<br/>隐藏状态: ${stateLabels[idx]}`
        }
      },
      legend: { data: ['观测序列', '隐藏状态(维特比)'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 60, right: 20, top: 40, bottom: 60 },
      xAxis: {
        type: 'category',
        data: timeSteps,
        axisLabel: { color: '#9ca3af', interval: Math.floor(observations.length / 10) - 1, rotate: 0 },
        axisLine: { lineStyle: { color: '#4b5563' } },
        name: '时间步',
        nameTextStyle: { color: '#9ca3af' },
      },
      yAxis: {
        type: 'category',
        data: ['观测', '隐藏'],
        axisLabel: { color: '#9ca3af' },
        axisLine: { lineStyle: { color: '#4b5563' } },
      },
      series: [
        {
          name: '观测序列',
          type: 'line',
          step: 'middle',
          data: observations,
          lineStyle: { color: '#60a5fa', width: 3 },
          itemStyle: { color: '#60a5fa' },
          symbol: 'circle',
          symbolSize: 8,
          label: { show: true, position: 'top', formatter: (p: any) => obsLabels[p.dataIndex]?.charAt(0) || p.value, color: '#60a5fa', fontSize: 11, fontWeight: 'bold' },
        },
        {
          name: '隐藏状态(维特比)',
          type: 'line',
          step: 'middle',
          data: bestPath.map((v: number) => v + 0.3),
          lineStyle: { color: '#f97316', width: 3 },
          itemStyle: { color: '#f97316' },
          symbol: 'rect',
          symbolSize: 8,
          label: { show: true, position: 'bottom', formatter: (p: any) => stateLabels[p.dataIndex]?.charAt(0) || '', color: '#f97316', fontSize: 11, fontWeight: 'bold' },
        },
      ],
    }
    return <ReactECharts option={option} style={{ height: 320 }} />
  }
  // 马尔可夫链时间序列图
  if (vis.type === 'time_series') {
    const trajectory = vis.trajectory || []
    const indices = vis.indices || trajectory.map((_: any, i: number) => i)
    const theoreticalMean = vis.theoretical_mean ?? 0
    const theoreticalStd = vis.theoretical_std ?? 0
    const upperBound = trajectory.map(() => theoreticalMean + 2 * theoreticalStd)
    const lowerBound = trajectory.map(() => theoreticalMean - 2 * theoreticalStd)
    const option = {
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', formatter: (p: any) => `t=${p.axisValue}<br/>值: ${p.value.toFixed(4)}` },
      legend: { data: ['轨迹', '均值±2σ'], textStyle: { color: '#9ca3af' }, bottom: 0 },
      grid: { left: 50, right: 20, top: 20, bottom: 50 },
      xAxis: { type: 'category', data: indices.map(String), axisLabel: { color: '#9ca3af', interval: Math.floor(indices.length / 10) }, axisLine: { lineStyle: { color: '#4b5563' } } },
      yAxis: { type: 'value', name: 'X_t', nameTextStyle: { color: '#9ca3af' }, axisLabel: { color: '#9ca3af' }, axisLine: { lineStyle: { color: '#4b5563' } }, splitLine: { lineStyle: { color: '#374151', type: 'dashed' } } },
      series: [
        { name: '轨迹', type: 'line', data: trajectory, lineStyle: { color: '#60a5fa', width: 1 }, itemStyle: { color: '#60a5fa' }, symbol: 'none' },
        { name: '均值±2σ', type: 'line', data: upperBound, lineStyle: { color: '#9ca3af', width: 1, type: 'dashed' }, itemStyle: { color: '#9ca3af' }, symbol: 'none' },
        { type: 'line', data: lowerBound, lineStyle: { color: '#9ca3af', width: 1, type: 'dashed' }, itemStyle: { color: '#9ca3af' }, symbol: 'none' },
      ],
    }
    return <ReactECharts option={option} style={{ height: 300 }} />
  }
  // 条件随机场序列标注结果
  if (vis.type === 'crf_sequence') {
    const sequences = vis.sequences || []
    if (sequences.length === 0) {
      return <div style={{ color: '#9ca3af' }}>暂无序列数据</div>
    }
    // 显示第一个序列作为示例
    const firstSeq = sequences[0]
    const words = firstSeq.words || []
    const option = {
      backgroundColor: 'transparent',
      tooltip: {
        formatter: (params: any) => {
          const idx = params.dataIndex
          const w = words[idx]
          return `<b>${w.word}</b><br/>位置: t${w.position}<br/>真实: ${w.true_tag}<br/>预测: ${w.pred_tag}<br/>正确: ${w.correct ? '✓' : '✗'}`
        }
      },
      grid: { left: 60, right: 20, top: 40, bottom: 60 },
      xAxis: {
        type: 'category',
        data: words.map((w: any) => w.word),
        axisLabel: { color: '#9ca3af', rotate: 30 },
        axisLine: { lineStyle: { color: '#4b5563' } },
        name: '词语',
        nameTextStyle: { color: '#9ca3af' },
      },
      yAxis: {
        type: 'category',
        data: ['真实', '预测'],
        axisLabel: { color: '#9ca3af' },
        axisLine: { lineStyle: { color: '#4b5563' } },
      },
      series: [
        {
          name: '真实',
          type: 'scatter',
          data: words.map((w: any) => ({ value: [w.word, 1], itemStyle: { color: w.correct ? '#34d399' : '#ef4444' } })),
          symbolSize: 20,
          label: { show: true, formatter: (p: any) => p.data.value[0], color: '#fff', fontSize: 10, position: 'inside' },
        },
        {
          name: '预测',
          type: 'scatter',
          data: words.map((w: any) => ({ value: [w.word, 0], itemStyle: { color: w.true_tag === w.pred_tag ? '#34d399' : '#f97316' } })),
          symbolSize: 20,
          label: { show: true, formatter: (p: any) => words[p.dataIndex].pred_tag, color: '#fff', fontSize: 10, position: 'inside' },
        },
      ],
    }
    return (
      <div>
        <div style={{ color: '#9ca3af', marginBottom: 8 }}>
          <span style={{ color: '#60a5fa' }}>句子 {firstSeq.sequence_id}:</span> {firstSeq.sentence}
          <span style={{ marginLeft: 16, color: '#34d399' }}>准确率: {(firstSeq.accuracy * 100).toFixed(0)}%</span>
        </div>
        <ReactECharts option={option} style={{ height: 200 }} />
        {sequences.length > 1 && (
          <div style={{ color: '#9ca3af', marginTop: 12, fontSize: 12 }}>
            共 {sequences.length} 个序列，查看完整结果...
          </div>
        )}
      </div>
    )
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
