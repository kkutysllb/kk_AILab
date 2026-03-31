/**
 * 交互实验 Tab
 * 实验列表、新建实验（3步Wizard）、运行实验 + ECharts 可视化
 */

import { useState } from 'react'
import { App, Card, List, Button, Tag, Badge, Space, Modal, Form, Input, Select, Spin, Statistic, Steps, InputNumber, Slider, Upload, Checkbox, Divider, Radio } from 'antd'
import {
  PlusOutlined, PlayCircleOutlined, DeleteOutlined,
  ExperimentOutlined, CheckCircleOutlined, CloseCircleOutlined,
  InboxOutlined, ReloadOutlined,
} from '@ant-design/icons'
import ReactECharts from 'echarts-for-react'
import { moduleApi } from '../../api'
import type { Experiment, ExperimentRunResult, ExperimentVisualization } from '../../types'

interface ExperimentsTabProps {
  module: string
  experiments: Experiment[]
  color: string
  onRefresh: () => void
}

const statusMap: Record<string, { color: string; text: string }> = {
  pending:   { color: 'default',    text: '待运行' },
  running:   { color: 'processing', text: '运行中' },
  paused:    { color: 'warning',    text: '已暂停' },
  done:      { color: 'success',    text: '已完成' },
  failed:    { color: 'error',      text: '失败'   },
  cancelled: { color: 'default',    text: '已取消' },
}

const ALGORITHM_OPTIONS: Record<string, { value: string; label: string }[]> = {
  ml: [
    { value: 'linear_regression',  label: '线性回归'    },
    { value: 'logistic_regression',label: '逻辑回归'    },
    { value: 'decision_tree',      label: '决策树'      },
    { value: 'random_forest',      label: '随机森林'    },
    { value: 'kmeans',             label: 'K-Means聚类' },
    { value: 'svm',                label: '支持向量机'  },
  ],
  dl:  [
    { value: 'mlp', label: '多层感知机' },
    { value: 'cnn', label: '卷积神经网络' },
  ],
  rl:  [
    { value: 'q_learning', label: 'Q-Learning' },
    { value: 'dqn',        label: 'DQN'        },
  ],
  llm: [
    { value: 'rag', label: 'RAG问答' },
  ],
}

// 超参数定义
type ParamDef = {
  name: string
  label: string
  type: 'int' | 'float' | 'select' | 'slider'
  default: any
  min?: number
  max?: number
  step?: number
  options?: { value: any; label: string }[]
}

const HYPERPARAMS: Record<string, ParamDef[]> = {
  linear_regression: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'noise', label: '数据噪声', type: 'float', default: 20.0, min: 0, max: 100 },
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
  logistic_regression: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'C', label: '正则化系数 C', type: 'float', default: 1.0, min: 0.01, max: 100 },
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
  decision_tree: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'max_depth', label: '最大深度(0=不限)', type: 'int', default: 5, min: 0, max: 20 },
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
  random_forest: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 300, min: 50, max: 3000 },
    { name: 'n_estimators', label: '树的数量', type: 'int', default: 100, min: 10, max: 500 },
    { name: 'max_depth', label: '最大深度(0=不限)', type: 'int', default: 0, min: 0, max: 30 },
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
  kmeans: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'n_clusters', label: '簇数量 K', type: 'int', default: 3, min: 2, max: 10 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
  svm: [
    { name: 'n_samples', label: '样本数', type: 'int', default: 200, min: 50, max: 2000 },
    { name: 'C', label: '惩罚参数 C', type: 'float', default: 1.0, min: 0.01, max: 100 },
    { name: 'kernel', label: '核函数', type: 'select', default: 'rbf', options: [
      { value: 'rbf', label: 'RBF' },
      { value: 'linear', label: '线性' },
      { value: 'poly', label: '多项式' },
      { value: 'sigmoid', label: 'Sigmoid' },
    ]},
    { name: 'test_size', label: '测试集比例', type: 'slider', default: 0.2, min: 0.1, max: 0.5, step: 0.05 },
    { name: 'random_state', label: '随机种子', type: 'int', default: 42, min: 0, max: 9999 },
  ],
}

// ── 可视化图表 ─────────────────────────────────────────────────────────────────

function VisualizationChart({ vis }: { vis: ExperimentVisualization }) {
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

// ── 结果弹窗 ──────────────────────────────────────────────────────────────────

function ResultModal({ result, expName, onClose }: { result: ExperimentRunResult; expName: string; onClose: () => void }) {
  const hasVisualization = result.visualization && result.visualization.type
  const hasStdout = result.model_info?.stdout
  return (
    <Modal open title={<Space><CheckCircleOutlined style={{ color: '#34d399' }} /><span style={{ color: '#f9fafb' }}>实验结果 — {expName}</span></Space>}
      onCancel={onClose} footer={<Button onClick={onClose}>关闭</Button>} width={720}
      style={{ background: '#111827' }}
      styles={{ header: { background: '#111827', borderBottom: '1px solid #374151' }, body: { background: '#111827' }, footer: { background: '#111827', borderTop: '1px solid #374151' } }}>
      {Object.keys(result.metrics).length > 0 && (
        <div style={{ display: 'grid', gridTemplateColumns: `repeat(${Math.min(Object.keys(result.metrics).length, 4)}, 1fr)`, gap: 12, marginBottom: 24 }}>
          {Object.entries(result.metrics).map(([key, val]) => (
            <Card key={key} size="small" style={{ background: '#1f2937', border: '1px solid #374151', textAlign: 'center' }} styles={{ body: { padding: '12px 16px' } }}>
              <Statistic title={<span style={{ color: '#9ca3af', fontSize: 12 }}>{key}</span>} value={typeof val === 'number' ? val : val} precision={typeof val === 'number' && val < 100 ? 4 : 0} valueStyle={{ color: '#60a5fa', fontSize: 20 }} />
            </Card>
          ))}
        </div>
      )}
      {hasVisualization && (
        <div style={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, padding: '16px 12px', marginBottom: 16 }}>
          <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 12 }}>
            {{ regression: '散点图 + 拟合线', confusion_matrix: '混淆矩阵', feature_importance: '特征重要性', clusters: '聚类结果' }[result.visualization!.type]}
          </div>
          <VisualizationChart vis={result.visualization!} />
        </div>
      )}
      {hasStdout && (
        <div style={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, padding: 16, marginBottom: 16 }}>
          <div style={{ color: '#9ca3af', fontSize: 12, marginBottom: 8 }}>脚本输出</div>
          <pre style={{ background: '#0f172a', color: '#34d399', padding: 12, borderRadius: 4, fontSize: 12, maxHeight: 300, overflow: 'auto', margin: 0 }}>{result.model_info.stdout}</pre>
          {result.model_info.stderr && <pre style={{ background: '#0f172a', color: '#ef4444', padding: 12, borderRadius: 4, fontSize: 12, maxHeight: 150, overflow: 'auto', marginTop: 8 }}>{result.model_info.stderr}</pre>}
        </div>
      )}
      {result.model_info && !hasStdout && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {Object.entries(result.model_info).map(([k, v]) => <Tag key={k} style={{ background: '#374151', border: 'none', color: '#d1d5db', fontSize: 12 }}>{k}: {String(v)}</Tag>)}
        </div>
      )}
    </Modal>
  )
}

// ── 主组件 ─────────────────────────────────────────────────────────────────────

export default function ExperimentsTab({ module, experiments, color, onRefresh }: ExperimentsTabProps) {
  const { message } = App.useApp()
  const [isCreateOpen, setIsCreateOpen] = useState(false)
  const [runningId, setRunningId] = useState<number | null>(null)
  const [result, setResult] = useState<{ data: ExperimentRunResult; name: string } | null>(null)

  // Wizard 状态
  const [step, setStep] = useState(0)
  const [wizardData, setWizardData] = useState<any>({
    name: '', description: '', algorithm: '', execution_mode: 'python',
    hyperparams: {}, script_path: '',
    dataset_source: 'builtin', dataset_path: '', dataset_columns: [],
    preprocessing: {
      enabled: false,
      scaler: 'none',
      handle_missing: 'none',
      handle_outliers: 'none',
      outlier_threshold: 1.5,
    },
  })

  const handleCreate = async () => {
    try {
      const config: any = { algorithm: wizardData.algorithm }
      if (wizardData.execution_mode === 'python') {
        Object.assign(config, wizardData.hyperparams)
        if (wizardData.dataset_source === 'upload' && wizardData.dataset_path) {
          config.dataset_path = wizardData.dataset_path
        }
        // 添加预处理配置
        if (wizardData.preprocessing.enabled) {
          config.preprocessing = {
            scaler: wizardData.preprocessing.scaler,
            handle_missing: wizardData.preprocessing.handle_missing,
            handle_outliers: wizardData.preprocessing.handle_outliers,
            outlier_threshold: wizardData.preprocessing.outlier_threshold,
          }
        }
      } else {
        config.script_path = wizardData.script_path
      }
      await moduleApi.createExperiment(module, {
        name: wizardData.name,
        description: wizardData.description || '',
        algorithm: wizardData.algorithm,
        execution_mode: wizardData.execution_mode,
        config,
      })
      message.success('实验已创建')
      setIsCreateOpen(false)
      setStep(0)
      setWizardData({ name: '', description: '', algorithm: '', execution_mode: 'python', hyperparams: {}, script_path: '', dataset_source: 'builtin', dataset_path: '', dataset_columns: [], preprocessing: { enabled: false, scaler: 'none', handle_missing: 'none', handle_outliers: 'none', outlier_threshold: 1.5 } })
      onRefresh()
    } catch (e: any) {
      message.error(e.message || '创建失败')
    }
  }

  const handleRun = async (exp: Experiment) => {
    setRunningId(exp.id)
    try {
      const res = await moduleApi.runExperiment(module, exp.id)
      setResult({ data: res.data.data as ExperimentRunResult, name: exp.name })
      onRefresh()
    } catch (e: any) {
      message.error(e.message || '运行失败')
      onRefresh()
    } finally {
      setRunningId(null)
    }
  }

  const handleDelete = async (exp: Experiment) => {
    try {
      await moduleApi.deleteExperiment(module, exp.id)
      message.success('已删除')
      onRefresh()
    } catch (e: any) {
      message.error(e.message || '删除失败')
    }
  }

  const handleViewResult = async (exp: Experiment) => {
    try {
      const res = await moduleApi.getResults(module, exp.id)
      setResult({ data: res.data.data as ExperimentRunResult, name: exp.name })
    } catch (e: any) {
      message.error(e.message || '获取结果失败')
    }
  }

  const handleDatasetUpload = async (file: File) => {
    try {
      const res = await moduleApi.uploadDataset(module, file)
      const data = res.data.data
      setWizardData({ ...wizardData, dataset_path: data.path, dataset_columns: data.columns })
      message.success('数据集上传成功')
      return false
    } catch (e: any) {
      message.error(e.message || '上传失败')
      return false
    }
  }

  const handleScriptUpload = async (file: File) => {
    try {
      const res = await moduleApi.uploadScript(module, file)
      const data = res.data.data
      setWizardData({ ...wizardData, script_path: data.path })
      message.success(`脚本上传成功: ${data.filename}`)
      return false
    } catch (e: any) {
      message.error(e.message || '上传失败')
      return false
    }
  }

  const renderStep0 = () => (
    <Form layout="vertical" style={{ marginTop: 16 }}>
      <Form.Item label={<span style={{ color: '#d1d5db' }}>实验名称</span>} required>
        <Input placeholder="例如：线性回归-房价预测" value={wizardData.name} onChange={e => setWizardData({ ...wizardData, name: e.target.value })} />
      </Form.Item>
      <Form.Item label={<span style={{ color: '#d1d5db' }}>实验描述</span>}>
        <Input.TextArea rows={2} placeholder="描述实验目的..." value={wizardData.description} onChange={e => setWizardData({ ...wizardData, description: e.target.value })} />
      </Form.Item>
      <Form.Item label={<span style={{ color: '#d1d5db' }}>算法</span>} required>
        <Select placeholder="选择算法" value={wizardData.algorithm} onChange={v => setWizardData({ ...wizardData, algorithm: v })} options={ALGORITHM_OPTIONS[module] || []} />
      </Form.Item>
      <Form.Item label={<span style={{ color: '#d1d5db' }}>执行模式</span>}>
        <Select value={wizardData.execution_mode} onChange={v => setWizardData({ ...wizardData, execution_mode: v })} options={[
          { value: 'python', label: 'Python函数（快速）' },
          { value: 'script', label: '自定义脚本（灵活）' },
        ]} />
      </Form.Item>
    </Form>
  )

  const renderStep1 = () => {
    if (wizardData.execution_mode === 'script') {
      return (
        <div style={{ marginTop: 16 }}>
          <div style={{ color: '#d1d5db', marginBottom: 12 }}>上传 Python 脚本</div>
          <Upload.Dragger beforeUpload={handleScriptUpload} accept=".py" maxCount={1} showUploadList={false}>
            <p className="ant-upload-drag-icon"><InboxOutlined style={{ color: '#60a5fa' }} /></p>
            <p className="ant-upload-text" style={{ color: '#d1d5db' }}>点击或拖拽上传 .py 文件</p>
            <p className="ant-upload-hint" style={{ color: '#6b7280' }}>脚本将在独立环境中执行，输出将显示在结果中</p>
          </Upload.Dragger>
          {wizardData.script_path && (
            <div style={{ marginTop: 12, padding: 12, background: '#1f2937', border: '1px solid #374151', borderRadius: 8, color: '#34d399', fontSize: 13 }}>
              ✓ 已上传: {wizardData.script_path.split('/').pop()}
            </div>
          )}
        </div>
      )
    }
    const params = HYPERPARAMS[wizardData.algorithm] || []
    if (params.length === 0) {
      return <div style={{ color: '#6b7280', marginTop: 16 }}>该算法无需配置参数</div>
    }
    const currentParams = wizardData.hyperparams
    return (
      <Form layout="vertical" style={{ marginTop: 16 }}>
        {params.map(p => {
          const val = currentParams[p.name] ?? p.default
          if (p.type === 'int' || p.type === 'float') {
            return (
              <Form.Item key={p.name} label={<span style={{ color: '#d1d5db' }}>{p.label}</span>}>
                <InputNumber style={{ width: '100%' }} value={val} onChange={v => setWizardData({ ...wizardData, hyperparams: { ...currentParams, [p.name]: v } })}
                  min={p.min} max={p.max} step={p.type === 'float' ? 0.1 : 1} />
              </Form.Item>
            )
          }
          if (p.type === 'slider') {
            return (
              <Form.Item key={p.name} label={<span style={{ color: '#d1d5db' }}>{p.label}: {val}</span>}>
                <Slider value={val} onChange={v => setWizardData({ ...wizardData, hyperparams: { ...currentParams, [p.name]: v } })}
                  min={p.min} max={p.max} step={p.step} marks={{ [p.min!]: p.min, [p.max!]: p.max }} />
              </Form.Item>
            )
          }
          if (p.type === 'select') {
            return (
              <Form.Item key={p.name} label={<span style={{ color: '#d1d5db' }}>{p.label}</span>}>
                <Select value={val} onChange={v => setWizardData({ ...wizardData, hyperparams: { ...currentParams, [p.name]: v } })} options={p.options} />
              </Form.Item>
            )
          }
          return null
        })}
      </Form>
    )
  }

  const renderStep2 = () => {
    const prep = wizardData.preprocessing
    return (
      <div style={{ marginTop: 16 }}>
        <Form.Item label={<span style={{ color: '#d1d5db' }}>数据来源</span>}>
          <Select value={wizardData.dataset_source} onChange={v => setWizardData({ ...wizardData, dataset_source: v })} options={[
            { value: 'builtin', label: '使用内置数据集' },
            { value: 'upload', label: '上传 CSV 数据集' },
          ]} />
        </Form.Item>
        {wizardData.dataset_source === 'upload' && (
          <>
            <Upload.Dragger beforeUpload={handleDatasetUpload} accept=".csv" maxCount={1} showUploadList={false}>
              <p className="ant-upload-drag-icon"><InboxOutlined style={{ color: '#60a5fa' }} /></p>
              <p className="ant-upload-text" style={{ color: '#d1d5db' }}>点击或拖拽上传 CSV 文件</p>
              <p className="ant-upload-hint" style={{ color: '#6b7280' }}>
                {wizardData.execution_mode === 'script'
                  ? '脚本将通过 --dataset 参数接收数据集路径'
                  : '最后一列将作为目标变量（y），其余列作为特征（X）'}
              </p>
            </Upload.Dragger>
            {wizardData.dataset_path && (
              <div style={{ marginTop: 12, padding: 12, background: '#1f2937', border: '1px solid #374151', borderRadius: 8 }}>
                <div style={{ color: '#34d399', fontSize: 13, marginBottom: 8 }}>✓ 已上传数据集</div>
                <div style={{ color: '#9ca3af', fontSize: 12 }}>列名: {wizardData.dataset_columns.join(', ')}</div>
                {wizardData.execution_mode === 'script' && (
                  <div style={{ color: '#60a5fa', fontSize: 12, marginTop: 4 }}>
                    脚本参数: --dataset {wizardData.dataset_path}
                  </div>
                )}
              </div>
            )}

            {/* 预处理配置 - 仅 Python 模式 */}
            {wizardData.execution_mode === 'python' && wizardData.dataset_path && (
              <>
                <Divider style={{ borderColor: '#374151', margin: '20px 0' }} />
                <div style={{ marginBottom: 12 }}>
                  <Checkbox checked={prep.enabled} onChange={e => setWizardData({ ...wizardData, preprocessing: { ...prep, enabled: e.target.checked } })}>
                    <span style={{ color: '#d1d5db', fontWeight: 500 }}>启用数据预处理</span>
                  </Checkbox>
                </div>

                {prep.enabled && (
                  <div style={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, padding: 16, marginTop: 12 }}>
                    {/* 特征缩放 */}
                    <Form.Item label={<span style={{ color: '#d1d5db' }}>特征缩放</span>} style={{ marginBottom: 16 }}>
                      <Radio.Group value={prep.scaler} onChange={e => setWizardData({ ...wizardData, preprocessing: { ...prep, scaler: e.target.value } })}>
                        <Space direction="vertical">
                          <Radio value="none" style={{ color: '#9ca3af' }}>不缩放</Radio>
                          <Radio value="standard" style={{ color: '#9ca3af' }}>标准化（StandardScaler）- 均值0，方差1</Radio>
                          <Radio value="minmax" style={{ color: '#9ca3af' }}>归一化（MinMaxScaler）- 缩放到 [0, 1]</Radio>
                        </Space>
                      </Radio.Group>
                    </Form.Item>

                    {/* 缺失值处理 */}
                    <Form.Item label={<span style={{ color: '#d1d5db' }}>缺失值处理</span>} style={{ marginBottom: 16 }}>
                      <Select value={prep.handle_missing} onChange={v => setWizardData({ ...wizardData, preprocessing: { ...prep, handle_missing: v } })}
                        options={[
                          { value: 'none', label: '不处理' },
                          { value: 'mean', label: '均值填充' },
                          { value: 'median', label: '中位数填充' },
                          { value: 'drop', label: '删除含缺失值的行' },
                        ]} />
                    </Form.Item>

                    {/* 异常值处理 */}
                    <Form.Item label={<span style={{ color: '#d1d5db' }}>异常值检测</span>} style={{ marginBottom: 8 }}>
                      <Select value={prep.handle_outliers} onChange={v => setWizardData({ ...wizardData, preprocessing: { ...prep, handle_outliers: v } })}
                        options={[
                          { value: 'none', label: '不处理' },
                          { value: 'iqr', label: 'IQR 方法（四分位距）' },
                          { value: 'zscore', label: 'Z-score 方法' },
                        ]} />
                    </Form.Item>

                    {prep.handle_outliers !== 'none' && (
                      <Form.Item label={<span style={{ color: '#d1d5db' }}>
                        {prep.handle_outliers === 'iqr' ? 'IQR 倍数' : 'Z-score 阈值'}
                      </span>}>
                        <InputNumber style={{ width: '100%' }} value={prep.outlier_threshold}
                          onChange={v => setWizardData({ ...wizardData, preprocessing: { ...prep, outlier_threshold: v || 1.5 } })}
                          min={0.1} max={10} step={0.1} />
                      </Form.Item>
                    )}
                  </div>
                )}
              </>
            )}
          </>
        )}
      </div>
    )
  }

  const canNext = () => {
    if (step === 0) return wizardData.name && wizardData.algorithm
    if (step === 1 && wizardData.execution_mode === 'script') return !!wizardData.script_path
    return true
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column' }}>
      <div style={{ marginBottom: 20, flexShrink: 0 }}>
        <Button type="primary" icon={<PlusOutlined />} onClick={() => setIsCreateOpen(true)} size="large" style={{ fontSize: 15, height: 44 }}>新建实验</Button>
      </div>

      <div style={{ flex: 1, overflow: 'auto', minHeight: 0 }}>
        {experiments.length === 0 ? (
          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: 300, color: '#6b7280' }}>
            <ExperimentOutlined style={{ fontSize: 48, marginBottom: 16, opacity: 0.4 }} />
            <div>还没有实验，点击「新建实验」开始</div>
          </div>
        ) : (
          <List grid={{ gutter: [20, 20], xs: 1, sm: 2, md: 2, lg: 3, xl: 4, xxl: 5 }} dataSource={experiments}
            renderItem={(exp) => {
              const s = statusMap[exp.status] || statusMap.pending
              const isRunning = runningId === exp.id
              const algorithm = exp.config?.algorithm || ''
              return (
                <List.Item>
                  <Card hoverable style={{ background: '#1f2937', border: '1px solid #374151', height: '100%' }} styles={{ body: { padding: 20 } }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 8 }}>
                      <span style={{ color: '#f9fafb', fontSize: 15, fontWeight: 600, flex: 1, marginRight: 8, wordBreak: 'break-word' }}>{exp.name}</span>
                      <Badge status={s.color as any} text={<span style={{ color: '#9ca3af', fontSize: 12 }}>{s.text}</span>} />
                    </div>
                    <p style={{ color: '#6b7280', fontSize: 13, marginBottom: 12, minHeight: 36, lineHeight: 1.6 }}>{exp.description || '暂无描述'}</p>
                    <Space wrap style={{ marginBottom: 12 }}>
                      <Tag color={color} style={{ fontSize: 12 }}>{exp.execution_mode || 'python'}</Tag>
                      {algorithm && <Tag style={{ fontSize: 12, background: '#374151', border: 'none', color: '#d1d5db' }}>{algorithm}</Tag>}
                    </Space>
                    {exp.status === 'done' && exp.metrics && Object.keys(exp.metrics).length > 0 && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 12 }}>
                        {Object.entries(exp.metrics).slice(0, 2).map(([k, v]) => (
                          <span key={k} style={{ fontSize: 11, color: '#34d399', background: 'rgba(52,211,153,0.1)', padding: '2px 6px', borderRadius: 4 }}>
                            {k}: {typeof v === 'number' ? v.toFixed(4) : v}
                          </span>
                        ))}
                      </div>
                    )}
                    <div style={{ display: 'flex', gap: 6 }}>
                      {exp.status === 'done' ? (
                        <>
                          <Button size="small" icon={<CheckCircleOutlined />} style={{ fontSize: 12, flex: 1 }} onClick={() => handleViewResult(exp)}>查看结果</Button>
                          <Button size="small" icon={<ReloadOutlined />} style={{ fontSize: 12 }} onClick={() => handleRun(exp)}>重新运行</Button>
                        </>
                      ) : (
                        <Button size="small" type="primary" icon={isRunning ? <Spin size="small" /> : <PlayCircleOutlined />}
                          onClick={() => handleRun(exp)} disabled={isRunning || exp.status === 'running'} style={{ fontSize: 12, flex: 1 }}>
                          {isRunning ? '运行中' : '运行'}
                        </Button>
                      )}
                      {exp.status === 'failed' && <Button size="small" icon={<CloseCircleOutlined style={{ color: '#ef4444' }} />} style={{ fontSize: 12 }} onClick={() => handleRun(exp)}>重试</Button>}
                      <Button size="small" danger icon={<DeleteOutlined />} style={{ fontSize: 12 }} onClick={() => handleDelete(exp)} />
                    </div>
                  </Card>
                </List.Item>
              )
            }}
          />
        )}
      </div>

      <Modal open={isCreateOpen} title={<span style={{ color: '#f9fafb' }}>新建实验</span>}
        onCancel={() => { setIsCreateOpen(false); setStep(0); setWizardData({ name: '', description: '', algorithm: '', execution_mode: 'python', hyperparams: {}, script_path: '', dataset_source: 'builtin', dataset_path: '', dataset_columns: [], preprocessing: { enabled: false, scaler: 'none', handle_missing: 'none', handle_outliers: 'none', outlier_threshold: 1.5 } }) }}
        footer={
          <Space>
            <Button onClick={() => { setIsCreateOpen(false); setStep(0) }}>取消</Button>
            {step > 0 && <Button onClick={() => setStep(step - 1)}>上一步</Button>}
            {step < 2 && <Button type="primary" onClick={() => setStep(step + 1)} disabled={!canNext()}>下一步</Button>}
            {step === 2 && <Button type="primary" onClick={handleCreate} disabled={!canNext()}>创建</Button>}
          </Space>
        }
        width={600}
        style={{ background: '#1f2937' }}
        styles={{ header: { background: '#1f2937', borderBottom: '1px solid #374151' }, body: { background: '#1f2937' }, footer: { background: '#1f2937', borderTop: '1px solid #374151' } }}>
        <Steps current={step} style={{ marginBottom: 24 }} items={[
          { title: '基本信息', description: '名称和算法' },
          { title: '参数配置', description: wizardData.execution_mode === 'script' ? '上传脚本' : '超参数' },
          { title: '数据集', description: '可选' },
        ]} />
        {step === 0 && renderStep0()}
        {step === 1 && renderStep1()}
        {step === 2 && renderStep2()}
      </Modal>

      {result && <ResultModal result={result.data} expName={result.name} onClose={() => setResult(null)} />}
    </div>
  )
}
