/**
 * 统一的模块页面组件
 * 4-Tab 布局: 知识点讲解 | 知识库 | 交互实验 | 结果分析
 */

import { useEffect, useState } from 'react'
import { Tabs, Tag, Spin } from 'antd'
import {
  BookOutlined,
  DatabaseOutlined,
  ExperimentOutlined,
  BarChartOutlined,
} from '@ant-design/icons'
import { moduleApi, knowledgeApi } from '../api'
import type { ModuleOverview, KnowledgeArticle, Experiment } from '../types'
import KnowledgeTab from './tabs/KnowledgeTab'
import KnowledgeBaseTab from './tabs/KnowledgeBaseTab'
import ExperimentsTab from './tabs/ExperimentsTab'
import AnalysisTab from './tabs/AnalysisTab'
import ClassroomView from './classroom/ClassroomView'

interface ModulePageProps {
  module: string
  color: string
}

export default function ModulePage({ module, color }: ModulePageProps) {
  const [loading, setLoading] = useState(true)
  const [overview, setOverview] = useState<ModuleOverview | null>(null)
  const [knowledge, setKnowledge] = useState<KnowledgeArticle[]>([])
  const [knowledgeBaseArticles, setKnowledgeBaseArticles] = useState<KnowledgeArticle[]>([])
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [activeTab, setActiveTab] = useState('knowledge')
  const [classroomArticle, setClassroomArticle] = useState<KnowledgeArticle | null>(null)

  useEffect(() => {
    loadData()
  }, [module])

  const loadData = async () => {
    setLoading(true)
    try {
      const [overviewRes, knowledgeRes, knowledgeBaseRes] = await Promise.all([
        moduleApi.getOverview(module).catch(() => ({ data: { data: null } })),
        moduleApi.getKnowledge(module).catch(() => ({ data: { data: [] } })),
        knowledgeApi.listArticles(module).catch(() => ({ data: { data: [] } })),
      ])

      let experimentsData = []
      try {
        const expRes = await moduleApi.getExperiments(module)
        experimentsData = expRes.data.data || []
      } catch {
        // experiments API may not exist for some modules
      }

      setOverview(overviewRes.data.data)
      setKnowledge(knowledgeRes.data.data || [])
      setExperiments(experimentsData)
      setKnowledgeBaseArticles(knowledgeBaseRes.data.data || [])
    } catch (error) {
      console.error('Failed to load module data:', error)
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div style={{
        height: 'calc(100vh - 56px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        background: '#111827'
      }}>
        <Spin size="large" />
      </div>
    )
  }

  return (
    <div style={{
      height: 'calc(100vh - 56px)',
      width: '100%',
      display: 'flex',
      flexDirection: 'column',
      background: '#111827',
      overflow: 'hidden',
    }}>
      {/* 模块标题区域 */}
      <div
        style={{
          padding: '20px 24px',
          borderBottom: '1px solid #374151',
          background: '#1f2937',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          <div style={{
            width: 48,
            height: 48,
            background: `linear-gradient(135deg, ${color}, ${color}88)`,
            borderRadius: 12,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: `0 4px 12px ${color}40`,
          }}>
            {module === 'ml' && <ExperimentOutlined style={{ fontSize: 24, color: '#fff' }} />}
            {module === 'dl' && <BookOutlined style={{ fontSize: 24, color: '#fff' }} />}
            {module === 'rl' && <BarChartOutlined style={{ fontSize: 24, color: '#fff' }} />}
            {module === 'llm' && <DatabaseOutlined style={{ fontSize: 24, color: '#fff' }} />}
          </div>
          <div>
            <h2 style={{ margin: 0, color: '#f9fafb', fontSize: 22, fontWeight: 600 }}>
              {overview?.title || module.toUpperCase()}
            </h2>
            <div style={{ marginTop: 6, display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {overview?.topics?.map((t) => (
                <Tag
                  key={t}
                  style={{
                    background: `${color}20`,
                    border: `1px solid ${color}40`,
                    color: color,
                    borderRadius: 4,
                    margin: 0,
                  }}
                >
                  {t}
                </Tag>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* 4-Tab 布局 */}
      <div style={{
        flex: 1,
        overflow: 'hidden',
        display: 'flex',
        flexDirection: 'column',
        width: '100%',
      }}>
        <Tabs
          activeKey={activeTab}
          onChange={setActiveTab}
          tabBarStyle={{
            padding: '0 24px',
            marginBottom: 0,
            background: 'transparent',
          }}
          style={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
            width: '100%',
            '--module-color': color,
          } as React.CSSProperties}
          styles={{
            content: {
              flex: 1,
              overflow: 'auto',
              height: '100%',
              width: '100%',
              padding: '20px 24px',
              boxSizing: 'border-box',
            },
          }}
          items={[
            {
              key: 'knowledge',
              label: (
                <span style={{
                  color: activeTab === 'knowledge' ? color : '#9ca3af',
                  fontSize: 15,
                  fontWeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                }}>
                  <BookOutlined style={{ fontSize: 16 }} /> 知识点讲解
                </span>
              ),
              children: classroomArticle ? (
                <ClassroomView
                  article={classroomArticle}
                  onExit={() => setClassroomArticle(null)}
                />
              ) : (
                <KnowledgeTab
                  module={module}
                  color={color}
                  articles={knowledge}
                  onEnterClassroom={setClassroomArticle}
                />
              ),
            },
            {
              key: 'knowledgebase',
              label: (
                <span style={{
                  color: activeTab === 'knowledgebase' ? color : '#9ca3af',
                  fontSize: 15,
                  fontWeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                }}>
                  <DatabaseOutlined style={{ fontSize: 16 }} /> 知识库
                </span>
              ),
              children: (
                <KnowledgeBaseTab
                  articles={knowledgeBaseArticles}
                  color={color}
                />
              ),
            },
            {
              key: 'experiments',
              label: (
                <span style={{
                  color: activeTab === 'experiments' ? color : '#9ca3af',
                  fontSize: 15,
                  fontWeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                }}>
                  <ExperimentOutlined style={{ fontSize: 16 }} /> 交互实验
                </span>
              ),
              children: (
                <ExperimentsTab
                  module={module}
                  onRefresh={loadData}
                />
              ),
            },
            {
              key: 'analysis',
              label: (
                <span style={{
                  color: activeTab === 'analysis' ? color : '#9ca3af',
                  fontSize: 15,
                  fontWeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                }}>
                  <BarChartOutlined style={{ fontSize: 16 }} /> 结果分析
                </span>
              ),
              children: (
                <AnalysisTab
                  module={module}
                  experiments={experiments}
                  color={color}
                  onRefresh={loadData}
                />
              ),
            },
          ]}
        />
      </div>
    </div>
  )
}
