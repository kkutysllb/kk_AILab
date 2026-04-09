/**
 * LLM & Agent 统一实验画廊
 * 在一个模块中展示两个子模块的实验
 */

import React, { useState } from 'react'
import { Tabs } from 'antd'
import LLMTemplateGallery from './LLMTemplateGallery'
import AgentTemplateGallery from '../agent/AgentTemplateGallery'

const LLM_COLOR = '#a855f7'
const AGENT_COLOR = '#f59e0b'

interface LLMAndAgentGalleryProps {
  onRefresh?: () => void
}

const LLMAndAgentGallery: React.FC<LLMAndAgentGalleryProps> = ({ onRefresh }) => {
  const [activeTab, setActiveTab] = useState('llm')

  return (
    <div style={{ height: '100%' }}>
      <Tabs
        activeKey={activeTab}
        onChange={setActiveTab}
        tabBarStyle={{ marginBottom: 16 }}
        items={[
          {
            key: 'llm',
            label: (
              <span style={{ color: activeTab === 'llm' ? LLM_COLOR : '#9ca3af' }}>
                大模型实验
              </span>
            ),
            children: (
              <div style={{ height: 'calc(100vh - 200px)', overflow: 'auto' }}>
                <LLMTemplateGallery onRefresh={onRefresh} />
              </div>
            ),
          },
          {
            key: 'agent',
            label: (
              <span style={{ color: activeTab === 'agent' ? AGENT_COLOR : '#9ca3af' }}>
                Agent 实验
              </span>
            ),
            children: (
              <div style={{ height: 'calc(100vh - 200px)', overflow: 'auto' }}>
                <AgentTemplateGallery onRefresh={onRefresh} />
              </div>
            ),
          },
        ]}
      />
    </div>
  )
}

export default LLMAndAgentGallery
