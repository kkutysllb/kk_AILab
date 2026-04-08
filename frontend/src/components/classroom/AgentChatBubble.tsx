/**
 * 智能体对话气泡组件
 */

import { LoadingOutlined } from '@ant-design/icons'
import type { ClassroomMessage } from '../../types/classroom'

interface AgentChatBubbleProps {
  message: ClassroomMessage
}

export default function AgentChatBubble({ message }: AgentChatBubbleProps) {
  const { agentName, agentColor, content, isStreaming } = message

  return (
    <div
      style={{
        display: 'flex',
        gap: 10,
        marginBottom: 16,
        flexDirection: 'row',
        alignItems: 'flex-start',
      }}
    >
      {/* 头像 */}
      <div
        style={{
          width: 36,
          height: 36,
          borderRadius: '50%',
          flexShrink: 0,
          background: `${agentColor}30`,
          border: `2px solid ${agentColor}`,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          fontSize: 16,
          fontWeight: 600,
          color: agentColor,
        }}
      >
        {agentName.charAt(0)}
      </div>

      {/* 消息内容 */}
      <div
        style={{
          maxWidth: '85%',
          position: 'relative',
          background: '#1a2332',
          border: `1px solid ${agentColor}40`,
          borderRadius: '4px 16px 16px 16px',
          padding: '10px 14px',
        }}
      >
        {/* 智能体名称标签 */}
        <div
          style={{
            fontSize: 11,
            fontWeight: 600,
            color: agentColor,
            marginBottom: 4,
          }}
        >
          {agentName}
        </div>

        {/* 消息内容 */}
        <div
          style={{
            color: '#e5e7eb',
            fontSize: 14,
            lineHeight: 1.7,
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
          }}
        >
          {content || (isStreaming && <LoadingOutlined style={{ color: '#6b7280' }} />)}
          {isStreaming && content && (
            <LoadingOutlined style={{ marginLeft: 4, color: '#6b7280' }} />
          )}
        </div>
      </div>
    </div>
  )
}
