/**
 * 多智能体互动课堂主视图
 */

import { useState, useRef, useEffect, useCallback } from 'react'
import { Button, Input, Spin, message, Modal } from 'antd'
import {
  CloseOutlined,
  SendOutlined,
  UserOutlined,
  PauseOutlined,
  PlayCircleOutlined,
  TeamOutlined,
  ExclamationCircleOutlined,
} from '@ant-design/icons'
import AgentChatBubble from './AgentChatBubble'
import classroomApi from '../../api/classroom'
import type { AgentConfig, ClassroomEvent, ClassroomMessage, ClassroomSession } from '../../types/classroom'
import type { KnowledgeArticle } from '../../types'

interface ClassroomViewProps {
  article: KnowledgeArticle
  onExit: () => void
}

const MAX_TURNS = 20

export default function ClassroomView({ article, onExit }: ClassroomViewProps) {
  const [session, setSession] = useState<ClassroomSession | null>(null)
  const [messages, setMessages] = useState<ClassroomMessage[]>([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isPaused, setIsPaused] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const connectionRef = useRef<{ close: () => void } | null>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  // 滚动到底部
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [])

  useEffect(() => {
    scrollToBottom()
  }, [messages, scrollToBottom])

  // 初始化课堂
  useEffect(() => {
    initClassroom()
    return () => {
      connectionRef.current?.close()
    }
  }, [])

  const initClassroom = async () => {
    setIsLoading(true)
    setError(null)

    try {
      // 创建会话并建立 SSE 连接
      const conn = await classroomApi.createSessionAndConnect(
        article.id,
        handleClassroomEvent,
        handleWsError
      )
      connectionRef.current = conn
    } catch (e: any) {
      setError(e.message || '初始化课堂失败')
      message.error(e.message || '初始化课堂失败')
    } finally {
      setIsLoading(false)
    }
  }

  const handleWsError = (err: string) => {
    console.error('SSE error:', err)
    message.error('连接中断: ' + err)
  }

  const handleClassroomEvent = useCallback((event: ClassroomEvent) => {
    console.log('[CLASSROOM] Received event:', event.type, event.data)
    switch (event.type) {
      case 'session_init':
        setSession({
          id: event.data.sessionId,
          articleId: article.id,
          articleTitle: article.title,
          agents: event.data.agents,
          status: event.data.status as ClassroomSession['status'],
          currentTurn: 0,
          maxTurns: MAX_TURNS,
          createdAt: Date.now(),
        })
        break

      case 'thinking':
        // 智能体正在思考，可以显示加载状态
        break

      case 'cue_user':
        // 提示用户输入
        setIsPaused(false)
        break

      case 'agent_start':
        // 新智能体开始发言
        setMessages((prev) => [
          ...prev,
          {
            id: event.data.messageId,
            agentId: event.data.agentId,
            agentName: event.data.agentName,
            agentColor: event.data.agentColor,
            content: '',
            timestamp: Date.now(),
            isStreaming: true,
          },
        ])
        break

      case 'text_delta':
        // 流式文本追加
        setMessages((prev) =>
          prev.map((m) =>
            m.id === event.data.messageId
              ? { ...m, content: m.content + event.data.content }
              : m
          )
        )
        break

      case 'action':
        // 白板动作（简化处理，暂不实现）
        break

      case 'agent_end':
        // 智能体发言结束
        setMessages((prev) =>
          prev.map((m) =>
            m.id === event.data.messageId ? { ...m, isStreaming: false } : m
          )
        )
        setSession((prev) =>
          prev ? { ...prev, currentTurn: prev.currentTurn + 1 } : prev
        )
        break

      case 'error':
        message.error(event.data.message)
        break

      case 'classroom_end':
        Modal.info({
          title: '课堂已结束',
          content: event.data.reason || '感谢参与本次课堂学习！',
          onOk: onExit,
        })
        break
    }
  }, [onExit])

  const sendMessage = () => {
    if (!input.trim() || !session || isPaused) return
    if (session.status === 'ended') {
      message.warning('课堂已结束')
      return
    }

    const text = input.trim()

    // 1. 立即显示用户消息
    const userMsg: ClassroomMessage = {
      id: `user-${Date.now()}`,
      agentId: 'user',
      agentName: '我',
      agentColor: '#60a5fa',
      content: text,
      timestamp: Date.now(),
    }
    setMessages((prev) => [...prev, userMsg])
    setInput('')

    // 2. 通过重新建立 SSE 连接发送用户消息
    // 注意：当前架构使用 SSE 单向流，用户消息需要通过新连接发送
    // TODO: 后续改为 WebSocket 双向通信
    message.info('用户消息功能开发中，请使用单向课堂模式')
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const handleExit = () => {
    if (session) {
      classroomApi.endSession(session.id).catch(() => {})
    }
    connectionRef.current?.close()
    onExit()
  }

  const confirmExit = () => {
    Modal.confirm({
      title: '确定退出课堂？',
      icon: <ExclamationCircleOutlined />,
      content: '退出后可以重新进入，继续未完的讨论。',
      okText: '退出',
      cancelText: '取消',
      onOk: handleExit,
    })
  }

  return (
    <div
      style={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        background: '#111827',
        borderRadius: 8,
        overflow: 'hidden',
      }}
    >
      {/* Header */}
      <div
        style={{
          padding: '12px 16px',
          borderBottom: '1px solid #374151',
          background: '#1f2937',
          display: 'flex',
          alignItems: 'center',
          gap: 12,
        }}
      >
        <TeamOutlined style={{ fontSize: 20, color: '#60a5fa' }} />
        <div style={{ flex: 1 }}>
          <div style={{ color: '#f9fafb', fontWeight: 600, fontSize: 15 }}>
            {article.title}
          </div>
          <div style={{ color: '#9ca3af', fontSize: 12 }}>
            {session?.agents?.length || 0} 位 AI 角色 · 第 {session?.currentTurn || 0}/{MAX_TURNS} 轮
          </div>
        </div>

        {/* 智能体头像 */}
        <div style={{ display: 'flex', gap: 8 }}>
          {session?.agents?.map((agent) => (
            <div
              key={agent.id}
              style={{
                width: 32,
                height: 32,
                borderRadius: '50%',
                background: `${agent.color}30`,
                border: `2px solid ${agent.color}`,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 12,
                fontWeight: 600,
                color: agent.color,
              }}
            >
              {agent.name.charAt(0)}
            </div>
          ))}
        </div>

        <Button
          type="text"
          icon={<CloseOutlined />}
          onClick={confirmExit}
          style={{ color: '#9ca3af' }}
        />
      </div>

      {/* Main Area */}
      <div style={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        {/* 消息区 */}
        <div
          style={{
            flex: 1,
            overflowY: 'auto',
            padding: 16,
          }}
        >
          {isLoading ? (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                height: '100%',
                gap: 16,
              }}
            >
              <Spin size="large" />
              <div style={{ color: '#9ca3af' }}>正在初始化课堂...</div>
            </div>
          ) : error ? (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                height: '100%',
                gap: 16,
              }}
            >
              <div style={{ color: '#ef4444' }}>{error}</div>
              <Button onClick={initClassroom}>重试</Button>
            </div>
          ) : (
            <>
              {messages.map((msg) => (
                <AgentChatBubble key={`${msg.id}-${msg.timestamp}`} message={msg} />
              ))}
              <div ref={messagesEndRef} />
            </>
          )}
        </div>
      </div>

      {/* 输入区 */}
      <div
        style={{
          padding: '12px 16px',
          borderTop: '1px solid #374151',
          background: '#1f2937',
          display: 'flex',
          gap: 10,
          alignItems: 'flex-end',
        }}
      >
        <Input.TextArea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            isPaused ? '等待 AI 发言结束...' : '输入问题参与讨论（Enter 发送）'
          }
          autoSize={{ minRows: 1, maxRows: 3 }}
          style={{
            flex: 1,
            background: '#111827',
            border: '1px solid #374151',
            color: '#e5e7eb',
            fontSize: 14,
          }}
          disabled={isPaused || isLoading || session?.status === 'ended'}
        />
        <Button
          type="primary"
          icon={isPaused ? <PlayCircleOutlined /> : <SendOutlined />}
          onClick={sendMessage}
          disabled={!input.trim() || isPaused || isLoading || session?.status === 'ended'}
          style={{
            background: '#60a5fa',
            borderColor: '#60a5fa',
            flexShrink: 0,
          }}
        >
          发送
        </Button>
      </div>
    </div>
  )
}
