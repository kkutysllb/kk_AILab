/**
 * 课堂 API 客户端
 * 基于 SSE 流式输出
 */

import { API_BASE_URL } from './index'
import type { AgentConfig, ClassroomEvent, ClassroomSession } from '../types/classroom'

class ClassroomApi {
  private getToken(): string | null {
    try {
      const s = localStorage.getItem('auth-storage')
      return s ? JSON.parse(s)?.state?.token : null
    } catch {
      return null
    }
  }

  /**
   * 创建课堂会话并建立 SSE 连接
   * 返回 EventSource 或 ReadableStream
   */
  async createSessionAndConnect(
    articleId: number,
    onEvent: (event: ClassroomEvent) => void,
    onError?: (error: string) => void
  ): Promise<{ close: () => void }> {
    const token = this.getToken()

    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    }
    if (token) {
      headers['Authorization'] = `Bearer ${token}`
    }

    const response = await fetch(`${API_BASE_URL}/classroom/chat`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        article_id: articleId,
        messages: [],
        agent_ids: ['teacher-1', 'assistant-1', 'student-1'],
      }),
    })

    if (!response.ok) {
      onError?.('创建课堂失败')
      return { close: () => {} }
    }

    const reader = response.body?.getReader()
    if (!reader) {
      onError?.('无法读取响应流')
      return { close: () => {} }
    }

    const decoder = new TextDecoder()
    let buffer = ''

    const processLine = (line: string) => {
      if (line.startsWith('event:')) {
        const eventType = line.slice(6).trim()
        return { type: eventType, data: '' }
      }
      if (line.startsWith('data:')) {
        return { type: null, data: line.slice(5).trim() }
      }
      return null
    }

    const read = async () => {
      try {
        while (true) {
          const { done, value } = await reader.read()
          if (done) break

          buffer += decoder.decode(value, { stream: true })
          const lines = buffer.split('\n')
          buffer = lines.pop() || ''

          let currentEvent: { type: string | null; data: string } | null = null

          for (const line of lines) {
            if (line.trim() === '') {
              // 空行表示事件结束
              if (currentEvent && currentEvent.type && currentEvent.data) {
                try {
                  const event = JSON.parse(currentEvent.data) as ClassroomEvent
                  event.type = currentEvent.type as ClassroomEvent['type']
                  onEvent(event)
                } catch (e) {
                  console.error('Failed to parse event:', e)
                }
              }
              currentEvent = null
            } else {
              const parsed = processLine(line)
              if (parsed) {
                if (parsed.type) {
                  currentEvent = { type: parsed.type, data: parsed.data }
                } else if (currentEvent && parsed.data) {
                  currentEvent.data += parsed.data
                }
              }
            }
          }
        }
      } catch (e) {
        onError?.(String(e))
      }
    }

    read()

    return {
      close: () => {
        reader.cancel()
      },
    }
  }

  /**
   * 创建课堂会话 (REST API)
   */
  async createSession(articleId: number): Promise<{
    sessionId: string
    agents: AgentConfig[]
    status: string
  }> {
    const token = this.getToken()
    const res = await fetch(`${API_BASE_URL}/classroom/session`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ article_id: articleId }),
    })
    if (!res.ok) throw new Error('创建课堂失败')
    const data = await res.json()
    return data.data
  }

  /**
   * 获取课堂会话状态
   */
  async getSession(sessionId: string): Promise<ClassroomSession> {
    const token = this.getToken()
    const res = await fetch(`${API_BASE_URL}/classroom/session/${sessionId}`, {
      headers: {
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
    })
    if (!res.ok) throw new Error('获取课堂状态失败')
    const data = await res.json()
    return data.data
  }

  /**
   * 结束课堂
   */
  async endSession(sessionId: string): Promise<void> {
    const token = this.getToken()
    const res = await fetch(`${API_BASE_URL}/classroom/session/${sessionId}/end`, {
      method: 'POST',
      headers: {
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
    })
    if (!res.ok) throw new Error('结束课堂失败')
  }
}

export const classroomApi = new ClassroomApi()
export default classroomApi
