/**
 * 多智能体课堂类型定义
 */

export type AgentRole = 'teacher' | 'assistant' | 'student'

export interface AgentConfig {
  id: string
  name: string
  role: AgentRole
  persona: string
  avatar: string
  color: string
}

export interface ClassroomSession {
  id: string
  articleId: number
  articleTitle: string
  agents: AgentConfig[]
  status: 'generating' | 'ready' | 'active' | 'paused' | 'ended'
  currentTurn: number
  maxTurns: number
  createdAt: number
}

export interface ClassroomMessage {
  id: string
  agentId: string
  agentName: string
  agentColor: string
  content: string
  timestamp: number
  isStreaming?: boolean
}

export interface WhiteboardAction {
  actionId: string
  actionName: string
  params: Record<string, unknown>
  agentId: string
}

export type ClassroomEvent =
  | { type: 'session_init'; data: { sessionId: string; agents: AgentConfig[]; status: string } }
  | { type: 'thinking'; data: { stage: 'director' | 'agent_loading'; agentId?: string } }
  | { type: 'cue_user'; data: { fromAgentId?: string } }
  | { type: 'agent_start'; data: { messageId: string; agentId: string; agentName: string; agentAvatar: string; agentColor: string } }
  | { type: 'text_delta'; data: { content: string; messageId: string } }
  | { type: 'action'; data: WhiteboardAction & { messageId: string } }
  | { type: 'agent_end'; data: { messageId: string; agentId: string } }
  | { type: 'error'; data: { message: string } }
  | { type: 'classroom_end'; data: { reason?: string } }
