/**
 * API 客户端
 * 支持认证、统一错误处理
 */

import axios from 'axios'
import { useAuthStore } from '../stores'

// 动态获取 API 地址，支持 WSL/局域网访问
export const API_BASE_URL = `http://${window.location.hostname}:8897/api`

// 创建 axios 实例
const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器 - 添加认证 token
api.interceptors.request.use(
  (config) => {
    const token = useAuthStore.getState().token
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    return config
  },
  (error) => Promise.reject(error)
)

// 响应拦截器 - 统一错误处理
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const { response } = error

    if (response) {
      // 统一响应格式处理
      const data = response.data

      // 认证失败，清除登录状态
      if (response.status === 401) {
        useAuthStore.getState().logout()
        window.location.href = '/login'
      }

      // 返回统一的错误格式
      return Promise.reject({
        code: data?.code || response.status,
        message: data?.message || '请求失败',
        data: data?.data
      })
    }

    return Promise.reject({
      code: -1,
      message: '网络错误，请检查连接'
    })
  }
)

// ── 认证相关 API ─────────────────────────────────────────────────────────────

export interface LoginData {
  username: string
  password: string
}

export interface RegisterData {
  username: string
  email: string
  password: string
  full_name?: string
}

export const authApi = {
  login: (data: LoginData) => api.post('/auth/login', data),
  register: (data: RegisterData) => api.post('/auth/register', data),
  getMe: () => api.get('/auth/me'),
  updateMe: (data: Partial<RegisterData>) => api.put('/auth/me', data),
  changePassword: (data: { old_password: string; new_password: string }) => 
    api.post('/auth/change-password', data),
}

// ── 模块通用 API ─────────────────────────────────────────────────────────────

export const moduleApi = {
  getOverview: (module: string) => api.get(`/${module}/overview`),
  getKnowledge: (module: string) => api.get(`/${module}/knowledge`),
  getExperiments: (module: string) => api.get(`/${module}/experiments`),
  getExperiment: (module: string, id: number) => api.get(`/${module}/experiments/${id}`),
  createExperiment: (module: string, data: any) => api.post(`/${module}/experiments`, data),
  runExperiment: (module: string, id: number) => api.post(`/${module}/experiments/${id}/run`),
  deleteExperiment: (module: string, id: number) => api.delete(`/${module}/experiments/${id}`),
  getResults: (module: string, id: number) => api.get(`/${module}/experiments/${id}/results`),
  uploadDataset: (module: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return api.post(`/${module}/upload/dataset`, fd, { headers: { 'Content-Type': 'multipart/form-data' } })
  },
  uploadScript: (module: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return api.post(`/${module}/upload/script`, fd, { headers: { 'Content-Type': 'multipart/form-data' } })
  },
}

// ── Notebook API ────────────────────────────────────────────────────────────

export const notebookApi = {
  listNotebooks: (module: string) => api.get(`/notebooks/list/${module}`),
  runNotebook: (module: string, notebook: string) =>
    api.post(`/notebooks/run/${module}/${notebook}`),
}

// ── LLM API ─────────────────────────────────────────────────────────────────

const llmApiBase = {
  chat: (message: string, enableSearch?: boolean) =>
    api.post('/llm/chat', { message, enable_search: enableSearch }),
  generateKnowledgeDoc: (topic: string, content: string, language?: string) =>
    api.post('/llm/generate-knowledge-doc', { topic, content, language }),
  summarize: (content: string, maxLength?: number) =>
    api.post('/llm/summarize', { content, max_length: maxLength }),
  getConfig: () => api.get('/llm/config'),
}

export const llmApi = {
  ...llmApiBase,
  getTemplates: () => api.get('/llm/templates'),
  getTemplate: (id: string) => api.get(`/llm/templates/${id}`),
  runTemplate: (id: string, params?: object) => api.post(`/llm/run-template/${id}`, params),
  getExperiments: () => api.get('/llm/experiments'),
  getExperimentResults: (expId: number) => api.get(`/llm/experiments/${expId}/results`),
  deleteExperiment: (expId: number) => api.delete(`/llm/experiments/${expId}`),
}

// ── Agent API ─────────────────────────────────────────────────────────────────

export const agentApi = {
  getTemplates: () => api.get('/agent/templates'),
  getTemplate: (id: string) => api.get(`/agent/templates/${id}`),
  runTemplate: (id: string, params?: object) => api.post(`/agent/run-template/${id}`, params),
  getExperiments: () => api.get('/agent/experiments'),
  getExperimentResults: (expId: number) => api.get(`/agent/experiments/${expId}/results`),
  deleteExperiment: (expId: number) => api.delete(`/agent/experiments/${expId}`),
}

// ── Knowledge API ───────────────────────────────────────────────────────────

export const knowledgeApi = {
  listArticles: (module: string, category?: string, difficulty?: string) => {
    const params = new URLSearchParams()
    if (category) params.append('category', category)
    if (difficulty) params.append('difficulty', difficulty)
    const query = params.toString()
    return api.get(`/knowledge/list/${module}${query ? `?${query}` : ''}`)
  },
  getArticleDetail: (articleId: number) =>
    api.get(`/knowledge/detail/${articleId}`),
  appendToArticle: (articleId: number, content: string, question?: string) =>
    api.post(`/knowledge/append/${articleId}`, { content, question }),
  // 流式 Q&A 使用原生 Fetch（SSE 不支持 axios）
  chatStream: (
    articleId: number,
    messages: { role: string; content: string }[],
    onChunk: (text: string) => void,
    onDone: () => void,
    onError: (err: string) => void,
    signal?: AbortSignal
  ) => {
    const token = (() => {
      try {
        const s = localStorage.getItem('auth-storage')
        return s ? JSON.parse(s)?.state?.token : null
      } catch { return null }
    })()

    fetch(`${API_BASE_URL}/knowledge/chat/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ article_id: articleId, messages }),
      signal,
    })
      .then(async (res) => {
        if (!res.ok) { onError(`请求失败: ${res.status}`); return }
        const reader = res.body!.getReader()
        const decoder = new TextDecoder()
        let buf = ''
        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buf += decoder.decode(value, { stream: true })
          const lines = buf.split('\n')
          buf = lines.pop() ?? ''
          for (const line of lines) {
            if (!line.startsWith('data: ')) continue
            const data = line.slice(6).trim()
            if (data === '[DONE]') { onDone(); return }
            try {
              const parsed = JSON.parse(data)
              if (parsed.error) { onError(parsed.error); return }
              if (parsed.content) onChunk(parsed.content)
            } catch { /* 忽略解析错误 */ }
          }
        }
      })
      .catch((err) => {
        if (err.name !== 'AbortError') onError(err.message)
      })
  },
}

// ── RL API ────────────────────────────────────────────────────────────────────

export const rlApi = {
  getTemplates: () => api.get('/rl/templates'),
  getTemplate: (id: string) => api.get(`/rl/templates/${id}`),
  runTemplate: (id: string, params?: object) => api.post(`/rl/run-template/${id}`, params),
  getResult: (expId: number) => api.get(`/rl/run/${expId}`),
}

// ── 全局统计 API（无认证）──────────────────────────────────────────────────

export interface GlobalStats {
  total_experiments: number
  completed_experiments: number
  total_articles: number
  module_count: number
  modules: string[]
  module_experiments: Record<string, number>
  module_articles: Record<string, number>
}

export const statsApi = {
  getGlobalStats: () => api.get<{ code: number; data: GlobalStats }>('/stats'),
}

export default api
