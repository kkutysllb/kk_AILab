/**
 * API 客户端
 * 支持认证、统一错误处理
 */

import axios, { type AxiosError, type InternalAxiosRequestConfig } from 'axios'
import { useAuthStore } from '../stores'

const API_BASE_URL = 'http://localhost:8000/api'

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
  getResults: (module: string, id: number) => api.get(`/${module}/experiments/${id}/results`),
}

// ── Notebook API ────────────────────────────────────────────────────────────

export const notebookApi = {
  listNotebooks: (module: string) => api.get(`/notebooks/list/${module}`),
  runNotebook: (module: string, notebook: string) =>
    api.post(`/notebooks/run/${module}/${notebook}`),
}

// ── LLM API ─────────────────────────────────────────────────────────────────

export const llmApi = {
  chat: (message: string, enableSearch?: boolean) => 
    api.post('/llm/chat', { message, enable_search: enableSearch }),
  generateKnowledgeDoc: (topic: string, content: string, language?: string) =>
    api.post('/llm/generate-knowledge-doc', { topic, content, language }),
  summarize: (content: string, maxLength?: number) =>
    api.post('/llm/summarize', { content, max_length: maxLength }),
  getConfig: () => api.get('/llm/config'),
}

export default api
