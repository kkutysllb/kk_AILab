/**
 * 用户认证状态管理
 * 使用 Zustand
 */

import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export interface User {
  id: number
  username: string
  email: string
  full_name: string | null
  avatar: string | null
  is_active: boolean
  is_superuser: boolean
  total_experiments: number
  completed_experiments: number
  total_articles_read: number
  created_at: string
}

interface AuthState {
  // 状态
  token: string | null
  user: User | null
  isAuthenticated: boolean
  isLoading: boolean
  
  // 方法
  setToken: (token: string) => void
  setUser: (user: User) => void
  logout: () => void
  setLoading: (loading: boolean) => void
  updateUser: (user: Partial<User>) => void
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      // 初始状态
      token: null,
      user: null,
      isAuthenticated: false,
      isLoading: false,
      
      // 设置 token
      setToken: (token) => set({ 
        token, 
        isAuthenticated: !!token 
      }),
      
      // 设置用户信息
      setUser: (user) => set({ 
        user, 
        isAuthenticated: true 
      }),
      
      // 退出登录
      logout: () => set({ 
        token: null, 
        user: null, 
        isAuthenticated: false 
      }),
      
      // 设置加载状态
      setLoading: (isLoading) => set({ isLoading }),
      
      // 更新用户信息
      updateUser: (updates) => set((state) => ({
        user: state.user ? { ...state.user, ...updates } : null
      })),
    }),
    {
      name: 'auth-storage', // localStorage 键名
      partialize: (state) => ({ 
        token: state.token, 
        user: state.user,
        isAuthenticated: state.isAuthenticated
      }),
    }
  )
)
