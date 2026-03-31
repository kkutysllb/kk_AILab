import { useEffect } from 'react'
import { BrowserRouter, Routes, Route, Navigate, useNavigate } from 'react-router-dom'
import { Layout, Avatar, Dropdown, message, ConfigProvider, App as AntApp, theme, Tooltip } from 'antd'
import {
  RobotOutlined,
  UserOutlined,
  LogoutOutlined,
  ArrowLeftOutlined,
} from '@ant-design/icons'
import Dashboard from './pages/Dashboard'
import ML from './pages/ml'
import DL from './pages/dl'
import RL from './pages/rl'
import LLM from './pages/llm'
import Login from './pages/Login'
import { useAuthStore } from './stores'
import { authApi } from './api'
import 'antd/dist/reset.css'

const { Content, Header } = Layout

// 认证保护组件
function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { isAuthenticated } = useAuthStore()

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />
  }

  return <>{children}</>
}

// 布局组件 - 用于模块页面
function ModuleLayout() {
  const navigate = useNavigate()
  const { user, logout, setUser } = useAuthStore()

  // 获取当前用户信息
  useEffect(() => {
    const fetchUser = async () => {
      try {
        const response = await authApi.getMe()
        setUser(response.data.data)
      } catch (error) {
        logout()
        navigate('/login')
      }
    }

    if (!user) {
      fetchUser()
    }
  }, [])

  const handleLogout = () => {
    logout()
    message.success('已退出登录')
    navigate('/login')
  }

  const userMenuItems = [
    {
      key: 'logout',
      icon: <LogoutOutlined />,
      label: '退出登录',
      onClick: handleLogout,
    },
  ]

  return (
    <Layout style={{ minHeight: '100vh', width: '100%' }}>
      <Header
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 24px',
          background: 'linear-gradient(90deg, #1a1a2e 0%, #16213e 100%)',
          height: 56,
          width: '100%',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <Tooltip title="返回系统地图">
            <div
              onClick={() => navigate('/')}
              style={{
                width: 32,
                height: 32,
                borderRadius: 8,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                cursor: 'pointer',
                color: '#9ca3af',
                border: '1px solid #374151',
                transition: 'all 0.2s',
              }}
              onMouseEnter={e => {
                (e.currentTarget as HTMLDivElement).style.color = '#f9fafb'
                ;(e.currentTarget as HTMLDivElement).style.borderColor = '#6b7280'
              }}
              onMouseLeave={e => {
                (e.currentTarget as HTMLDivElement).style.color = '#9ca3af'
                ;(e.currentTarget as HTMLDivElement).style.borderColor = '#374151'
              }}
            >
              <ArrowLeftOutlined style={{ fontSize: 14 }} />
            </div>
          </Tooltip>
          <div
            style={{
              width: 32,
              height: 32,
              background: 'linear-gradient(135deg, #00d4ff, #8a2be2)',
              borderRadius: 8,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <RobotOutlined style={{ color: '#fff', fontSize: 18 }} />
          </div>
          <span style={{ color: '#fff', fontSize: 18, fontWeight: 700 }}>KK_AILab</span>
          <span style={{ color: '#6b7280', fontSize: 13, marginLeft: 8 }}>AI 学习实验室</span>
        </div>

        <Dropdown menu={{ items: userMenuItems }} placement="bottomRight">
          <div style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ color: '#e5e7eb' }}>{user?.username}</span>
            <Avatar icon={<UserOutlined />} src={user?.avatar} style={{ backgroundColor: '#3b82f6' }} />
          </div>
        </Dropdown>
      </Header>

      <Layout style={{ width: '100%' }}>
        <Content
          style={{
            background: '#111827',
            minHeight: 'calc(100vh - 56px)',
            padding: 0,
            overflow: 'auto',
            width: '100%',
          }}
        >
          <Routes>
            <Route path="/ml" element={<ML />} />
            <Route path="/dl" element={<DL />} />
            <Route path="/rl" element={<RL />} />
            <Route path="/llm" element={<LLM />} />
          </Routes>
        </Content>
      </Layout>
    </Layout>
  )
}

export default function App() {
  return (
    <ConfigProvider
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorBgContainer: '#1f2937',
          colorBgElevated: '#1f2937',
          colorBorder: '#374151',
          colorBorderSecondary: '#374151',
          colorText: '#e5e7eb',
          colorTextSecondary: '#9ca3af',
          colorTextTertiary: '#6b7280',
          colorBgLayout: '#111827',
          borderRadius: 8,
        },
        components: {
          Menu: {
            itemBg: 'transparent',
            itemColor: '#9ca3af',
            itemSelectedColor: '#f9fafb',
            itemHoverColor: '#e5e7eb',
          },
          Tabs: {
            inkBarColor: 'var(--module-color, #00d4ff)',
            itemActiveColor: 'var(--module-color, #00d4ff)',
            itemSelectedColor: 'var(--module-color, #00d4ff)',
          },
        },
      }}
    >
    <AntApp>
    <BrowserRouter>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <Dashboard />
            </ProtectedRoute>
          }
        />
        <Route
          path="/*"
          element={
            <ProtectedRoute>
              <ModuleLayout />
            </ProtectedRoute>
          }
        />
      </Routes>
    </BrowserRouter>
    </AntApp>
    </ConfigProvider>
  )
}
