import { useEffect } from 'react'
import { BrowserRouter, Routes, Route, NavLink, Navigate, useNavigate, useLocation } from 'react-router-dom'
import { Layout, Menu, Avatar, Dropdown, message } from 'antd'
import {
  RobotOutlined,
  ExperimentOutlined,
  ThunderboltOutlined,
  StarOutlined,
  UserOutlined,
  LogoutOutlined,
  HomeOutlined,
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

const { Sider, Content, Header } = Layout

const modules = [
  { key: 'ml', label: '机器学习', icon: <ExperimentOutlined /> },
  { key: 'dl', label: '深度学习', icon: <RobotOutlined /> },
  { key: 'rl', label: '强化学习', icon: <ThunderboltOutlined /> },
  { key: 'llm', label: '大模型 & Agent', icon: <StarOutlined /> },
]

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
  const location = useLocation()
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
      key: 'home',
      icon: <HomeOutlined />,
      label: '返回首页',
      onClick: () => navigate('/'),
    },
    {
      key: 'logout',
      icon: <LogoutOutlined />,
      label: '退出登录',
      onClick: handleLogout,
    },
  ]

  // 获取当前选中的菜单项
  const currentPath = location.pathname.split('/')[1]
  const currentModule = currentPath || ''

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Header
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 24px',
          background: 'linear-gradient(90deg, #1a1a2e 0%, #16213e 100%)',
          height: 56,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div
            onClick={() => navigate('/')}
            style={{
              width: 32,
              height: 32,
              background: 'linear-gradient(135deg, #00d4ff, #8a2be2)',
              borderRadius: 8,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
          >
            <RobotOutlined style={{ color: '#fff', fontSize: 18 }} />
          </div>
          <span
            onClick={() => navigate('/')}
            style={{ color: '#fff', fontSize: 18, fontWeight: 700, cursor: 'pointer' }}
          >
            KK_AILab
          </span>
          <span style={{ color: '#6b7280', fontSize: 13, marginLeft: 8 }}>AI 学习实验室</span>
        </div>

        <Dropdown menu={{ items: userMenuItems }} placement="bottomRight">
          <div style={{ cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span style={{ color: '#e5e7eb' }}>{user?.username}</span>
            <Avatar icon={<UserOutlined />} src={user?.avatar} style={{ backgroundColor: '#3b82f6' }} />
          </div>
        </Dropdown>
      </Header>

      <Layout>
        <Sider
          width={220}
          style={{
            background: '#1f2937',
            borderRight: '1px solid #374151',
          }}
        >
          <Menu
            mode="inline"
            selectedKeys={[currentModule]}
            style={{
              height: '100%',
              borderRight: 0,
              background: 'transparent',
              color: '#9ca3af',
            }}
            items={[
              {
                key: '',
                icon: <HomeOutlined />,
                label: <NavLink to="/">系统地图</NavLink>,
              },
              ...modules.map((m) => ({
                key: m.key,
                icon: m.icon,
                label: <NavLink to={`/${m.key}`}>{m.label}</NavLink>,
              })),
            ]}
          />
        </Sider>

        <Content
          style={{
            background: '#111827',
            minHeight: 'calc(100vh - 56px)',
            padding: 0,
            overflow: 'auto',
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
  )
}
