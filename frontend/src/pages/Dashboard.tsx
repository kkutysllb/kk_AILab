/**
 * 系统地图页面 - 科技风设计
 * 四大模块入口
 */

import { useNavigate } from 'react-router-dom'
import { Progress } from 'antd'
import {
  ExperimentOutlined,
  ThunderboltOutlined,
  StarOutlined,
  RocketOutlined,
  BulbOutlined,
  CodeOutlined,
  ClusterOutlined,
} from '@ant-design/icons'
import { useAuthStore } from '../stores'
import { statsApi, type GlobalStats } from '../api'
import { useState, useEffect } from 'react'

interface ModuleCardProps {
  title: string
  subtitle: string
  description: string
  icon: React.ReactNode
  color: string
  gradient: string
  path: string
  topics: string[]
  progress?: number
}

function ModuleCard({ title, subtitle, description, icon, color, gradient, path, topics, progress }: ModuleCardProps) {
  const navigate = useNavigate()

  return (
    <div
      className="module-card"
      onClick={() => navigate(path)}
      style={{
        background: gradient,
        borderColor: `${color}40`,
      }}
    >
      {/* 背景装饰 */}
      <div className="card-bg-pattern" />
      <div className="card-glow" style={{ background: color }} />

      {/* 图标 */}
      <div className="card-icon" style={{ background: color }}>
        {icon}
      </div>

      {/* 内容 */}
      <div className="card-content">
        <div className="card-subtitle">{subtitle}</div>
        <div className="card-title">{title}</div>
        <div className="card-description">{description}</div>

        {/* 标签 */}
        <div className="card-topics">
          {topics.map((topic) => (
            <span key={topic} className="topic-tag" style={{ borderColor: `${color}60`, color }}>
              {topic}
            </span>
          ))}
        </div>

        {/* 进度条 */}
        {progress !== undefined && (
          <div className="card-progress">
            <Progress
              percent={progress}
              strokeColor={color}
              railColor="rgba(255,255,255,0.1)"
              showInfo={false}
              size="small"
            />
            <span className="progress-text">{progress}% 完成</span>
          </div>
        )}
      </div>

      {/* 箭头 */}
      <div className="card-arrow">
        <span>进入学习</span>
        <span>→</span>
      </div>
    </div>
  )
}

export default function Dashboard() {
  const { user } = useAuthStore()
  const [stats, setStats] = useState<GlobalStats | null>(null)

  // 默认用户名（无登录状态）
  const username = user?.username || '学习者'

  // 加载全局统计数据
  useEffect(() => {
    statsApi.getGlobalStats()
      .then((res) => {
        if (res.data.data) {
          setStats(res.data.data)
        }
      })
      .catch(() => {
        // 接口不可用时静默降级
      })
  }, [])

  const modules = [
    {
      title: '机器学习',
      subtitle: 'Machine Learning',
      description: '从数据中学习模式和规律，实现预测和分类任务。掌握监督学习、无监督学习等核心算法。',
      icon: <ExperimentOutlined />,
      color: '#00d4ff',
      gradient: 'linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(0, 212, 255, 0.02) 100%)',
      path: '/ml',
      topics: ['线性回归', '决策树', 'SVM', '聚类'],
      progress: 25,
    },
    {
      title: '深度学习',
      subtitle: 'Deep Learning',
      description: '神经网络与多层架构，CNN、RNN、Transformer 等深度学习模型原理与应用。',
      icon: <ClusterOutlined />,
      color: '#8a2be2',
      gradient: 'linear-gradient(135deg, rgba(138, 43, 226, 0.1) 0%, rgba(138, 43, 226, 0.02) 100%)',
      path: '/dl',
      topics: ['CNN', 'RNN', 'Transformer', 'GAN'],
      progress: 0,
    },
    {
      title: '强化学习',
      subtitle: 'Reinforcement Learning',
      description: '智能体通过与环境交互学习最优策略，探索 Q-Learning、DQN、PPO 等算法。',
      icon: <ThunderboltOutlined />,
      color: '#00ff88',
      gradient: 'linear-gradient(135deg, rgba(0, 255, 136, 0.1) 0%, rgba(0, 255, 136, 0.02) 100%)',
      path: '/rl',
      topics: ['Q-Learning', 'DQN', 'PPO', 'A3C'],
      progress: 0,
    },
    {
      title: '大模型 & Agent',
      subtitle: 'LLM & AI Agent',
      description: '大语言模型原理与应用，Prompt Engineering、RAG、AI Agent 构建与部署。',
      icon: <RocketOutlined />,
      color: '#f59e0b',
      gradient: 'linear-gradient(135deg, rgba(245, 158, 11, 0.1) 0%, rgba(245, 158, 11, 0.02) 100%)',
      path: '/llm',
      topics: ['LLM', 'RAG', 'Prompt', 'Agent'],
      progress: 10,
    },
  ]

  return (
    <>
      <style>{`
        .dashboard {
          height: 100vh;
          width: 100vw;
          background: #0a0e17;
          position: fixed;
          top: 0;
          left: 0;
          overflow: hidden;
        }

        /* 动态渐变背景 */
        .gradient-bg {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: 
            radial-gradient(ellipse at 20% 20%, rgba(0, 212, 255, 0.15) 0%, transparent 50%),
            radial-gradient(ellipse at 80% 80%, rgba(138, 43, 226, 0.15) 0%, transparent 50%),
            radial-gradient(ellipse at 40% 60%, rgba(245, 158, 11, 0.1) 0%, transparent 40%),
            radial-gradient(ellipse at 60% 40%, rgba(0, 255, 136, 0.1) 0%, transparent 40%);
          animation: gradientPulse 8s ease-in-out infinite alternate;
        }

        @keyframes gradientPulse {
          0% {
            opacity: 0.6;
            transform: scale(1);
          }
          50% {
            opacity: 1;
          }
          100% {
            opacity: 0.6;
            transform: scale(1.1);
          }
        }

        /* 网格背景 */
        .dashboard::before {
          content: '';
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background-image:
            linear-gradient(rgba(0, 212, 255, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 212, 255, 0.03) 1px, transparent 1px);
          background-size: 50px 50px;
          pointer-events: none;
          z-index: 1;
        }

        /* 扫描线动画 */
        .scan-line {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          height: 2px;
          background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.5), transparent);
          animation: scanDown 8s linear infinite;
          z-index: 2;
        }

        @keyframes scanDown {
          0% {
            top: 0;
            opacity: 0;
          }
          5% {
            opacity: 1;
          }
          95% {
            opacity: 1;
          }
          100% {
            top: 100%;
            opacity: 0;
          }
        }

        /* 粒子效果 */
        .particles {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          pointer-events: none;
          overflow: hidden;
          z-index: 2;
        }

        .particle {
          position: absolute;
          width: 4px;
          height: 4px;
          background: rgba(0, 212, 255, 0.6);
          border-radius: 50%;
          animation: particleFloat linear infinite;
          box-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
        }

        .particle:nth-child(odd) {
          background: rgba(138, 43, 226, 0.6);
          box-shadow: 0 0 10px rgba(138, 43, 226, 0.5);
        }

        @keyframes particleFloat {
          0% {
            transform: translateY(100vh) translateX(0) scale(0);
            opacity: 0;
          }
          10% {
            opacity: 1;
            transform: translateY(90vh) translateX(10px) scale(1);
          }
          90% {
            opacity: 1;
          }
          100% {
            transform: translateY(-10vh) translateX(-10px) scale(0.5);
            opacity: 0;
          }
        }

        /* 顶部区域 */
        .dashboard-header {
          padding: 24px 60px 20px;
          position: relative;
          z-index: 1;
          flex-shrink: 0;
        }

        .welcome-section {
          display: flex;
          align-items: center;
          gap: 16px;
          margin-bottom: 8px;
        }

        .welcome-icon {
          width: 56px;
          height: 56px;
          background: linear-gradient(135deg, #00d4ff, #8a2be2);
          border-radius: 14px;
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 8px 30px rgba(0, 212, 255, 0.3);
        }

        .welcome-text h1 {
          margin: 0;
          color: #fff;
          font-size: 28px;
          font-weight: 700;
        }

        .welcome-text p {
          margin: 4px 0 0;
          color: #6b7280;
          font-size: 14px;
        }

        .stats-bar {
          display: flex;
          gap: 40px;
          margin-top: 24px;
        }

        .stat-item {
          display: flex;
          align-items: center;
          gap: 10px;
        }

        .stat-icon {
          width: 40px;
          height: 40px;
          background: rgba(0, 212, 255, 0.1);
          border: 1px solid rgba(0, 212, 255, 0.2);
          border-radius: 10px;
          display: flex;
          align-items: center;
          justify-content: center;
          color: #00d4ff;
        }

        .stat-value {
          font-size: 20px;
          font-weight: 700;
          color: #fff;
        }

        .stat-label {
          font-size: 12px;
          color: #6b7280;
        }

        /* 模块卡片网格 */
        .modules-grid {
          display: grid;
          grid-template-columns: repeat(2, 1fr);
          gap: 24px;
          padding: 0 60px 40px;
          position: relative;
          z-index: 1;
          flex: 1;
          align-content: start;
        }

        .module-card {
          position: relative;
          padding: 28px;
          border-radius: 16px;
          border: 1px solid rgba(255, 255, 255, 0.08);
          cursor: pointer;
          transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
          overflow: hidden;
        }

        .module-card:hover {
          transform: translateY(-4px);
          border-color: rgba(255, 255, 255, 0.15);
          box-shadow: 0 20px 50px rgba(0, 0, 0, 0.3);
        }

        .card-bg-pattern {
          position: absolute;
          top: 0;
          right: 0;
          width: 200px;
          height: 200px;
          background: radial-gradient(circle at center, rgba(255,255,255,0.03) 0%, transparent 70%);
          pointer-events: none;
        }

        .card-glow {
          position: absolute;
          top: -50%;
          left: -50%;
          width: 200%;
          height: 200%;
          opacity: 0;
          filter: blur(100px);
          transition: opacity 0.4s;
          pointer-events: none;
        }

        .module-card:hover .card-glow {
          opacity: 0.1;
        }

        .card-icon {
          width: 56px;
          height: 56px;
          border-radius: 14px;
          display: flex;
          align-items: center;
          justify-content: center;
          font-size: 26px;
          color: #fff;
          margin-bottom: 20px;
          box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
        }

        .card-content {
          position: relative;
          z-index: 1;
        }

        .card-subtitle {
          font-size: 11px;
          color: #6b7280;
          text-transform: uppercase;
          letter-spacing: 2px;
          margin-bottom: 4px;
        }

        .card-title {
          font-size: 24px;
          font-weight: 700;
          color: #fff;
          margin-bottom: 8px;
        }

        .card-description {
          font-size: 14px;
          color: #9ca3af;
          line-height: 1.6;
          margin-bottom: 16px;
        }

        .card-topics {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 16px;
        }

        .topic-tag {
          padding: 4px 10px;
          border: 1px solid;
          border-radius: 4px;
          font-size: 12px;
          background: rgba(255, 255, 255, 0.03);
        }

        .card-progress {
          margin-top: 12px;
        }

        .progress-text {
          font-size: 12px;
          color: #6b7280;
          margin-top: 4px;
          display: block;
        }

        .card-arrow {
          position: absolute;
          bottom: 28px;
          right: 28px;
          display: flex;
          align-items: center;
          gap: 8px;
          color: #6b7280;
          font-size: 13px;
          transition: all 0.3s;
          opacity: 0;
          transform: translateX(-10px);
        }

        .module-card:hover .card-arrow {
          opacity: 1;
          transform: translateX(0);
          color: #fff;
        }

        /* 浮动符号背景 */
        .floating-symbols {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          pointer-events: none;
          overflow: hidden;
          z-index: 3;
        }

        .floating-symbol {
          position: absolute;
          color: rgba(0, 212, 255, 0.15);
          font-family: 'Times New Roman', serif;
          animation: floatUp linear infinite;
          text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
        }

        @keyframes floatUp {
          0% {
            transform: translateY(100vh) rotate(0deg);
            opacity: 0;
          }
          10% { opacity: 0.15; }
          90% { opacity: 0.15; }
          100% {
            transform: translateY(-50px) rotate(20deg);
            opacity: 0;
          }
        }

        /* 内容容器 */
        .dashboard-content {
          position: relative;
          z-index: 10;
          height: 100%;
          display: flex;
          flex-direction: column;
          overflow-y: auto;
        }

        /* 响应式 */
        @media (max-width: 1200px) {
          .modules-grid {
            grid-template-columns: 1fr;
            padding: 0 40px 40px;
          }
        }

        @media (max-width: 768px) {
          .dashboard-header {
            padding: 30px 24px 20px;
          }
          .modules-grid {
            padding: 0 24px 40px;
          }
          .stats-bar {
            flex-wrap: wrap;
            gap: 20px;
          }
        }
      `}</style>

      <div className="dashboard">
        {/* 动态渐变背景 */}
        <div className="gradient-bg" />

        {/* 扫描线 */}
        <div className="scan-line" />

        {/* 粒子效果 */}
        <div className="particles">
          {Array.from({ length: 30 }).map((_, i) => (
            <div
              key={`particle-${i}`}
              className="particle"
              style={{
                left: `${Math.random() * 100}%`,
                animationDelay: `${-Math.random() * 15}s`,
                animationDuration: `${10 + Math.random() * 10}s`,
              }}
            />
          ))}
        </div>

        {/* 浮动符号背景 */}
        <div className="floating-symbols">
          {['∑', '∫', '∂', '∇', '∞', 'π', 'α', 'β', 'γ', 'θ', 'λ', '∈', '⊂', '∪', '∀', '∃', '√', '±', '×', '÷'].map((symbol, i) => (
            <div
              key={i}
              className="floating-symbol"
              style={{
                left: `${Math.random() * 100}%`,
                fontSize: `${16 + Math.random() * 20}px`,
                animationDelay: `${-Math.random() * 20}s`,
                animationDuration: `${15 + Math.random() * 15}s`,
              }}
            >
              {symbol}
            </div>
          ))}
        </div>

        {/* 内容区域 */}
        <div className="dashboard-content">

        {/* 顶部欢迎区域 */}
        <div className="dashboard-header">
          <div className="welcome-section">
            <div className="welcome-icon">
              <BulbOutlined style={{ fontSize: 26, color: '#fff' }} />
            </div>
            <div className="welcome-text">
              <h1>欢迎回来，{username}</h1>
              <p>选择一个学习模块，开始你的 AI 之旅</p>
            </div>
          </div>

          <div className="stats-bar">
            <div className="stat-item">
              <div className="stat-icon">
                <CodeOutlined />
              </div>
              <div>
                <div className="stat-value">{stats?.total_experiments ?? 0}</div>
                <div className="stat-label">完成实验</div>
              </div>
            </div>
            <div className="stat-item">
              <div className="stat-icon">
                <StarOutlined />
              </div>
              <div>
                <div className="stat-value">{stats?.total_articles ?? 0}</div>
                <div className="stat-label">阅读文章</div>
              </div>
            </div>
            <div className="stat-item">
              <div className="stat-icon">
                <RocketOutlined />
              </div>
              <div>
                <div className="stat-value">{stats?.module_count ?? 4}</div>
                <div className="stat-label">学习模块</div>
              </div>
            </div>
          </div>
        </div>

        {/* 模块卡片网格 */}
        <div className="modules-grid">
          {modules.map((module) => (
            <ModuleCard key={module.path} {...module} />
          ))}
        </div>
        </div>
      </div>
    </>
  )
}
