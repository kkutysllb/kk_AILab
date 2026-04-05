/**
 * 首页 - 与 Dashboard 风格一致的欢迎页
 */

import { useNavigate } from 'react-router-dom'
import { Button } from 'antd'
import { RocketOutlined, ArrowRightOutlined } from '@ant-design/icons'

export default function Login() {
  const navigate = useNavigate()

  return (
    <>
      <style>{`
        .landing-page {
          position: fixed;
          top: 0;
          left: 0;
          width: 100vw;
          height: 100vh;
          background: #0a0e17;
          display: flex;
          align-items: center;
          justify-content: center;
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
          0% { opacity: 0.6; transform: scale(1); }
          50% { opacity: 1; }
          100% { opacity: 0.6; transform: scale(1.1); }
        }

        /* 网格背景 */
        .landing-page::before {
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
          0% { top: 0; opacity: 0; }
          5% { opacity: 1; }
          95% { opacity: 1; }
          100% { top: 100%; opacity: 0; }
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
          90% { opacity: 1; }
          100% {
            transform: translateY(-10vh) translateX(-10px) scale(0.5);
            opacity: 0;
          }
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

        /* 内容区域 */
        .landing-content {
          position: relative;
          z-index: 10;
          text-align: center;
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 24px;
        }

        .landing-icon {
          width: 80px;
          height: 80px;
          background: linear-gradient(135deg, #00d4ff, #8a2be2);
          border-radius: 20px;
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 8px 40px rgba(0, 212, 255, 0.3);
          animation: iconPulse 3s ease-in-out infinite;
        }

        @keyframes iconPulse {
          0%, 100% { transform: scale(1); box-shadow: 0 8px 40px rgba(0, 212, 255, 0.3); }
          50% { transform: scale(1.05); box-shadow: 0 12px 50px rgba(0, 212, 255, 0.5); }
        }

        .landing-title {
          font-size: 36px;
          font-weight: 800;
          background: linear-gradient(90deg, #fff, #00d4ff);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          background-clip: text;
          letter-spacing: 2px;
        }

        .landing-subtitle {
          font-size: 16px;
          color: rgba(255, 255, 255, 0.6);
          letter-spacing: 4px;
          text-transform: uppercase;
          margin-top: 8px;
        }

        .landing-desc {
          font-size: 14px;
          color: #9ca3af;
          max-width: 400px;
          line-height: 1.8;
          margin-top: 8px;
        }

        .landing-btn {
          height: 54px !important;
          padding: 0 48px !important;
          background: linear-gradient(135deg, #00d4ff 0%, #8a2be2 100%) !important;
          border: none !important;
          border-radius: 12px !important;
          font-size: 16px !important;
          font-weight: 600 !important;
          letter-spacing: 2px;
          box-shadow: 0 8px 25px rgba(0, 212, 255, 0.35);
          margin-top: 16px;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .landing-btn:hover {
          transform: translateY(-2px);
          box-shadow: 0 12px 35px rgba(0, 212, 255, 0.5);
        }
      `}</style>

      <div className="landing-page">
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
        <div className="landing-content">
          <div className="landing-icon">
            <RocketOutlined style={{ fontSize: 40, color: '#fff' }} />
          </div>
          <div className="landing-title">KK AILab</div>
          <div className="landing-subtitle">AI Learning Lab</div>
          <div className="landing-desc">
            集理论学习、交互实验、知识沉淀于一体的 AI 教育平台<br />
            探索机器学习、深度学习、强化学习与大语言模型
          </div>
          <Button
            type="primary"
            size="large"
            className="landing-btn"
            onClick={() => navigate('/home')}
          >
            开始使用
            <ArrowRightOutlined />
          </Button>
        </div>
      </div>
    </>
  )
}
