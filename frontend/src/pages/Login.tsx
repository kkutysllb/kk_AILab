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
          background: radial-gradient(ellipse at bottom, #0a0e17 0%, #050710 50%, #020408 100%);
          display: flex;
          align-items: center;
          justify-content: center;
          overflow: hidden;
        }

        /* 深邃星空背景 */
        .starfield {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          pointer-events: none;
          z-index: 0;
        }

        .star {
          position: absolute;
          background: white;
          border-radius: 50%;
          animation: twinkle var(--twinkle-duration) ease-in-out infinite;
        }

        .star.bright {
          box-shadow: 
            0 0 10px 3px rgba(255, 255, 255, 1),
            0 0 20px 6px rgba(0, 212, 255, 0.5),
            0 0 30px 10px rgba(0, 212, 255, 0.2);
          animation: twinkleBright var(--twinkle-duration) ease-in-out infinite;
        }

        .star.medium {
          box-shadow: 
            0 0 6px 2px rgba(255, 255, 255, 0.9),
            0 0 12px 4px rgba(138, 43, 226, 0.4),
            0 0 20px 6px rgba(138, 43, 226, 0.15);
          animation: twinkleMedium var(--twinkle-duration) ease-in-out infinite;
        }

        .star.dim {
          box-shadow: 
            0 0 4px 1px rgba(255, 255, 255, 0.7),
            0 0 8px 2px rgba(236, 72, 153, 0.2);
          animation: twinkleDim var(--twinkle-duration) ease-in-out infinite;
        }

        @keyframes twinkle {
          0%, 100% { opacity: var(--min-opacity); transform: scale(0.7); }
          50% { opacity: var(--max-opacity); transform: scale(1.3); }
        }

        @keyframes twinkleBright {
          0%, 100% { 
            opacity: var(--min-opacity); 
            transform: scale(0.6);
            box-shadow: 
              0 0 10px 3px rgba(255, 255, 255, 0.6),
              0 0 20px 6px rgba(0, 212, 255, 0.3),
              0 0 30px 10px rgba(0, 212, 255, 0.1);
          }
          50% { 
            opacity: var(--max-opacity); 
            transform: scale(1.4);
            box-shadow: 
              0 0 15px 5px rgba(255, 255, 255, 1),
              0 0 30px 10px rgba(0, 212, 255, 0.7),
              0 0 50px 15px rgba(0, 212, 255, 0.3);
          }
        }

        @keyframes twinkleMedium {
          0%, 100% { 
            opacity: var(--min-opacity); 
            transform: scale(0.7);
            box-shadow: 
              0 0 6px 2px rgba(255, 255, 255, 0.5),
              0 0 12px 4px rgba(138, 43, 226, 0.2),
              0 0 20px 6px rgba(138, 43, 226, 0.05);
          }
          50% { 
            opacity: var(--max-opacity); 
            transform: scale(1.3);
            box-shadow: 
              0 0 10px 3px rgba(255, 255, 255, 0.9),
              0 0 20px 6px rgba(138, 43, 226, 0.5),
              0 0 30px 10px rgba(138, 43, 226, 0.2);
          }
        }

        @keyframes twinkleDim {
          0%, 100% { 
            opacity: var(--min-opacity); 
            transform: scale(0.8);
            box-shadow: 
              0 0 4px 1px rgba(255, 255, 255, 0.4),
              0 0 8px 2px rgba(236, 72, 153, 0.1);
          }
          50% { 
            opacity: var(--max-opacity); 
            transform: scale(1.2);
            box-shadow: 
              0 0 6px 2px rgba(255, 255, 255, 0.7),
              0 0 12px 4px rgba(236, 72, 153, 0.3);
          }
        }

        /* 星云效果 */
        .nebula {
          position: absolute;
          border-radius: 50%;
          filter: blur(80px);
          opacity: 0.4;
          animation: nebulaFloat 20s ease-in-out infinite alternate;
        }

        .nebula-1 {
          width: 600px;
          height: 600px;
          background: radial-gradient(circle, rgba(138, 43, 226, 0.4) 0%, transparent 70%);
          top: -10%;
          right: -5%;
          animation-delay: 0s;
        }

        .nebula-2 {
          width: 500px;
          height: 500px;
          background: radial-gradient(circle, rgba(0, 212, 255, 0.3) 0%, transparent 70%);
          bottom: -15%;
          left: -10%;
          animation-delay: -7s;
        }

        .nebula-3 {
          width: 400px;
          height: 400px;
          background: radial-gradient(circle, rgba(236, 72, 153, 0.25) 0%, transparent 70%);
          top: 40%;
          left: 30%;
          animation-delay: -14s;
        }

        @keyframes nebulaFloat {
          0% { transform: translate(0, 0) scale(1); opacity: 0.3; }
          50% { transform: translate(30px, -20px) scale(1.1); opacity: 0.5; }
          100% { transform: translate(-20px, 30px) scale(0.95); opacity: 0.35; }
        }

        /* 流星效果 */
        .meteor {
          position: absolute;
          width: 100px;
          height: 2px;
          background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.8), rgba(0, 212, 255, 0.6));
          transform: rotate(-45deg);
          animation: meteorFall linear infinite;
          opacity: 0;
        }

        .meteor::after {
          content: '';
          position: absolute;
          right: 0;
          top: -2px;
          width: 6px;
          height: 6px;
          background: radial-gradient(circle, rgba(255, 255, 255, 1), transparent);
          border-radius: 50%;
          box-shadow: 0 0 10px 2px rgba(0, 212, 255, 0.8);
        }

        @keyframes meteorFall {
          0% {
            transform: translateX(-100px) translateY(-100px) rotate(-45deg);
            opacity: 0;
          }
          10% { opacity: 1; }
          90% { opacity: 1; }
          100% {
            transform: translateX(100vw) translateY(100vh) rotate(-45deg);
            opacity: 0;
          }
        }

        /* 银河光带 */
        .milky-way {
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background: 
            linear-gradient(135deg, 
              transparent 0%, 
              rgba(138, 43, 226, 0.05) 25%,
              rgba(0, 212, 255, 0.08) 50%,
              rgba(236, 72, 153, 0.05) 75%,
              transparent 100%);
          transform: skewY(-5deg);
          pointer-events: none;
          z-index: 1;
        }

        /* 网格背景 - 更淡 */
        .landing-page::before {
          content: '';
          position: absolute;
          top: 0;
          left: 0;
          right: 0;
          bottom: 0;
          background-image:
            linear-gradient(rgba(0, 212, 255, 0.015) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 212, 255, 0.015) 1px, transparent 1px);
          background-size: 80px 80px;
          pointer-events: none;
          z-index: 1;
        }

        /* 扫描线动画 - 已移除 */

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
          color: rgba(0, 212, 255, 0.12);
          font-family: 'Times New Roman', serif;
          animation: floatUp linear infinite;
          text-shadow: 0 0 30px rgba(0, 212, 255, 0.4);
        }

        @keyframes floatUp {
          0% {
            transform: translateY(100vh) rotate(0deg);
            opacity: 0;
          }
          10% { opacity: 0.12; }
          90% { opacity: 0.12; }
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
          width: 90px;
          height: 90px;
          background: linear-gradient(135deg, #00d4ff, #8a2be2, #ec4899);
          border-radius: 24px;
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 
            0 8px 40px rgba(0, 212, 255, 0.4),
            0 0 60px rgba(138, 43, 226, 0.2),
            inset 0 1px 0 rgba(255, 255, 255, 0.2);
          animation: iconPulse 4s ease-in-out infinite;
          position: relative;
          overflow: hidden;
        }

        .landing-icon::before {
          content: '';
          position: absolute;
          top: -50%;
          left: -50%;
          width: 200%;
          height: 200%;
          background: linear-gradient(
            45deg,
            transparent 30%,
            rgba(255, 255, 255, 0.1) 50%,
            transparent 70%
          );
          animation: shimmer 3s linear infinite;
        }

        @keyframes shimmer {
          0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
          100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
        }

        @keyframes iconPulse {
          0%, 100% { 
            transform: scale(1); 
            box-shadow: 
              0 8px 40px rgba(0, 212, 255, 0.4),
              0 0 60px rgba(138, 43, 226, 0.2);
          }
          50% { 
            transform: scale(1.05); 
            box-shadow: 
              0 12px 50px rgba(0, 212, 255, 0.6),
              0 0 80px rgba(138, 43, 226, 0.3);
          }
        }

        .landing-title {
          font-size: 42px;
          font-weight: 800;
          background: linear-gradient(90deg, #fff 0%, #00d4ff 25%, #8a2be2 50%, #ec4899 75%, #fff 100%);
          background-size: 200% auto;
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          background-clip: text;
          letter-spacing: 3px;
          animation: titleShine 5s linear infinite;
          text-shadow: 0 0 40px rgba(0, 212, 255, 0.3);
        }

        @keyframes titleShine {
          0% { background-position: 200% center; }
          100% { background-position: -200% center; }
        }

        .landing-subtitle {
          font-size: 14px;
          color: rgba(0, 212, 255, 0.7);
          letter-spacing: 6px;
          text-transform: uppercase;
          margin-top: 12px;
          text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
        }

        .landing-desc {
          font-size: 14px;
          color: rgba(156, 163, 175, 0.8);
          max-width: 420px;
          line-height: 1.8;
          margin-top: 16px;
          text-shadow: 0 2px 10px rgba(0, 0, 0, 0.5);
        }

        .landing-btn {
          height: 56px !important;
          padding: 0 52px !important;
          background: linear-gradient(135deg, #00d4ff 0%, #8a2be2 50%, #ec4899 100%) !important;
          background-size: 200% 200% !important;
          border: none !important;
          border-radius: 28px !important;
          font-size: 16px !important;
          font-weight: 600 !important;
          letter-spacing: 3px;
          box-shadow: 
            0 8px 30px rgba(0, 212, 255, 0.4),
            0 0 40px rgba(138, 43, 226, 0.2);
          margin-top: 24px;
          display: flex;
          align-items: center;
          gap: 10px;
          animation: btnGradient 4s ease infinite;
          position: relative;
          overflow: hidden;
        }

        @keyframes btnGradient {
          0%, 100% { background-position: 0% 50%; }
          50% { background-position: 100% 50%; }
        }

        .landing-btn::before {
          content: '';
          position: absolute;
          top: 0;
          left: -100%;
          width: 100%;
          height: 100%;
          background: linear-gradient(
            90deg,
            transparent,
            rgba(255, 255, 255, 0.2),
            transparent
          );
          transition: left 0.5s;
        }

        .landing-btn:hover {
          transform: translateY(-3px);
          box-shadow: 
            0 15px 40px rgba(0, 212, 255, 0.5),
            0 0 60px rgba(138, 43, 226, 0.3);
        }

        .landing-btn:hover::before {
          left: 100%;
        }
      `}</style>

      <div className="landing-page">
        {/* 深邃星空背景 */}
        <div className="starfield">
          {/* 多层星星 - 明亮的大星星 */}
          {Array.from({ length: 50 }).map((_, i) => (
            <div
              key={`star-bright-${i}`}
              className="star bright"
              style={{
                left: `${Math.random() * 100}%`,
                top: `${Math.random() * 100}%`,
                width: `${2 + Math.random() * 2}px`,
                height: `${2 + Math.random() * 2}px`,
                '--twinkle-duration': `${1.5 + Math.random() * 2}s`,
                '--min-opacity': 0.2,
                '--max-opacity': 1,
              } as React.CSSProperties}
            />
          ))}
          {/* 中等亮度的星星 */}
          {Array.from({ length: 80 }).map((_, i) => (
            <div
              key={`star-medium-${i}`}
              className="star medium"
              style={{
                left: `${Math.random() * 100}%`,
                top: `${Math.random() * 100}%`,
                width: `${1 + Math.random() * 1.5}px`,
                height: `${1 + Math.random() * 1.5}px`,
                '--twinkle-duration': `${2 + Math.random() * 3}s`,
                '--min-opacity': 0.15,
                '--max-opacity': 0.9,
              } as React.CSSProperties}
            />
          ))}
          {/* 暗淡的星星 */}
          {Array.from({ length: 120 }).map((_, i) => (
            <div
              key={`star-dim-${i}`}
              className="star dim"
              style={{
                left: `${Math.random() * 100}%`,
                top: `${Math.random() * 100}%`,
                width: `${0.5 + Math.random() * 1}px`,
                height: `${0.5 + Math.random() * 1}px`,
                '--twinkle-duration': `${2.5 + Math.random() * 4}s`,
                '--min-opacity': 0.1,
                '--max-opacity': 0.7,
              } as React.CSSProperties}
            />
          ))}
        </div>

        {/* 星云效果 */}
        <div className="nebula nebula-1" />
        <div className="nebula nebula-2" />
        <div className="nebula nebula-3" />

        {/* 流星效果 */}
        {Array.from({ length: 5 }).map((_, i) => (
          <div
            key={`meteor-${i}`}
            className="meteor"
            style={{
              top: `${Math.random() * 50}%`,
              left: `${Math.random() * 50}%`,
              animationDelay: `${i * 3 + Math.random() * 5}s`,
              animationDuration: `${2 + Math.random() * 2}s`,
            }}
          />
        ))}

        {/* 银河光带 */}
        <div className="milky-way" />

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
