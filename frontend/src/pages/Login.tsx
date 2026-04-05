/**
 * 首页 - 炫酷科技风欢迎页
 */

import { useNavigate } from 'react-router-dom'
import { Button } from 'antd'
import { RocketOutlined, ArrowRightOutlined } from '@ant-design/icons'

export default function Login() {
  const navigate = useNavigate()

  return (
    <>
      <style>{`
        * { margin: 0; padding: 0; box-sizing: border-box; }

        .login-page {
          position: fixed;
          top: 0;
          left: 0;
          width: 100vw;
          height: 100vh;
          background: linear-gradient(135deg, #0c1929 0%, #1a2a4a 50%, #0f2847 100%);
          display: flex;
          align-items: center;
          justify-content: center;
          overflow: hidden;
        }

        .grid-bg {
          position: absolute;
          width: 200%;
          height: 200%;
          top: -50%;
          left: -50%;
          background-image:
            linear-gradient(rgba(0, 212, 255, 0.06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 212, 255, 0.06) 1px, transparent 1px),
            linear-gradient(rgba(138, 43, 226, 0.04) 1px, transparent 1px),
            linear-gradient(90deg, rgba(138, 43, 226, 0.04) 1px, transparent 1px);
          background-size: 80px 80px, 80px 80px, 40px 40px, 40px 40px;
          animation: gridMove 25s linear infinite;
        }

        @keyframes gridMove {
          0% { transform: translate(0, 0) rotate(0deg); }
          100% { transform: translate(80px, 80px) rotate(1deg); }
        }

        .light-beam {
          position: absolute;
          background: linear-gradient(to bottom, transparent, #00d4ff, transparent);
          animation: beamFall 4s linear infinite;
          opacity: 0.5;
        }

        @keyframes beamFall {
          0% { top: -200px; opacity: 0; }
          10% { opacity: 0.5; }
          90% { opacity: 0.5; }
          100% { top: 110vh; opacity: 0; }
        }

        .fragment {
          position: absolute;
          background: rgba(0, 212, 255, 0.15);
          animation: fragmentFloat linear infinite;
        }

        @keyframes fragmentFloat {
          0% { transform: translateY(-100px) translateX(0) rotate(0deg); opacity: 0; }
          10% { opacity: 0.6; }
          90% { opacity: 0.6; }
          100% { transform: translateY(110vh) translateX(100px) rotate(360deg); opacity: 0; }
        }

        .sparkle {
          position: absolute;
          width: 3px;
          height: 3px;
          background: #00d4ff;
          border-radius: 50%;
          animation: sparkleBlink ease-in-out infinite;
        }

        @keyframes sparkleBlink {
          0%, 100% { opacity: 0; transform: scale(0); }
          50% { opacity: 1; transform: scale(1); }
        }

        .geo-line {
          position: absolute;
          height: 1px;
          background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.4), transparent);
          animation: geoLineMove linear infinite;
        }

        @keyframes geoLineMove {
          0% { transform: translateX(-100vw) scaleX(0.5); opacity: 0; }
          50% { opacity: 0.6; }
          100% { transform: translateX(100vw) scaleX(1.5); opacity: 0; }
        }

        .triangle {
          position: absolute;
          width: 0;
          height: 0;
          border-left: 8px solid transparent;
          border-right: 8px solid transparent;
          border-bottom: 14px solid rgba(0, 212, 255, 0.2);
          animation: triangleFloat linear infinite;
        }

        @keyframes triangleFloat {
          0% { transform: translateY(-50px) rotate(0deg); opacity: 0; }
          10% { opacity: 0.5; }
          90% { opacity: 0.5; }
          100% { transform: translateY(105vh) rotate(180deg); opacity: 0; }
        }

        .diamond {
          position: absolute;
          width: 10px;
          height: 10px;
          background: rgba(138, 43, 226, 0.2);
          transform: rotate(45deg);
          animation: diamondFloat linear infinite;
        }

        @keyframes diamondFloat {
          0% { transform: translateY(-30px) translateX(0) rotate(45deg); opacity: 0; }
          10% { opacity: 0.4; }
          90% { opacity: 0.4; }
          100% { transform: translateY(105vh) translateX(50px) rotate(225deg); opacity: 0; }
        }

        .hexagon {
          position: absolute;
          width: 12px;
          height: 7px;
          background: rgba(0, 255, 136, 0.15);
          position: relative;
          animation: hexFloat linear infinite;
        }

        .hexagon::before, .hexagon::after {
          content: '';
          position: absolute;
          width: 0;
          border-left: 6px solid transparent;
          border-right: 6px solid transparent;
        }

        .hexagon::before { bottom: 100%; border-bottom: 4px solid rgba(0, 255, 136, 0.15); }
        .hexagon::after { top: 100%; border-top: 4px solid rgba(0, 255, 136, 0.15); }

        @keyframes hexFloat {
          0% { transform: translateY(-50px) rotate(0deg); opacity: 0; }
          10% { opacity: 0.3; }
          90% { opacity: 0.3; }
          100% { transform: translateY(105vh) rotate(120deg); opacity: 0; }
        }

        .data-stream {
          position: absolute;
          width: 1px;
          height: 80px;
          background: linear-gradient(to bottom, transparent 0%, rgba(0, 212, 255, 0.8) 20%, rgba(0, 212, 255, 0.8) 80%, transparent 100%);
          animation: dataFlow linear infinite;
        }

        @keyframes dataFlow {
          0% { transform: translateY(-100px); opacity: 0; }
          5% { opacity: 0.8; }
          95% { opacity: 0.8; }
          100% { transform: translateY(105vh); opacity: 0; }
        }

        .math-symbol {
          position: absolute !important;
          color: rgba(0, 212, 255, 0.3);
          font-family: 'Times New Roman', Georgia, serif;
          font-size: 20px;
          animation: symbolFall linear infinite;
          text-shadow: 0 0 10px rgba(0, 212, 255, 0.4);
          pointer-events: none;
          will-change: transform;
        }

        @keyframes symbolFall {
          0% { transform: translateY(0) rotate(0deg); opacity: 0; }
          2% { opacity: 0.3; }
          98% { opacity: 0.3; }
          100% { transform: translateY(100vh) rotate(30deg); opacity: 0; }
        }

        .math-formula {
          position: absolute !important;
          color: rgba(138, 43, 226, 0.25);
          font-family: 'Courier New', Consolas, monospace;
          font-size: 14px;
          animation: formulaFall linear infinite;
          text-shadow: 0 0 8px rgba(138, 43, 226, 0.3);
          white-space: nowrap;
          pointer-events: none;
          will-change: transform;
        }

        @keyframes formulaFall {
          0% { transform: translateY(0) translateX(0) rotate(0deg); opacity: 0; }
          2% { opacity: 0.25; }
          98% { opacity: 0.25; }
          100% { transform: translateY(100vh) translateX(50px) rotate(10deg); opacity: 0; }
        }

        .code-symbol {
          position: absolute !important;
          color: rgba(0, 255, 136, 0.2);
          font-family: 'Fira Code', 'Courier New', Consolas, monospace;
          font-size: 11px;
          font-weight: 500;
          animation: codeFall linear infinite;
          pointer-events: none;
          will-change: transform;
        }

        @keyframes codeFall {
          0% { transform: translateY(0) scale(1); opacity: 0; }
          2% { opacity: 0.2; }
          98% { opacity: 0.2; }
          100% { transform: translateY(100vh) scale(1.1); opacity: 0; }
        }

        .pulse-ring {
          position: absolute;
          border: 1px solid rgba(0, 212, 255, 0.3);
          border-radius: 50%;
          animation: pulseExpand ease-out infinite;
        }

        @keyframes pulseExpand {
          0% { transform: scale(0); opacity: 0.8; }
          100% { transform: scale(4); opacity: 0; }
        }

        .glow-orb {
          position: absolute;
          border-radius: 50%;
          filter: blur(80px);
          animation: orbFloat 8s ease-in-out infinite;
        }

        .glow-orb-1 { width: 400px; height: 400px; background: rgba(0, 212, 255, 0.15); top: -100px; left: -100px; }
        .glow-orb-2 { width: 300px; height: 300px; background: rgba(138, 43, 226, 0.15); bottom: -50px; right: -50px; animation-delay: -4s; }
        .glow-orb-3 { width: 200px; height: 200px; background: rgba(0, 255, 136, 0.1); top: 50%; left: 50%; transform: translate(-50%, -50%); animation-delay: -2s; }

        @keyframes orbFloat {
          0%, 100% { transform: translate(0, 0) scale(1); }
          33% { transform: translate(30px, -30px) scale(1.1); }
          66% { transform: translate(-20px, 20px) scale(0.9); }
        }

        .scan-line {
          position: absolute;
          width: 100%;
          height: 3px;
          background: linear-gradient(90deg, transparent, #00d4ff, transparent);
          animation: scanMove 4s linear infinite;
          opacity: 0.4;
        }

        @keyframes scanMove {
          0% { top: -3px; opacity: 0; }
          5% { opacity: 0.4; }
          95% { opacity: 0.4; }
          100% { top: 100vh; opacity: 0; }
        }

        .glass-card {
          position: relative;
          width: 440px;
          background: rgba(15, 35, 60, 0.6);
          backdrop-filter: blur(20px);
          -webkit-backdrop-filter: blur(20px);
          border: 1px solid rgba(255, 255, 255, 0.1);
          border-radius: 20px;
          padding: 48px;
          box-shadow: 0 25px 50px rgba(0, 0, 0, 0.4), inset 0 1px 1px rgba(255, 255, 255, 0.1);
          z-index: 10;
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 24px;
        }

        .glass-card::before {
          content: '';
          position: absolute;
          top: -1px; left: -1px; right: -1px; bottom: -1px;
          border-radius: 20px;
          padding: 1px;
          background: linear-gradient(135deg, rgba(0, 212, 255, 0.4), transparent, rgba(138, 43, 226, 0.4));
          -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          -webkit-mask-composite: xor;
          mask-composite: exclude;
          pointer-events: none;
        }

        .logo-section {
          text-align: center;
        }

        .logo-icon {
          width: 64px;
          height: 64px;
          background: linear-gradient(135deg, #00d4ff, #8a2be2);
          border-radius: 16px;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          margin-bottom: 16px;
          box-shadow: 0 10px 40px rgba(0, 212, 255, 0.3);
          animation: iconPulse 3s ease-in-out infinite;
        }

        @keyframes iconPulse {
          0%, 100% { transform: scale(1); box-shadow: 0 10px 40px rgba(0, 212, 255, 0.3); }
          50% { transform: scale(1.05); box-shadow: 0 15px 50px rgba(0, 212, 255, 0.5); }
        }

        .logo-title {
          font-size: 32px;
          font-weight: 800;
          background: linear-gradient(90deg, #fff, #00d4ff);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
          background-clip: text;
          margin-bottom: 6px;
          letter-spacing: 1px;
        }

        .logo-subtitle {
          font-size: 12px;
          color: rgba(255, 255, 255, 0.6);
          letter-spacing: 4px;
          text-transform: uppercase;
        }

        .welcome-text {
          font-size: 14px;
          color: rgba(255, 255, 255, 0.5);
          text-align: center;
          line-height: 1.8;
          max-width: 320px;
        }

        .glass-card .ant-btn-primary {
          height: 50px !important;
          padding: 0 40px !important;
          background: linear-gradient(135deg, #00d4ff 0%, #8a2be2 100%) !important;
          border: none !important;
          border-radius: 12px !important;
          font-size: 16px !important;
          font-weight: 600 !important;
          letter-spacing: 2px;
          box-shadow: 0 8px 25px rgba(0, 212, 255, 0.35);
          position: relative;
          overflow: hidden;
          display: flex;
          align-items: center;
          gap: 8px;
        }

        .glass-card .ant-btn-primary::before {
          content: '';
          position: absolute;
          top: 0;
          left: -100%;
          width: 100%;
          height: 100%;
          background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.25), transparent);
          animation: btnShine 2.5s infinite;
        }

        @keyframes btnShine {
          0% { left: -100%; }
          50%, 100% { left: 100%; }
        }

        .glass-card .ant-btn-primary:hover {
          transform: translateY(-2px);
          box-shadow: 0 12px 35px rgba(0, 212, 255, 0.5);
        }

        .glass-card .ant-btn-primary:active {
          transform: translateY(0);
        }
      `}</style>

      <div className="login-page">
        <div className="grid-bg" />

        {Array.from({ length: 8 }).map((_, i) => (
          <div key={`beam-${i}`} className="light-beam" style={{
            left: `${10 + i * 12}%`,
            width: `${1 + Math.random() * 2}px`,
            height: `${100 + Math.random() * 150}px`,
            animationDelay: `${i * 0.5}s`,
            animationDuration: `${3 + Math.random() * 3}s`
          }} />
        ))}

        {Array.from({ length: 15 }).map((_, i) => (
          <div key={`fragment-${i}`} className="fragment" style={{
            left: `${Math.random() * 100}%`,
            width: `${3 + Math.random() * 6}px`,
            height: `${3 + Math.random() * 6}px`,
            borderRadius: `${Math.random() > 0.5 ? '50%' : '2px'}`,
            animationDelay: `${Math.random() * 8}s`,
            animationDuration: `${8 + Math.random() * 8}s`
          }} />
        ))}

        {Array.from({ length: 10 }).map((_, i) => (
          <div key={`triangle-${i}`} className="triangle" style={{
            left: `${Math.random() * 100}%`,
            animationDelay: `${Math.random() * 10}s`,
            animationDuration: `${10 + Math.random() * 8}s`
          }} />
        ))}

        {Array.from({ length: 8 }).map((_, i) => (
          <div key={`diamond-${i}`} className="diamond" style={{
            left: `${Math.random() * 100}%`,
            animationDelay: `${Math.random() * 12}s`,
            animationDuration: `${12 + Math.random() * 6}s`
          }} />
        ))}

        {Array.from({ length: 6 }).map((_, i) => (
          <div key={`hex-${i}`} className="hexagon" style={{
            left: `${Math.random() * 100}%`,
            animationDelay: `${Math.random() * 15}s`,
            animationDuration: `${15 + Math.random() * 8}s`
          }} />
        ))}

        {Array.from({ length: 30 }).map((_, i) => (
          <div key={`sparkle-${i}`} className="sparkle" style={{
            left: `${Math.random() * 100}%`,
            top: `${Math.random() * 100}%`,
            animationDelay: `${Math.random() * 3}s`,
            animationDuration: `${2 + Math.random() * 2}s`
          }} />
        ))}

        {Array.from({ length: 5 }).map((_, i) => (
          <div key={`geo-${i}`} className="geo-line" style={{
            top: `${15 + i * 18}%`,
            width: `${150 + Math.random() * 200}px`,
            animationDelay: `${i * 2}s`,
            animationDuration: `${6 + Math.random() * 4}s`
          }} />
        ))}

        {Array.from({ length: 6 }).map((_, i) => (
          <div key={`data-${i}`} className="data-stream" style={{
            left: `${5 + i * 16}%`,
            animationDelay: `${Math.random() * 5}s`,
            animationDuration: `${4 + Math.random() * 3}s`
          }} />
        ))}

        {['∑', '∫', '∂', '∇', '∞', 'π', 'α', 'β', 'γ', 'θ', 'λ', 'μ', 'σ', 'φ', 'ψ', 'ω', '∈', '⊂', '∪', '∩', '∀', '∃', '√', '±', '×', '÷', '≠', '≈', '≤', '≥', '⊕', '⊗', '⊙', '∟', '∠', '⊥', '∥', '∘', '★', '☆'].map((symbol, i) => (
          <div key={`math-${i}`} className="math-symbol" style={{
            left: `${Math.random() * 95}%`,
            top: `${Math.random() * 100}%`,
            fontSize: `${16 + Math.random() * 14}px`,
            animationDelay: `${-Math.random() * 20}s`,
            animationDuration: `${12 + Math.random() * 10}s`
          }}>{symbol}</div>
        ))}

        {['E=mc²', 'f(x)=x²', 'dy/dx', '∫f(x)dx', '∑(n)', 'lim x→∞', 'sin²θ+cos²θ', '∇×E=0', 'a²+b²=c²', 'log(n)', '√2', 'πr²', 'x∈R', 'A∪B', 'P(A|B)', 'e^(iπ)', 'h(x)', 'g(z)', 'σ(x)', 'tanh(x)', 'ReLU', 'softmax', 'L2 loss', 'argmax', 'argmin', 'O(n)', 'θᵀx', 'y=wx+b', '∂L/∂w', '∇J(θ)'].map((formula, i) => (
          <div key={`formula-${i}`} className="math-formula" style={{
            left: `${Math.random() * 90}%`,
            top: `${Math.random() * 100}%`,
            fontSize: `${11 + Math.random() * 5}px`,
            animationDelay: `${-Math.random() * 25}s`,
            animationDuration: `${18 + Math.random() * 12}s`
          }}>{formula}</div>
        ))}

        {['{ }', '[ ]', '( )', '=>', '->', '!==', '===', '&&', '||', 'fn()', 'async', 'await', 'const', 'let', 'return', 'if()', 'for()', 'map()', 'reduce', 'filter', 'class', 'import', 'export', 'default', 'function', 'null', 'true', 'false', 'NaN', 'async/await', 'Promise', 'callback', 'closure', 'scope', 'heap', 'stack', 'queue', 'tree', 'graph', 'hash', 'array', 'object', 'string', 'number', 'boolean', 'void', 'any', 'never'].map((code, i) => (
          <div key={`code-${i}`} className="code-symbol" style={{
            left: `${Math.random() * 92}%`,
            top: `${Math.random() * 100}%`,
            animationDelay: `${-Math.random() * 30}s`,
            animationDuration: `${15 + Math.random() * 15}s`
          }}>{code}</div>
        ))}

        {Array.from({ length: 3 }).map((_, i) => (
          <div key={`pulse-${i}`} className="pulse-ring" style={{
            left: `${20 + i * 30}%`,
            top: `${30 + (i % 2) * 40}%`,
            width: '40px',
            height: '40px',
            animationDelay: `${i * 2}s`,
            animationDuration: '4s'
          }} />
        ))}

        <div className="glow-orb glow-orb-1" />
        <div className="glow-orb glow-orb-2" />
        <div className="glow-orb glow-orb-3" />
        <div className="scan-line" />

        <div className="glass-card">
          <div className="logo-section">
            <div className="logo-icon">
              <RocketOutlined style={{ fontSize: 32, color: '#fff' }} />
            </div>
            <div className="logo-title">[KK]AILab</div>
            <div className="logo-subtitle">AI Learning Lab</div>
          </div>

          <p className="welcome-text">
            集理论学习、交互实验、知识沉淀于一体的 AI 教育平台<br />
            探索机器学习、深度学习、强化学习与大语言模型
          </p>

          <Button
            type="primary"
            size="large"
            onClick={() => navigate('/')}
          >
            开始使用
            <ArrowRightOutlined />
          </Button>
        </div>
      </div>
    </>
  )
}
