/**
 * 简化版白板组件
 * 目前仅作为占位，后续可扩展完整的绘图功能
 */

export default function WhiteboardCanvas() {
  return (
    <div
      style={{
        width: '100%',
        height: '100%',
        background: '#1a2332',
        borderRadius: 8,
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        justifyContent: 'center',
        color: '#6b7280',
        border: '1px solid #374151',
      }}
    >
      <svg
        width="64"
        height="64"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        style={{ marginBottom: 12, opacity: 0.5 }}
      >
        <path d="M12 19l7-7 3 3-7 7-3-3z" />
        <path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z" />
        <path d="M2 2l7.586 7.586" />
        <circle cx="11" cy="11" r="2" />
      </svg>
      <div style={{ fontSize: 14 }}>白板功能开发中</div>
      <div style={{ fontSize: 12, marginTop: 4, opacity: 0.7 }}>
        AI 教师将在这里进行板书说明
      </div>
    </div>
  )
}
