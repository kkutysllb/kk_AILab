/**
 * RL 动画播放器
 * 用于播放 RL 实验生成的动画帧序列
 */

import React, { useRef, useEffect, useState } from 'react'
import { Button, Slider, Space } from 'antd'
import { PlayCircleOutlined, PauseCircleOutlined } from '@ant-design/icons'

interface RLAnimationPlayerProps {
  frames: string[]
  fps?: number
  title?: string
}

const RLAnimationPlayer: React.FC<RLAnimationPlayerProps> = ({
  frames,
  fps = 10,
  title
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [playing, setPlaying] = useState(false)
  const [currentFrame, setCurrentFrame] = useState(0)
  const [speed, setSpeed] = useState(1)
  const intervalRef = useRef<number | null>(null)

  useEffect(() => {
    if (playing && frames.length > 0) {
      intervalRef.current = window.setInterval(() => {
        setCurrentFrame(prev => (prev + 1) % frames.length)
      }, 1000 / (fps * speed))
    }
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [playing, fps, speed, frames.length])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || frames.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const img = new Image()
    img.onload = () => {
      canvas.width = img.width
      canvas.height = img.height
      ctx.drawImage(img, 0, 0)
    }
    img.src = `data:image/png;base64,${frames[currentFrame]}`
  }, [currentFrame, frames])

  const handlePlayPause = () => setPlaying(!playing)
  const handleSliderChange = (val: number) => setCurrentFrame(val)

  if (frames.length === 0) {
    return (
      <div style={{ background: '#111827', borderRadius: 8, padding: 16, textAlign: 'center', color: '#9ca3af' }}>
        暂无动画数据
      </div>
    )
  }

  return (
    <div style={{ background: '#111827', borderRadius: 8, padding: 16 }}>
      {title && <div style={{ color: '#9ca3af', marginBottom: 8 }}>{title}</div>}
      <canvas
        ref={canvasRef}
        style={{ width: '100%', borderRadius: 4, background: '#1f2937' }}
      />
      <div style={{ marginTop: 12 }}>
        <Slider
          min={0}
          max={frames.length - 1}
          value={currentFrame}
          onChange={handleSliderChange}
          tooltip={{ formatter: (v) => `Frame ${v! + 1}/${frames.length}` }}
        />
        <Space>
          <Button
            icon={playing ? <PauseCircleOutlined /> : <PlayCircleOutlined />}
            onClick={handlePlayPause}
            style={{ background: '#374151', borderColor: '#4b5563', color: '#d1d5db' }}
          />
          <span style={{ color: '#9ca3af' }}>{currentFrame + 1} / {frames.length}</span>
          <span style={{ color: '#6b7280', fontSize: 12 }}>速度: {speed}x</span>
        </Space>
      </div>
    </div>
  )
}

export default RLAnimationPlayer