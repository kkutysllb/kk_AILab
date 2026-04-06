/**
 * RL 强化学习页面入口
 */

import React from 'react'
import ModulePage from '../../components/ModulePage'

const MODULE = 'rl'
const COLOR = '#00ff88' // 绿色

const RLPage: React.FC = () => {
  return (
    <ModulePage
      module={MODULE}
      color={COLOR}
    />
  )
}

export default RLPage