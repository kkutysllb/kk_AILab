/**
 * RL 强化学习页面入口
 */

import React, { useState } from 'react'
import { useParams } from 'react-router-dom'
import ModulePage from '../../components/ModulePage'
import ExperimentsTab from '../../components/tabs/ExperimentsTab'
import AnalysisTab from '../../components/tabs/AnalysisTab'
import RLTemplateGallery from '../../components/rl/RLTemplateGallery'
import type { Experiment } from '../../types'

const MODULE = 'rl'
const COLOR = '#06b6d4' // 青色

const RLPage: React.FC = () => {
  const [refreshKey, setRefreshKey] = useState(0)

  const handleRefresh = () => {
    setRefreshKey(prev => prev + 1)
  }

  return (
    <ModulePage
      module={MODULE}
      color={COLOR}
      title="强化学习"
      subtitle="Reinforcement Learning"
    >
      <ExperimentsTab
        module={MODULE}
        color={COLOR}
        templateGallery={<RLTemplateGallery onRefresh={handleRefresh} />}
      />
      <AnalysisTab
        module={MODULE}
        experiments={[]}
        color={COLOR}
        onRefresh={handleRefresh}
      />
    </ModulePage>
  )
}

export default RLPage