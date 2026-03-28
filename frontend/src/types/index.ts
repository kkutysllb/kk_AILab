export interface Experiment {
  id: number
  module: string
  name: string
  description: string
  notebook_path: string
  metrics: Record<string, number>
  status: 'pending' | 'running' | 'paused' | 'done' | 'failed' | 'cancelled'
  execution_mode?: string
  config?: Record<string, any>
  created_at: string
}

export interface KnowledgeArticle {
  id: number
  module: string
  title: string
  file_path: string
  tags: string[]
  summary?: string
}

export interface ModuleOverview {
  module: string
  title: string
  sections: string[]
  topics: string[]
}
