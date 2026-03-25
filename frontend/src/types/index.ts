export interface Experiment {
  id: number
  module: string
  name: string
  description: string
  notebook_path: string
  metrics: Record<string, number>
  status: 'pending' | 'running' | 'done' | 'failed'
  created_at: string
}

export interface KnowledgeArticle {
  id: number
  module: string
  title: string
  file_path: string
  tags: string[]
}

export interface ModuleOverview {
  module: string
  title: string
  sections: string[]
  topics: string[]
}
