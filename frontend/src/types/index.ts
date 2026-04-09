export interface Experiment {
  id: number
  module: string
  name: string
  description: string
  notebook_path: string
  metrics: Record<string, number> | null
  status: 'pending' | 'running' | 'paused' | 'done' | 'failed' | 'cancelled'
  execution_mode?: string
  config?: Record<string, any>
  created_at: string
}

export interface ExperimentRunResult {
  id: number
  status: string
  metrics: Record<string, number>
  visualization: ExperimentVisualization
  model_info: Record<string, any>
  analysis_data?: {
    train_metrics: Record<string, number>
    test_metrics: Record<string, number>
    residuals: {
      train: number[]
      test: number[]
    }
    predictions: {
      train: {
        y_true: number[]
        y_pred: number[]
      }
      test: {
        y_true: number[]
        y_pred: number[]
      }
    }
  }
  // 自定义实验字段
  execution_mode?: string
  stdout?: string
  stderr?: string
  images?: string[]
  // LLM 实验字段
  response?: string
  steps?: string[]
  examples?: Array<{ input: string; output: string }>
  task_prompt?: string
  optimized_prompt?: string
  parsed_output?: Record<string, any>
}

// LLM 实验模板类型
export interface LLMExperimentTemplate {
  id: string
  name: string
  category: string
  algorithm: string
  purpose: string
  defaultParams: Record<string, any>
  difficulty: string
}

// Agent 实验模板类型
export interface AgentExperimentTemplate {
  id: string
  name: string
  category: string
  algorithm: string
  purpose: string
  environment: {
    tools?: string[]
    max_steps?: number
    memory_type?: string
    max_history?: number
    num_thoughts?: number
    max_depth?: number
    max_retries?: number
    top_k?: number
  }
  defaultParams: Record<string, any>
  difficulty: string
}

export interface ExperimentVisualization {
  type: 'regression' | 'confusion_matrix' | 'feature_importance' | 'clusters' | 'pca_scatter' | 'roc_curve' | 'learning_curve' | 'bayesian_network' | 'hmm_sequence' | 'time_series' | 'crf_sequence'
  // regression
  scatter?: [number, number][]
  fit_line?: [number, number][]
  residuals?: number[]
  // confusion_matrix
  matrix?: number[][]
  labels?: string[]
  // feature_importance
  features?: string[]
  importances?: number[]
  // clusters
  clusters?: [number, number][][]
  centers?: [number, number][]
  // pca_scatter
  explained_variance_ratio?: number[]
  n_clusters?: number
  // roc_curve
  fpr?: number[]
  tpr?: number[]
  auc?: number
  // learning_curve
  train_sizes?: number[]
  train_scores_mean?: number[]
  train_scores_std?: number[]
  test_scores_mean?: number[]
  test_scores_std?: number[]
  // bayesian_network
  structure?: string
  node_labels?: Record<string, string>
  // hmm_sequence
  observations?: number[]
  observation_labels?: string[]
  best_path?: number[]
  state_labels?: string[]
  // time_series
  trajectory?: number[]
  theoretical_mean?: number
  theoretical_std?: number
  // crf_sequence
  sequences?: Array<{
    sequence_id: number
    sentence: string
    words: Array<{
      word: string
      true_tag: string
      pred_tag: string
      correct: boolean
      position: number
    }>
    accuracy: number
  }>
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
