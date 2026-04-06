export interface DatasetInfo {
  name: string;
  description: string;
  source: string;
  autoLoad: boolean;
  uploadRequired?: string;
  features?: string[];
}

export interface ExperimentTemplate {
  id: string;
  name: string;
  category: 'supervised' | 'unsupervised' | 'evaluation' | 'pgm' | 'basic' | 'sequence' | 'nlp' | 'generative' | 'optimization' | 'regularization' | 'segmentation' | 'metric_learning';
  subCategory: string;
  algorithm: string;
  purpose: string;
  dataset: DatasetInfo;
  defaultParams: Record<string, any>;
  difficulty: '入门' | '初级' | '中级' | '高级';
  code?: string;
}

export interface TemplateCategory {
  key: string;
  label: string;
  count: number;
}

export interface ExperimentResult {
  algorithm: string;
  [key: string]: any;
}
