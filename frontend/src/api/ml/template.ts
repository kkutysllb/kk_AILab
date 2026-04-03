import api from '../';
import type { ExperimentTemplate, ExperimentResult } from '../../types/ml';

export const templateApi = {
  /** 获取所有模板 */
  getTemplates: () => {
    return api.get<{ code: number; data: ExperimentTemplate[] }>('/ml/templates');
  },

  /** 获取单个模板详情 */
  getTemplate: (templateId: string) => {
    return api.get<{ code: number; data: ExperimentTemplate }>(`/ml/templates/${templateId}`);
  },

  /** 运行模板实验 */
  runTemplate: (templateId: string, params?: Record<string, any>) => {
    return api.post<{
      experiment_id: string;
      status: string;
      results: ExperimentResult;
    }>(`/ml/run-template/${templateId}`, params);
  },
};
