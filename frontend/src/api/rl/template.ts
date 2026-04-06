import api from '../';
import type { ExperimentTemplate } from '../../types/ml';

export const rlTemplateApi = {
  /** 获取所有模板 */
  getTemplates: () => {
    return api.get<{ code: number; data: ExperimentTemplate[] }>('/rl/templates');
  },

  /** 获取单个模板详情 */
  getTemplate: (templateId: string) => {
    return api.get<{ code: number; data: ExperimentTemplate }>(`/rl/templates/${templateId}`);
  },

  /** 运行模板实验 */
  runTemplate: (templateId: string, params?: Record<string, any>) => {
    return api.post<{
      id: number;
      status: string;
      metrics: any;
      result: any;
    }>(`/rl/run-template/${templateId}`, params);
  },
};
