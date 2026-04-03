import axios from '../axios';
import { ExperimentTemplate, ExperimentResult } from '../../types/ml';

export const templateApi = {
  /** 获取所有模板 */
  getTemplates: () => {
    return axios.get<ExperimentTemplate[]>('/ml/templates');
  },

  /** 获取单个模板详情 */
  getTemplate: (templateId: string) => {
    return axios.get<ExperimentTemplate>(`/ml/templates/${templateId}`);
  },

  /** 运行模板实验 */
  runTemplate: (templateId: string, params?: Record<string, any>) => {
    return axios.post<{
      experiment_id: string;
      status: string;
      results: ExperimentResult;
    }>(`/ml/run-template/${templateId}`, params);
  },
};
