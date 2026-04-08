# 交互实验功能增强 - 任务计划

> 状态: **大部分已完成**
> 更新日期: 2026-04-08

## 项目概述

为交互实验模块添加自定义实验功能，用户可以选择预设实验或创建自定义实验。

## 已完成 ✅

### Phase 1: 基础架构 ✅

#### API 端点 ✅
- [x] `POST /ml/custom-experiments` - 创建自定义实验
- [x] `POST /ml/upload/dataset-multi` - 支持多格式（CSV、JSON、Excel）
- [x] `GET /ml/custom-experiments/{id}/status` - 轮询实验状态
- [x] `GET /ml/experiments/{id}/results` - 获取实验结果

#### 后端服务 ✅
- [x] `custom_runner.py` - 异步实验执行器
- [x] `preprocessing.py` - 数据预处理服务

#### 前端组件 ✅
- [x] `CustomExperimentWizard.tsx` - 5步向导组件
- [x] `TemplateGallery.tsx` - 自定义实验入口卡片
- [x] 深色主题样式修复

### Phase 2: 结果展示 ✅

- [x] 自定义实验结果轮询和展示
- [x] Monaco Editor 语法高亮
- [x] stdout/stderr 输出展示
- [x] base64 图片展示

---

## 待完成

### Phase 3: 预设实验集成

- [ ] 预设实验也使用相同的结果展示页面
- [ ] 统一样式和交互体验

### Phase 4: 模板系统完善

- [ ] 模板市场 / 模板推荐
- [ ] 用户模板分享

---

## 已删除的功能

以下原计划功能已移除：

- ~~多智能体课堂系统~~ → 改用 OpenMAIC 视频课堂
- ~~Jupyter Notebook 执行模式~~ → 改用纯 Python 脚本执行
- ~~LangGraph 编排~~ → 不再需要

---

## 技术决策记录

1. **前端状态管理**: React useState + useReducer
2. **代码编辑器**: @monaco-editor/react（替代不兼容的 CodeMirror）
3. **步骤导航**: antd Steps 组件
4. **数据上传**: FormData + axios
5. **异步执行**: 后端立即返回 experiment_id，前端轮询状态
6. **代码安全**: 受限的 Python 执行环境（超时 60s）

---

*本文档历史记录见 progress.md*
