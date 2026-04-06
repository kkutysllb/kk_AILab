# 进度记录

## 2026-04-06

### 今日完成
- [x] 交互实验深色主题样式优化
- [x] 搜索框和标签间距调整
- [x] 卡片按钮深色背景
- [x] Modal 深色主题覆盖
- [x] 半监督学习文档 LaTeX 算法块转伪代码
- [x] AnalysisTab 删除实验功能
- [x] 运行实验消息重复问题修复
- [x] 自定义实验功能 Phase 1 完成

### Phase 1 完成功能
- [x] 后端 API: `/ml/custom-experiments` 创建自定义实验
- [x] 后端 API: `/ml/custom-experiments/{id}/status` 轮询状态
- [x] 后端 API: `/ml/upload/dataset-multi` 多格式数据集上传
- [x] 后端服务: `custom_runner.py` 异步实验执行器
- [x] 后端服务: `preprocessing.py` 数据预处理服务
- [x] 前端组件: `CustomExperimentWizard.tsx` 6步骤向导
- [x] 前端样式: `CustomExperimentWizard.css` 深色主题
- [x] 前端集成: `TemplateGallery.tsx` 添加自定义实验入口
- [x] 深色主题修复: Input/Select/TextArea 组件样式
- [x] 深色主题修复: Steps 步骤条和禁用按钮样式

### 遇到的问题
- Ant Design Modal 边框样式优先级问题（已解决）
- API 返回字段名不一致 result vs results（已修复）
- Modal Portal 渲染导致 CSS 选择器失效（通过内联样式和 ConfigProvider 解决）

### Phase 2 完成
- [x] 自定义实验结果轮询和展示（完成后显示指标、stdout、stderr）
- [!] CodeMirror 语法高亮 - 因 React 19 兼容性问题暂时禁用

### 遇到的问题
- @uiw/react-codemirror 与 React 19 存在兼容性问题（useState null error）
- 解决方案：暂时使用 TextArea，等待官方修复

### 下一步
- Phase 3: 预设实验也使用相同的结果展示页面
