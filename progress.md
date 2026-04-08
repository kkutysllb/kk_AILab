# 进度记录

## 2026-04-08

### 视频课堂功能

**OpenMAIC 集成方案确定**：
- 直接调用 OpenMAIC 项目页面 (`http://localhost:3742?topic=...`)
- 知识点通过 base64 编码 URL 参数传递
- 入口：KnowledgeTab 中的"进入课堂"按钮

**已删除的方案**（撤回）：
- `backend/app/api/classroom.py` - 多智能体课堂 API (SSE 流式)
- `backend/app/api/openmaic_integration.py` - OpenMAIC 集成 API
- `backend/app/services/classroom_orchestrator.py` - 课堂编排器
- `backend/app/services/classroom_langgraph.py` - LangGraph 编排
- `backend/app/services/agent_factory.py` - 智能体工厂
- `frontend/src/components/classroom/` - 前端课堂组件
- 依赖移除: `httpx`, `langgraph`, `langchain-core`

---

## 2026-04-07

### RL 模块大规模完成

**后端新增文件**：
- `backend/app/services/rl_runner.py` (2263 行) - 18 个 RL 算法
- `backend/app/config/rl_templates.json` - 模板配置
- `backend/app/api/rl.py` - RL API 路由

**RL 实验模板 (rl-01 ~ rl-18)**：

| ID | 算法 | 环境 | 类型 |
|----|------|------|------|
| rl-01 | 多臂老虎机 | 自定义 | 基础 |
| rl-02 | 策略迭代 | FrozenLake 4x4 | 规划 |
| rl-03 | 价值迭代 | FrozenLake 4x4 | 规划 |
| rl-04 | Q-Learning | FrozenLake 4x4 | 表格 |
| rl-05 | SARSA | FrozenLake 4x4 | 表格 |
| rl-06 | DQN | CartPole-v1 | 深度 |
| rl-07 | Double DQN | CartPole-v1 | 深度 |
| rl-08 | Dueling DQN | CartPole-v1 | 深度 |
| rl-09 | Policy Gradient | CartPole-v1 | 策略 |
| rl-10 | Actor-Critic | CartPole-v1 | 策略 |
| rl-11 | A3C | CartPole-v1 | 策略 |
| rl-12 | PPO | CartPole-v1 | 高级 |
| rl-13 | DDPG | Pendulum-v1 | 高级 |
| rl-14 | TD3 | Pendulum-v1 | 高级 |
| rl-15 | SAC | Pendulum-v1 | 高级 |
| rl-16 | CartPole | CartPole-v1 | 环境 |
| rl-17 | Mountain Car | MountainCar-v0 | 环境 |
| rl-18 | Lunar Lander | LunarLander-v2 | 环境 |

**前端新增组件**：
- `RLTemplateGallery.tsx` - RL 模板画廊
- `RLExperimentCard.tsx` - RL 实验卡片
- `RLCustomExperimentWizard.tsx` - 自定义实验向导
- `RLAnimationPlayer.tsx` - 动画播放器

**API 统一响应格式**：
- `POST /rl/run-template` - 运行 RL 模板实验
- `GET /rl/get-result` - 获取实验结果

### DL 模块完善

- **dl-16**: VAE (变分自编码器)
- **dl-17**: U-Net (图像分割)
- **dl-18**: Siamese Network (孪生网络)
- 自适应设备选择: CUDA > MPS > CPU
- DLTemplateGallery + DLCustomExperimentWizard

### 修复的问题

- `datetime.utcnow()` → `datetime.now(timezone.utc)` (Python 3.13)
- numpy 类型 JSON 序列化 (`np.int64` → Python int)
- SQLAlchemy JSON 字段变更检测
- 前端导入路径修复

---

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
- [x] Monaco Editor 语法高亮（替代不兼容的 CodeMirror）

### 遇到的问题
- @uiw/react-codemirror 与 React 19 存在兼容性问题
- 解决方案：使用 @monaco-editor/react（官方支持 React 19）

---

## 历史记录

### 2026-04-05
- RL 知识文档 LaTeX 修复
- LLM 上下文工程文档

### 2026-04-04
- DL 混淆矩阵和 ROC 曲线可视化
- DL 训练历史可视化

### 2026-04-03
- DL experiments design 文档
- get_results 结构调整

### 2026-04-02
- 删除登录功能，改为单用户 Guest 模式
- 首页改为欢迎着陆页，`/home` 为系统地图
- API URL 从 localhost:8000 修正为 localhost:8897
