# 发现与研究

## 当前架构分析

### 现有组件
- `TemplateGallery.tsx` - 实验模板列表页
- `ExperimentCard.tsx` - 单个实验卡片
- `DetailModal.tsx` - 实验详情弹窗
- `RunDrawer.tsx` - 运行抽屉

### API 现状
- `POST /ml/run-template/{template_id}` - 运行预设模板实验
- `POST /ml/experiments` - 创建实验记录
- `POST /ml/upload/dataset` - 上传数据集
- `POST /ml/upload/script` - 上传脚本

### 数据流
1. 用户点击实验卡片 → DetailModal 展示详情
2. 用户点击"运行实验" → RunDrawer 打开
3. RunDrawer 调用 API 运行实验 → 返回结果
4. 结果展示在抽屉中

## 待研究问题

### 1. 数据集上传后如何存储？
- 存储在服务器文件系统？
- 存储在数据库？
- 存储路径配置

### 2. 自定义代码如何执行？
- 安全性考虑（沙箱？）
- 执行超时设置
- 输出捕获方式

### 3. 数据预处理选项
- 标准化/归一化
- 缺失值处理
- 特征选择
- 数据分割比例

## 参考资料
- 现有 ml_runner 实现
- 现有 pgm_runner 实现
