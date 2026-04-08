# AILab 研究与发现

## OpenMAIC 视频课堂集成

### 方案确定 (2026-04-08)

**最终方案**：直接调用 OpenMAIC 项目页面

1. **OpenMAIC 项目位置**: `/Users/libing/kk_Projects/kk_AILab/OpenMAIC`
2. **启动端口**: 3742
3. **集成方式**:
   - 知识点通过 URL 参数传递: `http://localhost:3742?topic={base64_encoded}`
   - base64 编码包含知识点标题和内容
4. **前端入口**: KnowledgeTab 中的"进入课堂"按钮

### 已删除的方案 (2026-04-07)

最初尝试在后端实现完整的多智能体课堂系统：

- `backend/app/api/classroom.py` - SSE 流式输出多智能体对话
- `backend/app/services/classroom_orchestrator.py` - 自定义编排器
- `backend/app/services/classroom_langgraph.py` - LangGraph 编排
- `backend/app/services/agent_factory.py` - AI 角色生成

**问题**：实现复杂，与 OpenMAIC 功能重复

---

## 技术问题与解决方案

### 1. Ant Design Modal CSS 选择器失效

**问题**: Modal 使用 Portal 渲染，导致 CSS 选择器无法命中

**解决**:
- 使用内联样式 `style={{ ... }}` 优先于 CSS 选择器
- Modal 的 `styles={{ popup: { root: { ... } } }}` 设置深层样式

### 2. SQLAlchemy JSON 字段变更检测

**问题**: `exp.config["key"] = value` 不会触发变更检测

**解决**: `exp.config = dict(exp.config)` 重新赋值触发检测

### 3. uvicorn --reload 触发问题

**问题**: 保存 .py 文件到 `backend/uploads/codes/` 触发重载

**解决**: uploads 目录移到 backend 外

### 4. numpy 类型 JSON 序列化

**问题**: `np.int64` 等类型无法 JSON 序列化

**解决**: 使用 `int()` 转换为 Python 原生类型

### 5. Python 3.13 datetime.utcnow() 移除

**问题**: Python 3.13 移除了 `datetime.utcnow()`

**解决**: 改用 `datetime.now(timezone.utc)`

**状态**: 仅修复了 `rl.py`，其他文件待修复

---

## 前端架构优化

### 布局系统

使用 `calc(100vh - 230px)` 解决 Ant Design Tabs 高度链路断裂问题：

```typescript
// FIXED_HEIGHT = nav(56) + 模块标题区(88) + tabbar(46) + 内容padding(40) = 230
<div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column' }}>
```

### 代码编辑器选型

| 方案 | 状态 | 说明 |
|------|------|------|
| @uiw/react-codemirror | ❌ 不兼容 | React 19 存在兼容性问题 |
| @monaco-editor/react | ✅ 使用 | 官方支持 React 19 |

---

## API 设计

### 统一响应格式

```python
{
    "code": 0,           # 0=成功，非0=失败
    "message": "success",
    "data": {...}
}
```

### SSE 流式输出

后端使用 `StreamingResponse`，前端使用原生 Fetch + ReadableStream：

```typescript
const response = await fetch('/api/knowledge/chat', {
    method: 'POST',
    body: JSON.stringify({ message, enable_search: true }),
    headers: { 'Content-Type': 'application/json' }
})

const reader = response.body.getReader()
while (true) {
    const { done, value } = await reader.read()
    if (done) break
    // 处理 SSE 事件
}
```
