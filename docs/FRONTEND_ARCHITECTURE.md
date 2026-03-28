# 前端架构文档

> 更新日期: 2026-03-27
> 版本: v1.0

---

## 📐 整体架构

### 技术栈

- **框架**: React 19.x + TypeScript
- **构建工具**: Vite
- **UI组件库**: Ant Design 6.x
- **状态管理**: Zustand (with persist)
- **路由**: React Router v7
- **HTTP客户端**: Axios
- **图表**: ECharts (echarts-for-react)
- **Markdown**: react-markdown + remark-gfm

---

## 🗂️ 目录结构

```
frontend/src/
├── api/                    # API客户端
│   └── index.ts           # Axios实例配置、API方法
├── components/            # 组件
│   ├── tabs/              # Tab组件
│   │   ├── KnowledgeTab.tsx       # 知识点讲解
│   │   ├── KnowledgeBaseTab.tsx   # 知识库
│   │   ├── ExperimentsTab.tsx     # 交互实验
│   │   └── AnalysisTab.tsx        # 结果分析
│   ├── ModulePage.tsx     # 统一模块页面容器
│   └── MarkdownReader.tsx # Markdown渲染器
├── pages/                 # 页面组件
│   ├── Dashboard.tsx      # 系统地图（首页）
│   ├── Login.tsx          # 登录/注册
│   ├── ml/index.tsx       # ML模块入口
│   ├── dl/index.tsx       # DL模块入口
│   ├── rl/index.tsx       # RL模块入口
│   └── llm/index.tsx      # LLM模块入口
├── stores/                # 状态管理
│   ├── authStore.ts       # 认证状态
│   └── index.ts           # 导出所有stores
├── types/                 # TypeScript类型定义
│   └── index.ts           # 全局类型
├── App.tsx                # 根组件（路由配置）
├── index.css              # 全局样式
└── main.tsx               # 入口文件
```

---

## 🎨 布局系统

### 全局布局

**根容器** (`#root` in index.css):
```css
#root {
  width: 100%;              /* 充分利用屏幕宽度 */
  max-width: 100%;
  margin: 0;
  min-height: 100svh;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
}
```

**应用布局** (App.tsx):
```
┌─────────────────────────────────────┐
│  Header (56px)                      │  ← 固定高度
├─────────────────────────────────────┤
│                                     │
│  Content (calc(100vh - 56px))      │  ← 自适应高度
│                                     │
└─────────────────────────────────────┘
```

### 模块页面布局

**ModulePage.tsx 结构**:
```
┌─────────────────────────────────────┐
│  模块标题区域                        │  ← flexShrink: 0
│  (图标 + 标题 + 标签)               │
├─────────────────────────────────────┤
│  Tab导航栏                          │  ← flexShrink: 0
├─────────────────────────────────────┤
│                                     │
│  Tab内容区域                        │  ← flex: 1, overflow: auto
│  (充分利用剩余空间)                 │
│                                     │
└─────────────────────────────────────┘
```

### Tab组件布局模式

#### 1. 知识点讲解 (KnowledgeTab)

**左右分栏布局**:
```
┌──────────┬────────────────────────┐
│          │                        │
│  导航树  │    内容区域            │
│  280px   │    flex: 1             │
│  固定    │    自适应              │
│          │                        │
└──────────┴────────────────────────┘
```

#### 2. 知识库 (KnowledgeBaseTab)

**垂直布局**:
```
┌─────────────────────────────────────┐
│  搜索栏 + 标签筛选                   │  ← flexShrink: 0
├─────────────────────────────────────┤
│                                     │
│  文档卡片网格                        │  ← flex: 1, overflow: auto
│  (响应式列数)                       │
│                                     │
└─────────────────────────────────────┘
```

#### 3. 交互实验 (ExperimentsTab)

**垂直布局**:
```
┌─────────────────────────────────────┐
│  新建实验按钮                        │  ← flexShrink: 0
├─────────────────────────────────────┤
│                                     │
│  实验卡片网格                        │  ← flex: 1, overflow: auto
│  (响应式列数)                       │
│                                     │
└─────────────────────────────────────┘
```

#### 4. 结果分析 (AnalysisTab)

**垂直布局**:
```
┌─────────────────────────────────────┐
│  实验选择器 + 操作按钮               │  ← flexShrink: 0
├─────────────────────────────────────┤
│                                     │
│  图表网格 (auto-fit)                │  ← flex: 1, overflow: auto
│  · 实验状态分布                     │
│  · 实验列表                         │
│                                     │
└─────────────────────────────────────┘
```

---

## 📱 响应式设计

### 网格系统

使用Ant Design的Grid组件，配置响应式断点：

```typescript
<List
  grid={{
    gutter: [20, 20],  // 水平和垂直间距
    xs: 1,   // <576px: 1列
    sm: 2,   // ≥576px: 2列
    md: 2,   // ≥768px: 2列
    lg: 3,   // ≥992px: 3列
    xl: 4,   // ≥1200px: 4列
    xxl: 5,  // ≥1600px: 5列
  }}
/>
```

### 自适应网格

结果分析页面使用CSS Grid的auto-fit：

```typescript
<div style={{
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))',
  gap: 20,
}}>
```

---

## 🎨 设计系统

### 颜色系统

**主题色** (Dark Mode):
```typescript
{
  colorBgContainer: '#1f2937',      // 卡片背景
  colorBgElevated: '#1f2937',       // 浮层背景
  colorBorder: '#374151',           // 边框
  colorText: '#e5e7eb',             // 主文字
  colorTextSecondary: '#9ca3af',    // 次要文字
  colorTextTertiary: '#6b7280',     // 辅助文字
  colorBgLayout: '#111827',         // 页面背景
}
```

**模块主题色**:
- ML: `#1677ff` (蓝色)
- DL: `#52c41a` (绿色)
- RL: `#fa8c16` (橙色)
- LLM: `#722ed1` (紫色)

### 字体层级

| 用途 | 字号 | 字重 | 行高 |
|------|------|------|------|
| 页面标题 | 22px | 600 | - |
| 卡片标题 | 16-17px | 600 | - |
| Tab标签 | 15px | 500 | - |
| 正文 | 14-15px | 400 | 1.6-1.8 |
| 辅助文字 | 12-13px | 400 | - |

### 图标尺寸

| 用途 | 尺寸 |
|------|------|
| Tab图标 | 16px |
| 按钮图标 | 15px |
| 装饰图标 | 40px |
| 模块图标 | 24px |

### 间距系统

| 用途 | 间距 |
|------|------|
| 页面边距 | 24px |
| 卡片间距 | 20px |
| 卡片内边距 | 24px |
| 元素间距 | 8-12px |
| 按钮高度 | 44px (large) |

---

## 🔄 状态管理

### Zustand Store

**authStore.ts**:
```typescript
interface AuthState {
  token: string | null
  user: User | null
  isAuthenticated: boolean
  login: (token: string, user: User) => void
  logout: () => void
  setUser: (user: User) => void
}

// 使用persist中间件实现持久化
export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      // ...
    }),
    {
      name: 'auth-storage',
    }
  )
)
```

---

## 🌐 API客户端

### Axios配置

**自动Token注入**:
```typescript
apiClient.interceptors.request.use((config) => {
  const token = useAuthStore.getState().token
  if (token) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})
```

**统一错误处理**:
```typescript
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      useAuthStore.getState().logout()
      window.location.href = '/login'
    }
    return Promise.reject(error)
  }
)
```

### API方法

```typescript
export const authApi = {
  register: (data) => apiClient.post('/api/auth/register', data),
  login: (data) => apiClient.post('/api/auth/login', data),
  getMe: () => apiClient.get('/api/auth/me'),
}

export const moduleApi = {
  getOverview: (module) => apiClient.get(`/api/${module}/overview`),
  getKnowledge: (module) => apiClient.get(`/api/${module}/knowledge`),
  getExperiments: (module) => apiClient.get(`/api/${module}/experiments`),
}
```

---

## 🛣️ 路由配置

### 路由结构

```typescript
<Routes>
  <Route path="/login" element={<Login />} />
  <Route path="/" element={
    <ProtectedRoute>
      <Dashboard />
    </ProtectedRoute>
  } />
  <Route path="/*" element={
    <ProtectedRoute>
      <ModuleLayout />  {/* 包含 /ml, /dl, /rl, /llm */}
    </ProtectedRoute>
  } />
</Routes>
```

### 路由保护

```typescript
function ProtectedRoute({ children }) {
  const { isAuthenticated } = useAuthStore()

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />
  }

  return <>{children}</>
}
```

---

## 🎯 性能优化

### 代码分割

- 使用React.lazy()懒加载页面组件
- 路由级别的代码分割

### 列表优化

- 使用Ant Design的虚拟滚动（大数据量时）
- 合理的分页和加载更多

### 图表优化

- ECharts按需引入
- 图表数据缓存

---

## 🔧 开发规范

### 组件命名

- 页面组件：PascalCase (Dashboard.tsx)
- 通用组件：PascalCase (ModulePage.tsx)
- Hooks：camelCase with use prefix (useAuth.ts)

### 文件组织

- 一个文件一个组件
- 相关组件放在同一目录
- 类型定义统一放在types/

### TypeScript规范

- 所有组件必须有类型定义
- Props使用interface定义
- 避免使用any类型

---

## 📦 构建配置

### Vite配置

```typescript
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
```

---

## 🚀 未来优化方向

### 短期 (Phase 2)

- [ ] 添加加载状态组件
- [ ] 实现WebSocket实时通信
- [ ] 优化移动端体验

### 中期 (Phase 3-4)

- [ ] 添加主题切换功能
- [ ] 实现国际化(i18n)
- [ ] 添加单元测试

### 长期 (Phase 5-6)

- [ ] PWA支持
- [ ] 离线模式
- [ ] 性能监控

---

*本文档持续更新中...*
