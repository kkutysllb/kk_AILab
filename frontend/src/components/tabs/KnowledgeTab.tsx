/**
 * 知识点讲解 Tab
 *
 * 布局：左侧树（固定宽度可滚动）+ 右侧单列滚动区
 *   右侧：文档标题（sticky top）→ 文档正文 → 分隔线 → 对话消息 → 输入框（sticky bottom）
 *
 * 不依赖任何 height:100% 链路，用固定 calc 高度 + 单列自然流解决所有布局问题。
 */

import { useState, useRef, useEffect, useCallback } from 'react'
import { Tree, Empty, Button, Input, Spin, Tooltip, message, Tag } from 'antd'
import {
  SendOutlined, PlusCircleOutlined, LoadingOutlined,
  BookOutlined, MessageOutlined, UserOutlined, RobotOutlined,
  MenuFoldOutlined, MenuUnfoldOutlined, TeamOutlined,
} from '@ant-design/icons'
import type { TreeDataNode } from 'antd'
import ReactMarkdown from 'react-markdown'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { visit } from 'unist-util-visit'
import 'katex/dist/katex.min.css'
import { knowledgeApi } from '../../api'
import type { KnowledgeArticle } from '../../types'

// ── 常量：页面固定高度之和（nav 56 + 模块标题区 88 + tab bar 46 + 内容 padding 40）
const FIXED_HEIGHT = 230

// ── Remark 插件：转换 algorithm 算法块为代码块 ─────────────────────────────────
/**
 * 将 $$ 包裹的 LaTeX 算法块（algorithm/alorithmic）转换为代码块，
 * 避免 KaTeX 渲染失败。因为 KaTeX 不支持 algorithm 环境。
 */
function remarkAlgorithmAsCode() {
  return (tree: any) => {
    visit(tree, (node: any) => {
      if (node.type === 'math' && node.value) {
        if (node.value.includes('\\begin{algorithm') || node.value.includes('\\begin{algorithmic')) {
          node.type = 'code'
          node.className = 'language-latex'
        }
      }
    })
  }
}

// ── Markdown 去除格式工具函数 ──────────────────────────────────
function stripMarkdown(md: string): string {
  return md
    // 代码块
    .replace(/```[\s\S]*?```/g, (m) => m.replace(/```\w*\n?/g, '').trim())
    // 行内代码
    .replace(/`([^`]+)`/g, '$1')
    // 图片
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g, '$1')
    // 链接
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    // 标题标记
    .replace(/^#{1,6}\s+/gm, '')
    // 粗体/斜体
    .replace(/(\*\*|__)(.*?)\1/g, '$2')
    .replace(/(\*|_)(.*?)\1/g, '$2')
    // 删除线
    .replace(/~~(.*?)~~/g, '$1')
    // 引用块
    .replace(/^>\s?/gm, '')
    // 无序列表标记
    .replace(/^[\s]*[-*+]\s+/gm, '')
    // 有序列表标记
    .replace(/^[\s]*\d+\.\s+/gm, '')
    // 水平线
    .replace(/^---+$/gm, '')
    // HTML 标签
    .replace(/<[^>]+>/g, '')
    // LaTeX 块 $$...$$
    .replace(/\$\$[\s\S]*?\$\$/g, (m) => m.replace(/\$\$/g, '').trim())
    // LaTeX 行内 $...$
    .replace(/\$([^$]+)\$/g, '$1')
    // 多余空行合并
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

// ── 类型 ─────────────────────────────────────────────────────────────────────

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  streaming?: boolean
}

interface KnowledgeTabProps {
  module: string
  color: string
  articles: KnowledgeArticle[]
  onEnterClassroom?: (article: KnowledgeArticle) => void
}

// ── 工具函数 ──────────────────────────────────────────────────────────────────

const ZH_NAMES: Record<string, string> = {
  // 顶级目录
  math: '数学基础',
  // math 子目录
  calculus: '高等数学',
  linear_algebra: '线性代数',
  probability: '概率统计',
  information_theory: '信息论',
  functional_analysis: '泛函分析',
  optimization: '数值优化',
  graph_theory: '图论',
  analytic_geometry: '解析几何',
  matrix_decomposition: '矩阵分解',
  applications: '应用数学',
}

function stripPrefix(s: string) {
  const bare = s.replace(/^\d+_/, '')
  return ZH_NAMES[bare] ?? bare
}

// 支持两层分组：普通文档 ml/cat/file.md，数学文档 ml/math/subcat/file.md
function buildTree(articles: KnowledgeArticle[]): TreeDataNode[] {
  // top-level groups keyed by parts[1] (e.g. "01_基础概念" or "math")
  const topGroups: Record<string, {
    display: string
    items: KnowledgeArticle[]
    subGroups: Record<string, { display: string; items: KnowledgeArticle[] }>
  }> = {}

  articles.forEach((a) => {
    if (!a.file_path) return
    const parts = a.file_path.split('/')
    // parts[0]=module, parts[1]=top-cat, [parts[2]=sub-cat or file], [parts[3]=file]
    const topCat = parts.length >= 2 ? parts[1] : 'other'
    const topDisplay = stripPrefix(topCat)

    if (!topGroups[topCat]) topGroups[topCat] = { display: topDisplay, items: [], subGroups: {} }

    if (parts.length >= 4) {
      // has sub-category (e.g. math/01_calculus/file.md)
      const subCat = parts[2]
      const subDisplay = stripPrefix(subCat)
      if (!topGroups[topCat].subGroups[subCat]) {
        topGroups[topCat].subGroups[subCat] = { display: subDisplay, items: [] }
      }
      topGroups[topCat].subGroups[subCat].items.push(a)
    } else {
      topGroups[topCat].items.push(a)
    }
  })

  return Object.entries(topGroups)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([topCat, { display, items, subGroups }]) => {
      const hasSubGroups = Object.keys(subGroups).length > 0
      const leafStyle = { fontSize: 14, color: '#9ca3af' }
      const catStyle = { fontSize: 14, fontWeight: 600, color: '#d1d5db' }
      const subCatStyle = { fontSize: 13, fontWeight: 600, color: '#6b7280' }

      const directChildren = items
        .sort((a, b) => a.file_path.localeCompare(b.file_path))
        .map((a) => ({
          title: <span style={leafStyle}>{a.title}</span>,
          key: `article-${a.id}`,
          isLeaf: true,
        }))

      const subChildren = Object.entries(subGroups)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([subCat, { display: subDisplay, items: subItems }]) => ({
          title: <span style={subCatStyle}>{subDisplay}</span>,
          key: `subcat-${topCat}-${subCat}`,
          selectable: false,
          children: subItems
            .sort((a, b) => a.file_path.localeCompare(b.file_path))
            .map((a) => ({
              title: <span style={leafStyle}>{a.title}</span>,
              key: `article-${a.id}`,
              isLeaf: true,
            })),
        }))

      return {
        title: <span style={catStyle}>{display}</span>,
        key: `cat-${topCat}`,
        selectable: false,
        children: hasSubGroups ? subChildren : directChildren,
      }
    })
}

// ── 子组件 ────────────────────────────────────────────────────────────────────

function CodeBlock({ inline, className, children, ...props }: any) {
  const match = /language-(\w+)/.exec(className || '')
  const codeContent = Array.isArray(children)
    ? children.filter(c => typeof c === 'string').join('')
    : String(children)
  // 如果是带语言标识的代码块，使用语法高亮
  if (!inline && match) {
    return (
      <SyntaxHighlighter
        style={oneDark}
        language={match[1]}
        PreTag="div"
        customStyle={{
          margin: '12px 0',
          borderRadius: 8,
          border: '1px solid #374151',
        }}
        {...props}
      >
        {codeContent.replace(/\n$/, '')}
      </SyntaxHighlighter>
    )
  }
  if (inline) return <code className={className} {...props}>{children}</code>
  return (
    <pre style={{
      background: '#111827', border: '1px solid #374151', borderRadius: 8,
      padding: '12px 16px', overflow: 'auto', margin: '12px 0',
    }}>
      <code className={className} style={{ color: '#e5e7eb', fontSize: 13, lineHeight: 1.6 }}>
        {children}
      </code>
    </pre>
  )
}

// 处理 KaTeX 无法渲染的算法环境（如 algorithm, algorithmic 等）
function LatexBlock({ children, ...props }: any) {
  // 检测是否是 KaTeX 渲染失败产生的错误元素
  if (children?.props?.className === 'katex-error') {
    // 从错误元素中提取原始 LaTeX 代码
    const rawLatex = children.props.children || ''
    return (
      <pre style={{
        background: '#1e1e1e',
        border: '1px solid #374151',
        borderRadius: 8,
        padding: '16px',
        overflow: 'auto',
        margin: '16px 0',
        fontFamily: 'Consolas, Monaco, "Courier New", monospace',
        fontSize: 13,
        lineHeight: 1.6,
        color: '#d4d4d4',
        whiteSpace: 'pre-wrap',
        wordBreak: 'break-all',
      }}>
        <code>{rawLatex}</code>
      </pre>
    )
  }

  // 其他情况，正常渲染
  return <pre {...props}><code>{children}</code></pre>
}

function MD({ content }: { content: string }) {
  return (
    <div className="markdown-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, remarkAlgorithmAsCode]}
        rehypePlugins={[rehypeKatex]}
        components={{
          code: CodeBlock,
          pre: LatexBlock,
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}

// ── 主组件 ────────────────────────────────────────────────────────────────────

export default function KnowledgeTab({ color, articles, onEnterClassroom }: KnowledgeTabProps) {
  const [selectedArticleId, setSelectedArticleId] = useState<number | null>(null)
  const [articleContent, setArticleContent] = useState('')
  const [loadingArticle, setLoadingArticle] = useState(false)
  const [expandedKeys, setExpandedKeys] = useState<string[]>([])
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [inputValue, setInputValue] = useState('')
  const [chatLoading, setChatLoading] = useState(false)

  const scrollRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const treeData = buildTree(articles)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)

  // 默认展开第一个分类
  useEffect(() => {
    if (treeData.length > 0 && expandedKeys.length === 0) {
      setExpandedKeys([treeData[0].key as string])
    }
  }, [treeData.length])

  // 新消息时滚动到底部
  useEffect(() => {
    const el = scrollRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [chatMessages])

  // 组件卸载时清理流式请求
  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  const handleSelect = async (keys: React.Key[]) => {
    const key = keys[0] as string
    if (!key?.startsWith('article-')) return
    const articleId = parseInt(key.replace('article-', ''), 10)
    if (articleId === selectedArticleId) return

    abortRef.current?.abort()
    setSelectedArticleId(articleId)
    setArticleContent('')
    setChatMessages([])
    setLoadingArticle(true)

    // 切换文章时滚回顶部
    if (scrollRef.current) scrollRef.current.scrollTop = 0

    try {
      const res = await knowledgeApi.getArticleDetail(articleId)
      const data = res.data.data
      setArticleContent(data.content || '')
      setChatMessages([{
        role: 'assistant',
        content: `你好！我已阅读了「**${data.title}**」的内容。\n\n有什么问题可以问我，我们一起深入探讨这个知识点。`,
      }])
    } catch {
      message.error('加载文档失败')
    } finally {
      setLoadingArticle(false)
    }
  }

  const handleSend = useCallback(() => {
    const text = inputValue.trim()
    if (!text || chatLoading || selectedArticleId === null) return

    const userMsg: ChatMessage = { role: 'user', content: text }
    const assistantMsg: ChatMessage = { role: 'assistant', content: '', streaming: true }
    setChatMessages((prev) => [...prev, userMsg, assistantMsg])
    setInputValue('')
    setChatLoading(true)

    const history = [...chatMessages, userMsg].map((m) => ({ role: m.role, content: m.content }))
    const ctrl = new AbortController()
    abortRef.current = ctrl
    let acc = ''

    knowledgeApi.chatStream(
      selectedArticleId, history,
      (chunk) => {
        acc += chunk
        setChatMessages((prev) => {
          const updated = [...prev]
          const last = updated[updated.length - 1]
          if (last?.streaming) updated[updated.length - 1] = { ...last, content: acc }
          return updated
        })
      },
      () => {
        setChatMessages((prev) => {
          const updated = [...prev]
          const last = updated[updated.length - 1]
          if (last?.streaming) updated[updated.length - 1] = { ...last, streaming: false }
          return updated
        })
        setChatLoading(false)
        abortRef.current = null
      },
      (err) => {
        message.error(`对话失败: ${err}`)
        setChatMessages((prev) => prev.filter((m) => !m.streaming))
        setChatLoading(false)
      },
      ctrl.signal,
    )
  }, [inputValue, chatLoading, selectedArticleId, chatMessages])

  const handleAppend = async (msg: ChatMessage, index: number) => {
    if (selectedArticleId === null) return
    const question = [...chatMessages].slice(0, index).reverse().find((m) => m.role === 'user')?.content
    try {
      await knowledgeApi.appendToArticle(selectedArticleId, msg.content, question)
      message.success('已追加到知识库')
    } catch {
      message.error('追加失败')
    }
  }

  const selectedArticle = articles.find((a) => a.id === selectedArticleId)
  const containerH = `calc(100vh - ${FIXED_HEIGHT}px)`

  return (
    <div style={{ display: 'flex', gap: 16, height: containerH }}>

      {/* ── 左侧：课程大纲树（可收起）── */}
      <div style={{
        width: sidebarCollapsed ? 40 : 260,
        flexShrink: 0, height: '100%',
        transition: 'width 0.25s ease',
        position: 'relative',
        overflow: 'hidden',
        background: '#1f2937', border: '1px solid #374151', borderRadius: 8,
        boxSizing: 'border-box',
      }}>
        {/* 收起时：只显示展开按钮 */}
        {sidebarCollapsed ? (
          <div style={{
            height: '100%', display: 'flex', flexDirection: 'column',
            alignItems: 'center', paddingTop: 12, gap: 16,
          }}>
            <Tooltip title="展开大纲" placement="right">
              <Button
                type="text" size="small"
                icon={<MenuUnfoldOutlined style={{ fontSize: 16, color: '#9ca3af' }} />}
                onClick={() => setSidebarCollapsed(false)}
              />
            </Tooltip>
            {/* 竖排标题 */}
            <span style={{
              writingMode: 'vertical-rl', color: '#4b5563', fontSize: 12,
              letterSpacing: 2, userSelect: 'none',
            }}>
              课程大纲
            </span>
          </div>
        ) : (
          /* 展开时：完整内容 */
          <div style={{ height: '100%', overflow: 'auto', padding: '16px 12px' }}>
            {/* 标题栏 */}
            <div style={{ marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
              <BookOutlined style={{ color, fontSize: 16 }} />
              <span style={{ color: '#f9fafb', fontWeight: 600, fontSize: 15 }}>课程大纲</span>
              <Tag style={{
                marginLeft: 'auto', background: `${color}20`,
                border: `1px solid ${color}40`, color, fontSize: 11,
              }}>
                {articles.length} 篇
              </Tag>
              <Tooltip title="收起大纲" placement="right">
                <Button
                  type="text" size="small"
                  icon={<MenuFoldOutlined style={{ fontSize: 14, color: '#6b7280' }} />}
                  onClick={() => setSidebarCollapsed(true)}
                />
              </Tooltip>
            </div>

            {/* 树形导航 */}
            {treeData.length > 0 ? (
              <Tree
                treeData={treeData}
                expandedKeys={expandedKeys}
                onExpand={(keys) => setExpandedKeys(keys as string[])}
                selectedKeys={selectedArticleId ? [`article-${selectedArticleId}`] : []}
                onSelect={handleSelect}
                style={{ background: 'transparent' }}
                className="dark-tree"
              />
            ) : (
              <Empty
                description={<span style={{ color: '#6b7280', fontSize: 13 }}>暂无知识文档</span>}
                image={Empty.PRESENTED_IMAGE_SIMPLE}
              />
            )}
          </div>
        )}
      </div>

      {/* ── 右侧：单列滚动区 ── */}
      {selectedArticle ? (
        <div
          ref={scrollRef}
          style={{
            flex: 1, minWidth: 0, height: '100%',
            overflowY: 'auto', position: 'relative',
          }}
        >
          {/* 文档标题：sticky 顶部 */}
          <div style={{
            position: 'sticky', top: 0, zIndex: 10,
            display: 'flex', alignItems: 'center', gap: 10,
            padding: '10px 16px', marginBottom: 12,
            background: '#111827', borderBottom: '1px solid #374151',
          }}>
            <BookOutlined style={{ color, fontSize: 16 }} />
            <span style={{ color: '#f9fafb', fontWeight: 600, fontSize: 16 }}>
              {selectedArticle.title}
            </span>
            {selectedArticle.tags?.map((tag) => (
              <Tag key={tag} style={{ fontSize: 12 }}>{tag}</Tag>
            ))}
          </div>

          {/* 文档正文 */}
          <div style={{
            background: '#1f2937', border: '1px solid #374151',
            borderRadius: 8, padding: '20px 24px', marginBottom: 12,
          }}>
            {loadingArticle ? (
              <div style={{ textAlign: 'center', padding: '60px 0' }}>
                <Spin size="large" />
              </div>
            ) : (
              <MD content={articleContent} />
            )}
          </div>

          {/* 多智能体课堂入口 */}
          {selectedArticle && onEnterClassroom && (
            <div style={{
              background: 'linear-gradient(135deg, #1f2937 0%, #111827 100%)',
              border: `1px solid ${color}40`,
              borderRadius: 8, padding: '16px 20px', marginBottom: 12,
              display: 'flex', alignItems: 'center', gap: 12,
            }}>
              <div style={{ flex: 1 }}>
                <div style={{ color: '#f9fafb', fontWeight: 600, fontSize: 15, marginBottom: 4 }}>
                  多智能体互动课堂
                </div>
                <div style={{ color: '#9ca3af', fontSize: 13 }}>
                  AI教师 + AI助教 + AI同学，多智能体互动授课，支持语音、白板、测验
                </div>
              </div>
              <Button
                type="primary"
                size="large"
                icon={<TeamOutlined />}
                onClick={() => {
                  // 构造知识点提示词并传给 OpenMAIC
                  const plainContent = stripMarkdown(articleContent)
                  // 限制内容长度，避免 URL 过长（约 4000 字符安全阈值）
                  const maxContentLen = 3000
                  const truncated = plainContent.length > maxContentLen
                    ? plainContent.slice(0, maxContentLen) + '...'
                    : plainContent
                  const topic = `请基于以下知识点为我授课：\n${selectedArticle.title}\n\n${truncated}`
                  const encoded = btoa(unescape(encodeURIComponent(topic)))
                    .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
                  const openmaicUrl = `http://localhost:3742?topic=${encoded}`
                  window.open(openmaicUrl, '_blank')
                  message.success('已打开 OpenMAIC AI 课堂，知识点已填入')
                }}
                style={{ background: color, borderColor: color }}
              >
                进入课堂
              </Button>
            </div>
          )}

          {/* Q&A 区域 */}
          <div style={{
            background: '#1f2937', border: '1px solid #374151',
            borderRadius: 8, overflow: 'hidden',
          }}>
            {/* Q&A 标题 */}
            <div style={{
              padding: '10px 16px', borderBottom: '1px solid #374151',
              display: 'flex', alignItems: 'center', gap: 8,
            }}>
              <MessageOutlined style={{ color, fontSize: 14 }} />
              <span style={{ color: '#9ca3af', fontSize: 13 }}>与 AI 讨论这个知识点</span>
              <span style={{ marginLeft: 'auto', color: '#4b5563', fontSize: 12 }}>
                点击 <PlusCircleOutlined /> 可将回复追加到知识库
              </span>
            </div>

            {/* 对话消息（自然流，不限高） */}
            <div style={{ padding: '12px 16px' }}>
              {chatMessages.map((msg, index) => (
                <div key={index} style={{
                  display: 'flex', gap: 10, marginBottom: 16,
                  flexDirection: msg.role === 'user' ? 'row-reverse' : 'row',
                  alignItems: 'flex-start',
                }}>
                  <div style={{
                    width: 32, height: 32, borderRadius: '50%', flexShrink: 0,
                    background: msg.role === 'user' ? `${color}30` : '#374151',
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                  }}>
                    {msg.role === 'user'
                      ? <UserOutlined style={{ fontSize: 14, color }} />
                      : <RobotOutlined style={{ fontSize: 14, color: '#9ca3af' }} />}
                  </div>
                  <div style={{
                    maxWidth: '80%', position: 'relative',
                    background: msg.role === 'user' ? `${color}18` : '#111827',
                    border: `1px solid ${msg.role === 'user' ? `${color}30` : '#374151'}`,
                    borderRadius: msg.role === 'user' ? '12px 4px 12px 12px' : '4px 12px 12px 12px',
                    padding: '10px 14px',
                  }}>
                    {msg.streaming && !msg.content
                      ? <LoadingOutlined style={{ color: '#6b7280' }} />
                      : msg.role === 'assistant'
                        ? <MD content={msg.content} />
                        : <span style={{ color: '#e5e7eb', fontSize: 14, lineHeight: 1.7 }}>{msg.content}</span>
                    }
                    {msg.streaming && <LoadingOutlined style={{ marginLeft: 6, color: '#6b7280' }} />}
                    {msg.role === 'assistant' && !msg.streaming && index > 0 && (
                      <Tooltip title="追加到知识库" placement="top">
                        <Button
                          type="text" size="small"
                          icon={<PlusCircleOutlined />}
                          onClick={() => handleAppend(msg, index)}
                          className="append-btn"
                          style={{
                            position: 'absolute', top: 4, right: 4,
                            color: '#4b5563', fontSize: 13, opacity: 0.6,
                          }}
                        />
                      </Tooltip>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {/* 输入框：sticky 底部 */}
            <div style={{
              position: 'sticky', bottom: 0, zIndex: 10,
              padding: '12px 16px',
              borderTop: '1px solid #374151',
              background: '#1f2937',
              display: 'flex', gap: 10, alignItems: 'flex-end',
            }}>
              <Input.TextArea
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() }
                }}
                placeholder="输入问题与 AI 讨论（Enter 发送，Shift+Enter 换行）"
                autoSize={{ minRows: 1, maxRows: 4 }}
                style={{
                  flex: 1, background: '#111827',
                  border: '1px solid #374151', color: '#e5e7eb', fontSize: 14,
                }}
                disabled={chatLoading}
              />
              <Button
                type="primary"
                icon={chatLoading ? <LoadingOutlined /> : <SendOutlined />}
                onClick={handleSend}
                disabled={!inputValue.trim() || chatLoading}
                style={{ background: color, borderColor: color, flexShrink: 0 }}
              >
                发送
              </Button>
            </div>
          </div>

          {/* 底部留白，防止输入框遮住最后一条消息 */}
          <div style={{ height: 16 }} />
        </div>
      ) : (
        <div style={{
          flex: 1, height: '100%',
          background: '#1f2937', border: '1px solid #374151', borderRadius: 8,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <Empty
            image={<BookOutlined style={{ fontSize: 64, color: '#374151' }} />}
            description={
              <div style={{ textAlign: 'center' }}>
                <p style={{ color: '#6b7280', fontSize: 15, marginBottom: 8 }}>
                  从左侧选择一个知识点开始学习
                </p>
                <p style={{ color: '#4b5563', fontSize: 13 }}>
                  可阅读文档内容，并与 AI 深入讨论
                </p>
              </div>
            }
          />
        </div>
      )}
    </div>
  )
}
