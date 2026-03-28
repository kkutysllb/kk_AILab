/**
 * 知识点讲解 Tab
 * 左侧：课程大纲树（从知识库文章动态构建）
 * 右上：知识库文档内容（Markdown 渲染）
 * 右下：Q&A 对话区（流式 LLM，可将回复追加到知识库）
 */

import { useState, useRef, useEffect, useCallback } from 'react'
import {
  Tree, Empty, Button, Input, Spin, Tooltip, message, Tag,
} from 'antd'
import {
  SendOutlined, PlusCircleOutlined, LoadingOutlined,
  BookOutlined, MessageOutlined, UserOutlined, RobotOutlined,
} from '@ant-design/icons'
import type { TreeDataNode } from 'antd'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import { knowledgeApi } from '../../api'
import type { KnowledgeArticle } from '../../types'

// ── 类型定义 ──────────────────────────────────────────────────────────────────

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  streaming?: boolean  // 正在流式输出中
}

interface KnowledgeTabProps {
  module: string
  color: string
  articles: KnowledgeArticle[]
}

// ── 工具函数 ──────────────────────────────────────────────────────────────────

/** 从 file_path 提取分类目录名，去除前缀序号 */
function parsePath(filePath: string | undefined) {
  if (!filePath) return { category: 'other', categoryDisplay: '未分类' }
  const parts = filePath.split('/')
  // file_path 格式: ml/01_基础概念/01_什么是机器学习.md
  const category = parts.length >= 3 ? parts[1] : 'other'
  const categoryDisplay = category.replace(/^\d+_/, '')
  return { category, categoryDisplay }
}

/** 从知识库文章列表构建树形结构 */
function buildTreeFromArticles(articles: KnowledgeArticle[]): TreeDataNode[] {
  const groups: Record<string, { display: string; items: KnowledgeArticle[] }> = {}

  articles.forEach((article) => {
    const { category, categoryDisplay } = parsePath(article.file_path)
    if (!groups[category]) groups[category] = { display: categoryDisplay, items: [] }
    groups[category].items.push(article)
  })

  return Object.entries(groups)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([cat, { display, items }]) => ({
      title: <span style={{ fontSize: 14, fontWeight: 600, color: '#d1d5db' }}>{display}</span>,
      key: `cat-${cat}`,
      selectable: false,
      children: items
        .sort((a, b) => a.file_path.localeCompare(b.file_path))
        .map((article) => ({
          title: <span style={{ fontSize: 14, color: '#9ca3af' }}>{article.title}</span>,
          key: `article-${article.id}`,
          isLeaf: true,
        })),
    }))
}

// ── 代码块组件（带复制） ───────────────────────────────────────────────────────

function CodeBlock({ inline, className, children, ...props }: any) {
  const code = String(children).replace(/\n$/, '')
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

// ── Markdown 渲染器（共用） ────────────────────────────────────────────────────

function MarkdownRenderer({ content }: { content: string }) {
  return (
    <div className="markdown-content">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{ code: CodeBlock }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}

// ── 主组件 ────────────────────────────────────────────────────────────────────

export default function KnowledgeTab({ module, color, articles }: KnowledgeTabProps) {
  const [selectedArticleId, setSelectedArticleId] = useState<number | null>(null)
  const [articleContent, setArticleContent] = useState<string>('')
  const [loadingArticle, setLoadingArticle] = useState(false)
  const [expandedKeys, setExpandedKeys] = useState<string[]>([])

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [inputValue, setInputValue] = useState('')
  const [chatLoading, setChatLoading] = useState(false)

  const chatContainerRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const treeData = buildTreeFromArticles(articles)

  // 默认展开第一个分类
  useEffect(() => {
    if (treeData.length > 0 && expandedKeys.length === 0) {
      setExpandedKeys([treeData[0].key as string])
    }
  }, [treeData.length])

  // 在聊天容器内部滚动到底部（不影响外层页面）
  useEffect(() => {
    const container = chatContainerRef.current
    if (container) container.scrollTop = container.scrollHeight
  }, [chatMessages])

  // 选择知识点节点
  const handleSelect = async (keys: React.Key[]) => {
    if (keys.length === 0) return
    const key = keys[0] as string
    if (!key.startsWith('article-')) return

    const articleId = parseInt(key.replace('article-', ''), 10)
    if (articleId === selectedArticleId) return

    setSelectedArticleId(articleId)
    setArticleContent('')
    setChatMessages([])
    setLoadingArticle(true)

    // 中止上一次流式请求
    abortRef.current?.abort()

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

  // 发送消息
  const handleSend = useCallback(() => {
    const text = inputValue.trim()
    if (!text || chatLoading || selectedArticleId === null) return

    const userMsg: ChatMessage = { role: 'user', content: text }
    const assistantMsg: ChatMessage = { role: 'assistant', content: '', streaming: true }

    setChatMessages((prev) => [...prev, userMsg, assistantMsg])
    setInputValue('')
    setChatLoading(true)

    // 构建发送给后端的历史（不含当前刚加的 assistant 占位）
    const history = [...chatMessages, userMsg].map((m) => ({
      role: m.role,
      content: m.content,
    }))

    const ctrl = new AbortController()
    abortRef.current = ctrl

    let accumulated = ''

    knowledgeApi.chatStream(
      selectedArticleId,
      history,
      (chunk) => {
        accumulated += chunk
        setChatMessages((prev) => {
          const updated = [...prev]
          const last = updated[updated.length - 1]
          if (last?.streaming) updated[updated.length - 1] = { ...last, content: accumulated }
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

  // 追加 AI 回复到知识库
  const handleAppend = async (msg: ChatMessage, index: number) => {
    if (selectedArticleId === null) return
    // 找到该消息之前最近的用户提问
    const question = [...chatMessages]
      .slice(0, index)
      .reverse()
      .find((m) => m.role === 'user')?.content

    try {
      await knowledgeApi.appendToArticle(selectedArticleId, msg.content, question)
      message.success('已追加到知识库')
    } catch {
      message.error('追加失败')
    }
  }

  const selectedArticle = articles.find((a) => a.id === selectedArticleId)

  return (
    <div style={{ display: 'flex', gap: 16, height: '100%', minHeight: 0, overflow: 'hidden' }}>
      {/* ── 左侧课程大纲树 ── */}
      <div style={{
        width: 260, flexShrink: 0, minHeight: 0, overflow: 'auto',
        background: '#1f2937', border: '1px solid #374151',
        borderRadius: 8, padding: '16px 12px',
      }}>
        <div style={{ marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
          <BookOutlined style={{ color, fontSize: 16 }} />
          <span style={{ color: '#f9fafb', fontWeight: 600, fontSize: 15 }}>课程大纲</span>
          <Tag style={{
            marginLeft: 'auto', background: `${color}20`,
            border: `1px solid ${color}40`, color, fontSize: 11,
          }}>
            {articles.length} 篇
          </Tag>
        </div>

        {treeData.length > 0 ? (
          <Tree
            treeData={treeData}
            expandedKeys={expandedKeys}
            onExpand={(keys) => setExpandedKeys(keys as string[])}
            selectedKeys={selectedArticleId ? [`article-${selectedArticleId}`] : []}
            onSelect={handleSelect}
            style={{ background: 'transparent' }}
          />
        ) : (
          <Empty
            description={<span style={{ color: '#6b7280', fontSize: 13 }}>暂无知识文档</span>}
            image={Empty.PRESENTED_IMAGE_SIMPLE}
          />
        )}
      </div>

      {/* ── 右侧主区域 ── */}
      {selectedArticle ? (
        /* position:relative flex item → absolute 内层获得确定尺寸 */
        <div style={{ flex: 1, minWidth: 0, position: 'relative' }}>
          <div style={{
            position: 'absolute', inset: 0,
            display: 'flex', flexDirection: 'column', gap: 12,
          }}>
          {/* 文档标题栏 */}
          <div style={{
            display: 'flex', alignItems: 'center', gap: 10, flexShrink: 0,
            padding: '10px 16px', background: '#1f2937',
            border: '1px solid #374151', borderRadius: 8,
          }}>
            <BookOutlined style={{ color, fontSize: 16 }} />
            <span style={{ color: '#f9fafb', fontWeight: 600, fontSize: 16 }}>
              {selectedArticle.title}
            </span>
            {selectedArticle.tags?.map((tag) => (
              <Tag key={tag} style={{ fontSize: 12 }}>{tag}</Tag>
            ))}
          </div>

          {/* 上区：文档内容（比例 6）*/}
          <div style={{
            flex: 6, minHeight: 0, overflow: 'auto',
            background: '#1f2937', border: '1px solid #374151',
            borderRadius: 8, padding: '20px 24px',
          }}>
            {loadingArticle ? (
              <div style={{ display: 'flex', justifyContent: 'center', paddingTop: 60 }}>
                <Spin size="large" />
              </div>
            ) : (
              <MarkdownRenderer content={articleContent} />
            )}
          </div>

          {/* 下区：Q&A 对话（比例 4）*/}
          <div style={{
            flex: 4, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden',
            background: '#1f2937', border: '1px solid #374151', borderRadius: 8,
          }}>
            {/* 对话区标题 */}
            <div style={{
              padding: '10px 16px', borderBottom: '1px solid #374151',
              display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0,
            }}>
              <MessageOutlined style={{ color, fontSize: 14 }} />
              <span style={{ color: '#9ca3af', fontSize: 13 }}>与 AI 讨论这个知识点</span>
              <span style={{ marginLeft: 'auto', color: '#4b5563', fontSize: 12 }}>
                点击 <PlusCircleOutlined /> 可将 AI 回复追加到知识库
              </span>
            </div>

            {/* 消息列表 */}
            <div
              ref={chatContainerRef}
              style={{ flex: 1, overflow: 'auto', padding: '12px 16px', minHeight: 0 }}
            >
              {chatMessages.map((msg, index) => (                <div key={index} style={{
                  display: 'flex', gap: 10, marginBottom: 16,
                  flexDirection: msg.role === 'user' ? 'row-reverse' : 'row',
                  alignItems: 'flex-start',
                }}>
                  {/* 头像 */}
                  <div style={{
                    width: 32, height: 32, borderRadius: '50%', flexShrink: 0,
                    background: msg.role === 'user' ? `${color}30` : '#374151',
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                  }}>
                    {msg.role === 'user'
                      ? <UserOutlined style={{ fontSize: 14, color }} />
                      : <RobotOutlined style={{ fontSize: 14, color: '#9ca3af' }} />}
                  </div>

                  {/* 消息气泡 */}
                  <div style={{
                    maxWidth: '80%', position: 'relative',
                    background: msg.role === 'user' ? `${color}18` : '#111827',
                    border: `1px solid ${msg.role === 'user' ? `${color}30` : '#374151'}`,
                    borderRadius: msg.role === 'user' ? '12px 4px 12px 12px' : '4px 12px 12px 12px',
                    padding: '10px 14px',
                  }}>
                    {msg.streaming && !msg.content ? (
                      <LoadingOutlined style={{ color: '#6b7280' }} />
                    ) : msg.role === 'assistant' ? (
                      <MarkdownRenderer content={msg.content} />
                    ) : (
                      <span style={{ color: '#e5e7eb', fontSize: 14, lineHeight: 1.7 }}>
                        {msg.content}
                      </span>
                    )}
                    {msg.streaming && <LoadingOutlined style={{ marginLeft: 6, color: '#6b7280' }} />}

                    {/* 追加到知识库按钮（AI 消息，非流式中） */}
                    {msg.role === 'assistant' && !msg.streaming && index > 0 && (
                      <Tooltip title="追加到知识库" placement="top">
                        <Button
                          type="text"
                          size="small"
                          icon={<PlusCircleOutlined />}
                          onClick={() => handleAppend(msg, index)}
                          style={{
                            position: 'absolute', top: 4, right: 4,
                            color: '#4b5563', fontSize: 13,
                            opacity: 0.6,
                          }}
                          className="append-btn"
                        />
                      </Tooltip>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {/* 输入区 */}
            <div style={{
              padding: '12px 16px', borderTop: '1px solid #374151',
              display: 'flex', gap: 10, flexShrink: 0, alignItems: 'flex-end',
            }}>
              <Input.TextArea
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend() }
                }}
                placeholder="输入问题与 AI 讨论（Enter 发送，Shift+Enter 换行）"
                autoSize={{ minRows: 1, maxRows: 4 }}
                style={{ flex: 1, background: '#111827', border: '1px solid #374151', color: '#e5e7eb', fontSize: 14 }}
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
          </div>
        </div>
      ) : (
        /* 未选择知识点时的提示 */
        <div style={{
          flex: 1, background: '#1f2937', border: '1px solid #374151', borderRadius: 8,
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
