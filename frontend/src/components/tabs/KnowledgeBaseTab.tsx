/**
 * 知识库 Tab
 * 展示和管理知识文档
 */

import { useState } from 'react'
import { Card, List, Input, Tag, Empty, Button, Space, Modal, Spin, message } from 'antd'
import { FileTextOutlined, SearchOutlined, EyeOutlined, ClockCircleOutlined, CopyOutlined, CheckOutlined, FilterOutlined, CloseOutlined } from '@ant-design/icons'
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

// ── Remark 插件：转换 algorithm 算法块为代码块 ─────────────────────────────────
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

interface KnowledgeBaseTabProps {
  articles: KnowledgeArticle[]
  color: string
}

// 自定义代码块组件，带复制功能
function CodeBlock({ inline, className, children, ...props }: any) {
  const [copied, setCopied] = useState(false)
  const code = String(children).replace(/\n$/, '')
  const match = /language-(\w+)/.exec(className || '')

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      message.success('代码已复制')
      setTimeout(() => setCopied(false), 2000)
    } catch (err) {
      message.error('复制失败')
    }
  }

  // 行内代码
  if (inline) {
    return <code className={className} {...props}>{children}</code>
  }

  // 如果是带语言标识的代码块，使用语法高亮
  if (match) {
    return (
      <div style={{ position: 'relative', marginBottom: 16 }}>
        <Button
          type="text"
          size="small"
          icon={copied ? <CheckOutlined /> : <CopyOutlined />}
          onClick={handleCopy}
          style={{
            position: 'absolute',
            top: 8,
            right: 8,
            zIndex: 1,
            color: copied ? '#52c41a' : '#9ca3af',
            background: 'rgba(0, 0, 0, 0.3)',
          }}
        >
          {copied ? '已复制' : '复制'}
        </Button>
        <SyntaxHighlighter
          style={oneDark}
          language={match[1]}
          PreTag="div"
          customStyle={{
            margin: 0,
            borderRadius: 8,
            border: '1px solid #374151',
          }}
          {...props}
        >
          {code}
        </SyntaxHighlighter>
      </div>
    )
  }

  // 普通代码块
  return (
    <div style={{ position: 'relative', marginBottom: 16 }}>
      <Button
        type="text"
        size="small"
        icon={copied ? <CheckOutlined /> : <CopyOutlined />}
        onClick={handleCopy}
        style={{
          position: 'absolute',
          top: 8,
          right: 8,
          zIndex: 1,
          color: copied ? '#52c41a' : '#9ca3af',
          background: 'rgba(0, 0, 0, 0.3)',
        }}
      >
        {copied ? '已复制' : '复制'}
      </Button>
      <pre style={{
        background: '#1f2937',
        border: '1px solid #374151',
        borderRadius: 8,
        padding: 16,
        overflow: 'auto',
        margin: 0,
      }}>
        <code className={className} {...props}>
          {children}
        </code>
      </pre>
    </div>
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
  return <pre {...props}><code>{children}</code></pre>
}

export default function KnowledgeBaseTab({
  articles,
  color,
}: KnowledgeBaseTabProps) {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedTag, setSelectedTag] = useState<string>()
  const [filterOpen, setFilterOpen] = useState(false)
  const [viewModalOpen, setViewModalOpen] = useState(false)
  const [currentArticle, setCurrentArticle] = useState<any>(null)
  const [loadingContent, setLoadingContent] = useState(false)

  // 过滤文章
  const filteredArticles = articles.filter((article) => {
    const matchesSearch =
      !searchQuery ||
      article.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (article.summary &&
        article.summary.toLowerCase().includes(searchQuery.toLowerCase()))
    const matchesTag = !selectedTag || article.tags?.includes(selectedTag)
    return matchesSearch && matchesTag
  })

  // 获取所有标签
  const allTags = Array.from(
    new Set(articles.flatMap((a) => a.tags || []))
  )

  // 查看文档详情
  const handleViewArticle = async (article: KnowledgeArticle) => {
    setViewModalOpen(true)
    setLoadingContent(true)
    try {
      const response = await knowledgeApi.getArticleDetail(article.id)
      setCurrentArticle(response.data.data)
    } catch (error) {
      console.error('Failed to load article:', error)
    } finally {
      setLoadingContent(false)
    }
  }

  return (
    <div style={{ height: 'calc(100vh - 230px)', display: 'flex', flexDirection: 'column', width: '100%' }}>
      {/* 搜索栏 */}
      <div style={{ marginBottom: 12, flexShrink: 0 }}>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <Input
            placeholder="搜索知识文档..."
            prefix={<SearchOutlined style={{ fontSize: 15, color: '#6b7280' }} />}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            allowClear
            style={{ flex: 1, background: '#1f2937', borderColor: '#374151', color: '#f9fafb' }}
          />
          <Button
            icon={<FilterOutlined />}
            onClick={() => setFilterOpen((v) => !v)}
            style={{
              background: filterOpen || selectedTag ? `${color}20` : '#1f2937',
              borderColor: filterOpen || selectedTag ? color : '#374151',
              color: filterOpen || selectedTag ? color : '#9ca3af',
              flexShrink: 0,
            }}
          >
            筛选
            {selectedTag && (
              <span style={{
                marginLeft: 6, background: color, color: '#fff',
                borderRadius: 10, padding: '0 6px', fontSize: 11,
              }}>1</span>
            )}
          </Button>
          {selectedTag && (
            <Tag
              closable
              onClose={() => setSelectedTag(undefined)}
              closeIcon={<CloseOutlined style={{ fontSize: 10 }} />}
              style={{
                background: `${color}20`, borderColor: `${color}60`,
                color, flexShrink: 0, margin: 0,
              }}
            >
              {selectedTag}
            </Tag>
          )}
        </div>

        {/* 折叠标签面板 */}
        {filterOpen && allTags.length > 0 && (
          <div style={{
            marginTop: 8, padding: '12px 16px',
            background: '#1f2937', border: '1px solid #374151',
            borderRadius: 8,
          }}>
            <div style={{ marginBottom: 8, color: '#6b7280', fontSize: 12 }}>
              选择标签筛选（共 {allTags.length} 个）
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {allTags.map((tag) => (
                <Tag
                  key={tag}
                  style={{
                    cursor: 'pointer', margin: 0,
                    background: selectedTag === tag ? `${color}30` : '#374151',
                    borderColor: selectedTag === tag ? color : '#4b5563',
                    color: selectedTag === tag ? color : '#d1d5db',
                    fontSize: 12, padding: '2px 10px',
                    transition: 'all 0.15s',
                  }}
                  onClick={() => {
                    setSelectedTag(selectedTag === tag ? undefined : tag)
                    setFilterOpen(false)
                  }}
                >
                  {tag}
                </Tag>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* 文档列表 */}
      <div style={{ flex: 1, overflow: 'auto', minHeight: 0, width: '100%' }}>
        {filteredArticles.length > 0 ? (
          <List
          grid={{
            gutter: [16, 16],
            xs: 1,
            sm: 2,
            md: 3,
            lg: 4,
            xl: 5,
            xxl: 6,
          }}
          dataSource={filteredArticles}
          renderItem={(article) => (
            <List.Item style={{ height: '100%' }}>
              <Card
                hoverable
                style={{
                  background: '#1f2937',
                  border: '1px solid #374151',
                  display: 'flex',
                  flexDirection: 'column',
                  transition: 'all 0.3s',
                  height: 220,
                }}
                styles={{
                  body: { padding: '16px', flex: 1, overflow: 'hidden' },
                  actions: { background: '#1f2937', borderTop: '1px solid #374151', padding: '8px 0' },
                }}
                actions={[
                  <Button
                    key="read"
                    type="link"
                    icon={<EyeOutlined style={{ fontSize: 14 }} />}
                    style={{ fontSize: 14, color: color }}
                    onClick={() => handleViewArticle(article)}
                  >
                    阅读
                  </Button>,
                ]}
              >
                <div style={{ display: 'flex', gap: 12, height: '100%' }}>
                  <FileTextOutlined style={{ fontSize: 32, color, flexShrink: 0, marginTop: 4 }} />
                  <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column' }}>
                    <span style={{
                      color: '#f9fafb',
                      fontSize: 15,
                      fontWeight: 600,
                      marginBottom: 8,
                      display: 'block',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}>
                      {article.title}
                    </span>
                    <p style={{
                      color: '#9ca3af',
                      margin: 0,
                      fontSize: 13,
                      lineHeight: 1.5,
                      flex: 1,
                      overflow: 'hidden',
                      display: '-webkit-box',
                      WebkitLineClamp: 3,
                      WebkitBoxOrient: 'vertical',
                    }}>
                      {article.summary || '暂无摘要'}
                    </p>
                    <div style={{ marginTop: 8, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                      {article.tags?.slice(0, 3).map((tag) => (
                        <Tag
                          key={tag}
                          style={{
                            fontSize: 10,
                            margin: 0,
                            background: '#374151',
                            borderColor: '#4b5563',
                            color: '#d1d5db',
                            padding: '0 6px',
                          }}
                        >
                          {tag}
                        </Tag>
                      ))}
                      {article.tags && article.tags.length > 3 && (
                        <Tag style={{
                          fontSize: 10,
                          margin: 0,
                          background: 'transparent',
                          borderColor: '#4b5563',
                          color: '#6b7280',
                          padding: '0 6px',
                        }}>
                          +{article.tags.length - 3}
                        </Tag>
                      )}
                    </div>
                  </div>
                </div>
              </Card>
            </List.Item>
          )}
        />
      ) : (
        <Card style={{
          background: '#1f2937',
          border: '1px solid #374151',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}>
          <Empty
            description={<span style={{ fontSize: 15, color: '#9ca3af' }}>暂无知识文档</span>}
            style={{ padding: '80px 0' }}
          />
        </Card>
      )}
      </div>

      {/* 文档详情 Modal */}
      <Modal
        title={currentArticle?.title}
        open={viewModalOpen}
        onCancel={() => setViewModalOpen(false)}
        footer={null}
        width="80%"
        style={{ top: 20 }}
        styles={{
          body: {
            maxHeight: 'calc(100vh - 200px)',
            overflow: 'auto',
            padding: '24px',
            background: '#1f2937',
          },
        }}
      >
        {loadingContent ? (
          <div style={{ textAlign: 'center', padding: '60px 0' }}>
            <Spin size="large" />
          </div>
        ) : currentArticle ? (
          <div>
            {/* 文档元信息 */}
            <div style={{
              marginBottom: 24,
              paddingBottom: 16,
              borderBottom: '1px solid #374151',
            }}>
              <Space size="large">
                {currentArticle.difficulty && (
                  <Tag color={
                    currentArticle.difficulty === 'beginner' ? 'green' :
                    currentArticle.difficulty === 'intermediate' ? 'blue' : 'red'
                  }>
                    {currentArticle.difficulty === 'beginner' ? '入门' :
                     currentArticle.difficulty === 'intermediate' ? '中级' : '高级'}
                  </Tag>
                )}
                {currentArticle.category && (
                  <Tag>{currentArticle.category === 'concept' ? '概念' : '算法'}</Tag>
                )}
                {currentArticle.reading_time && (
                  <span style={{ color: '#9ca3af', fontSize: 14 }}>
                    <ClockCircleOutlined /> {currentArticle.reading_time} 分钟阅读
                  </span>
                )}
                {currentArticle.view_count !== undefined && (
                  <span style={{ color: '#9ca3af', fontSize: 14 }}>
                    <EyeOutlined /> {currentArticle.view_count} 次浏览
                  </span>
                )}
              </Space>
              {currentArticle.tags && currentArticle.tags.length > 0 && (
                <div style={{ marginTop: 12 }}>
                  {currentArticle.tags.map((tag: string) => (
                    <Tag key={tag} style={{ marginBottom: 4 }}>{tag}</Tag>
                  ))}
                </div>
              )}
            </div>

            {/* Markdown 内容 */}
            <div style={{
              color: '#e5e7eb',
              fontSize: 15,
              lineHeight: 1.8,
            }} className="markdown-content">
              <ReactMarkdown
                remarkPlugins={[remarkGfm, remarkMath, remarkAlgorithmAsCode]}
                rehypePlugins={[rehypeKatex]}
                components={{
                  code: CodeBlock,
                  pre: LatexBlock,
                }}
              >
                {currentArticle.content || ''}
              </ReactMarkdown>
            </div>
          </div>
        ) : null}
      </Modal>
    </div>
  )
}
