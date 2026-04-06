/**
 * 知识库 Tab
 * 展示和管理知识文档
 */

import { useState } from 'react'
import { Card, Input, Tag, Empty, Button, Modal, Spin, message } from 'antd'
import { SearchOutlined, EyeOutlined, FilterOutlined, CloseOutlined } from '@ant-design/icons'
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

function CodeBlock({ inline, className, children, ...props }: any) {
  const match = /language-(\w+)/.exec(className || '')
  if (inline) return <code className={className} {...props}>{children}</code>
  const codeContent = Array.isArray(children)
    ? children.filter(c => typeof c === 'string').join('')
    : String(children)
  if (match) {
    return (
      <SyntaxHighlighter style={oneDark} language={match[1]} PreTag="div"
        customStyle={{ margin: '12px 0', borderRadius: 8, border: '1px solid #374151' }} {...props}>
        {codeContent.replace(/\n$/, '')}
      </SyntaxHighlighter>
    )
  }
  return <pre style={{ background: '#1f2937', border: '1px solid #374151', borderRadius: 8, padding: 16, margin: '12px 0' }}>
    <code>{children}</code>
  </pre>
}

function LatexBlock({ children, ...props }: any) {
  if (children?.props?.className === 'katex-error') {
    return <pre style={{ background: '#1e1e1e', border: '1px solid #374151', borderRadius: 8, padding: 16, margin: '16px 0', fontFamily: 'Consolas, monospace', fontSize: 13, color: '#d4d4d4', whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
      <code>{children.props.children}</code>
    </pre>
  }
  return <pre {...props}><code>{children}</code></pre>
}

export default function KnowledgeBaseTab({ articles, color }: KnowledgeBaseTabProps) {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedTag, setSelectedTag] = useState<string>()
  const [filterOpen, setFilterOpen] = useState(false)
  const [viewModalOpen, setViewModalOpen] = useState(false)
  const [currentArticle, setCurrentArticle] = useState<any>(null)
  const [loadingContent, setLoadingContent] = useState(false)

  const filteredArticles = articles.filter((article) => {
    const matchesSearch = !searchQuery ||
      article.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
      (article.summary && article.summary.toLowerCase().includes(searchQuery.toLowerCase()))
    const matchesTag = !selectedTag || article.tags?.includes(selectedTag)
    return matchesSearch && matchesTag
  })

  const allTags = Array.from(new Set(articles.flatMap((a) => a.tags || [])))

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
      <div style={{ marginBottom: 16, display: 'flex', gap: 12, alignItems: 'center' }}>
        <Input
          placeholder="搜索知识文档..."
          prefix={<SearchOutlined style={{ color: '#6b7280' }} />}
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          allowClear
          style={{ flex: 1, background: '#1f2937', borderColor: '#374151', color: '#f9fafb' }}
        />
        <Button
          icon={<FilterOutlined />}
          onClick={() => setFilterOpen(!filterOpen)}
          style={{
            background: filterOpen || selectedTag ? `${color}20` : '#1f2937',
            borderColor: filterOpen || selectedTag ? color : '#374151',
            color: filterOpen || selectedTag ? color : '#9ca3af',
          }}
        >
          筛选
        </Button>
        {selectedTag && (
          <Tag
            closable
            onClose={() => setSelectedTag(undefined)}
            closeIcon={<CloseOutlined style={{ fontSize: 10 }} />}
            style={{ background: `${color}20`, borderColor: `${color}60`, color, margin: 0 }}
          >
            {selectedTag}
          </Tag>
        )}
      </div>

      {/* 标签筛选面板 */}
      {filterOpen && allTags.length > 0 && (
        <div style={{ marginBottom: 16, padding: 12, background: '#1f2937', border: '1px solid #374151', borderRadius: 8 }}>
          <div style={{ marginBottom: 8, color: '#6b7280', fontSize: 12 }}>选择标签筛选（共 {allTags.length} 个）</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {allTags.map((tag) => (
              <Tag
                key={tag}
                style={{
                  cursor: 'pointer', margin: 0,
                  background: selectedTag === tag ? `${color}30` : 'transparent',
                  borderColor: selectedTag === tag ? color : '#4b5563',
                  color: selectedTag === tag ? color : '#d1d5db',
                }}
                onClick={() => { setSelectedTag(selectedTag === tag ? undefined : tag); setFilterOpen(false) }}
              >
                {tag}
              </Tag>
            ))}
          </div>
        </div>
      )}

      {/* 文档网格 */}
      <div style={{ flex: 1, overflowX: 'hidden', width: '100%', boxSizing: 'border-box' }}>
        {filteredArticles.length > 0 ? (
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))',
            gap: 16,
            width: '100%',
            boxSizing: 'border-box',
          }}>
            {filteredArticles.map((article) => (
              <Card
                key={article.id}
                hoverable
                style={{
                  background: '#1f2937',
                  border: '1px solid #374151',
                  cursor: 'pointer',
                  minWidth: 0,
                }}
                styles={{ body: { padding: 0 } }}
                onClick={() => handleViewArticle(article)}
              >
                {/* 卡片内容区 */}
                <div style={{ padding: 16 }}>
                  <div style={{ color: '#f9fafb', fontSize: 14, fontWeight: 600, marginBottom: 8, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {article.title}
                  </div>
                  <div style={{
                    color: '#9ca3af',
                    fontSize: 12,
                    lineHeight: 1.6,
                    height: 58,
                    overflow: 'hidden',
                    display: '-webkit-box',
                    WebkitLineClamp: 3,
                    WebkitBoxOrient: 'vertical',
                    marginBottom: 12,
                  }}>
                    {article.summary && article.summary !== '---' ? article.summary : '暂无摘要'}
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {article.tags?.slice(0, 3).map((tag) => (
                      <span
                        key={tag}
                        style={{
                          fontSize: 11,
                          padding: '2px 10px',
                          borderRadius: 12,
                          background: `${color}25`,
                          border: `1px solid ${color}50`,
                          color: color,
                        }}
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </div>
                {/* 底部阅读按钮 */}
                <div style={{
                  padding: '10px 16px',
                  borderTop: '1px solid #374151',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}>
                  <span style={{ color, fontSize: 13, display: 'flex', alignItems: 'center', gap: 6 }}>
                    <EyeOutlined /> 阅读
                  </span>
                </div>
              </Card>
            ))}
          </div>
        ) : (
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: 300 }}>
            <Empty description={<span style={{ color: '#9ca3af' }}>暂无知识文档</span>} />
          </div>
        )}
      </div>

      {/* 文档详情 Modal */}
      <Modal
        title={<span style={{ color: '#f9fafb' }}>{currentArticle?.title}</span>}
        open={viewModalOpen}
        onCancel={() => setViewModalOpen(false)}
        footer={null}
        width="80%"
        style={{ top: 20 }}
        styles={{
          body: { maxHeight: 'calc(100vh - 200px)', overflow: 'auto', padding: 24, background: '#1f2937' },
          header: { background: '#1f2937', borderBottom: '1px solid #374151' },
        }}
      >
        {loadingContent ? (
          <div style={{ textAlign: 'center', padding: 60 }}><Spin size="large" /></div>
        ) : currentArticle ? (
          <div style={{ color: '#e5e7eb', fontSize: 15, lineHeight: 1.8 }}>
            {currentArticle.tags?.length > 0 && (
              <div style={{ marginBottom: 16 }}>
                {currentArticle.tags.map((tag: string) => (
                  <Tag key={tag} style={{ marginBottom: 4 }}>{tag}</Tag>
                ))}
              </div>
            )}
            <div className="markdown-content">
              <ReactMarkdown
                remarkPlugins={[remarkGfm, remarkMath, remarkAlgorithmAsCode]}
                rehypePlugins={[rehypeKatex]}
                components={{ code: CodeBlock, pre: LatexBlock }}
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
