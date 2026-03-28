/**
 * 知识库 Tab
 * 展示和管理知识文档
 */

import { useState } from 'react'
import { Card, List, Input, Tag, Empty, Button, Space, Modal, Spin, message } from 'antd'
import { FileTextOutlined, SearchOutlined, EyeOutlined, ClockCircleOutlined, CopyOutlined, CheckOutlined } from '@ant-design/icons'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'
import { knowledgeApi } from '../../api'
import type { KnowledgeArticle } from '../../types'

interface KnowledgeBaseTabProps {
  articles: KnowledgeArticle[]
  color: string
}

// 自定义代码块组件，带复制功能
function CodeBlock({ inline, className, children, ...props }: any) {
  const [copied, setCopied] = useState(false)
  const match = /language-(\w+)/.exec(className || '')
  const code = String(children).replace(/\n$/, '')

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

  // 代码块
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

export default function KnowledgeBaseTab({
  articles,
  color,
}: KnowledgeBaseTabProps) {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedTag, setSelectedTag] = useState<string>()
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
      {/* 搜索和筛选 */}
      <Card style={{
        marginBottom: 20,
        background: '#1f2937',
        border: '1px solid #374151',
        flexShrink: 0,
      }}>
        <Space direction="vertical" style={{ width: '100%', display: 'flex' }} size="large">
          <Input
            placeholder="搜索知识文档..."
            prefix={<SearchOutlined style={{ fontSize: 16 }} />}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            allowClear
            size="large"
            style={{ fontSize: 15 }}
          />
          {allTags.length > 0 && (
            <div>
              <span style={{
                marginRight: 12,
                color: '#9ca3af',
                fontSize: 14,
                fontWeight: 500,
              }}>
                标签筛选:
              </span>
              {allTags.map((tag) => (
                <Tag
                  key={tag}
                  color={selectedTag === tag ? color : undefined}
                  style={{
                    cursor: 'pointer',
                    fontSize: 13,
                    padding: '4px 12px',
                    marginBottom: 8,
                  }}
                  onClick={() =>
                    setSelectedTag(selectedTag === tag ? undefined : tag)
                  }
                >
                  {tag}
                </Tag>
              ))}
            </div>
          )}
        </Space>
      </Card>

      {/* 文档列表 */}
      <div style={{ flex: 1, overflow: 'auto', minHeight: 0, width: '100%' }}>
        {filteredArticles.length > 0 ? (
          <List
          grid={{
            gutter: [20, 20],
            xs: 1,
            sm: 2,
            md: 2,
            lg: 3,
            xl: 4,
            xxl: 5,
          }}
          dataSource={filteredArticles}
          renderItem={(article) => (
            <List.Item style={{ height: 'auto' }}>
              <Card
                hoverable
                style={{
                  background: '#1f2937',
                  border: '1px solid #374151',
                  display: 'flex',
                  flexDirection: 'column',
                  transition: 'all 0.3s',
                }}
                styles={{ body: { padding: '24px', flex: 1 } }}
                actions={[
                  <Button
                    key="read"
                    type="link"
                    icon={<EyeOutlined style={{ fontSize: 15 }} />}
                    style={{ fontSize: 15 }}
                    onClick={() => handleViewArticle(article)}
                  >
                    阅读
                  </Button>,
                ]}
              >
                <Card.Meta
                  avatar={
                    <FileTextOutlined
                      style={{ fontSize: 40, color }}
                    />
                  }
                  title={
                    <span style={{
                      color: '#f9fafb',
                      fontSize: 16,
                      fontWeight: 600,
                    }}>
                      {article.title}
                    </span>
                  }
                  description={
                    <div>
                      <p style={{
                        color: '#9ca3af',
                        marginBottom: 12,
                        fontSize: 14,
                        lineHeight: 1.6,
                      }}>
                        {article.summary || '暂无摘要'}
                      </p>
                      <div>
                        {article.tags?.map((tag) => (
                          <Tag key={tag} style={{ fontSize: 12, marginBottom: 4 }}>
                            {tag}
                          </Tag>
                        ))}
                      </div>
                    </div>
                  }
                />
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
                remarkPlugins={[remarkGfm, remarkMath]}
                rehypePlugins={[rehypeKatex]}
                components={{
                  code: CodeBlock,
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
