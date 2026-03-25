/**
 * 知识库 Tab
 * 展示和管理知识文档
 */

import { useState } from 'react'
import { Card, List, Input, Tag, Empty, Button, Space } from 'antd'
import { FileTextOutlined, SearchOutlined, EyeOutlined } from '@ant-design/icons'
import type { KnowledgeArticle } from '../../types'

interface KnowledgeBaseTabProps {
  module: string
  articles: KnowledgeArticle[]
  color: string
}

export default function KnowledgeBaseTab({
  module,
  articles,
  color,
}: KnowledgeBaseTabProps) {
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedTag, setSelectedTag] = useState<string>()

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

  return (
    <div>
      {/* 搜索和筛选 */}
      <Card style={{ marginBottom: 16 }}>
        <Space direction="vertical" style={{ width: '100%' }}>
          <Input
            placeholder="搜索知识文档..."
            prefix={<SearchOutlined />}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            allowClear
          />
          {allTags.length > 0 && (
            <div>
              <span style={{ marginRight: 8 }}>标签筛选:</span>
              {allTags.map((tag) => (
                <Tag
                  key={tag}
                  color={selectedTag === tag ? color : undefined}
                  style={{ cursor: 'pointer' }}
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
      {filteredArticles.length > 0 ? (
        <List
          grid={{ gutter: 16, xs: 1, sm: 2, md: 3, lg: 3 }}
          dataSource={filteredArticles}
          renderItem={(article) => (
            <List.Item>
              <Card
                hoverable
                actions={[
                  <Button type="link" icon={<EyeOutlined />}>
                    阅读
                  </Button>,
                ]}
              >
                <Card.Meta
                  avatar={
                    <FileTextOutlined
                      style={{ fontSize: 32, color }}
                    />
                  }
                  title={article.title}
                  description={
                    <div>
                      <p style={{ color: '#666', marginBottom: 8 }}>
                        {article.summary || '暂无摘要'}
                      </p>
                      <div>
                        {article.tags?.map((tag) => (
                          <Tag key={tag} size="small">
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
        <Empty description="暂无知识文档" />
      )}
    </div>
  )
}
