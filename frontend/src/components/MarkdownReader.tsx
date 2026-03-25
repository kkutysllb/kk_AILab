/**
 * Markdown 阅读器组件
 * 支持语法高亮、数学公式、代码块
 */

import React from 'react'
import ReactMarkdown from 'react-markdown'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'

interface MarkdownReaderProps {
  content: string
  className?: string
}

const MarkdownReader: React.FC<MarkdownReaderProps> = ({ content, className }) => {
  return (
    <div className={`markdown-body ${className || ''}`} style={styles.container}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          // 代码块高亮
          code({ node, inline, className, children, ...props }: any) {
            const match = /language-(\w+)/.exec(className || '')
            return !inline && match ? (
              <SyntaxHighlighter
                style={oneDark}
                language={match[1]}
                PreTag="div"
                {...props}
              >
                {String(children).replace(/\n$/, '')}
              </SyntaxHighlighter>
            ) : (
              <code className={className} {...props} style={styles.inlineCode}>
                {children}
              </code>
            )
          },
          // 链接在新窗口打开
          a({ children, href, ...props }: any) {
            return (
              <a 
                href={href} 
                target="_blank" 
                rel="noopener noreferrer"
                style={styles.link}
                {...props}
              >
                {children}
              </a>
            )
          },
          // 表格样式
          table({ children }: any) {
            return (
              <div style={styles.tableWrapper}>
                <table style={styles.table}>{children}</table>
              </div>
            )
          },
          // 图片样式
          img({ src, alt, ...props }: any) {
            return (
              <img 
                src={src} 
                alt={alt} 
                style={styles.image}
                {...props} 
              />
            )
          },
          // 标题锚点
          h1({ children, ...props }: any) {
            return <h1 style={styles.h1} {...props}>{children}</h1>
          },
          h2({ children, ...props }: any) {
            return <h2 style={styles.h2} {...props}>{children}</h2>
          },
          h3({ children, ...props }: any) {
            return <h3 style={styles.h3} {...props}>{children}</h3>
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    fontSize: 16,
    lineHeight: 1.8,
    color: '#333',
  },
  h1: {
    fontSize: 28,
    fontWeight: 600,
    margin: '32px 0 16px',
    paddingBottom: 8,
    borderBottom: '1px solid #e8e8e8',
  },
  h2: {
    fontSize: 24,
    fontWeight: 600,
    margin: '28px 0 14px',
    paddingBottom: 6,
    borderBottom: '1px solid #e8e8e8',
  },
  h3: {
    fontSize: 20,
    fontWeight: 600,
    margin: '24px 0 12px',
  },
  inlineCode: {
    background: '#f0f0f0',
    padding: '2px 6px',
    borderRadius: 4,
    fontFamily: 'monospace',
    fontSize: 14,
  },
  link: {
    color: '#1890ff',
    textDecoration: 'none',
  },
  tableWrapper: {
    overflowX: 'auto',
    margin: '16px 0',
  },
  table: {
    width: '100%',
    borderCollapse: 'collapse',
  },
  image: {
    maxWidth: '100%',
    borderRadius: 4,
    margin: '16px 0',
  },
}

export default MarkdownReader
