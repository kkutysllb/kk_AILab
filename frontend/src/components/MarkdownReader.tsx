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
import { visit } from 'unist-util-visit'
import 'katex/dist/katex.min.css'

interface MarkdownReaderProps {
  content: string
  className?: string
}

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

// 处理 KaTeX 无法渲染的算法环境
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

const MarkdownReader: React.FC<MarkdownReaderProps> = ({ content, className }) => {
  return (
    <div className={`markdown-body ${className || ''}`} style={styles.container}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, remarkAlgorithmAsCode]}
        rehypePlugins={[rehypeKatex]}
        components={{
          // 代码块高亮
          code({ node, inline, className, children, ...props }: any) {
            const match = /language-(\w+)/.exec(className || '')
            const codeContent = Array.isArray(children)
              ? children.filter(c => typeof c === 'string').join('')
              : String(children)
            return !inline && match ? (
              <SyntaxHighlighter
                style={oneDark}
                language={match[1]}
                PreTag="div"
                {...props}
              >
                {codeContent.replace(/\n$/, '')}
              </SyntaxHighlighter>
            ) : (
              <code className={className} {...props} style={styles.inlineCode}>
                {children}
              </code>
            )
          },
          // 处理 KaTeX 无法渲染的算法块
          pre: LatexBlock,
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
