import React from 'react';

interface CodeBlockProps {
  code: string;
  language?: string;
  maxHeight?: number;
}

const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  maxHeight = 120,
}) => {
  return (
    <pre
      style={{
        backgroundColor: '#1e1e1e',
        color: '#d4d4d4',
        padding: '12px',
        borderRadius: '6px',
        fontSize: '12px',
        lineHeight: '1.5',
        margin: 0,
        overflow: 'auto',
        maxHeight: maxHeight ? `${maxHeight}px` : 'none',
        whiteSpace: 'pre-wrap',
        wordBreak: 'break-word',
        fontFamily: 'Monaco, Menlo, "Ubuntu Mono", Consolas, monospace',
      }}
    >
      <code>{code}</code>
    </pre>
  );
};

export default CodeBlock;
