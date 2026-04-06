import React from 'react';

interface CodeBlockProps {
  code: string;
  language?: string;
  maxHeight?: number;
}

const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  maxHeight,
}) => {
  return (
    <pre
      className="ml-code-block"
      style={{
        background: '#1e1e1e',
        color: '#d4d4d4',
        padding: '12px',
        borderRadius: '6px',
        border: '1px solid #374151',
        overflow: 'auto',
        maxHeight: maxHeight ? `${maxHeight}px` : 'calc(100vh - 250px)',
        margin: 0,
        fontSize: maxHeight ? 12 : 13,
        lineHeight: 1.5,
        whiteSpace: 'pre-wrap',
        wordBreak: 'break-all',
      }}
    >
      <code style={{ fontFamily: 'Consolas, Monaco, "Courier New", monospace' }}>
        {code}
      </code>
    </pre>
  );
};

export default CodeBlock;
