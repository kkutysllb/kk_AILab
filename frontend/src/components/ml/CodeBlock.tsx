import React from 'react';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism';

interface CodeBlockProps {
  code: string;
  language?: string;
  maxHeight?: number;
}

const CodeBlock: React.FC<CodeBlockProps> = ({
  code,
  language = 'python',
  maxHeight = 120,
}) => {
  return (
    <div style={{ maxHeight: maxHeight ? `${maxHeight}px` : 'none', overflow: 'auto', borderRadius: 6 }}>
      <SyntaxHighlighter
        style={oneDark}
        language={language}
        PreTag="div"
        customStyle={{
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
          margin: 0,
        }}
        codeStyle={{
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
        }}
      >
        {code}
      </SyntaxHighlighter>
    </div>
  );
};

export default CodeBlock;
