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
    <SyntaxHighlighter
      style={oneDark}
      language={language}
      PreTag="div"
      customStyle={{
        margin: 0,
        padding: '12px',
        fontSize: '12px',
        lineHeight: '1.5',
        borderRadius: '6px',
        maxHeight: maxHeight ? `${maxHeight}px` : 'none',
        overflow: 'auto',
      }}
      {...({} as any)}
    >
      {code}
    </SyntaxHighlighter>
  );
};

export default CodeBlock;
