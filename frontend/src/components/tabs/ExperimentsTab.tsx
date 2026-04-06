/**
 * 交互实验 Tab
 * 集成各模块的 TemplateGallery
 */

import React from 'react';
import MLTemplateGallery from '../ml/TemplateGallery';
import DLTemplateGallery from '../dl/DLTemplateGallery';

interface ExperimentsTabProps {
  module: string;
  onRefresh?: () => void;
}

const ExperimentsTab: React.FC<ExperimentsTabProps> = ({ module, onRefresh }) => {
  if (module === 'ml') {
    return (
      <div style={{ height: '100%', overflow: 'auto' }}>
        <MLTemplateGallery onRefresh={onRefresh} />
      </div>
    );
  }

  if (module === 'dl') {
    return (
      <div style={{ height: '100%', overflow: 'auto' }}>
        <DLTemplateGallery onRefresh={onRefresh} />
      </div>
    );
  }

  // 其他模块暂用占位
  return (
    <div style={{
      height: '100%',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      color: '#6b7280',
      fontSize: 14,
    }}>
      {module.toUpperCase()} 模块实验功能开发中...
    </div>
  );
};

export default ExperimentsTab;
