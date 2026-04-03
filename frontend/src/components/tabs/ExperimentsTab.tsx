/**
 * 交互实验 Tab
 * 集成 TemplateGallery 模板画廊
 */

import React from 'react';
import TemplateGallery from '../ml/TemplateGallery';

interface ExperimentsTabProps {
  onRefresh?: () => void;
}

const ExperimentsTab: React.FC<ExperimentsTabProps> = ({ onRefresh }) => {
  return (
    <div style={{ height: '100%', overflow: 'auto' }}>
      <TemplateGallery onRefresh={onRefresh} />
    </div>
  );
};

export default ExperimentsTab;
