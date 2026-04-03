/**
 * 交互实验 Tab
 * 集成 TemplateGallery 模板画廊
 */

import React from 'react';
import TemplateGallery from '../ml/TemplateGallery';

const ExperimentsTab: React.FC = () => {
  return (
    <div style={{ height: '100%', overflow: 'auto' }}>
      <TemplateGallery />
    </div>
  );
};

export default ExperimentsTab;
