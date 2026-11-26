/**
 * remotion/src/Root.tsx
 * Declares the primary Remotion Composition for the SOSDaR24 Scene Compositor.
 */

import React from 'react';
import { Composition } from 'remotion';
import { SceneComposition } from './SceneComposition';
import { SceneData } from './types';
import mockSceneData from './mock_scene_data.json';

export const Root: React.FC = () => {
  return (
    <Composition
      id="SOSDaR24Scene"
      component={SceneComposition}
      durationInFrames={60}
      fps={20}
      width={1920}
      height={1080}
      defaultProps={mockSceneData as SceneData}
    />
  );
};
