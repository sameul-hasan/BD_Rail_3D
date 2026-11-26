/**
 * remotion/src/SceneComposition.tsx
 * Master 1080p layout layer orchestrator coordinating CameraView, ObstacleTracker,
 * TelemetryHUD, BevRadarView, DangerBanner, TimelineBar, and IntroCard.
 */

import React from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import { SceneData, FrameData } from './types';
import defaultMockData from './mock_scene_data.json';
import { CameraView } from './components/CameraView';
import { ObstacleTracker } from './components/ObstacleTracker';
import { TelemetryHUD } from './components/TelemetryHUD';
import { BevRadarView } from './components/BevRadarView';
import { DangerBanner } from './components/DangerBanner';
import { TimelineBar } from './components/TimelineBar';
import { IntroCard } from './components/IntroCard';

export const SceneComposition: React.FC<Partial<SceneData>> = (props) => {
  const frame = useCurrentFrame();
  const { fps, width, height, durationInFrames } = useVideoConfig();

  // Merge with mock scene data as graceful fallback
  const sceneData = (props.frames && props.frames.length > 0 ? props : defaultMockData) as SceneData;

  const totalFrames = sceneData.frames.length || durationInFrames;
  const clampedIdx = Math.max(0, Math.min(frame, totalFrames - 1));
  const currentFrameData: FrameData = sceneData.frames[clampedIdx] ?? {
    frameIdx: clampedIdx,
    timestampMs: 0,
    speedKmh: 45.0,
    odometry: { x: 0, y: 0, z: 0, yaw: 0 },
    dangerActive: false,
    obstacles: [],
    rails: [],
  };

  // Find nearest dangerous obstacle if danger is active
  const nearestObstacle = currentFrameData.obstacles.find((o) => o.dangerous) ?? currentFrameData.obstacles[0];

  return (
    <div
      style={{
        width,
        height,
        position: 'relative',
        backgroundColor: '#040810',
        overflow: 'hidden',
      }}
    >
      {/* Layer 0: Camera Viewport with SVG Rail and 3D Cuboid Overlays */}
      <CameraView
        cameraStream={sceneData.cameraStream}
        width={width}
        height={height}
        currentFrameData={currentFrameData}
        showBoxes={true}
        showRails={true}
      />

      {/* Layer 15: Tactical Obstacle Tracker (Corner Brackets & Badges) */}
      <ObstacleTracker
        obstacles={currentFrameData.obstacles}
        viewportWidth={width}
        viewportHeight={height}
      />

      {/* Layer 20: Glassmorphic Cockpit Telemetry HUD */}
      <TelemetryHUD
        speedKmh={currentFrameData.speedKmh}
        odometry={currentFrameData.odometry}
        dangerActive={currentFrameData.dangerActive}
        fps={fps}
        frameIdx={clampedIdx}
        totalFrames={totalFrames}
        sensorStatus={currentFrameData.sensorStatus}
      />

      {/* Layer 25: Synchronized BEV Radar Inset */}
      <BevRadarView
        bevStream={sceneData.bevStream}
        obstacles={currentFrameData.obstacles}
        width={340}
        height={310}
        maxRangeM={120}
      />

      {/* Layer 30: Danger / Collision Risk Warning Banner */}
      <DangerBanner
        active={currentFrameData.dangerActive}
        level={currentFrameData.dangerLevel ?? 'danger'}
        message={currentFrameData.warningMessage ?? 'CRITICAL: OBSTACLE IN TRACK ENVELOPE'}
        nearestObstacle={nearestObstacle}
      />

      {/* Layer 35: Bottom Timeline Progress and Threat Scrub Bar */}
      <TimelineBar
        currentFrame={clampedIdx}
        durationInFrames={totalFrames}
        fps={fps}
        dangerActive={currentFrameData.dangerActive}
        dangerIntervals={[[18, 45]]}
      />

      {/* Layer 40: Opening Intro Title Card */}
      <IntroCard
        sceneId={sceneData.sceneId}
        sceneName={sceneData.sceneName}
        pathName={sceneData.pathName}
        mapName={sceneData.mapName}
        durationInFrames={totalFrames}
        fps={fps}
        fadeFrameCount={45}
      />
    </div>
  );
};
