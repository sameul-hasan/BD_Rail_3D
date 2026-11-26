/**
 * remotion/src/components/CameraView.tsx
 * Camera viewport rendering background video or high-tech synthetic fallback,
 * along with SVG overlays for projected rail polylines and 3D cuboid wireframe boxes.
 */

import React from 'react';
import { Video, staticFile, useCurrentFrame } from 'remotion';
import { CameraViewProps, CUBOID_EDGES, ObstacleData, RailData } from '../types';
import { theme, getClassMeta } from '../theme';
import { SyntheticCameraBackground } from './fallbacks/SyntheticCameraBackground';

// Front-facing cuboid edge keys (0-3, 3-7, 7-4, 4-0)
const FRONT_EDGES = new Set(['0-3', '3-7', '4-7', '0-4']);

export const CameraView: React.FC<CameraViewProps> = ({
  cameraStream,
  width,
  height,
  currentFrameData,
  showBoxes = true,
  showRails = true,
}) => {
  // Check if camera stream is a valid non-empty media file
  const hasStream = Boolean(
    cameraStream &&
      cameraStream !== 'none' &&
      cameraStream !== '' &&
      (cameraStream.startsWith('http://') ||
        cameraStream.startsWith('https://') ||
        cameraStream.endsWith('.mp4') ||
        cameraStream.endsWith('.webm'))
  );

  const frame = useCurrentFrame();
  const dashOffset = -(frame * 4) % 48;
  const scanY = height * 0.45 + ((frame * 12) % (height * 0.55));
  const { obstacles, rails = [] } = currentFrameData;

  return (
    <div
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width,
        height,
        backgroundColor: theme.colors.bgCanvas,
        overflow: 'hidden',
      }}
    >
      {/* Layer 1: Background Video Stream or Synthetic Fallback */}
      {hasStream && cameraStream ? (
        <Video
          src={
            cameraStream.startsWith('http://') || cameraStream.startsWith('https://')
              ? cameraStream
              : staticFile(cameraStream)
          }
          style={{
            width: '100%',
            height: '100%',
            objectFit: 'cover',
          }}
        />
      ) : (
        <SyntheticCameraBackground
          width={width}
          height={height}
          speedKmh={currentFrameData.speedKmh}
        />
      )}

      {/* Layer 2: SVG Overlays (Rail Polylines & 3D Cuboid Wireframes) */}
      <svg
        width={width}
        height={height}
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          pointerEvents: 'none',
        }}
      >
        <defs>
          <filter id="railGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          <filter id="boxGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="2.5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* 1. Rail Polylines */}
        {showRails &&
          rails.map((rail: RailData, rIdx: number) => {
            if (!rail.points2D || rail.points2D.length < 2) return null;
            const pointsStr = rail.points2D.map((p) => `${p[0]},${p[1]}`).join(' ');
            const isCenter = rail.name === 'centerline';
            const strokeColor = rail.color ?? (isCenter ? '#00ccff' : '#00ff88');

            return (
              <g key={`rail-${rIdx}-${rail.name}`}>
                <polyline
                  points={pointsStr}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={isCenter ? 2.0 : 3.4}
                  strokeDasharray={isCenter ? '6 6' : undefined}
                  strokeOpacity={isCenter ? 0.65 : 0.9}
                  filter="url(#railGlow)"
                />
                {!isCenter && (
                  <polyline
                    points={pointsStr}
                    fill="none"
                    stroke="#ffffff"
                    strokeWidth={1.6}
                    strokeDasharray="10 38"
                    strokeDashoffset={dashOffset}
                    strokeOpacity={0.55}
                  />
                )}
              </g>
            );
          })}

        {/* Animated LiDAR Scan-line Pulse */}
        <line
          x1={0}
          y1={scanY}
          x2={width}
          y2={scanY}
          stroke="#00f3ff"
          strokeWidth={1.2}
          strokeOpacity={0.18}
        />

        {/* 2. 3D Cuboid Wireframe Overlays */}
        {showBoxes &&
          obstacles.map((obs: ObstacleData) => {
            const { corners2D, dangerous } = obs;
            if (!corners2D || corners2D.length < 8) return null;

            // Validate corner points
            const valid = corners2D.map(
              (p) => p && Number.isFinite(p[0]) && Number.isFinite(p[1])
            );
            const validCount = valid.filter(Boolean).length;
            if (validCount < 4) return null;

            const isRed = dangerous;
            const meta = getClassMeta(obs.cls, isRed);
            const color = obs.color ?? (isRed ? theme.colors.redDanger : meta.color);

            const [p0, p1, p2, p3, p4, p5, p6, p7] = corners2D;

            return (
              <g key={`cuboid-${obs.uid}`} filter="url(#boxGlow)">
                {/* Ground Footprint Shading (0, 1, 2, 3) */}
                {valid[0] && valid[1] && valid[2] && valid[3] && (
                  <polygon
                    points={`${p0[0]},${p0[1]} ${p1[0]},${p1[1]} ${p2[0]},${p2[1]} ${p3[0]},${p3[1]}`}
                    fill={isRed ? 'rgba(255, 34, 71, 0.22)' : `${color}22`}
                    stroke="none"
                  />
                )}

                {/* Front Face Shading (0, 3, 7, 4) */}
                {valid[0] && valid[3] && valid[7] && valid[4] && (
                  <>
                    <polygon
                      points={`${p0[0]},${p0[1]} ${p3[0]},${p3[1]} ${p7[0]},${p7[1]} ${p4[0]},${p4[1]}`}
                      fill={isRed ? 'rgba(255, 34, 71, 0.25)' : `${color}28`}
                      stroke={color}
                      strokeWidth={2.2}
                    />
                    {/* Front Orientation Cross */}
                    <line
                      x1={p0[0]}
                      y1={p0[1]}
                      x2={p7[0]}
                      y2={p7[1]}
                      stroke={color}
                      strokeWidth={1.2}
                      strokeDasharray="3 3"
                    />
                    <line
                      x1={p3[0]}
                      y1={p3[1]}
                      x2={p4[0]}
                      y2={p4[1]}
                      stroke={color}
                      strokeWidth={1.2}
                      strokeDasharray="3 3"
                    />
                  </>
                )}

                {/* 12 Wireframe Edges */}
                {CUBOID_EDGES.map(([i, j]) => {
                  if (!valid[i] || !valid[j]) return null;
                  const key = `${Math.min(i, j)}-${Math.max(i, j)}`;
                  const isFront = FRONT_EDGES.has(key);
                  return (
                    <line
                      key={`edge-${obs.uid}-${key}`}
                      x1={corners2D[i][0]}
                      y1={corners2D[i][1]}
                      x2={corners2D[j][0]}
                      y2={corners2D[j][1]}
                      stroke={color}
                      strokeWidth={isFront ? 2.5 : 1.6}
                      strokeOpacity={isFront ? 1.0 : 0.75}
                      strokeLinecap="round"
                    />
                  );
                })}

                {/* Corner Vertex Dots */}
                {corners2D.map((p, pIdx) =>
                  valid[pIdx] ? (
                    <circle
                      key={`corner-${obs.uid}-${pIdx}`}
                      cx={p[0]}
                      cy={p[1]}
                      r={2.4}
                      fill="#ffffff"
                    />
                  ) : null
                )}
              </g>
            );
          })}
      </svg>
    </div>
  );
};
