/**
 * remotion/src/components/IntroCard.tsx
 * Elegant title card displaying Scene ID, Scene Name, Path Name, Map Name,
 * and sensor metadata during the opening sequence (frames 0 to 45).
 */

import React from 'react';
import { useCurrentFrame, interpolate } from 'remotion';
import { IntroCardProps } from '../types';
import { theme } from '../theme';

export const IntroCard: React.FC<IntroCardProps> = ({
  sceneId,
  sceneName,
  pathName,
  mapName = 'urban_rail_map',
  durationInFrames,
  fps,
  fadeFrameCount = 45,
}) => {
  const frame = useCurrentFrame();

  if (frame > fadeFrameCount) {
    return null;
  }

  // Smooth fade-in (0-12), hold (12-35), fade-out (35-45)
  const opacity = interpolate(frame, [0, 12, 35, fadeFrameCount], [0, 1, 1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  // Subtle zoom/scale effect (0.95 -> 1.0)
  const scale = interpolate(frame, [0, 15], [0.95, 1.0], {
    extrapolateRight: 'clamp',
  });

  return (
    <div
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: '100%',
        height: '100%',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 40,
        pointerEvents: 'none',
        opacity,
        transform: `scale(${scale})`,
      }}
    >
      <div
        style={{
          ...theme.glassmorphism.panel,
          padding: '28px 48px',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 12,
          border: '1px solid rgba(0, 243, 255, 0.45)',
          boxShadow: '0 12px 48px rgba(0, 0, 0, 0.8), 0 0 25px rgba(0, 243, 255, 0.25)',
          maxWidth: 680,
          textAlign: 'center',
        }}
      >
        {/* Top Tagline */}
        <div
          style={{
            fontFamily: theme.typography.mono,
            fontSize: 11,
            color: theme.colors.cyanPrimary,
            letterSpacing: 2.5,
            textShadow: theme.colors.cyanGlow,
          }}
        >
          SOSDaR24 MULTI-MODAL DATASET // VISUAL SUITE
        </div>

        {/* Scene Title */}
        <div
          style={{
            fontFamily: theme.typography.display,
            fontSize: 32,
            fontWeight: 800,
            color: '#ffffff',
            letterSpacing: 1.0,
            margin: '4px 0',
          }}
        >
          SCENE {sceneId} : {sceneName}
        </div>

        {/* Scene Details Matrix */}
        <div
          style={{
            display: 'flex',
            gap: 20,
            fontFamily: theme.typography.mono,
            fontSize: 11,
            color: theme.colors.textMuted,
            paddingTop: 8,
            borderTop: '1px solid rgba(255, 255, 255, 0.1)',
          }}
        >
          <div>
            PATH: <span style={{ color: '#ffffff' }}>{pathName}</span>
          </div>
          <div>
            MAP: <span style={{ color: '#ffffff' }}>{mapName}</span>
          </div>
          <div>
            RATE: <span style={{ color: theme.colors.cyanPrimary }}>{fps} FPS</span>
          </div>
          <div>
            TOTAL: <span style={{ color: '#ffffff' }}>{durationInFrames} FR</span>
          </div>
        </div>

        {/* Sensors list */}
        <div
          style={{
            fontFamily: theme.typography.mono,
            fontSize: 9.5,
            color: theme.colors.textDim,
            letterSpacing: 1.0,
          }}
        >
          SENSORS: RGB CAMERA (1232x1028) • TELE-15 LIDAR • PANDAR64 • GNSS/ODOM
        </div>
      </div>
    </div>
  );
};
