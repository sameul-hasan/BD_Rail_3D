/**
 * remotion/src/components/DangerBanner.tsx
 * High-visibility animated danger / collision risk alert banner
 * displayed when dangerActive === true.
 */

import React from 'react';
import { useCurrentFrame, useVideoConfig } from 'remotion';
import { DangerBannerProps } from '../types';
import { theme } from '../theme';

export const DangerBanner: React.FC<DangerBannerProps> = ({
  active,
  level = 'danger',
  message = 'CRITICAL: OBSTACLE IN TRACK ENVELOPE',
  nearestObstacle,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  if (!active) return null;

  // Frame-deterministic pulsating glow
  const pulse = Math.sin((frame / fps) * Math.PI * 4) * 0.25 + 0.75;

  return (
    <div
      style={{
        position: 'absolute',
        top: 76,
        left: '50%',
        transform: 'translateX(-50%)',
        zIndex: 30,
        pointerEvents: 'none',
      }}
    >
      <div
        style={{
          ...theme.glassmorphism.dangerAlert,
          opacity: pulse,
          padding: '10px 24px',
          display: 'flex',
          alignItems: 'center',
          gap: 16,
          boxShadow: `0 0 ${20 * pulse}px rgba(255, 34, 71, 0.9), inset 0 0 15px rgba(255, 34, 71, 0.4)`,
        }}
      >
        {/* Animated Warning Icon */}
        <div
          style={{
            fontSize: 22,
            filter: 'drop-shadow(0 0 8px #ff2247)',
            display: 'flex',
            alignItems: 'center',
          }}
        >
          ⚠️
        </div>

        {/* Text Details */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          <div
            style={{
              fontFamily: theme.typography.mono,
              fontSize: 14,
              fontWeight: 800,
              color: '#ffffff',
              letterSpacing: 2.0,
              textShadow: '0 0 8px #ff2247',
            }}
          >
            {message}
          </div>
          <div
            style={{
              fontFamily: theme.typography.mono,
              fontSize: 10,
              color: '#ffc2c9',
              letterSpacing: 1.0,
              display: 'flex',
              gap: 12,
            }}
          >
            <span>LEVEL: {level.toUpperCase()}</span>
            {nearestObstacle && (
              <span>
                TARGET: {nearestObstacle.cls.toUpperCase()} #{nearestObstacle.uid} (
                {nearestObstacle.distanceM.toFixed(1)}m)
              </span>
            )}
            <span>AUTOMATIC BRAKING ENGAGED</span>
          </div>
        </div>

        {/* Lateral Hazard Bar */}
        <div
          style={{
            width: 8,
            height: 32,
            backgroundColor: '#ff2247',
            borderRadius: 2,
            boxShadow: '0 0 8px #ff2247',
          }}
        />
      </div>
    </div>
  );
};
