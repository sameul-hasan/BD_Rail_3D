/**
 * remotion/src/components/TimelineBar.tsx
 * Bottom dock timeline scrub bar showing elapsed playback progress,
 * threat interval heatzones, frame counter, and timecode.
 */

import React from 'react';
import { TimelineBarProps } from '../types';
import { theme } from '../theme';

export const TimelineBar: React.FC<TimelineBarProps> = ({
  currentFrame,
  durationInFrames,
  fps,
  dangerActive,
  dangerIntervals = [[18, 45]],
}) => {
  const progressRatio = Math.max(0, Math.min(1, currentFrame / Math.max(1, durationInFrames - 1)));
  const progressPct = (progressRatio * 100).toFixed(2);

  const currentTimeSec = (currentFrame / fps).toFixed(2);
  const totalTimeSec = (durationInFrames / fps).toFixed(2);

  return (
    <div
      style={{
        position: 'absolute',
        bottom: 0,
        left: 0,
        right: 0,
        height: 28,
        backgroundColor: 'rgba(4, 8, 14, 0.94)',
        borderTop: '1px solid rgba(0, 243, 255, 0.22)',
        display: 'flex',
        alignItems: 'center',
        padding: '0 28px',
        gap: 16,
        zIndex: 35,
        fontFamily: theme.typography.mono,
        userSelect: 'none',
      }}
    >
      {/* Timecode Readout */}
      <div
        style={{
          fontSize: 10,
          color: theme.colors.cyanPrimary,
          letterSpacing: 1.0,
          flexShrink: 0,
        }}
      >
        T+<span style={{ color: '#ffffff', fontWeight: 'bold' }}>{currentTimeSec}s</span> / {totalTimeSec}s
      </div>

      {/* Scrubber Track Container */}
      <div
        style={{
          position: 'relative',
          flex: 1,
          height: 6,
          backgroundColor: 'rgba(255, 255, 255, 0.08)',
          borderRadius: 3,
          overflow: 'hidden',
        }}
      >
        {/* Threat / Danger Active Interval Heatbars */}
        {dangerIntervals.map(([start, end], idx) => {
          const leftPct = (start / durationInFrames) * 100;
          const widthPct = ((end - start) / durationInFrames) * 100;
          return (
            <div
              key={`danger-interval-${idx}`}
              style={{
                position: 'absolute',
                top: 0,
                bottom: 0,
                left: `${leftPct}%`,
                width: `${widthPct}%`,
                backgroundColor: 'rgba(255, 34, 71, 0.55)',
                borderLeft: '1px solid #ff2247',
                borderRight: '1px solid #ff2247',
              }}
            />
          );
        })}

        {/* Active Progress Bar */}
        <div
          style={{
            position: 'absolute',
            top: 0,
            bottom: 0,
            left: 0,
            width: `${progressPct}%`,
            backgroundColor: dangerActive ? theme.colors.redDanger : theme.colors.cyanPrimary,
            boxShadow: dangerActive
              ? '0 0 8px #ff2247'
              : '0 0 8px rgba(0, 243, 255, 0.8)',
            borderRadius: 3,
          }}
        />
      </div>

      {/* Frame Status Badge */}
      <div
        style={{
          fontSize: 10,
          color: theme.colors.textMuted,
          letterSpacing: 0.8,
          flexShrink: 0,
        }}
      >
        FR <span style={{ color: '#ffffff', fontWeight: 'bold' }}>{currentFrame}</span> / {durationInFrames}
      </div>
    </div>
  );
};
