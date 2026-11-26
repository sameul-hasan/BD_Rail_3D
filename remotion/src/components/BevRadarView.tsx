/**
 * remotion/src/components/BevRadarView.tsx
 * Synchronized Bird's-Eye View (BEV) radar inset positioned in the bottom-right corner.
 * Renders video asset or vector synthetic radar with range rings, ego marker, and obstacle blips.
 */

import React from 'react';
import { Video, staticFile, useCurrentFrame } from 'remotion';
import { BevRadarViewProps } from '../types';
import { theme } from '../theme';
import { SyntheticBevRadar } from './fallbacks/SyntheticBevRadar';

export const BevRadarView: React.FC<BevRadarViewProps> = ({
  bevStream,
  obstacles,
  width = 330,
  height = 300,
  maxRangeM = 120,
}) => {
  const frame = useCurrentFrame();
  const sweepX = (frame * 9) % width;
  const hasStream = Boolean(
    bevStream &&
      bevStream !== 'none' &&
      bevStream !== '' &&
      (bevStream.startsWith('http://') ||
        bevStream.startsWith('https://') ||
        bevStream.endsWith('.mp4') ||
        bevStream.endsWith('.webm'))
  );

  return (
    <div
      style={{
        position: 'absolute',
        bottom: 40,
        right: 28,
        width,
        height,
        zIndex: 25,
      }}
    >
      {hasStream && bevStream ? (
        <div
          style={{
            width,
            height,
            borderRadius: 8,
            overflow: 'hidden',
            border: '1px solid rgba(0, 243, 255, 0.35)',
            boxShadow: '0 8px 24px rgba(0, 0, 0, 0.6)',
            position: 'relative',
          }}
        >
          <Video
            src={
              bevStream.startsWith('http://') || bevStream.startsWith('https://')
                ? bevStream
                : staticFile(bevStream)
            }
            style={{
              width: '100%',
              height: '100%',
              objectFit: 'cover',
            }}
          />
          <div
            style={{
              position: 'absolute',
              top: 6,
              left: 10,
              fontFamily: theme.typography.mono,
              fontSize: 10,
              color: theme.colors.cyanPrimary,
              letterSpacing: 1.2,
            }}
          >
            BEV LIDAR STREAM
          </div>
          <div
            style={{
              position: 'absolute',
              top: 0,
              bottom: 0,
              left: sweepX,
              width: 2,
              background: 'linear-gradient(180deg, rgba(0,243,255,0), rgba(0,243,255,0.6), rgba(0,243,255,0))',
              pointerEvents: 'none',
            }}
          />
        </div>
      ) : (
        <SyntheticBevRadar
          obstacles={obstacles}
          width={width}
          height={height}
          maxRangeM={maxRangeM}
        />
      )}
    </div>
  );
};
