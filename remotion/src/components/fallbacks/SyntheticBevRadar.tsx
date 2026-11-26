/**
 * remotion/src/components/fallbacks/SyntheticBevRadar.tsx
 * Pure vector-rendered Bird's-Eye View (BEV) radar display with concentric range rings,
 * train ego marker, track clearance corridor, rotating radar sweep, and obstacle blips.
 */

import React from 'react';
import { useCurrentFrame } from 'remotion';
import { ObstacleData } from '../../types';
import { theme } from '../../theme';

interface SyntheticBevRadarProps {
  obstacles: ObstacleData[];
  width?: number;
  height?: number;
  maxRangeM?: number;
}

export const SyntheticBevRadar: React.FC<SyntheticBevRadarProps> = ({
  obstacles,
  width = 320,
  height = 300,
  maxRangeM = 120,
}) => {
  const frame = useCurrentFrame();

  // Ego position (origin) at bottom center of radar screen
  const originX = width / 2;
  const originY = height - 28;
  const usableHeight = originY - 20;

  // Radar range rings (meters)
  const rings = [25, 50, 75, 100];
  const pxPerMeter = usableHeight / maxRangeM;

  // Continuous rotating radar sweep angle in degrees
  const sweepAngle = (frame * 5.5) % 360;
  const sweepRad = (sweepAngle * Math.PI) / 180;
  const sweepLength = usableHeight;
  const sweepX = originX + sweepLength * Math.sin(sweepRad);
  const sweepY = originY - sweepLength * Math.cos(sweepRad);

  return (
    <div
      style={{
        width,
        height,
        position: 'relative',
        backgroundColor: 'rgba(5, 10, 18, 0.94)',
        borderRadius: 8,
        border: '1px solid rgba(0, 243, 255, 0.35)',
        boxShadow: '0 8px 24px rgba(0, 0, 0, 0.6), inset 0 0 20px rgba(0, 243, 255, 0.04)',
        overflow: 'hidden',
        userSelect: 'none',
      }}
    >
      {/* Header bar */}
      <div
        style={{
          position: 'absolute',
          top: 6,
          left: 10,
          right: 10,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          fontFamily: theme.typography.mono,
          fontSize: 10,
          color: theme.colors.cyanPrimary,
          letterSpacing: 1.2,
          zIndex: 10,
        }}
      >
        <span>BEV RADAR // 120M</span>
        <span style={{ color: theme.colors.textMuted }}>EGO TRACK</span>
      </div>

      <svg width={width} height={height} style={{ position: 'absolute', top: 0, left: 0 }}>
        <defs>
          {/* Radar Sweep Gradient */}
          <radialGradient id="sweepGrad" cx={originX} cy={originY} r={usableHeight} gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="rgba(0, 243, 255, 0.25)" />
            <stop offset="70%" stopColor="rgba(0, 243, 255, 0.08)" />
            <stop offset="100%" stopColor="rgba(0, 243, 255, 0.0)" />
          </radialGradient>
        </defs>

        {/* Track Clearance Envelope Corridor */}
        <polygon
          points={`
            ${originX - 12},${originY} 
            ${originX + 12},${originY} 
            ${originX + 22},${originY - usableHeight} 
            ${originX - 22},${originY - usableHeight}
          `}
          fill="rgba(0, 255, 136, 0.06)"
          stroke="rgba(0, 255, 136, 0.25)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />

        {/* Centerline */}
        <line
          x1={originX}
          y1={originY}
          x2={originX}
          y2={originY - usableHeight}
          stroke="rgba(0, 243, 255, 0.25)"
          strokeWidth="1"
          strokeDasharray="4 4"
        />

        {/* Concentric Range Arc Rings */}
        {rings.map((rMeters) => {
          const rPx = rMeters * pxPerMeter;
          return (
            <g key={rMeters}>
              <path
                d={`M ${originX - rPx} ${originY} A ${rPx} ${rPx} 0 0 1 ${originX + rPx} ${originY}`}
                fill="none"
                stroke="rgba(0, 243, 255, 0.22)"
                strokeWidth="1"
                strokeDasharray="2 4"
              />
              <text
                x={originX + 6}
                y={originY - rPx + 11}
                fill="rgba(0, 243, 255, 0.65)"
                fontFamily={theme.typography.mono}
                fontSize="9"
              >
                {rMeters}m
              </text>
            </g>
          );
        })}

        {/* Rotating Radar Sweep Line */}
        <line
          x1={originX}
          y1={originY}
          x2={sweepX}
          y2={sweepY}
          stroke="rgba(0, 243, 255, 0.7)"
          strokeWidth="1.6"
        />

        {/* Obstacle Blips */}
        {obstacles.map((obs) => {
          // If bevPosition is provided, use it; otherwise estimate from distanceM
          const forwardM = obs.bevPosition?.x ?? obs.distanceM;
          const lateralM = obs.bevPosition?.y ?? (obs.uid === '710' ? 0.0 : 3.8);

          if (forwardM <= 0 || forwardM > maxRangeM) return null;

          // Convert coordinates to radar pixels:
          // forwardM -> y (moves up towards 0)
          // lateralM -> x (positive = left in camera convention, or standard cartesian)
          const blipY = originY - forwardM * pxPerMeter;
          const blipX = originX + lateralM * pxPerMeter * 2.2; // slight scale for lateral visibility

          const isDanger = obs.dangerous;
          const blipColor = isDanger ? theme.colors.redDanger : obs.distanceM < 40 ? theme.colors.amberWarning : theme.colors.cyanPrimary;

          return (
            <g key={obs.uid} transform={`translate(${blipX}, ${blipY})`}>
              {/* Outer Pulsing Target Ring */}
              {isDanger && (
                <circle
                  cx={0}
                  cy={0}
                  r={8 + Math.sin(frame * 0.4) * 3}
                  fill="none"
                  stroke={theme.colors.redDanger}
                  strokeWidth="1.5"
                  opacity={0.8}
                />
              )}

              {/* Blip Core */}
              <circle
                cx={0}
                cy={0}
                r={isDanger ? 4.5 : 3.5}
                fill={blipColor}
                filter={`drop-shadow(0 0 5px ${blipColor})`}
              />

              {/* Tactical Label */}
              <text
                x={6}
                y={-4}
                fill={blipColor}
                fontFamily={theme.typography.mono}
                fontSize="9"
                fontWeight="bold"
              >
                {obs.cls.substring(0, 3).toUpperCase()} {Math.round(obs.distanceM)}m
              </text>
            </g>
          );
        })}

        {/* Ego Vehicle Indicator (Train Triangle) */}
        <g transform={`translate(${originX}, ${originY})`}>
          <polygon
            points="0,-12 6,4 -6,4"
            fill="#00ff88"
            stroke="#ffffff"
            strokeWidth="1"
            filter="drop-shadow(0 0 6px #00ff88)"
          />
        </g>
      </svg>

      {/* Lat/Lon grid coordinates readout */}
      <div
        style={{
          position: 'absolute',
          bottom: 4,
          left: 10,
          right: 10,
          display: 'flex',
          justifyContent: 'space-between',
          fontFamily: theme.typography.mono,
          fontSize: 8.5,
          color: theme.colors.textDim,
        }}
      >
        <span>FOV 120°</span>
        <span>LAT RANGE ±25M</span>
      </div>
    </div>
  );
};
