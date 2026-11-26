/**
 * remotion/src/components/fallbacks/SyntheticCameraBackground.tsx
 * High-tech synthetic camera perspective fallback rendering railway track,
 * animated cross-ties, LiDAR point cloud particles, and sensor status indicator.
 */

import React, { useMemo } from 'react';
import { useCurrentFrame } from 'remotion';
import { theme } from '../../theme';

interface SyntheticCameraBackgroundProps {
  width: number;
  height: number;
  speedKmh?: number;
}

export const SyntheticCameraBackground: React.FC<SyntheticCameraBackgroundProps> = ({
  width,
  height,
  speedKmh = 45,
}) => {
  const frame = useCurrentFrame();

  const vpX = 960;
  const vpY = 520;

  // Track sleeper animation: speed in m/s scaled to sleeper spacing
  const speedFactor = Math.max(speedKmh, 5) / 36.0;
  const sleeperCycle = 16;
  const animOffset = (frame * speedFactor * 1.5) % sleeperCycle;

  // Generate deterministic LiDAR particle points
  const particles = useMemo(() => {
    const pts: { x: number; y: number; z: number; r: number; color: string }[] = [];
    const colors = ['#00f3ff', '#00ff88', '#3b82f6', '#8b5cf6'];
    for (let i = 0; i < 220; i++) {
      // Deterministic PRNG using linear congruential generator
      const seed1 = (i * 9301 + 49297) % 233280;
      const seed2 = (seed1 * 9301 + 49297) % 233280;
      const seed3 = (seed2 * 9301 + 49297) % 233280;
      const normX = (seed1 / 233280.0) * 2 - 1; // -1 to 1
      const normY = (seed2 / 233280.0) * 0.9 - 0.1; // -0.1 to 0.8
      const normZ = seed3 / 233280.0; // 0 to 1
      const color = colors[i % colors.length];
      pts.push({ x: normX, y: normY, z: normZ, r: 1.2 + (i % 3) * 0.6, color });
    }
    return pts;
  }, []);

  // Compute animated cross-ties (sleepers) along perspective track
  const sleepers = useMemo(() => {
    const lines: { y: number; leftX: number; rightX: number; opacity: number }[] = [];
    const numSleepers = 24;
    for (let i = 0; i < numSleepers; i++) {
      // Exponential distribution towards horizon
      const t = (i + animOffset / sleeperCycle) / numSleepers;
      if (t <= 0 || t >= 1) continue;
      const curveT = Math.pow(t, 2.2); // compress near horizon
      const y = vpY + (height - vpY) * curveT;
      const leftX = vpX - (vpX - 280) * curveT;
      const rightX = vpX + (1640 - vpX) * curveT;
      const opacity = Math.min(1.0, curveT * 1.2);
      lines.push({ y, leftX, rightX, opacity });
    }
    return lines;
  }, [animOffset, height, vpX, vpY]);

  return (
    <div
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width,
        height,
        backgroundColor: '#040810',
        overflow: 'hidden',
        pointerEvents: 'none',
      }}
    >
      <svg width={width} height={height} style={{ position: 'absolute', top: 0, left: 0 }}>
        <defs>
          {/* Sky to Ground Horizon Gradient */}
          <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#020409" />
            <stop offset="48%" stopColor="#081020" />
            <stop offset="50%" stopColor="#0b172a" />
            <stop offset="100%" stopColor="#03060c" />
          </linearGradient>

          {/* Rail Ballast Gradient */}
          <linearGradient id="ballastGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="rgba(14, 25, 42, 0.2)" />
            <stop offset="100%" stopColor="rgba(8, 14, 24, 0.85)" />
          </linearGradient>
        </defs>

        {/* Horizon Background */}
        <rect x="0" y="0" width={width} height={height} fill="url(#skyGrad)" />

        {/* Distant Horizon Line */}
        <line
          x1="0"
          y1={vpY}
          x2={width}
          y2={vpY}
          stroke="rgba(0, 243, 255, 0.18)"
          strokeWidth="1"
          strokeDasharray="4 8"
        />

        {/* Track Ballast Bed (Polygon between rails) */}
        <polygon
          points={`${vpX - 80},${vpY} ${vpX + 80},${vpY} 1680,${height} 240,${height}`}
          fill="url(#ballastGrad)"
        />

        {/* Railway Sleepers / Cross-Ties */}
        {sleepers.map((s, idx) => (
          <line
            key={idx}
            x1={s.leftX}
            y1={s.y}
            x2={s.rightX}
            y2={s.y}
            stroke="rgba(0, 243, 255, 0.35)"
            strokeWidth={Math.max(1.2, 4.0 * (s.y - vpY) / (height - vpY))}
            strokeOpacity={s.opacity}
          />
        ))}

        {/* Perspective Rails */}
        <line
          x1={vpX}
          y1={vpY}
          x2={320}
          y2={height}
          stroke="#00ff88"
          strokeWidth="3.5"
          strokeOpacity="0.85"
          filter="drop-shadow(0 0 6px #00ff88)"
        />
        <line
          x1={vpX}
          y1={vpY}
          x2={1600}
          y2={height}
          stroke="#00ff88"
          strokeWidth="3.5"
          strokeOpacity="0.85"
          filter="drop-shadow(0 0 6px #00ff88)"
        />

        {/* Outer Clearance Guide Rails */}
        <line
          x1={vpX}
          y1={vpY}
          x2={180}
          y2={height}
          stroke="rgba(0, 243, 255, 0.25)"
          strokeWidth="1.5"
          strokeDasharray="6 6"
        />
        <line
          x1={vpX}
          y1={vpY}
          x2={1740}
          y2={height}
          stroke="rgba(0, 243, 255, 0.25)"
          strokeWidth="1.5"
          strokeDasharray="6 6"
        />

        {/* LiDAR Particle Starfield Streaming Past Camera */}
        {particles.map((pt, idx) => {
          // Animate particle depth: moves toward camera (z decreases)
          const zProgress = (pt.z - (frame * 0.015 * speedFactor)) % 1.0;
          const currentZ = zProgress < 0 ? zProgress + 1.0 : zProgress;
          const depth = Math.max(0.04, currentZ);
          const px = vpX + (pt.x * 1200) / depth;
          const py = vpY + (pt.y * 700) / depth;
          const size = Math.min(6.0, pt.r / depth);
          const alpha = Math.min(1.0, (1.0 - depth) * 1.3);

          if (px < -50 || px > width + 50 || py < -50 || py > height + 50) return null;

          return (
            <circle
              key={idx}
              cx={px}
              cy={py}
              r={Math.max(0.8, size * 0.5)}
              fill={pt.color}
              opacity={alpha * 0.65}
            />
          );
        })}
      </svg>

      {/* Synthetic Environment Status Ribbon */}
      <div
        style={{
          position: 'absolute',
          top: 18,
          left: '50%',
          transform: 'translateX(-50%)',
          backgroundColor: 'rgba(5, 12, 22, 0.72)',
          border: '1px solid rgba(0, 243, 255, 0.35)',
          borderRadius: 4,
          padding: '4px 14px',
          fontFamily: theme.typography.mono,
          fontSize: 11,
          letterSpacing: 1.5,
          color: theme.colors.cyanPrimary,
          textShadow: theme.colors.cyanGlow,
          display: 'flex',
          alignItems: 'center',
          gap: 8,
        }}
      >
        <span
          style={{
            width: 7,
            height: 7,
            borderRadius: '50%',
            backgroundColor: '#00ff88',
            boxShadow: '0 0 6px #00ff88',
            display: 'inline-block',
          }}
        />
        <span>SYNTHETIC SENSOR ENVIRONMENT // CAMERA STREAM OFFLINE</span>
      </div>
    </div>
  );
};
