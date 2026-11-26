/**
 * remotion/src/components/ObstacleTracker.tsx
 * Tactical tracking layer displaying corner brackets around obstacle 2D bounding boxes,
 * floating badges with class names, distance callouts, danger warning tags, and distinct
 * tactical visual styling for realistic environment classes:
 * - Road signs (amber/cyan sign badge)
 * - Building structures (slate/blue architectural bracket)
 * - Overbridges (purple/violet overhead clearance badge)
 * - Humans (bright warning yellow/gold badge)
 * - Cattle (orange hazard badge)
 * - Trees (emerald/green environmental badge)
 */

import React from 'react';
import { ObstacleTrackerProps, ObstacleData } from '../types';
import { theme, getClassMeta } from '../theme';

export const ObstacleTracker: React.FC<ObstacleTrackerProps> = ({
  obstacles,
  viewportWidth,
  viewportHeight,
}) => {
  return (
    <div
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        width: viewportWidth,
        height: viewportHeight,
        pointerEvents: 'none',
        zIndex: 15,
      }}
    >
      {obstacles.map((obs: ObstacleData) => {
        // Calculate 2D bounding box if available or derived from corners2D
        let x = obs.bbox2D?.x;
        let y = obs.bbox2D?.y;
        let w = obs.bbox2D?.w;
        let h = obs.bbox2D?.h;

        if (x === undefined || y === undefined || w === undefined || h === undefined) {
          if (obs.corners2D && obs.corners2D.length > 0) {
            const xs = obs.corners2D.map((p) => p[0]);
            const ys = obs.corners2D.map((p) => p[1]);
            const minX = Math.min(...xs);
            const maxX = Math.max(...xs);
            const minY = Math.min(...ys);
            const maxY = Math.max(...ys);
            x = minX;
            y = minY;
            w = maxX - minX;
            h = maxY - minY;
          } else {
            return null;
          }
        }

        // Clamp to screen bounds
        if (x + w < 0 || x > viewportWidth || y + h < 0 || y > viewportHeight) {
          return null;
        }

        const isDanger = obs.dangerous;
        const meta = getClassMeta(obs.cls, isDanger);
        const color = obs.color ?? meta.color;
        const bracketSize = Math.max(6, Math.min(16, w * 0.25));

        return (
          <div key={`tracker-${obs.uid}`} style={{ position: 'absolute', left: x, top: y }}>
            {/* Tactical Corner Brackets */}
            <svg
              width={w}
              height={h}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                overflow: 'visible',
              }}
            >
              {/* Top-Left Bracket */}
              <polyline
                points={`0,${bracketSize} 0,0 ${bracketSize},0`}
                fill="none"
                stroke={color}
                strokeWidth="2.4"
              />
              {/* Top-Right Bracket */}
              <polyline
                points={`${w - bracketSize},0 ${w},0 ${w},${bracketSize}`}
                fill="none"
                stroke={color}
                strokeWidth="2.4"
              />
              {/* Bottom-Left Bracket */}
              <polyline
                points={`0,${h - bracketSize} 0,${h} ${bracketSize},${h}`}
                fill="none"
                stroke={color}
                strokeWidth="2.4"
              />
              {/* Bottom-Right Bracket */}
              <polyline
                points={`${w - bracketSize},${h} ${w},${h} ${w},${h - bracketSize}`}
                fill="none"
                stroke={color}
                strokeWidth="2.4"
              />
            </svg>

            {/* Floating Tactical Badge Above Obstacle */}
            <div
              style={{
                position: 'absolute',
                bottom: h + 6,
                left: '50%',
                transform: 'translateX(-50%)',
                whiteSpace: 'nowrap',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: 2,
              }}
            >
              {/* Threat Alert Badge */}
              {isDanger && (
                <div
                  style={{
                    backgroundColor: 'rgba(255, 34, 71, 0.95)',
                    color: '#ffffff',
                    fontFamily: theme.typography.mono,
                    fontSize: 9,
                    fontWeight: 'bold',
                    padding: '2px 6px',
                    borderRadius: 3,
                    boxShadow: '0 0 10px rgba(255, 34, 71, 0.8)',
                    letterSpacing: 0.8,
                  }}
                >
                  ⚠️ CLEARANCE THREAT
                </div>
              )}

              {/* Class & Distance Badge */}
              <div
                style={{
                  ...theme.glassmorphism.tacticalBadge,
                  borderColor: color,
                  color: color,
                  boxShadow: `0 0 8px ${color}33`,
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                }}
              >
                <span style={{ fontSize: 11 }}>{meta.icon}</span>
                <span style={{ fontWeight: 'bold' }}>{meta.label}</span>
                <span style={{ color: '#ffffff' }}>{obs.distanceM.toFixed(1)}m</span>
                {obs.ttcSeconds !== undefined && obs.ttcSeconds < 10 && (
                  <span style={{ color: theme.colors.amberWarning, fontSize: 9 }}>
                    (TTC {obs.ttcSeconds.toFixed(1)}s)
                  </span>
                )}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
};
