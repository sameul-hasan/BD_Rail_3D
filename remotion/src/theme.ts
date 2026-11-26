/**
 * remotion/src/theme.ts
 * Visual design system tokens, color palettes, and glassmorphic styling
 * for the SOSDaR24 Railway Remotion Compositor.
 */

import React from 'react';

export interface ClassMetadata {
  label: string;
  tag: string;
  color: string;
  glow: string;
  icon: string;
}

export const theme = {
  colors: {
    bgCanvas: '#060a12',
    glassBase: 'rgba(9, 16, 26, 0.78)',
    glassDark: 'rgba(5, 10, 18, 0.90)',
    borderGlass: 'rgba(0, 243, 255, 0.28)',
    borderSubtle: 'rgba(255, 255, 255, 0.08)',
    cyanPrimary: '#00f3ff',
    cyanGlow: '0 0 12px rgba(0, 243, 255, 0.65)',
    greenNominal: '#00ff88',
    greenGlow: '0 0 10px rgba(0, 255, 136, 0.55)',
    amberWarning: '#ffb800',
    amberGlow: '0 0 12px rgba(255, 184, 0, 0.65)',
    redDanger: '#ff2247',
    redDangerGlow: '0 0 20px rgba(255, 34, 71, 0.85)',
    railGlow: '0 0 8px rgba(0, 255, 136, 0.7)',
    textLight: '#f0f6fc',
    textMuted: '#8b949e',
    textDim: '#484f58',
    gridLines: 'rgba(0, 243, 255, 0.08)',
  },
  typography: {
    mono: '"SF Mono", "Fira Code", "JetBrains Mono", Consolas, "Courier New", monospace',
    display: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  },
  glassmorphism: {
    panel: {
      background: 'linear-gradient(135deg, rgba(10, 18, 30, 0.82) 0%, rgba(5, 10, 18, 0.92) 100%)',
      backdropFilter: 'blur(16px) saturate(180%)',
      WebkitBackdropFilter: 'blur(16px) saturate(180%)',
      border: '1px solid rgba(0, 243, 255, 0.25)',
      boxShadow: '0 8px 32px 0 rgba(0, 0, 0, 0.55), inset 0 0 0 1px rgba(255, 255, 255, 0.06)',
      borderRadius: '8px',
    } as React.CSSProperties,
    dangerAlert: {
      background: 'linear-gradient(135deg, rgba(80, 12, 24, 0.92) 0%, rgba(40, 6, 12, 0.96) 100%)',
      backdropFilter: 'blur(16px) saturate(220%)',
      WebkitBackdropFilter: 'blur(16px) saturate(220%)',
      border: '1px solid rgba(255, 34, 71, 0.85)',
      boxShadow: '0 0 35px rgba(255, 34, 71, 0.75), inset 0 0 20px rgba(255, 34, 71, 0.4)',
      borderRadius: '8px',
    } as React.CSSProperties,
    tacticalBadge: {
      background: 'rgba(6, 12, 20, 0.88)',
      backdropFilter: 'blur(8px)',
      border: '1px solid rgba(0, 243, 255, 0.45)',
      borderRadius: '4px',
      padding: '3px 8px',
      fontFamily: '"SF Mono", "Fira Code", monospace',
      fontSize: '11px',
      color: '#00f3ff',
      textShadow: '0 0 6px rgba(0, 243, 255, 0.6)',
    } as React.CSSProperties,
  },
};

/**
 * Returns distinct visual tokens, icons, and colors for realistic railway environment classes:
 * - Road signs (traffic_sign / road_sign)
 * - Building structures (building / structure)
 * - Overbridges (overbridge / bridge)
 * - Humans (pedestrian / human)
 * - Cattle (cattle / animal / cow)
 * - Trees (tree / vegetation)
 */
export const getClassMeta = (cls: string, dangerous: boolean): ClassMetadata => {
  if (dangerous) {
    return {
      label: 'THREAT',
      tag: 'COLLISION RISK',
      color: theme.colors.redDanger,
      glow: theme.colors.redDangerGlow,
      icon: '⚠️',
    };
  }

  const normalized = cls.toLowerCase();

  switch (normalized) {
    case 'road_sign':
    case 'traffic_sign':
    case 'sign':
      return {
        label: 'ROAD SIGN',
        tag: 'TRAFFIC ADVISORY',
        color: '#00e5ff',
        glow: '0 0 10px rgba(0, 229, 255, 0.7)',
        icon: '🚏',
      };

    case 'building':
    case 'structure':
    case 'facility':
      return {
        label: 'STRUCTURE',
        tag: 'TRACKSIDE FACILITY',
        color: '#60a5fa',
        glow: '0 0 10px rgba(96, 165, 250, 0.65)',
        icon: '🏢',
      };

    case 'overbridge':
    case 'bridge':
    case 'viaduct':
      return {
        label: 'OVERBRIDGE',
        tag: 'CLEARANCE CORRIDOR',
        color: '#c084fc',
        glow: '0 0 12px rgba(192, 132, 252, 0.75)',
        icon: '🌉',
      };

    case 'pedestrian':
    case 'human':
    case 'person':
      return {
        label: 'HUMAN',
        tag: 'PEDESTRIAN',
        color: '#fbbf24',
        glow: '0 0 10px rgba(251, 191, 36, 0.7)',
        icon: '🚶',
      };

    case 'cattle':
    case 'animal':
    case 'cow':
    case 'livestock':
      return {
        label: 'CATTLE',
        tag: 'LIVESTOCK PROXIMITY',
        color: '#fb923c',
        glow: '0 0 10px rgba(251, 146, 60, 0.7)',
        icon: '🐂',
      };

    case 'tree':
    case 'vegetation':
    case 'plant':
      return {
        label: 'VEGETATION',
        tag: 'TREE CANOPY',
        color: '#34d399',
        glow: '0 0 10px rgba(52, 211, 153, 0.65)',
        icon: '🌲',
      };

    case 'car':
    case 'vehicle':
    case 'truck':
      return {
        label: 'VEHICLE',
        tag: 'MOTOR VEHICLE',
        color: '#38bdf8',
        glow: '0 0 10px rgba(56, 189, 248, 0.65)',
        icon: '🚗',
      };

    case 'train':
      return {
        label: 'TRAIN',
        tag: 'ROLLING STOCK',
        color: '#f43f5e',
        glow: '0 0 12px rgba(244, 63, 94, 0.7)',
        icon: '🚆',
      };

    case 'obstacle':
    default:
      return {
        label: 'OBSTACLE',
        tag: 'TRACK OBSTRUCTION',
        color: '#38bdf8',
        glow: '0 0 8px rgba(56, 189, 248, 0.6)',
        icon: '📦',
      };
  }
};
