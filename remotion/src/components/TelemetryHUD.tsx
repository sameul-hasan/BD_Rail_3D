/**
 * remotion/src/components/TelemetryHUD.tsx
 * Glassmorphic railway cockpit HUD displaying digital speedometer gauge,
 * odometry Cartesian readout, compass heading, and sensor diagnostic chips.
 */

import React from 'react';
import { TelemetryHUDProps, SensorStatus } from '../types';
import { theme } from '../theme';

// Helper to convert yaw radians to compass cardinal direction
const yawToHeading = (yawRad: number): { degrees: number; cardinal: string } => {
  let deg = (yawRad * 180) / Math.PI;
  deg = ((deg % 360) + 360) % 360;
  const directions = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const index = Math.round(deg / 45) % 8;
  return { degrees: Math.round(deg), cardinal: directions[index] };
};

export const TelemetryHUD: React.FC<TelemetryHUDProps> = ({
  speedKmh,
  odometry,
  dangerActive,
  fps,
  frameIdx,
  totalFrames,
  sensorStatus,
}) => {
  const heading = yawToHeading(odometry.yaw ?? 0);
  const maxGaugeSpeed = 120;
  const clampedSpeed = Math.max(0, Math.min(speedKmh, maxGaugeSpeed));

  // Circular gauge arc calculations (240-degree sweep from 150 deg to 390 deg)
  const radius = 54;
  const circumference = 2 * Math.PI * radius; // ~339.29
  const arcLength = circumference * (240 / 360); // ~226.2
  const progressRatio = clampedSpeed / maxGaugeSpeed;
  const strokeDashoffset = arcLength * (1 - progressRatio);

  const defaultSensors: SensorStatus = sensorStatus ?? {
    camera: 'nominal',
    tele15: 'nominal',
    pandar64: 'nominal',
    odometry: 'nominal',
  };

  const renderSensorBadge = (label: string, status: any) => {
    const isNominal = status === 'nominal' || status === true;
    const isDegraded = status === 'degraded';
    const badgeColor = isNominal
      ? theme.colors.greenNominal
      : isDegraded
      ? theme.colors.amberWarning
      : theme.colors.redDanger;

    return (
      <div
        key={label}
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 6,
          padding: '2px 8px',
          borderRadius: 4,
          backgroundColor: 'rgba(5, 10, 18, 0.75)',
          border: `1px solid ${isNominal ? 'rgba(0, 255, 136, 0.3)' : 'rgba(255, 34, 71, 0.5)'}`,
        }}
      >
        <div
          style={{
            width: 6,
            height: 6,
            borderRadius: '50%',
            backgroundColor: badgeColor,
            boxShadow: `0 0 6px ${badgeColor}`,
          }}
        />
        <span
          style={{
            fontFamily: theme.typography.mono,
            fontSize: 9.5,
            color: '#c9d1d9',
            letterSpacing: 0.8,
          }}
        >
          {label}:{' '}
          <span style={{ color: badgeColor, fontWeight: 'bold' }}>
            {typeof status === 'string' ? status.toUpperCase() : isNominal ? 'ONLINE' : 'OFFLINE'}
          </span>
        </span>
      </div>
    );
  };

  return (
    <>
      {/* 1. Top Diagnostic Header Bar */}
      <div
        style={{
          position: 'absolute',
          top: 20,
          left: 28,
          right: 28,
          height: 44,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '0 16px',
          ...theme.glassmorphism.panel,
          zIndex: 20,
        }}
      >
        {/* System Title */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div
            style={{
              width: 10,
              height: 10,
              borderRadius: 2,
              backgroundColor: theme.colors.cyanPrimary,
              boxShadow: theme.colors.cyanGlow,
            }}
          />
          <span
            style={{
              fontFamily: theme.typography.mono,
              fontSize: 13,
              fontWeight: 'bold',
              color: theme.colors.textLight,
              letterSpacing: 1.5,
            }}
          >
            SOSDaR24 RAIL TELEMETRY
          </span>
          <span
            style={{
              fontFamily: theme.typography.mono,
              fontSize: 10,
              color: theme.colors.textMuted,
              paddingLeft: 8,
              borderLeft: '1px solid rgba(255, 255, 255, 0.15)',
            }}
          >
            SYS VER 2.4.0
          </span>
        </div>

        {/* Sensor Diagnostic Status Chips */}
        <div style={{ display: 'flex', gap: 8 }}>
          {renderSensorBadge('CAM', defaultSensors.camera)}
          {renderSensorBadge('TELE15', defaultSensors.tele15)}
          {renderSensorBadge('PANDAR64', defaultSensors.pandar64)}
          {renderSensorBadge('ODOM', defaultSensors.odometry)}
        </div>

        {/* Frame / FPS Counter */}
        <div
          style={{
            fontFamily: theme.typography.mono,
            fontSize: 11,
            color: theme.colors.cyanPrimary,
            letterSpacing: 1.0,
          }}
        >
          FRAME <span style={{ color: '#ffffff', fontWeight: 'bold' }}>{frameIdx}</span> / {totalFrames}{' '}
          <span style={{ color: theme.colors.textMuted }}>({fps} FPS)</span>
        </div>
      </div>

      {/* 2. Bottom-Left Glassmorphic Instrument Cluster */}
      <div
        style={{
          position: 'absolute',
          bottom: 40,
          left: 28,
          width: 380,
          padding: '16px 18px',
          ...theme.glassmorphism.panel,
          border: dangerActive
            ? '1px solid rgba(255, 34, 71, 0.65)'
            : '1px solid rgba(0, 243, 255, 0.28)',
          boxShadow: dangerActive ? theme.colors.redDangerGlow : undefined,
          display: 'flex',
          gap: 16,
          alignItems: 'center',
          zIndex: 20,
        }}
      >
        {/* Circular Speedometer Arc */}
        <div style={{ position: 'relative', width: 130, height: 130, flexShrink: 0 }}>
          <svg width={130} height={130} viewBox="0 0 130 130">
            <defs>
              <linearGradient id="speedGaugeGrad" x1="0" y1="1" x2="1" y2="0">
                <stop offset="0%" stopColor="#00f3ff" />
                <stop offset="65%" stopColor="#00ff88" />
                <stop offset="100%" stopColor="#ff2247" />
              </linearGradient>
            </defs>

            {/* Gauge Background Track (240 deg arc) */}
            <circle
              cx="65"
              cy="65"
              r={radius}
              fill="none"
              stroke="rgba(255, 255, 255, 0.08)"
              strokeWidth="9"
              strokeDasharray={`${arcLength} ${circumference}`}
              strokeDashoffset="0"
              transform="rotate(150 65 65)"
              strokeLinecap="round"
            />

            {/* Gauge Active Progress Arc */}
            <circle
              cx="65"
              cy="65"
              r={radius}
              fill="none"
              stroke={dangerActive ? theme.colors.redDanger : 'url(#speedGaugeGrad)'}
              strokeWidth="9"
              strokeDasharray={`${arcLength} ${circumference}`}
              strokeDashoffset={strokeDashoffset}
              transform="rotate(150 65 65)"
              strokeLinecap="round"
              filter={
                dangerActive
                  ? 'drop-shadow(0 0 6px #ff2247)'
                  : 'drop-shadow(0 0 6px rgba(0, 243, 255, 0.6))'
              }
            />
          </svg>

          {/* Speed Center Readout */}
          <div
            style={{
              position: 'absolute',
              top: '50%',
              left: '50%',
              transform: 'translate(-50%, -50%)',
              textAlign: 'center',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
            }}
          >
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 26,
                fontWeight: 'bold',
                color: dangerActive ? theme.colors.redDanger : theme.colors.textLight,
                lineHeight: 1,
              }}
            >
              {speedKmh.toFixed(1)}
            </span>
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 9,
                color: theme.colors.textMuted,
                letterSpacing: 1.2,
                marginTop: 2,
              }}
            >
              KM / H
            </span>
          </div>
        </div>

        {/* Odometry & Heading Telemetry Readouts */}
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
          {/* Compass Heading */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              paddingBottom: 4,
              borderBottom: '1px solid rgba(255, 255, 255, 0.08)',
            }}
          >
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 10,
                color: theme.colors.textMuted,
                letterSpacing: 1.0,
              }}
            >
              HEADING
            </span>
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 12,
                fontWeight: 'bold',
                color: theme.colors.cyanPrimary,
              }}
            >
              {heading.degrees}° {heading.cardinal}
            </span>
          </div>

          {/* Odometry Cartesian Coordinates */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
            <div>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 9, color: theme.colors.textMuted }}>
                X:{' '}
              </span>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 11, color: '#f0f6fc' }}>
                {odometry.x.toFixed(2)}m
              </span>
            </div>
            <div>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 9, color: theme.colors.textMuted }}>
                Y:{' '}
              </span>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 11, color: '#f0f6fc' }}>
                {odometry.y.toFixed(2)}m
              </span>
            </div>
            <div>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 9, color: theme.colors.textMuted }}>
                Z:{' '}
              </span>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 11, color: '#f0f6fc' }}>
                {odometry.z.toFixed(2)}m
              </span>
            </div>
            <div>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 9, color: theme.colors.textMuted }}>
                DIST:{' '}
              </span>
              <span style={{ fontFamily: theme.typography.mono, fontSize: 11, color: '#00ff88' }}>
                {(odometry.distanceTravelledM ?? 0).toFixed(1)}m
              </span>
            </div>
          </div>

          {/* Danger Status Ribbon */}
          <div
            style={{
              marginTop: 4,
              padding: '4px 8px',
              borderRadius: 3,
              backgroundColor: dangerActive ? 'rgba(255, 34, 71, 0.25)' : 'rgba(0, 255, 136, 0.12)',
              border: `1px solid ${dangerActive ? '#ff2247' : '#00ff88'}`,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
            }}
          >
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 9.5,
                fontWeight: 'bold',
                color: dangerActive ? '#ff2247' : '#00ff88',
                letterSpacing: 1.0,
              }}
            >
              {dangerActive ? '⚠️ COLLISION ALERT' : 'STATUS: CLEAR'}
            </span>
            <span
              style={{
                fontFamily: theme.typography.mono,
                fontSize: 8.5,
                color: dangerActive ? '#ff8090' : theme.colors.textMuted,
              }}
            >
              {dangerActive ? 'BRAKE ACTIVE' : 'NOMINAL'}
            </span>
          </div>
        </div>
      </div>
    </>
  );
};
