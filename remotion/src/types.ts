/**
 * remotion/src/types.ts
 * SOSDaR24 Remotion Video Compositor Type Definitions
 * Authoritative interface contracts for Milestone 1 React Compositor
 */

export interface BBox2D {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type Point2D = [number, number]; // [x, y] in screen pixels
export type Point3D = [number, number, number]; // [x, y, z] in meters

/**
 * 8 projected 3D cuboid corners in viewport pixel space [u, v].
 * Corner ordering follows OpenLABEL / geometry.py convention:
 * 0-3: bottom face (z-) counter-clockwise starting at (+x, +y)
 * 4-7: top face (z+) counter-clockwise starting at (+x, +y)
 */
export type Corners2D = [
  Point2D, Point2D, Point2D, Point2D,
  Point2D, Point2D, Point2D, Point2D
];

/**
 * Cuboid edge indices (0-7) connecting the 8 corners:
 * Bottom face: (0,1), (1,2), (2,3), (3,0)
 * Top face:    (4,5), (5,6), (6,7), (7,4)
 * Pillars:     (0,4), (1,5), (2,6), (3,7)
 */
export type CuboidEdge = [number, number];

export const CUBOID_EDGES: readonly CuboidEdge[] = [
  [0, 1], [1, 2], [2, 3], [3, 0], // Bottom face
  [4, 5], [5, 6], [6, 7], [7, 4], // Top face
  [0, 4], [1, 5], [2, 6], [3, 7], // Vertical pillars
] as const;

export type ObstacleClass =
  | 'pedestrian'
  | 'human'
  | 'cattle'
  | 'animal'
  | 'cow'
  | 'tree'
  | 'vegetation'
  | 'road_sign'
  | 'traffic_sign'
  | 'building'
  | 'structure'
  | 'overbridge'
  | 'bridge'
  | 'obstacle'
  | 'car'
  | 'train'
  | 'truck'
  | 'bicycle'
  | string;

export type DangerAlertLevel = 'safe' | 'caution' | 'warning' | 'danger' | 'critical';

export interface BevPoint {
  x: number; // longitudinal forward distance in meters (0 to 150m)
  y: number; // lateral distance in meters (-30 to +30m, positive = left)
}

export interface ObstacleData {
  uid: string;
  name?: string;
  cls: ObstacleClass;
  distanceM: number;
  dangerous: boolean;
  dynamic: boolean;
  bbox2D?: BBox2D;
  corners2D?: Point2D[]; // 8 projected corners in viewport coordinates
  bevPosition?: BevPoint;
  ttcSeconds?: number; // Time-to-collision in seconds (estimated)
  color?: string; // Optional custom overlay color (hex or rgb)
}

export interface RailData {
  name: string; // 'left_rail' | 'right_rail' | 'centerline' | string
  points2D: Point2D[]; // 2D projected polyline vertices in viewport space
  color?: string; // e.g. '#00ff88' or '#00ccff'
}

export interface OdometryData {
  x: number;
  y: number;
  z: number;
  yaw: number; // heading in radians
  pitch?: number;
  roll?: number;
  distanceTravelledM?: number; // cumulative distance along track
}

export interface SensorStatus {
  camera: 'nominal' | 'degraded' | 'offline' | boolean;
  tele15: 'nominal' | 'degraded' | 'offline' | boolean;
  pandar64: 'nominal' | 'degraded' | 'offline' | boolean;
  odometry: 'nominal' | 'degraded' | 'offline' | boolean;
}

export interface FrameData {
  frameIdx: number;
  timestampMs: number;
  speedKmh: number;
  odometry: OdometryData;
  dangerActive: boolean;
  dangerLevel?: DangerAlertLevel;
  warningMessage?: string;
  obstacles: ObstacleData[];
  rails?: RailData[];
  sensorStatus?: SensorStatus;
}

export interface SceneData {
  sceneId: string;
  sceneName: string;
  pathName: string;
  fps: number;
  durationInFrames: number;
  width: number;
  height: number;
  cameraStream?: string; // Relative asset path or URL to camera MP4
  bevStream?: string; // Relative asset path or URL to BEV MP4
  mapName?: string;
  description?: string;
  frames: FrameData[];
}

/** Component Props Interfaces */

export interface CameraViewProps {
  cameraStream?: string;
  width: number;
  height: number;
  currentFrameData: FrameData;
  showBoxes?: boolean;
  showRails?: boolean;
  showLabels?: boolean;
}

export interface BevRadarViewProps {
  bevStream?: string;
  obstacles: ObstacleData[];
  width?: number;
  height?: number;
  maxRangeM?: number;
  radarRadiusPx?: number;
}

export interface TelemetryHUDProps {
  speedKmh: number;
  odometry: OdometryData;
  dangerActive: boolean;
  fps: number;
  frameIdx: number;
  totalFrames: number;
  sensorStatus?: SensorStatus;
}

export interface ObstacleTrackerProps {
  obstacles: ObstacleData[];
  viewportWidth: number;
  viewportHeight: number;
}

export interface DangerBannerProps {
  active: boolean;
  level?: DangerAlertLevel;
  message?: string;
  nearestObstacle?: ObstacleData;
}

export interface TimelineBarProps {
  currentFrame: number;
  durationInFrames: number;
  fps: number;
  dangerActive: boolean;
  dangerIntervals?: [number, number][];
}

export interface IntroCardProps {
  sceneId: string;
  sceneName: string;
  pathName: string;
  mapName?: string;
  durationInFrames: number;
  fps: number;
  fadeFrameCount?: number;
}
