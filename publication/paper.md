# BD-Rail24 and an Open Interpretable LiDAR Perception Toolkit for South Asian Railway Safety

**Author:** Sameul  
**Repository / Toolkit:** `sosdar24` (v0.1.0)  

---

## Abstract

On-board LiDAR perception for railway track extraction and obstacle detection is critical for preventing level-crossing and track-intrusion accidents, yet existing public benchmarks such as SOSDaR24 focus exclusively on European standard-gauge urban corridors. In this work, we present:
1. An open-source Python toolkit (`sosdar24`) and Remotion broadcast renderer that standardize OpenLABEL v1.0.0 parsing, binary PCD I/O, coordinate transforms, camera/BEV visualization, and dataset auditing for SOSDaR24.
2. **BD-Rail24 v3.0**, a **100-scene, 12,000-frame** (`36,000` sensor files, `28 GB`) Bangladesh-specific synthetic railway benchmark rendered with Open3D Filament Vulkan 3D PBR materials (seamless normal-mapped ballast/sleepers/facades, cast shadows, ambient occlusion, atmospheric skydome) and occlusion-aware 3D `RaycastingScene` LiDAR, spanning five dataset parts (`BD_Rail24_part_01..05`), three gauges (Broad `1.676 m`, Meter `1.000 m`, Dual `1.676 m + 1.000 m`), six local railway corridors, five weather and lighting regimes (including winter *kuasha* fog, monsoon rain, and nighttime locomotive headlights), 15 South Asian obstacle classes, and stratified `70 / 15 / 15` train/val/test splits.
3. A transparent, geometry-driven **interpretable LiDAR perception pipeline** evaluated on both datasets. On the held-out BD-Rail24 `test` split (360 sampled frames), the geometric baseline achieves **97.2%** track detection rate, **0.119 m** lateral RMSE at 50 m, **87.7%** obstacle recall, and **89.6%** safety-critical dangerous-obstacle recall, while semantic tag assistance reduces lateral RMSE by more than **2.4×** to **0.048 m** (`0.060 m` gauge error).

---

## 1. Introduction

Railway transport in Bangladesh faces unique operational hazards: unmanned level crossings, dense urban bazaar encroachment along rail corridors, crowded station platforms, multi-track junctions, livestock on rural embankments, dense winter fog (*kuasha*), and heavy monsoon storms. While deep learning detectors offer strong benchmarks, safety-critical railway certification demands *interpretable* perception pipelines whose decisions can be traced to explicit geometric rules (Iglesias et al., *IEEE Sensors Journal*, 2026).

---

## 2. SOSDaR24 Toolkit & Full Dataset Audit

Using `sosdar24 stats -j 20`, we audited all 100 SOSDaR24 scenes (~69 GB):
- **Frames**: 22,208 total (`22,208` Tele-15 PCDs, `22,208` Pandar64 PCDs, `22,035` camera PNGs), spanning 24.70 km across `urban_01`–`urban_10`.
- **Objects**: 146 static, 97 dynamic, and 241 dangerous objects (`146` obstacles, `87` pedestrians, `10` cars).
- **Integrity Findings**: Scene `064_urban_04_03_00` is missing its `.log` file and has 27/200 camera PNGs on disk.
- **Inferred Semantic Tags**: `30: ballast`, `31: fastening`, `32: rail`, `33: sleeper`.

---

## 3. BD-Rail24 v3.0: 100-Scene Bangladesh PBR Railway Benchmark

BD-Rail24 (`BD_Rail24/`) uses the exact OpenLABEL v1.0.0 schema, dual-LiDAR setup (`pandar64` + `tele15`), and `1232×1028` pinhole camera intrinsics of SOSDaR24, generated with headless Vulkan 3D PBR rendering and 3D raycast LiDAR:
- **100 Scenes / 12,000 Frames** (`36,000` sensor files across `BD_Rail24_part_01..05`, `28 GB`, `0` missing files, `595.0 s` simulated travel over `7.14 km`, ≈`40,315` Pandar64 and `11,902` Tele-15 points/frame).
- **Three Authentic Gauges**: Broad Gauge (`1.676 m`, 36 scenes), Meter Gauge (`1.000 m`, 32 scenes), and Dual Gauge (`1.676 m` outer + `1.000 m` inner third rail, 32 scenes).
- **Six Corridors (18 Paths)**: `dhaka` (20), `station` (16), `crossing` (20), `bridge` (14, Jamuna truss & Padma viaduct), `junction` (14, parallel siding + `parked_wagon`), and `floodplain` (16).
- **Five Weather & Lighting Regimes**: `clear_day` (35), `overcast_haze` (15), `monsoon_rain` (20), `winter_fog` (15, *kuasha*), and `night` (15, twin locomotive spotlights + active LiDAR).
- **15 Obstacle Classes**: 259 annotated objects (98 static, 161 dynamic, 198 dangerous; `18,218` Pandar64 and `17,386` Tele-15 cuboid object-frames) plus 4 zero-obstacle scenes and 8 safe-bystander hard-negative scenes.
- **Stratified Splits**: `70` train / `15` val / `15` test scenes in `info/splits.json`.

![SOSDaR24 vs BD-Rail24 v3.0 Reference Parity](figures/fig5_sosdar_vs_bd_reference.png)

![BD-Rail24 Environments](figures/fig2_bd_environments.png)

![Object Class Distributions](figures/fig1_class_distribution.png)

---

## 4. Interpretable LiDAR Perception Pipeline

1. **Sliding-Window Rail Extraction**: Estimates local track-bed height `z_bed` (20th percentile) per longitudinal window, pairs rail-head ridges under adaptive gauge constraints, and fits a smooth cubic centerline with normal-offset rail polylines.
2. **Corridor & Ground Filtering**: Retains points within `±4.5 m` laterally and `0.28–3.20 m` above the extracted rail plane.
3. **Euclidean Clustering & Interpretable Risk**: Clusters foreground points (`eps = 0.85 m`), fits PCA-yaw 3D bounding boxes, and flags `dangerous` based on explicit lateral clearance intrusion (`<= 1.25 m` from nearest rail head) and height above rail (`>= 0.30 m`).

---

## 5. Quantitative Evaluation

| Benchmark (Mode) | Frames | Track Det. Rate | RMSE @ 50m | RMSE @ 100m | Gauge Error | Recall | Dangerous Recall |
|---|---|---|---|---|---|---|---|
| **SOSDaR24 (Geometric)** | 247 | 100.0% | 1.620 m | 1.917 m | 0.041 m | 58.6% | 58.6% |
| **SOSDaR24 (Tag-Assisted)** | 247 | 100.0% | 1.497 m | 1.504 m | 0.020 m | 48.3% | 39.7% |
| **BD-Rail24 Test (Geometric)** | 360 | **97.2%** | 0.119 m | 0.135 m | 0.160 m | 87.7% | **89.6%** |
| **BD-Rail24 Test (Tag-Assisted)** | 360 | 93.6% | **0.048 m** | **0.060 m** | **0.060 m** | **87.9%** | 87.9% |

![Evaluation Metrics](figures/fig3_eval_metrics.png)

![Weather and Gauge Breakdown](figures/fig4_weather_gauge_breakdown.png)

---

## 6. Conclusion

We reconstructed the SOSDaR24 project into a tested Python toolkit with Remotion video rendering, audited the full 69 GB dataset, built the 100-scene **BD-Rail24 v3.0** 3D PBR multi-gauge and adverse-weather railway benchmark, and evaluated an interpretable LiDAR detection pipeline across both datasets.
