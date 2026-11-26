<div align="center">

# 🚆 BD_Rail_3D — BD-Rail26 v3.0

**A 3D-PBR synthetic railway perception benchmark for Bangladesh + an open interpretable LiDAR toolkit**

![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![Scenes](https://img.shields.io/badge/scenes-100-brightgreen) ![Frames](https://img.shields.io/badge/frames-12%2C000-brightgreen) ![Gauges](https://img.shields.io/badge/gauges-broad%20%7C%20meter%20%7C%20dual-orange) ![Tests](https://img.shields.io/badge/tests-121%20passed-success) ![Code license](https://img.shields.io/badge/code-MIT-lightgrey)

<img src="docs/media/showcase.gif" alt="BD-Rail24 live detection showcase across six corridors" width="860"/>

**[▶ Open the interactive explorer](https://sameul-hasan.github.io/BD_Rail_3D/)** · [Full-resolution MP4](docs/media/bd_rail24_detection_showcase.mp4) · [Single-scene detection MP4](docs/media/bd_004_dhaka_detect.mp4)

</div>

> The explorer is a standalone JavaScript page in [`docs/index.html`](docs/index.html) (real LiDAR frames and detections from all six corridors). Enable it once with **Settings → Pages → Branch `main` / folder `/docs`**.

---

## ✨ What is inside

| | |
|---|---|
| **Scenes / frames** | 100 scenes · 12,000 frames · 36,000 stream files (`tele15`, `pandar64`, `camera`) · ≈28 GB |
| **Rendering** | Open3D Filament **Vulkan 3D PBR** (normal-mapped ballast, sleepers, facades, cast shadows, ambient occlusion, skydome) |
| **LiDAR** | Occlusion-aware 3D `RaycastingScene` casting for a 64-ch surround Pandar64 and a Risley-prism Tele-15 |
| **Corridors (6)** | `dhaka` · `station` · `crossing` · `bridge` (Jamuna truss / Padma viaduct) · `junction` · `floodplain` |
| **Gauges (3)** | Broad 1.676 m (36) · Meter 1.000 m (32) · Dual 1.676 + 1.000 m (32) |
| **Weather (5)** | `clear_day` 35 · `overcast_haze` 15 · `monsoon_rain` 20 · `winter_fog` 15 · `night` 15 |
| **Objects** | 15 classes, 259 annotated objects (98 static / 161 dynamic / 198 dangerous), 4 empty scenes, 8 safe-bystander hard negatives |
| **Splits** | 70 train / 15 val / 15 test (stratified) |
| **Integrity audit** | 0 missing files · 0 scenes missing rails · 0 folder-name vs annotation mismatches |
| **Format** | ASAM OpenLABEL 1.0.0 + binary PCD (`x y z object_id object_tag`) + 1232×1028 PNG — same layout as SOSDaR24 |

## 🖼️ Visual parity with the SOSDaR24 benchmark

<details open>
<summary><b>Raw SOSDaR24 frames (top) vs BD-Rail24 v3.0 renders (bottom)</b></summary>

![SOSDaR24 vs BD-Rail24](docs/media/fig5_sosdar_vs_bd_reference.png)

</details>

<details>
<summary><b>Six corridors with projected LiDAR, rails and obstacle cuboids</b></summary>

![Six corridors](docs/media/fig2_bd_environments.png)

</details>

<details>
<summary><b>Quality-gate sheet (reference, six environments, LiDAR overlay alignment)</b></summary>

![Quality gate](docs/media/sosdar_vs_bd_pbr_check.png)

</details>

## 🧭 Pipeline

```mermaid
flowchart LR
    A[bd_catalog\n100-scene specs + splits] --> B[bd_meshes + bd_textures\n3D corridor, props, PBR maps]
    B --> C[bd_pbr\nVulkan PBR camera]
    B --> D[bd_pbr\n3D raycast LiDAR]
    C --> E[(OpenLABEL JSON\nPCD + PNG)]
    D --> E
    E --> F[stats\nintegrity audit]
    E --> G[detection\ninterpretable track + obstacles]
    G --> H[video / GIF / Remotion\nlive detection HUD]
```

```mermaid
flowchart TD
    BD[BD-Rail24 v3.0] --> C1[Corridors: dhaka · station · crossing · bridge · junction · floodplain]
    BD --> C2[Gauges: broad · meter · dual]
    BD --> C3[Weather: clear · haze · monsoon · fog · night]
    BD --> C4[15 obstacle classes]
```

## 📊 Interpretable LiDAR detection results (held-out test split, 360 frames)

| Mode | Track det. | RMSE @ 50 m | RMSE @ 100 m | Gauge err. | Recall | Dangerous recall |
|---|---|---|---|---|---|---|
| Geometric | 97.2 % | 0.119 m | 0.135 m | 0.160 m | 87.7 % | **89.6 %** |
| Tag-assisted | 93.6 % | **0.048 m** | **0.060 m** | **0.060 m** | **87.9 %** | 87.9 % |

<details>
<summary><b>Breakdown by weather and gauge (geometric mode)</b></summary>

| Weather | Frames | Track det. | RMSE @ 50 m | Recall | Dangerous recall |
|---|---|---|---|---|---|
| clear_day | 70 | 98.6 % | 0.105 m | 91.7 % | 96.9 % |
| overcast_haze | 66 | 100 % | 0.135 m | 90.6 % | 91.7 % |
| monsoon_rain | 78 | 96.2 % | 0.123 m | 86.8 % | 86.9 % |
| winter_fog | 70 | 95.7 % | 0.130 m | 88.4 % | 85.3 % |
| night | 76 | 96.1 % | 0.103 m | 82.9 % | 89.4 % |

| Gauge | Frames | Track det. | RMSE @ 50 m | Gauge err. | Dangerous recall |
|---|---|---|---|---|---|
| broad | 118 | 96.6 % | 0.108 m | 0.107 m | 81.0 % |
| meter | 112 | 96.4 % | 0.156 m | 0.275 m | 91.9 % |
| dual | 130 | 98.5 % | 0.097 m | 0.110 m | 94.3 % |

Full numbers: [`data/info/eval_bd_geo.json`](data/info/eval_bd_geo.json), [`data/info/eval_bd_tags.json`](data/info/eval_bd_tags.json).

![Metrics](docs/media/fig3_eval_metrics.png)
![Breakdown](docs/media/fig4_weather_gauge_breakdown.png)

</details>

<details>
<summary><b>Objects by type and dataset statistics</b></summary>

Pedestrian 64 · vendor_stall 45 · handcart 30 · track_worker 25 · fallen_tree 17 · cow 15 · parked_wagon 14 · rickshaw 12 · bus 7 · motorcycle 7 · cng 6 · easybike 5 · truck 5 · car 4 · goat 3.
Pandar64 cuboid object-frames: 18,218 · Tele-15: 17,386 · simulated travel 7.14 km (595 s).

Full report: [`data/info/summary.md`](data/info/summary.md), per-scene table: [`data/info/scenes.csv`](data/info/scenes.csv).

![Classes](docs/media/fig1_class_distribution.png)

</details>

## 📦 What is in this repository (and what is not)

| Path | Content |
|---|---|
| `src/sosdar24/` | Toolkit: loaders, geometry, viz, video, detection, BD generator (`bd_*`) |
| `data/annotations/` | **All 100 BD-Rail24 OpenLABEL scene files** (`BD_Rail24_part_0X/<scene>/<scene>.json`, ≈68 MB) |
| `data/info/` | Catalog, `splits.json`, paths, stats and evaluation results |
| `samples/BD_Rail24_sample/` | One complete 8-frame scene (camera PNG + both PCDs + OpenLABEL) to try everything offline |
| `docs/` | Interactive explorer (`index.html`) and README media |
| `publication/` | Paper (LaTeX + Markdown) and figure script |
| `remotion/` | React/Remotion 1080p broadcast compositor |
| `tests/` | 121 tests |

**Not committed:** the 28 GB of raw PNG/PCD streams (above GitHub's per-file/repo limits) and the SOSDaR24 dataset itself (CC BY-NC-ND 4.0, © Vicomtech — get it from [Vicomtech/SOSDaR24](https://github.com/Vicomtech/SOSDaR24)).

### Regenerate the full dataset (deterministic)

```bash
sosdar24 generate-bd -o BD_Rail24 --preset full100 -j 6   # needs a Vulkan GPU; ≈5 min on a GTX 1660 Ti
sosdar24 --root BD_Rail24 stats -j 20 -o outputs/bd_stats  # expect 0 missing files
```

## 🚀 Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[viz3d,gif,dev]"

# try the bundled sample scene
sosdar24 --root samples/BD_Rail24_sample list
sosdar24 --root samples/BD_Rail24_sample overlay 1 -f 3 -l pandar64 -o outputs/overlay_sample.png

# live detection video + GIF for any scene of a full dataset
sosdar24 --root BD_Rail24 video 4 --detect --stride 2 --start 0 --end 58 --fps 15 --gif -o outputs/bd_004.mp4

# evaluate the interpretable detector on the test split
sosdar24 --root BD_Rail24 eval --split test --stride 5 --breakdown -o outputs/eval_bd_geo.json
sosdar24 --root BD_Rail24 eval --split test --stride 5 --use-tags --breakdown -o outputs/eval_bd_tags.json
```

## 🧰 Toolkit features

- **Scene discovery & splits** (`sosdar24.index`): `SOSDaR24_part_*` and `BD_Rail24_part_*`, filtered by `info/splits.json`.
- **PCD I/O** (`sosdar24.pcd`) and **OpenLABEL API** (`sosdar24.openlabel`): lazy `Scene`/`Frame`, rails, 9-DoF cuboids, coordinate transforms.
- **Visualization & video** (`sosdar24.viz`, `sosdar24.video`, `sosdar24.remotion`): BEV, camera overlays, Open3D viewer, H.264 MP4 / palette GIF with a live detection HUD, 1080p Remotion compositor.
- **Interpretable detection** (`sosdar24.detection`): sliding-window multi-gauge rail extraction, spatial-hash Euclidean clustering, clearance-based risk scoring.
- **BD-Rail24 generator** (`bd_catalog`, `bd_meshes`, `bd_textures`, `bd_pbr`, `bd_gen`) and **stats** (`sosdar24.stats`).

### Semantic tags (`object_tag`)

CARLA 0.9.14 ids 0–28 plus custom railway tags: `30` ballast · `31` fastening · `32` rail · `33` sleeper.

## ✅ Tests

```bash
MPLCONFIGDIR=/tmp/mpl pytest -q   # 121 passed (SOSDaR24 integration tests skip when that dataset is absent)
```

## 📄 License & citation

Toolkit code: MIT. BD-Rail24 annotations/media in this repo are generated synthetic data released with the code. SOSDaR24 (not included) is © Vicomtech under CC BY-NC-ND 4.0. If you use SOSDaR24 or the detection method, please cite:

```bibtex
@ARTICLE{11686188,
  author={Iglesias, A. and Apellaniz, J.L. and Aranjuelo, N. and Brandimarte, P. and Irastorza, J. and Nieto, M.},
  journal={IEEE Sensors Journal},
  title={Interpretable Railway Track and Obstacle Detection using On-board LiDAR},
  year={2026},
  doi={10.1109/JSEN.2026.3730546}
}
```
