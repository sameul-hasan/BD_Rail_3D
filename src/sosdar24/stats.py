"""Dataset-wide statistics and integrity checks."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .index import SceneInfo, discover
from .openlabel import Scene
from .pcd import read_pcd

DIST_BINS = [0, 25, 50, 75, 100, 125, 150, 200, 1000]


def scene_stats(info: SceneInfo, pcd_stride: int = 25) -> dict:
    """Statistics for one scene. PCDs are sampled every ``pcd_stride`` frames."""
    sc = Scene(info)
    r: dict = {
        "scene": info.name, "id": info.id, "map": info.map, "path": info.path_name,
        "n_static_name": info.n_static, "n_dynamic_name": info.n_dynamic,
        "frames": len(sc), "has_log": info.log is not None,
    }
    # files on disk vs. referenced in JSON
    missing = Counter()
    for s in sc.sensors:
        d = info.streams_dir / s
        on_disk = {p.name for p in d.iterdir()} if d.is_dir() else set()
        referenced = {sc.frame(i).uri(s).name for i in sc.frame_ids}
        r[f"files_{s}"] = len(on_disk)
        missing[s] = len(referenced - on_disk)
        r[f"unreferenced_{s}"] = len(on_disk - referenced)
    r["missing_files"] = sum(missing.values())

    # objects
    obs = sc.obstacles
    r["objects_by_type"] = dict(Counter(o.type for o in obs))
    dyn_flags, danger_flags = {}, {}
    sizes = defaultdict(list)
    dist_hist = defaultdict(lambda: np.zeros(len(DIST_BINS) - 1, dtype=np.int64))
    boxes_per_sensor = Counter()
    track_ok = True
    for f in sc:
        for a in f.cuboids():
            sensor = a.coordinate_system
            boxes_per_sensor[sensor] += 1
            dyn_flags.setdefault(a.uid, a.dynamic)
            danger_flags[a.uid] = danger_flags.get(a.uid, False) or a.dangerous
            if sensor == "pandar64":
                sizes[a.cls].append(a.size.tolist())
                h, _ = np.histogram([a.distance], bins=DIST_BINS)
                dist_hist[a.cls] += h
        if len(f.rails()) < 2:
            track_ok = False
    r["n_dynamic_objects"] = int(sum(dyn_flags.values()))
    r["n_static_objects"] = int(len(dyn_flags) - sum(dyn_flags.values()))
    r["n_dangerous_objects"] = int(sum(danger_flags.values()))
    r["boxes_per_sensor"] = dict(boxes_per_sensor)
    r["rails_every_frame"] = track_ok
    r["box_sizes"] = {k: np.asarray(v).mean(0).round(3).tolist() for k, v in sizes.items()}
    r["box_dist_hist"] = {k: v.tolist() for k, v in dist_hist.items()}

    # point clouds (sampled)
    pts = defaultdict(list)
    tag_counts: Dict[str, Counter] = defaultdict(Counter)
    for i in sc.frame_ids[::pcd_stride]:
        f = sc.frame(i)
        for s in sc.lidars:
            try:
                pc = read_pcd(f.uri(s))
            except FileNotFoundError:
                continue
            pts[s].append(len(pc))
            t, c = np.unique(pc["object_tag"], return_counts=True)
            tag_counts[s].update(dict(zip(t.tolist(), c.tolist())))
    r["mean_points"] = {s: float(np.mean(v)) for s, v in pts.items()}
    r["tag_counts"] = {s: dict(c) for s, c in tag_counts.items()}
    traj = sc.ego_trajectory()
    r["distance_travelled_m"] = float(np.linalg.norm(np.diff(traj, axis=0), axis=1).sum())
    ts = [sc.frame(i).timestamp_ms for i in (sc.frame_ids[0], sc.frame_ids[-1])]
    r["duration_s"] = (ts[1] - ts[0]) / 1000.0 if None not in ts else None
    return r


def _worker(args):
    info, stride = args
    try:
        return scene_stats(info, stride)
    except Exception as e:  # keep going, report later
        return {"scene": info.name, "error": repr(e)}


def dataset_stats(root=None, out_dir: Path = Path("outputs/stats"), jobs: int = 8,
                  pcd_stride: int = 25, scenes: Optional[List[SceneInfo]] = None, progress: bool = True) -> dict:
    """Compute stats for all scenes and write ``scenes.csv``, ``summary.json`` and ``summary.md``."""
    from tqdm import tqdm

    infos = scenes if scenes is not None else discover(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        it = ex.map(_worker, [(i, pcd_stride) for i in infos])
        rows = list(tqdm(it, total=len(infos), desc="stats", disable=not progress))
    rows.sort(key=lambda r: r["scene"])
    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]

    summary = _aggregate(ok)
    summary["errors"] = errors
    (out_dir / "summary.json").write_text(json.dumps({"summary": summary, "scenes": rows}, indent=1, default=str))
    _write_csv(ok, out_dir / "scenes.csv")
    (out_dir / "summary.md").write_text(_markdown(summary))
    return summary


def _aggregate(rows: List[dict]) -> dict:
    s: dict = {"scenes": len(rows)}
    s["frames_total"] = int(sum(r["frames"] for r in rows))
    for key in [k for k in (rows[0] if rows else {}) if k.startswith("files_")]:
        s[key] = int(sum(r.get(key, 0) for r in rows))
    s["missing_files"] = int(sum(r["missing_files"] for r in rows))
    s["scenes_without_log"] = [r["scene"] for r in rows if not r["has_log"]]
    s["scenes_without_rails_every_frame"] = [r["scene"] for r in rows if not r["rails_every_frame"]]
    s["frames_per_scene"] = {
        "min": int(min(r["frames"] for r in rows)), "max": int(max(r["frames"] for r in rows)),
        "mean": float(np.mean([r["frames"] for r in rows])),
    }
    s["scenes_per_path"] = dict(sorted(Counter(r["path"] for r in rows).items()))
    s["objects_by_type"] = dict(sum((Counter(r["objects_by_type"]) for r in rows), Counter()))
    s["static_objects"] = int(sum(r["n_static_objects"] for r in rows))
    s["dynamic_objects"] = int(sum(r["n_dynamic_objects"] for r in rows))
    s["dangerous_objects"] = int(sum(r["n_dangerous_objects"] for r in rows))
    s["name_vs_annotation_mismatch"] = [
        r["scene"] for r in rows
        if (r["n_static_name"], r["n_dynamic_name"]) != (r["n_static_objects"], r["n_dynamic_objects"])
    ]
    s["boxes_per_sensor"] = dict(sum((Counter(r["boxes_per_sensor"]) for r in rows), Counter()))
    hist = defaultdict(lambda: np.zeros(len(DIST_BINS) - 1, dtype=np.int64))
    for r in rows:
        for k, v in r["box_dist_hist"].items():
            hist[k] += np.asarray(v)
    s["box_dist_hist"] = {k: v.tolist() for k, v in hist.items()}
    s["mean_points"] = {}
    tags: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        for sensor, c in r["tag_counts"].items():
            tags[sensor].update({int(k): v for k, v in c.items()})
    for sensor in tags:
        s["mean_points"][sensor] = float(np.mean([r["mean_points"][sensor] for r in rows if sensor in r["mean_points"]]))
    s["tag_fraction"] = {
        sensor: {int(k): v / sum(c.values()) for k, v in sorted(c.items())} for sensor, c in tags.items()
    }
    s["distance_travelled_km"] = float(sum(r["distance_travelled_m"] for r in rows) / 1000)
    s["duration_total_s"] = float(sum(r["duration_s"] or 0 for r in rows))
    return s


def _write_csv(rows: List[dict], path: Path) -> None:
    cols = ["scene", "id", "map", "path", "frames", "duration_s", "distance_travelled_m", "has_log",
            "n_static_name", "n_dynamic_name", "n_static_objects", "n_dynamic_objects", "n_dangerous_objects",
            "missing_files", "rails_every_frame"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ["objects_by_type", "mean_points"])
        for r in rows:
            w.writerow([r.get(c) for c in cols] + [json.dumps(r["objects_by_type"]), json.dumps(r["mean_points"])])


def _markdown(s: dict) -> str:
    from . import tags as tagmod

    lines = ["# SOSDaR24 dataset statistics", ""]
    lines += [
        "| metric | value |", "|---|---|",
        f"| scenes | {s['scenes']} |",
        f"| frames (total) | {s['frames_total']} |",
    ]
    for k, v in s.items():
        if k.startswith("files_"):
            lines.append(f"| files on disk – {k[6:]} | {v} |")
    lines += [
        f"| frames per scene (min / mean / max) | {s['frames_per_scene']['min']} / {s['frames_per_scene']['mean']:.1f} / {s['frames_per_scene']['max']} |",
        f"| simulated duration | {s['duration_total_s']:.1f} s |",
        f"| distance travelled | {s['distance_travelled_km']:.2f} km |",
        f"| static / dynamic / dangerous objects | {s['static_objects']} / {s['dynamic_objects']} / {s['dangerous_objects']} |",
        f"| missing referenced files | {s['missing_files']} |",
        f"| scenes without .log | {', '.join(s['scenes_without_log']) or '–'} |",
        f"| scenes with missing rails in some frame | {', '.join(s['scenes_without_rails_every_frame']) or '–'} |",
        f"| folder name ≠ annotated static/dynamic counts | {', '.join(s['name_vs_annotation_mismatch']) or '–'} |",
        "",
        "## Objects by type", "", "| type | count |", "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in sorted(s["objects_by_type"].items())]
    lines += ["", "## Cuboid annotations per sensor (object-frames)", "", "| sensor | boxes |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(s["boxes_per_sensor"].items())]
    lines += ["", "## Pandar64 box distance histogram", "",
              "| class | " + " | ".join(f"{a}-{b} m" for a, b in zip(DIST_BINS[:-1], DIST_BINS[1:])) + " |",
              "|---|" + "---|" * (len(DIST_BINS) - 1)]
    lines += [f"| {k} | " + " | ".join(str(x) for x in v) + " |" for k, v in sorted(s["box_dist_hist"].items())]
    lines += ["", "## Scenes per path", "", "| path | scenes |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["scenes_per_path"].items()]
    lines += ["", "## LiDAR semantic tags (sampled frames)", ""]
    for sensor, frac in s["tag_fraction"].items():
        lines += [f"### {sensor} (≈{s['mean_points'][sensor]:.0f} points/frame)", "", "| tag | name | fraction |", "|---|---|---|"]
        lines += [f"| {k} | {tagmod.name(k)}{' *' if k in tagmod.INFERRED_TAGS else ''} | {v:.4%} |" for k, v in frac.items()]
        lines.append("")
    lines.append("`*` custom railway tag, name inferred from geometry.")
    if s.get("errors"):
        lines += ["", "## Errors", ""] + [f"- {e['scene']}: {e['error']}" for e in s["errors"]]
    return "\n".join(lines) + "\n"

