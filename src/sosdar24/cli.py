"""``sosdar24`` command line interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from .index import default_root, discover, find_scene
from .openlabel import Scene


def _scene(args) -> Scene:
    return Scene(find_scene(args.scene, args.root))


def _out(path: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cmd_list(args):
    scenes = discover(args.root, split=getattr(args, "split", None))
    print(f"{'id':>3}  {'name':<22} {'path':<14} {'static':>6} {'dyn':>4}  log")
    for s in scenes:
        print(f"{s.id:>3}  {s.name:<22} {s.path_name:<14} {s.n_static:>6} {s.n_dynamic:>4}  {'yes' if s.log else 'NO'}")
    print(f"{len(scenes)} scenes under {Path(args.root).resolve()}")


def cmd_info(args):
    sc = _scene(args)
    f0 = sc.frame(sc.frame_ids[0])
    print(sc)
    print(f"  dir       : {sc.dir}")
    print(f"  path      : {sc.info.path_name}   log: {sc.info.log or 'missing'}")
    sensors = ", ".join("%s (%s)" % (s, sc.streams[s].get("type")) for s in sc.sensors)
    print(f"  sensors   : {sensors}")
    w, h = sc.image_size()
    print(f"  camera    : {w}x{h}, K=\n{sc.intrinsics()[:, :3].round(2)}")
    print(f"  frames    : {len(sc)}  t0={f0.timestamp_ms}")
    print("  objects   :")
    for o in sc.objects.values():
        ivs = ", ".join(f"{a}-{b}" for a, b in o.frame_intervals[:4]) + (" ..." if len(o.frame_intervals) > 4 else "")
        print(f"    {o.uid:>5} {o.name:<16} {o.type:<11} {ivs}")


def cmd_bev(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .viz import plot_bev

    sc = _scene(args)
    ax = plot_bev(sc.frame(args.frame), args.sensor, color_by=args.color, xlim=(args.xmin, args.xmax),
                  ylim=(-args.ywidth / 2, args.ywidth / 2))
    out = _out(args.output or f"outputs/bev_{sc.info.id:03d}_{args.frame}_{args.sensor}.png")
    ax.figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    print(out)


def cmd_overlay(args):
    import cv2
    from .viz import overlay_camera

    sc = _scene(args)
    img = overlay_camera(sc.frame(args.frame), lidar=None if args.lidar == "none" else args.lidar)
    out = _out(args.output or f"outputs/overlay_{sc.info.id:03d}_{args.frame}.png")
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(out)


def cmd_view3d(args):
    from . import viz

    sc = _scene(args)
    f = sc.frame(args.frame)
    if args.ply:
        out = _out(args.ply)
        viz.export_ply(f, str(out), args.sensor, args.color, args.accumulate)
        print(out)
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit("No display available. Use --ply out.ply to export the colored cloud instead.")
    viz.view3d(f, args.sensor, args.color, args.accumulate)


def cmd_video(args):
    sc = _scene(args)
    out = _out(args.output or f"outputs/{sc.name}.mp4")
    if getattr(args, "backend", "opencv") == "remotion":
        from .remotion import default_export_dir, export_scene_to_remotion, render_remotion_video

        out_dir = default_export_dir(sc)
        manifest = export_scene_to_remotion(
            sc,
            out_dir=out_dir,
            fps=getattr(args, "fps", 20),
            stride=getattr(args, "stride", 1),
            start=getattr(args, "start", 0),
            end=getattr(args, "end", None),
        )
        rendered = render_remotion_video(manifest, out_mp4=out)
        print(rendered)
        return

    from .video import render_scene_video

    gif = out.with_suffix(".gif") if getattr(args, "gif", False) else None
    render_scene_video(
        sc, out, fps=args.fps, stride=args.stride, start=args.start, end=args.end,
        width=args.width, gif=gif,
        detect=getattr(args, "detect", False),
        use_tags=getattr(args, "use_tags", False),
    )
    print(out, gif or "")


def cmd_remotion(args):
    from .remotion import default_export_dir, export_scene_to_remotion, render_remotion_video

    sc = _scene(args)
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else default_export_dir(sc)
    manifest = export_scene_to_remotion(
        sc,
        out_dir=out_dir,
        fps=getattr(args, "fps", 20),
        stride=getattr(args, "stride", 1),
        start=getattr(args, "start", 0),
        end=getattr(args, "end", None),
    )
    if getattr(args, "export_only", False):
        print(f"Exported Remotion manifest to {manifest}")
        print(f"Assets located in {out_dir}")
        return

    out = _out(args.output or f"outputs/{sc.name}_remotion.mp4")
    browser_exe = getattr(args, "browser_executable", "/usr/bin/google-chrome")
    rendered = render_remotion_video(manifest, out_mp4=out, browser_executable=browser_exe)
    print(rendered)


def cmd_stats(args):
    from .stats import dataset_stats

    scenes = discover(args.root, split=getattr(args, "split", None))
    if args.limit:
        scenes = scenes[: args.limit]
    s = dataset_stats(out_dir=Path(args.output), jobs=args.jobs, pcd_stride=args.pcd_stride, scenes=scenes)
    print((Path(args.output) / "summary.md").read_text())
    if s.get("errors"):
        sys.exit(1)


def cmd_generate_bd(args):
    from .bd_gen import generate_bd_dataset

    dirs = generate_bd_dataset(
        Path(args.output),
        n_frames=args.frames,
        preset=args.preset,
        jobs=args.jobs,
    )
    print(f"Generated {len(dirs)} BD-Rail24 scenes ({args.preset}) under {Path(args.output).resolve()}")


def cmd_eval(args):
    import json
    from .detection import evaluate_scenes, evaluate_scenes_breakdown

    infos = discover(args.root, split=getattr(args, "split", None))
    if args.limit:
        infos = infos[: args.limit]
    scenes = [Scene(i) for i in infos]
    fn = evaluate_scenes_breakdown if getattr(args, "breakdown", False) else evaluate_scenes
    res = fn(
        scenes,
        sensor=args.sensor,
        stride=args.stride,
        expected_gauge=args.gauge,
        use_tags=args.use_tags,
    )
    print(json.dumps(res, indent=2))
    if args.output:
        p = _out(args.output)
        p.write_text(json.dumps(res, indent=2))
        print(f"Saved -> {p}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sosdar24", description="SOSDaR24 dataset toolkit")
    p.add_argument("--root", default=str(default_root()), help="dataset root (default: $SOSDAR24_ROOT or cwd)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", help="list scenes")
    s.add_argument("--split", choices=["train", "val", "test"], default=None)
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("info", help="scene details")
    s.add_argument("scene")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("bev", help="bird's-eye-view PNG")
    s.add_argument("scene")
    s.add_argument("-f", "--frame", type=int, default=0)
    s.add_argument("-s", "--sensor", default="pandar64", choices=["pandar64", "tele15"])
    s.add_argument("-c", "--color", default="tag", choices=["tag", "height", "distance", "object"])
    s.add_argument("--xmin", type=float, default=-10)
    s.add_argument("--xmax", type=float, default=160)
    s.add_argument("--ywidth", type=float, default=60)
    s.add_argument("-o", "--output")
    s.set_defaults(func=cmd_bev)

    s = sub.add_parser("overlay", help="camera image with projected LiDAR, rails and boxes")
    s.add_argument("scene")
    s.add_argument("-f", "--frame", type=int, default=0)
    s.add_argument("-l", "--lidar", default="tele15", choices=["tele15", "pandar64", "none"])
    s.add_argument("-o", "--output")
    s.set_defaults(func=cmd_overlay)

    s = sub.add_parser("view3d", help="interactive Open3D viewer (or --ply export)")
    s.add_argument("scene")
    s.add_argument("-f", "--frame", type=int, default=0)
    s.add_argument("-s", "--sensor", default="pandar64", choices=["pandar64", "tele15"])
    s.add_argument("-c", "--color", default="tag", choices=["tag", "height", "distance", "object"])
    s.add_argument("-a", "--accumulate", type=int, default=0, help="merge N previous frames using odometry")
    s.add_argument("--ply", help="write a PLY instead of opening a window")
    s.set_defaults(func=cmd_view3d)

    s = sub.add_parser("video", help="render MP4 (camera overlay + BEV)")
    s.add_argument("scene")
    s.add_argument("-o", "--output")
    s.add_argument("--backend", default="opencv", choices=["opencv", "remotion"],
                   help="rendering backend: 'opencv' (fast overlay) or 'remotion' (React compositor)")
    s.add_argument("--fps", type=int, default=20)
    s.add_argument("--stride", type=int, default=1)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int)
    s.add_argument("--width", type=int, default=1280)
    s.add_argument("--gif", action="store_true", help="also write a downscaled GIF")
    s.add_argument("--detect", action="store_true", help="render live LiDAR detection HUD & BEV radar")
    s.add_argument("--use-tags", action="store_true", help="use semantic tags for track extraction")
    s.set_defaults(func=cmd_video)

    s = sub.add_parser("remotion", help="render Remotion broadcast video (React compositor)")
    s.add_argument("scene", help="scene ID or name (e.g. 85 or 085_urban_05_03_03)")
    s.add_argument("-o", "--output", help="output MP4 path (default: outputs/<scene>_remotion.mp4)")
    s.add_argument("--stride", type=int, default=1, help="subsampling stride (default: 1)")
    s.add_argument("--fps", type=int, default=20, help="frames per second (default: 20)")
    s.add_argument("--export-only", action="store_true", help="export scene manifest and streams without rendering")
    s.add_argument("--out-dir", help="directory for exported assets (default: remotion/public/scenes/<scene_id>)")
    s.add_argument("--start", type=int, default=0, help="start frame index (default: 0)")
    s.add_argument("--end", type=int, default=None, help="end frame index (default: None)")
    s.add_argument("--browser-executable", default="/usr/bin/google-chrome", help="path to Chrome executable")
    s.set_defaults(func=cmd_remotion)

    s = sub.add_parser("stats", help="dataset statistics and integrity report")
    s.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    s.add_argument("--pcd-stride", type=int, default=25, help="sample every Nth frame's point clouds")
    s.add_argument("--split", choices=["train", "val", "test"], default=None)
    s.add_argument("--limit", type=int, help="only the first N scenes")
    s.add_argument("-o", "--output", default="outputs/stats")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("generate-bd", help="generate BD-Rail24 Bangladesh-specific railway dataset")
    s.add_argument("-o", "--output", default="BD_Rail24")
    s.add_argument("--preset", default="full100", choices=["full100", "prototype12"])
    s.add_argument("--frames", type=int, default=None, help="override frames per scene")
    s.add_argument("-j", "--jobs", type=int, default=min(20, os.cpu_count() or 4), help="parallel workers")
    s.set_defaults(func=cmd_generate_bd)

    s = sub.add_parser("eval", help="evaluate interpretable LiDAR track & obstacle detection")
    s.add_argument("-s", "--sensor", default="pandar64", choices=["pandar64", "tele15"])
    s.add_argument("--stride", type=int, default=10)
    s.add_argument("--split", choices=["train", "val", "test"], default=None)
    s.add_argument("--breakdown", action="store_true", help="include corridor, gauge, and weather breakdowns")
    s.add_argument("--limit", type=int, help="only the first N scenes")
    s.add_argument("--gauge", type=float, default=None, help="expected gauge in meters (auto-estimated if omitted)")
    s.add_argument("--use-tags", action="store_true", help="use semantic tags (ablation upper-bound)")
    s.add_argument("-o", "--output", help="optional JSON output path")
    s.set_defaults(func=cmd_eval)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
