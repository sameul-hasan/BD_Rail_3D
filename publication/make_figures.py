"""Generate publication-quality figures for the SOSDaR24 / BD-Rail24 v3.0 paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sosdar24 as sd
from sosdar24.viz import overlay_camera

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def fig_dataset_comparison():
    s_sos = json.loads(Path("outputs/stats/summary.json").read_text())["summary"]
    s_bd = json.loads(Path("outputs/bd_stats/summary.json").read_text())["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)

    c_sos = dict(sorted(s_sos["objects_by_type"].items(), key=lambda kv: kv[1]))
    c_bd = dict(sorted(s_bd["objects_by_type"].items(), key=lambda kv: kv[1]))

    ax1.barh(list(c_sos.keys()), list(c_sos.values()), color="#4C72B0", alpha=0.88)
    ax1.set_title("SOSDaR24 (100 Scenes, 3 Classes)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Annotated Object Count")
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(list(c_bd.keys()), list(c_bd.values()), color="#DD8452", alpha=0.92)
    ax2.set_title("BD-Rail24 v3.0 (100 Scenes, 15 Classes)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Annotated Object Count")
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "fig1_class_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_bd_environments():
    root = Path("BD_Rail24")
    picks = [
        (4, 25, "Dhaka Urban"),
        (34, 25, "Station Platform"),
        (42, 25, "Level Crossing"),
        (57, 25, "River Bridge"),
        (82, 25, "Multi-Track Junction"),
        (89, 25, "Rural Floodplain"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12, 13.5), dpi=180)
    for ax, (sid, fid, label) in zip(axes.flat, picks):
        sc = sd.Scene(sd.find_scene(sid, root))
        md = sc.raw.get("metadata", {})
        gauge_t = str(md.get("gauge_type", "")).title()
        weather = str(md.get("weather", "")).replace("_", " ").title()
        img = overlay_camera(sc.frame(fid), lidar="tele15")
        ax.imshow(img)
        ax.set_title(f"{label} ({gauge_t} Gauge, {weather})", fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(OUT / "fig2_bd_environments.png", bbox_inches="tight")
    plt.close(fig)


def fig_eval_metrics():
    e_bd_g = json.loads(Path("outputs/eval_bd_geo.json").read_text())
    e_bd_t = json.loads(Path("outputs/eval_bd_tags.json").read_text())
    e_sos_g = json.loads(Path("outputs/eval_sosdar_geo.json").read_text())
    e_sos_t = json.loads(Path("outputs/eval_sosdar_tags.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=200)

    labels = ["SOSDaR24\n(Geo)", "SOSDaR24\n(Tag-Assisted)", "BD-Rail24 Test\n(Geo)", "BD-Rail24 Test\n(Tag-Assisted)"]
    r50 = [e_sos_g["track_rmse_50m"], e_sos_t["track_rmse_50m"], e_bd_g["track_rmse_50m"], e_bd_t["track_rmse_50m"]]
    r100 = [e_sos_g["track_rmse_100m"], e_sos_t["track_rmse_100m"], e_bd_g["track_rmse_100m"], e_bd_t["track_rmse_100m"]]
    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w / 2, r50, w, label="RMSE @ 50 m", color="#4C72B0")
    ax1.bar(x + w / 2, r100, w, label="RMSE @ 100 m", color="#55A868")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Lateral Error RMSE (m)")
    ax1.set_title("Track Extraction Lateral RMSE", fontsize=11, fontweight="bold")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    rec = [e_sos_g["recall"], e_sos_t["recall"], e_bd_g["recall"], e_bd_t["recall"]]
    drec = [e_sos_g["dangerous_recall"], e_sos_t["dangerous_recall"], e_bd_g["dangerous_recall"], e_bd_t["dangerous_recall"]]
    ax2.bar(x - w / 2, [v * 100 for v in rec], w, label="Obstacle Recall (%)", color="#C44E52")
    ax2.bar(x + w / 2, [v * 100 for v in drec], w, label="Dangerous Recall (%)", color="#8172B3")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Obstacle & Safety-Critical Recall", fontsize=11, fontweight="bold")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "fig3_eval_metrics.png", bbox_inches="tight")
    plt.close(fig)


def fig_weather_gauge_breakdown():
    e_bd = json.loads(Path("outputs/eval_bd_geo.json").read_text())["breakdown"]
    weathers = list(e_bd["weather"].keys())
    gauges = list(e_bd["gauge_type"].keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=200)

    x_w = np.arange(len(weathers))
    w = 0.36
    rmse_w = [e_bd["weather"][k]["track_rmse_50m"] * 100.0 for k in weathers]
    drec_w = [e_bd["weather"][k]["dangerous_recall"] * 100.0 for k in weathers]

    ax1_r = ax1.twinx()
    b1 = ax1.bar(x_w - w / 2, drec_w, w, color="#8172B3", label="Dangerous Recall (%)")
    b2 = ax1_r.bar(x_w + w / 2, rmse_w, w, color="#4C72B0", label="RMSE @ 50m (cm)")
    ax1.set_xticks(x_w)
    ax1.set_xticklabels([s.replace("_", "\n") for s in weathers], fontsize=8.5)
    ax1.set_ylabel("Dangerous Recall (%)", color="#8172B3")
    ax1.set_ylim(0, 128)
    ax1_r.set_ylabel("Lateral RMSE @ 50m (cm)", color="#4C72B0")
    ax1_r.set_ylim(0, max(rmse_w) * 1.45)
    ax1.set_title("BD-Rail24 Test Split by Weather / Lighting", fontsize=10.5, fontweight="bold")
    ax1.legend([b1, b2], ["Dangerous Recall (%)", "RMSE @ 50m (cm)"], loc="upper right", ncol=2, fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    x_g = np.arange(len(gauges))
    drec_g = [e_bd["gauge_type"][k]["dangerous_recall"] * 100.0 for k in gauges]
    gerr_g = [e_bd["gauge_type"][k]["gauge_error_m"] * 100.0 for k in gauges]

    ax2_r = ax2.twinx()
    b3 = ax2.bar(x_g - w / 2, drec_g, w, color="#55A868", label="Dangerous Recall (%)")
    b4 = ax2_r.bar(x_g + w / 2, gerr_g, w, color="#DD8452", label="Gauge Error (cm)")
    ax2.set_xticks(x_g)
    ax2.set_xticklabels([f"{g.title()} Gauge" for g in gauges], fontsize=9.5)
    ax2.set_ylabel("Dangerous Recall (%)", color="#55A868")
    ax2.set_ylim(0, 128)
    ax2_r.set_ylabel("Gauge Estimation Error (cm)", color="#DD8452")
    ax2_r.set_ylim(0, max(gerr_g) * 1.45)
    ax2.set_title("BD-Rail24 Test Split by Track Gauge", fontsize=10.5, fontweight="bold")
    ax2.legend([b3, b4], ["Dangerous Recall (%)", "Gauge Error (cm)"], loc="upper left", ncol=2, fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT / "fig4_weather_gauge_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def fig_sosdar_vs_bd_reference():
    """Side-by-side raw camera comparison of SOSDaR24 benchmarks vs BD-Rail24 v3.0 PBR."""
    sos_picks = [
        (1, 25, "SOSDaR24 Scene 001 (Urban Curve)"),
        (11, 25, "SOSDaR24 Scene 011 (Corridor & Overbridge)"),
        (93, 25, "SOSDaR24 Scene 093 (Buildings & Catenary)"),
    ]
    bd_root = Path("BD_Rail24")
    bd_picks = [
        (4, 25, "BD-Rail24 v3.0 Scene 004 (Dhaka)"),
        (34, 25, "BD-Rail24 v3.0 Scene 034 (Station)"),
        (57, 25, "BD-Rail24 v3.0 Scene 057 (Truss Bridge)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), dpi=180)
    for col, (sid, fid, title) in enumerate(sos_picks):
        sc = sd.Scene(sd.find_scene(sid, Path(".")))
        axes[0, col].imshow(sc.frame(min(fid, len(sc) - 1)).image("camera"))
        axes[0, col].set_title(title, fontsize=10.5, fontweight="bold")
        axes[0, col].axis("off")
    for col, (sid, fid, title) in enumerate(bd_picks):
        sc = sd.Scene(sd.find_scene(sid, bd_root))
        axes[1, col].imshow(sc.frame(min(fid, len(sc) - 1)).image("camera"))
        axes[1, col].set_title(title, fontsize=10.5, fontweight="bold")
        axes[1, col].axis("off")
    plt.tight_layout()
    fig.savefig(OUT / "fig5_sosdar_vs_bd_reference.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_dataset_comparison()
    fig_bd_environments()
    fig_eval_metrics()
    fig_weather_gauge_breakdown()
    fig_sosdar_vs_bd_reference()
    print(f"Saved publication figures to {OUT}")
