"""Aggregate scripts/ucf_velocity_probe.py's results.json into the probe's answer.

Run after ucf_velocity_probe.py finishes: `python scripts/ucf_probe_report.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from argus.core.schema import MIN_TORSO_PX

RESULTS = Path("data/ucf_probe/results.json")

# 74h target extraction, per the brief. UCF-Crime clips run at a source fps
# that varies but is documented (and observed in this run's video metadata)
# to cluster around 30 fps -- used only for the video-hours -> frame-count
# conversion in the throughput projection, not for any measured statistic.
ASSUMED_SOURCE_FPS = 30.0
TARGET_HOURS = 74.0


def pct(a: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(a, dtype=float), q)) if a else float("nan")


def main() -> None:
    rows = json.loads(RESULTS.read_text())
    violent = [r for r in rows if r["label"] == "violent"]
    normal = [r for r in rows if r["label"] == "normal"]

    print(f"n clips: {len(rows)} ({len(violent)} violent, {len(normal)} normal)\n")

    # --- Viability -----------------------------------------------------
    all_torso = [t for r in rows for t in r["torso_px"]]
    total_frames = sum(r["n_frames"] for r in rows)
    total_dyad_frames = sum(r["n_frames_dyad"] for r in rows)
    n_pose_failed = sum(1 for r in rows if r["pose_failed"])
    frac_usable_torso = float(np.mean([t >= MIN_TORSO_PX for t in all_torso])) if all_torso else float("nan")

    print("=== Viability ===")
    print(f"frames with >=1 usable dyad: {total_dyad_frames}/{total_frames} "
          f"({100 * total_dyad_frames / total_frames:.1f}%)")
    print(f"median torso px (all detections): {np.median(all_torso):.1f} px "
          f"(MIN_TORSO_PX={MIN_TORSO_PX:.0f} px, {100 * frac_usable_torso:.1f}% of detections clear it)")
    print(f"clips with pose_failed (zero people ever detected): {n_pose_failed}/{len(rows)}")
    print()

    # --- The answer ------------------------------------------------------
    v_peaks = [r["peak_wrist_tl"] for r in violent]
    n_peaks = [r["peak_wrist_tl"] for r in normal]

    print("=== Peak wrist speed, torso-lengths/sec (sanity-filtered) ===")
    print(f"{'':10s} {'p50':>8s} {'p90':>8s} {'max':>8s}")
    print(f"{'violent':10s} {pct(v_peaks,50):8.2f} {pct(v_peaks,90):8.2f} {max(v_peaks):8.2f}")
    print(f"{'normal':10s} {pct(n_peaks,50):8.2f} {pct(n_peaks,90):8.2f} {max(n_peaks):8.2f}")
    print()

    # --- Artifact rate, honestly reported -------------------------------
    total_outliers = sum(r["n_speed_outliers"] for r in rows)
    total_swap = sum(r["n_torso_swap_frames"] for r in rows)
    raw_max_v = max(r["peak_wrist_tl_raw"] for r in violent)
    raw_max_n = max(r["peak_wrist_tl_raw"] for r in normal)
    print("=== Sanity-bound artifacts excluded from the peak above ===")
    print(f"frames excluded for wrist speed > 25 TL/s: {total_outliers} "
          f"({100 * total_outliers / total_frames:.2f}% of frames)")
    print(f"frames excluded for torso-ratio track swap (>3x): {total_swap} "
          f"({100 * total_swap / total_frames:.2f}% of frames)")
    print(f"unfiltered max (would have been reported without filtering): "
          f"violent={raw_max_v:.1f}, normal={raw_max_n:.1f} TL/s")
    print()

    # --- Throughput / projection ----------------------------------------
    total_pose_s = sum(r["pose_seconds"] for r in rows)
    pose_fps = total_frames / total_pose_s
    frames_74h = TARGET_HOURS * 3600 * ASSUMED_SOURCE_FPS
    projected_hours_serial = frames_74h / pose_fps / 3600

    print("=== Throughput ===")
    print(f"measured: {pose_fps:.2f} frames/sec pose extraction "
          f"(single stream, 8-vCPU CPU-only box, yolo11n-pose.pt @ imgsz=640)")
    print(f"projected wall-clock for {TARGET_HOURS:.0f}h of video at this rate "
          f"(assuming ~{ASSUMED_SOURCE_FPS:.0f} fps source, single stream): "
          f"{projected_hours_serial:.0f} hours (~{projected_hours_serial/24:.1f} days)")
    print(f"  with N=8 parallel workers (independent files, not measured -- upper bound): "
          f"~{projected_hours_serial/8:.0f} hours (~{projected_hours_serial/8/24:.1f} days)")


if __name__ == "__main__":
    main()
