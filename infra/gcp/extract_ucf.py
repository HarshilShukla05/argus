#!/usr/bin/env python3
"""Extract skeleton clips from UCF-Crime video, on the GPU VM.

    python3 infra/gcp/extract_ucf.py --source-url URL --classes Normal,Fighting \
        --work-dir /mnt/work --bucket my-bucket [--limit 20]

Design notes
------------
**Depends only on committed modules.** Pose comes from `argus.core.pose.YoloPose`
and decoding from `argus.core.source.VideoFileSource`. It deliberately does not
import `argus.data.video`, so extraction is not blocked on that package being
pushed. Training afterwards still needs `argus.data.featurize`.

**Resumable.** Spot instances get reclaimed. Every clip is uploaded as soon as it
is written and the bucket is the source of truth for what is done, so a restarted
run skips finished work rather than repeating it.

**Video is deleted as it is consumed** (D11). At no point does the disk hold the
whole dataset, and no video is uploaded anywhere.

**Pose viability is measured, not assumed.** UCF-Crime is ~320x240 and
`MIN_TORSO_PX = 24`, so distant figures may yield no usable skeleton at all. The
run reports the torso-pixel distribution it actually saw; if the bulk of it sits
under 24 px, skeleton-space training on this source does not work and that is a
result worth having before the credit is spent rather than after.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from argus.core.pose import YoloPose
from argus.core.schema import MIN_TORSO_PX, NUM_KP, TARGET_FPS
from argus.core.source import VideoFileSource

#: UCF-Crime categories that are human-on-human violence, and `Normal`.
#: The rest of UCF's 13 anomaly classes are property crime or traffic events;
#: using them as positives teaches the model that proximity to a till is violent.
POSITIVE_CLASSES = {"Fighting", "Assault", "Abuse"}

VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".mpg", ".mpeg"}


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, **kw)


def log(msg: str) -> None:
    print(f"[extract {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------- resume
def already_done(bucket: str) -> set[str]:
    """Clip stems already in the bucket. The bucket, not local state, is truth."""
    r = sh(["gcloud", "storage", "ls", f"gs://{bucket}/clips/"])
    if r.returncode != 0:
        return set()
    return {
        Path(line.strip()).stem
        for line in r.stdout.splitlines()
        if line.strip().endswith(".npz")
    }


# -------------------------------------------------------------------- fetch
def fetch_dataset(source_url: str, dest: Path) -> Path:
    """Download and unpack the dataset archive.

    Kept deliberately dumb: it handles a direct archive URL and nothing else.
    UCF-Crime is distributed through a few different hosts with different
    access requirements, and guessing at one is how a run downloads 128 GB of
    the wrong thing. The URL comes from argus/data/ACQUISITION.md, which is
    where the licence terms for it are recorded.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        log(f"dataset dir {dest} already populated — skipping download")
        return dest

    archive = dest / "ucf.archive"
    log(f"downloading {source_url}")
    r = sh(["curl", "-fSL", "--retry", "4", "--retry-delay", "5", "-o", str(archive), source_url])
    if r.returncode != 0:
        raise SystemExit(f"download failed: {r.stderr[-500:]}")

    log(f"unpacking ({archive.stat().st_size / 1e9:.1f} GB)")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(dest)
    else:
        raise SystemExit("archive is neither zip nor tar — check UCF_SOURCE_URL")
    archive.unlink()
    return dest


def find_videos(root: Path, classes: list[str]) -> list[tuple[Path, str]]:
    """(path, class) for every video under a wanted class directory.

    Matches on any path component so it works whether the archive nests as
    `Fighting/x.mp4` or `Anomaly-Videos-Part-1/Fighting/x.mp4`.
    """
    wanted = {c.lower() for c in classes}
    out = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        hit = next((part for part in p.parts if part.lower() in wanted), None)
        if hit:
            out.append((p, hit))
    return out


# ------------------------------------------------------------------- extract
def extract_clip(path: Path, pose: YoloPose, max_people: int = 2) -> dict | None:
    """Decode one video and return arrays in the `.npz` layout train.py reads.

    Returns `xy` (T, max_people, NUM_KP, 2) and `conf` (T, max_people, NUM_KP),
    with absent people as NaN. Slots are assigned by track id, most-frequently
    seen first, so a given person keeps one slot for the whole clip.

    NOTE: this layout is inferred from how `argus.train.build_dataset` consumes
    the arrays; it has not been checked against `argus.data.clip.Clip`, which is
    not in the repo yet. Run with `--limit` first and confirm the output loads
    through `clip_to_windows` before committing a full run to it.
    """
    src = VideoFileSource(str(path), stride=max(1, round(src_fps(path) / TARGET_FPS)))
    pose.reset()

    per_frame: list[tuple[float, dict[int, tuple[np.ndarray, np.ndarray]]]] = []
    torsos: list[float] = []
    try:
        for raw in src:
            frame = pose.infer(raw.bgr, raw.index, raw.t)
            people = {p.track_id: (p.xy, p.conf) for p in frame.people}
            torsos.extend(p.torso_length for p in frame.people)
            per_frame.append((raw.t, people))
    finally:
        src.close()

    if not per_frame:
        return None

    # Slot assignment: the two most persistent tracks. A clip where nobody is
    # tracked for long is not a dyad and carries no relational signal.
    seen: dict[int, int] = {}
    for _, people in per_frame:
        for tid in people:
            seen[tid] = seen.get(tid, 0) + 1
    top = [tid for tid, _ in sorted(seen.items(), key=lambda kv: -kv[1])[:max_people]]
    if not top:
        return None

    T = len(per_frame)
    xy = np.full((T, max_people, NUM_KP, 2), np.nan, dtype=np.float32)
    conf = np.zeros((T, max_people, NUM_KP), dtype=np.float32)
    t = np.zeros(T, dtype=np.float32)
    for i, (ts, people) in enumerate(per_frame):
        t[i] = ts
        for slot, tid in enumerate(top):
            if tid in people:
                xy[i, slot], conf[i, slot] = people[tid]

    return {"xy": xy, "conf": conf, "t": t, "torsos": np.asarray(torsos, dtype=np.float32)}


def src_fps(path: Path) -> float:
    s = VideoFileSource(str(path))
    try:
        return s.fps or 30.0
    finally:
        s.close()


# ---------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-url", required=True)
    ap.add_argument("--classes", required=True, help="comma-separated")
    ap.add_argument("--work-dir", type=Path, default=Path("/mnt/work"))
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only N videos — use this for a smoke test first")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    video_dir = args.work_dir / "video"
    clip_dir = args.work_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)

    fetch_dataset(args.source_url, video_dir)
    videos = find_videos(video_dir, classes)
    log(f"{len(videos)} videos across {classes}")
    if not videos:
        raise SystemExit("no videos matched the requested classes — check the archive layout")

    done = already_done(args.bucket)
    log(f"{len(done)} already in gs://{args.bucket}/clips/ — skipping those")
    todo = [(p, c) for p, c in videos if p.stem not in done]
    if args.limit:
        todo = todo[: args.limit]
        log(f"SMOKE TEST: limited to {len(todo)} videos")

    pose = YoloPose(weights=args.weights, device="cuda")
    all_torsos: list[np.ndarray] = []
    n_ok = n_empty = n_fail = 0
    t0 = time.time()

    for i, (path, cls) in enumerate(todo, 1):
        try:
            res = extract_clip(path, pose)
        except Exception as e:  # one corrupt file must not end a 16-hour run
            log(f"  FAIL {path.name}: {type(e).__name__} {e}")
            n_fail += 1
            path.unlink(missing_ok=True)
            continue

        if res is None:
            n_empty += 1
            path.unlink(missing_ok=True)
            continue

        all_torsos.append(res["torsos"])
        out = clip_dir / f"{cls}_{path.stem}.npz"
        np.savez_compressed(
            out,
            xy=res["xy"],
            conf=res["conf"],
            t=res["t"],
            label=np.int64(1 if cls in POSITIVE_CLASSES else 0),
            action=str(cls.lower()),
        )
        r = sh(["gcloud", "storage", "cp", str(out), f"gs://{args.bucket}/clips/"])
        if r.returncode != 0:
            log(f"  upload failed for {out.name}: {r.stderr[-200:]}")
        else:
            out.unlink()
            n_ok += 1

        # D11: the source video is discarded the moment its skeletons exist.
        path.unlink(missing_ok=True)

        if i % 25 == 0:
            rate = i / (time.time() - t0)
            log(f"  {i}/{len(todo)}  ok={n_ok} empty={n_empty} fail={n_fail}  "
                f"{rate*3600:.0f}/h  eta {(len(todo)-i)/rate/3600:.1f}h")

    # ------------------------------------------------- pose viability report
    report: dict = {
        "videos_seen": len(todo),
        "clips_written": n_ok,
        "no_usable_track": n_empty,
        "decode_failures": n_fail,
        "classes": classes,
    }
    if all_torsos:
        tor = np.concatenate(all_torsos)
        pct = {f"p{q}": float(np.percentile(tor, q)) for q in (10, 25, 50, 75, 90)}
        report["torso_px"] = pct
        report["frac_below_min_torso_px"] = float((tor < MIN_TORSO_PX).mean())
        report["min_torso_px"] = float(MIN_TORSO_PX)

    log("report: " + json.dumps(report, indent=2))
    rp = clip_dir / "extraction_report.json"
    rp.write_text(json.dumps(report, indent=2))
    sh(["gcloud", "storage", "cp", str(rp), f"gs://{args.bucket}/"])

    if "torso_px" in report and report["frac_below_min_torso_px"] > 0.5:
        log("WARNING: over half of detected torsos are below MIN_TORSO_PX. "
            "At this resolution the skeletons are largely unusable and this "
            "source may not support skeleton-space training. See DATA_STRATEGY.md.")


if __name__ == "__main__":
    main()
