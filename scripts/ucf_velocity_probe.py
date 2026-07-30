"""UCF-Crime velocity probe: does real CCTV restore punch > hug ordering?

D16 measured that NTU (lab-acted) inverts the ordering -- a hug's wrist moves
faster than a punch's there. D17 confirmed mocap (real strike kinematics)
restores it. This script answers the same question on a third, independent
source: real CCTV.

Deliberately small: ~30 Fighting/Assault clips, ~30 Normal clips, sampled
directly out of UCF-Crime's public Dropbox zips via HTTP Range requests --
this reads each zip's *central directory* only and then fetches just the
selected members' byte ranges, so a 6 GB category zip never has to be
downloaded whole to pull ~15 videos out of it. See docs/DECISIONS.md D12/D16
and STATUS.md for why this exists and what it must not become.

Per clip: fetch -> run pose (argus.core.pose/normalize/dyad, the *same* path
used for every other number in this project) -> record stats -> delete the
video (D11). Raw video is never accumulated on disk.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import requests

from argus.core.dyad import DyadExtractor
from argus.core.normalize import TrackStore
from argus.core.pose import YoloPose
log = logging.getLogger("ucf_probe")

FOLDER_URL = (
    "https://www.dropbox.com/scl/fo/2aczdnx37hxvcfdo4rq4q/"
    "AOjRokSTaiKxXmgUyqdcI6k?rlkey=5bg7mxxbq46t7aujfch46dlvz"
)
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

#: (zip filename inside the folder, path-prefix of members we want, our label)
#: Assault and Fighting are pooled into one "violent" bucket per the probe's
#: scope (~30 Fighting/Assault total, not 30 each).
SOURCES: list[tuple[str, str, str]] = [
    ("Anomaly-Videos-Part-1.zip", "Assault/", "violent"),
    ("Anomaly-Videos-Part-2.zip", "Fighting/", "violent"),
    ("Testing_Normal_Videos.zip", "", "normal"),
]
N_VIOLENT = 30
N_NORMAL = 30
MAX_FRAMES_PER_CLIP = 1800  # bounds CPU cost per clip; see STATUS.md

#: Sanity bounds from the brief: a violation is a bug (track-id switch,
#: occlusion-driven keypoint jump), not a finding, so these frames are
#: excluded from the reported peak rather than allowed to contaminate it.
SANITY_MAX_WRIST_TL = 25.0       # ~12 m/s, faster than any human strike
SANITY_MAX_TORSO_RATIO = 3.0     # tracker swapped a near/far person


class _ExpiredLink(RuntimeError):
    """The signed CDN URL died mid-read (Dropbox links expire after ~8 min)."""


# --------------------------------------------------------------------------
# Remote zip access -- read the central directory, fetch only what we pick.
# --------------------------------------------------------------------------
class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file-like object backed by HTTP Range requests.

    Lets `zipfile.ZipFile` read a remote archive's central directory and then
    extract individual members without the caller ever touching the bytes in
    between -- the whole point of this probe being "small".
    """

    def __init__(self, url: str, session: requests.Session, size: int) -> None:
        self._url = url
        self._session = session
        self._size = size
        self._pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._pos + size, self._size) - 1
        if end < self._pos:
            return b""
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                r = self._session.get(
                    self._url,
                    headers={"User-Agent": UA, "Range": f"bytes={self._pos}-{end}"},
                    timeout=60,
                )
                if r.status_code == 206:
                    data = r.content
                    self._pos += len(data)
                    return data
                if r.status_code == 410:
                    # Gone is unambiguous: the signed link is dead and retrying
                    # it is pointless. 403 is left to the retry loop below --
                    # empirically it is sometimes transient rate-limiting that
                    # clears on its own, not always a dead link.
                    raise _ExpiredLink(f"{self._url} expired ({r.status_code})")
                last_exc = RuntimeError(
                    f"range fetch got {r.status_code}, not 206: {r.text[:200]!r}"
                )
            except requests.RequestException as exc:
                last_exc = exc
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"range fetch failed after retries: {last_exc}") from last_exc


def resolve_zip_url(session: requests.Session, filename: str) -> str:
    """Follow the Dropbox folder's per-file preview link to a direct CDN URL."""
    import urllib.parse

    enc = urllib.parse.quote(filename)
    preview = f"{FOLDER_URL}&dl=1&e=1&preview={enc}"
    r = session.get(preview, headers={"User-Agent": UA}, timeout=30, allow_redirects=True)
    r.raise_for_status()
    return r.url


def _probe_size(session: requests.Session, url: str, attempts: int = 5) -> int:
    """Total size via a 1-byte Range GET.

    A freshly resolved CDN URL sometimes answers the first hit with a
    provisioning placeholder (chunked, no `Content-Range`) before it settles
    into serving real byte ranges; retrying the same request clears it.
    """
    last_status = None
    for i in range(attempts):
        r = session.get(
            url, headers={"User-Agent": UA, "Range": "bytes=0-0"}, timeout=30
        )
        last_status = r.status_code
        cr = r.headers.get("Content-Range")  # "bytes 0-0/<size>"
        if r.status_code == 206 and cr and "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"could not determine size for {url} (last status {last_status})")


def open_remote_zip(session: requests.Session, filename: str) -> tuple[zipfile.ZipFile, HTTPRangeFile]:
    url = resolve_zip_url(session, filename)
    size = _probe_size(session, url)
    log.info("%s -> %.2f GiB, range-readable", filename, size / 2**30)
    fp = HTTPRangeFile(url, session, size)
    return zipfile.ZipFile(fp), fp


def open_remote_zip_resilient(
    session: requests.Session, filename: str, attempts: int = 4
) -> tuple[zipfile.ZipFile, HTTPRangeFile]:
    """`open_remote_zip`, re-resolving a fresh signed link on any failure.

    Every step here -- resolving the preview link, probing size, and every
    `zipfile` read of the central directory -- goes over a signed CDN URL that
    can die (expiry or transient rate-limiting) at any point, including before
    a single clip has been fetched. Retrying the *same* dead URL cannot work,
    so each attempt starts from a fresh `resolve_zip_url` call.
    """
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return open_remote_zip(session, filename)
        except Exception as exc:  # noqa: BLE001 -- any failure means "get a fresh link"
            last_exc = exc
            log.warning("open %s attempt %d/%d failed: %s", filename, attempt + 1, attempts, exc)
            time.sleep(3.0 * (attempt + 1))
    raise RuntimeError(f"could not open {filename} after {attempts} attempts") from last_exc


def sample_members(names: list[str], n: int) -> list[str]:
    """Evenly spaced sample across the sorted list, for subject diversity."""
    names = sorted(names)
    if len(names) <= n:
        return names
    idx = np.linspace(0, len(names) - 1, n).round().astype(int)
    return [names[i] for i in sorted(set(idx.tolist()))]


# --------------------------------------------------------------------------
# Per-clip pose/velocity measurement -- same code path as D16/D17.
# --------------------------------------------------------------------------
@dataclass
class ClipResult:
    clip_id: str
    label: str
    n_frames: int = 0
    n_frames_dyad: int = 0
    torso_px: list[float] = field(default_factory=list)
    peak_wrist_tl: float = 0.0          # sanity-filtered -- the trustworthy number
    peak_wrist_tl_raw: float = 0.0      # unfiltered, kept for transparency
    n_speed_outliers: int = 0           # frames excluded: > SANITY_MAX_WRIST_TL
    n_torso_swap_frames: int = 0        # frames excluded: torso ratio > SANITY_MAX_TORSO_RATIO
    pose_seconds: float = 0.0
    pose_failed: bool = False


def measure_clip(video_path: Path, clip_id: str, label: str, pose: YoloPose) -> ClipResult:
    res = ClipResult(clip_id=clip_id, label=label)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        res.pose_failed = True
        return res

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or not np.isfinite(fps):
        fps = 25.0

    pose.reset()
    store, extractor = TrackStore(), DyadExtractor()
    any_person_ever = False
    prev_raw_torso: dict[int, float] = {}
    swapped_this_frame: set[int] = set()

    i = 0
    while i < MAX_FRAMES_PER_CLIP:
        ok, bgr = cap.read()
        if not ok:
            break
        t = i / fps

        t0 = time.perf_counter()
        frame = pose.infer(bgr, i, t)
        res.pose_seconds += time.perf_counter() - t0

        swapped_this_frame = set()
        for p in frame.people:
            any_person_ever = True
            torso = float(np.linalg.norm(p.mid_shoulder - p.mid_hip))
            res.torso_px.append(torso)

            prev = prev_raw_torso.get(p.track_id)
            if prev is not None and prev > 0:
                ratio = torso / prev
                if ratio > SANITY_MAX_TORSO_RATIO or ratio < 1.0 / SANITY_MAX_TORSO_RATIO:
                    res.n_torso_swap_frames += 1
                    swapped_this_frame.add(p.track_id)
            prev_raw_torso[p.track_id] = torso

        states = store.update(frame.people, t)
        dyads = extractor.extract(states, t)
        if dyads:
            res.n_frames_dyad += 1

        for tid, s in states.items():
            speed = float(max(s.features[0], s.features[1]))  # l/r wrist speed, TL/s
            res.peak_wrist_tl_raw = max(res.peak_wrist_tl_raw, speed)
            # A violated sanity bound is a bug (track-id switch, keypoint jump
            # between two occluding people), not a finding -- exclude it from
            # the trustworthy peak rather than let one bad frame define the clip.
            if speed > SANITY_MAX_WRIST_TL or tid in swapped_this_frame:
                if speed > SANITY_MAX_WRIST_TL:
                    res.n_speed_outliers += 1
                continue
            res.peak_wrist_tl = max(res.peak_wrist_tl, speed)

        res.n_frames += 1
        i += 1

    cap.release()
    res.pose_failed = not any_person_ever
    return res


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run(out_dir: Path, results_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.verify = False
    import urllib3

    urllib3.disable_warnings()

    pose = YoloPose()  # defaults: yolo11n-pose.pt, imgsz=640, CPU -- matches argus.apps.live

    plan: list[tuple[str, str, str, str]] = []  # (zip, member, label, dest_name)
    for zip_name, prefix, label in SOURCES:
        zf, fp = open_remote_zip_resilient(session, zip_name)
        names = [
            n for n in zf.namelist()
            if not n.endswith("/") and n.lower().endswith(".mp4") and prefix in n
        ]
        want = N_NORMAL if label == "normal" else N_VIOLENT
        # Split the violent budget evenly across the two zips feeding it.
        if label == "violent":
            want = want // 2 + (want % 2 if zip_name.endswith("1.zip") else 0)
        picked = sample_members(names, want)
        log.info("%s: %d candidates under %r, sampled %d", zip_name, len(names), prefix, len(picked))
        for m in picked:
            plan.append((zip_name, m, label, Path(m).name))
        zf.close()
        fp.close()

    log.info("plan: %d clips total (%d violent, %d normal)",
              len(plan), sum(1 for p in plan if p[2] == "violent"),
              sum(1 for p in plan if p[2] == "normal"))

    results: list[ClipResult] = []
    if results_path.exists():
        for row in json.loads(results_path.read_text()):
            results.append(ClipResult(**row))
    done_ids = {r.clip_id for r in results}

    def _close(zip_name: str) -> None:
        old = zf_cache.pop(zip_name, None)
        if old is not None:
            for h in old:
                try:
                    h.close()
                except Exception:
                    pass

    zf_cache: dict[str, tuple[zipfile.ZipFile, HTTPRangeFile]] = {}
    for zip_name, member, label, dest_name in plan:
        clip_id = f"{label}/{dest_name}"
        if clip_id in done_ids:
            log.info("skip %s (already measured)", clip_id)
            continue

        local = out_dir / dest_name
        log.info("fetching %s (%s)", member, clip_id)
        t0 = time.time()
        # Dropbox's signed CDN links expire after ~8 minutes, well inside the
        # time it takes to work through one zip's worth of clips, so a stale
        # link is expected mid-run -- re-resolve and retry rather than abort.
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if zip_name not in zf_cache:
                    zf_cache[zip_name] = open_remote_zip_resilient(session, zip_name)
                zf, _fp = zf_cache[zip_name]
                with zf.open(member) as src, open(local, "wb") as dst:
                    dst.write(src.read())
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001 -- any failure means "get a fresh link"
                last_exc = exc
                log.warning("fetch attempt %d failed for %s: %s", attempt + 1, member, exc)
                _close(zip_name)
                local.unlink(missing_ok=True)
                time.sleep(3.0)
        if last_exc is not None:
            raise RuntimeError(f"could not fetch {member} after retries") from last_exc
        log.info("  %.1f MiB in %.0fs", local.stat().st_size / 2**20, time.time() - t0)

        try:
            res = measure_clip(local, clip_id, label, pose)
        finally:
            local.unlink(missing_ok=True)  # D11: never accumulate raw video

        log.info(
            "  frames=%d dyad_frames=%d peak_wrist_tl=%.2f pose_failed=%s",
            res.n_frames, res.n_frames_dyad, res.peak_wrist_tl, res.pose_failed,
        )
        results.append(res)
        results_path.write_text(json.dumps([r.__dict__ for r in results], indent=2))

    for zf, fp in zf_cache.values():
        zf.close()
        fp.close()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/ucf_probe/raw")
    ap.add_argument("--results", default="data/ucf_probe/results.json")
    args = ap.parse_args()
    run(Path(args.out), Path(args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
