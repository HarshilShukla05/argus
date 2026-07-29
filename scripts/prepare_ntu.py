"""Fetch, extract and convert NTU RGB+D 120 into training clips.

One command takes a fresh clone to a trainable dataset:

    python scripts/prepare_ntu.py && python -m argus.train

The dataset itself is never committed -- the licence forbids redistribution and
the working set is ~19 GB -- so this script is the reproducibility contract. A
cloud runner clones the repo, runs this, and is in the same state as a laptop
that has been working on it for a day.

Every stage is resumable and skips work already done, so an interrupted run
costs only the stage it was in. Intermediates can be deleted afterwards with
`--clean`: the ~17 GB of archives and raw `.skeleton` files are regenerable,
while the ~1.2 GB of converted clips is what training actually consumes.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

# Run as `python scripts/prepare_ntu.py` from a fresh clone, before any install
# step -- so make the repo importable rather than requiring one.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

#: Published on the official NTU repo outside the request-form flow. Sizes are
#: asserted so a truncated or redirected download fails loudly here rather than
#: as a confusing parse error thousands of files later.
ARCHIVES = [
    ("1CUZnBtYwifVXS21yVg62T-vrPVayso5H", "nturgbd_skeletons_s001_to_s017.zip", 6_181_024_200),
    ("1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w", "nturgbd_skeletons_s018_to_s032.zip", 4_780_938_300),
]

MISSING_LIST_URL = (
    "https://raw.githubusercontent.com/shahroudy/NTURGB-D/master/Matlab/"
    "NTU_RGBD120_samples_with_missing_skeletons.txt"
)


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


def download(root: Path) -> None:
    import gdown

    for file_id, name, expected in ARCHIVES:
        dest = root / name
        if dest.exists() and dest.stat().st_size == expected:
            log(f"{name} already present, skipping")
            continue
        log(f"downloading {name} ({expected / 2**30:.1f} GiB)")
        gdown.download(id=file_id, output=str(dest), quiet=False, resume=True)
        actual = dest.stat().st_size
        if actual != expected:
            raise RuntimeError(
                f"{name}: expected {expected} bytes, got {actual}. "
                "A Google Drive virus-scan interstitial or a partial transfer "
                "produces a plausible-looking file that is not the archive."
            )


def fetch_missing_list(root: Path) -> Path:
    """NTU ships the ids of samples whose skeletons are absent or truncated."""
    import urllib.request

    dest = root / "NTU_RGBD120_samples_with_missing_skeletons.txt"
    if not dest.exists():
        log("fetching official exclusion list")
        urllib.request.urlretrieve(MISSING_LIST_URL, dest)
    return dest


def extract(root: Path) -> Path:
    """Unpack only the two-person mutual actions -- the rest is not our problem."""
    from argus.data.ntu import NTU_MUTUAL_ACTIONS

    raw = root / "raw" / "nturgb+d_skeletons"
    raw.mkdir(parents=True, exist_ok=True)
    existing = len(list(raw.glob("*.skeleton")))
    if existing >= 24_000:
        log(f"{existing} skeleton files already extracted, skipping")
        return raw

    for _, name, _ in ARCHIVES:
        archive = root / name
        if not archive.exists():
            continue
        with zipfile.ZipFile(archive) as z:
            wanted = [
                n for n in z.namelist()
                if (m := re.search(r"A(\d{3})\.skeleton$", n))
                and int(m.group(1)) in NTU_MUTUAL_ACTIONS
            ]
            log(f"extracting {len(wanted)} mutual-action files from {name}")
            z.extractall(raw.parent, members=wanted)

    # The two archives disagree on layout: one nests under `nturgb+d_skeletons/`,
    # the other writes flat. Normalise so the converter sees a single directory.
    for stray in raw.parent.glob("*.skeleton"):
        stray.rename(raw / stray.name)

    log(f"{len(list(raw.glob('*.skeleton')))} skeleton files ready")
    return raw


def convert(raw: Path, out: Path, missing: Path, n_views: int) -> None:
    from argus.data.ntu import NtuConfig, convert_directory

    if out.exists() and len(list(out.glob("*.npz"))) > 1000:
        log(f"{len(list(out.glob('*.npz')))} clips already converted, skipping")
        return
    log(f"converting to clips ({n_views} CCTV-angle views per sample)")
    t0 = time.time()
    summary = convert_directory(
        raw, out, NtuConfig(n_views=n_views, seed=0), missing_list=missing
    )
    log(
        f"{summary.files_converted} files -> {summary.clips_written} clips "
        f"in {time.time() - t0:.0f}s ({summary.files_failed} skipped, "
        "almost all because the Kinect only tracked one of the two people)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/ntu120")
    ap.add_argument("--views", type=int, default=4,
                    help="synthetic CCTV viewpoints rendered per sample")
    ap.add_argument("--clean", action="store_true",
                    help="delete archives and raw skeletons once clips exist")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    clips = root / "clips"

    # Short-circuit the whole chain when the only artefact that matters already
    # exists. Everything upstream of `clips` is a regenerable intermediate, so
    # re-downloading 10 GiB to rebuild files we would immediately discard is
    # pure waste -- and the common case after a `--clean` run.
    if len(list(clips.glob("*.npz"))) > 1000:
        log(f"{len(list(clips.glob('*.npz')))} clips already present, nothing to do")
    else:
        if not args.skip_download:
            download(root)
        missing = fetch_missing_list(root)
        raw = extract(root)
        convert(raw, clips, missing, args.views)

    if args.clean:
        freed = 0
        for p in [root / "raw", *[root / n for _, n, _ in ARCHIVES]]:
            if p.exists():
                freed += sum(f.stat().st_size for f in p.rglob("*")) if p.is_dir() else p.stat().st_size
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        log(f"removed {freed / 2**30:.1f} GiB of regenerable intermediates")

    n = len(list((root / "clips").glob("*.npz")))
    log(f"done -- {n} clips at {root / 'clips'}")
    log("next: python -m argus.train --clips %s" % (root / "clips"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
