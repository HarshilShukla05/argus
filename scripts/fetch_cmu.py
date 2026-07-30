"""Fetch the CMU MoCap subjects relevant to violence detection.

    python scripts/fetch_cmu.py

Downloads only the subjects that carry signal for us, not the 1 GB archive.
Trial numbers are discovered by probing, since the index page is generated
server-side and parsing it is more fragile than asking for files.

Why these subjects
------------------
D18 showed fine-tuning on real kinematics halves benign false-fire but overfits
23 dyads. More dyads is the fix, and these three groups each supply something
distinct:

* **18/19, 20/21, 22/23** -- matched two-person captures. A and B were recorded
  together, so trial N of one pairs with trial N of the other and the dyad needs
  no composition at all. Mostly benign close-range interaction, which is exactly
  the class NTU structurally lacks.
* **144, 74, 135** -- punching, kicks, martial-arts movement. Real strike
  kinematics.
* **10, 11, 81** -- kicking a football, pushing a box. Violent-*looking* motion
  aimed at objects rather than people, which is the sharpest available statement
  that a strike must be directed at someone.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE = "https://mocap.cs.cmu.edu/subjects"

#: subject -> (label for logging, is one half of a matched pair)
SUBJECTS: dict[int, tuple[str, bool]] = {
    18: ("interaction A", True), 19: ("interaction B", True),
    20: ("at-play A", True),     21: ("at-play B", True),
    22: ("interaction2 A", True), 23: ("interaction2 B", True),
    144: ("punching", False),
    74: ("kicks", False),
    135: ("martial arts walks", False),
    10: ("kick football (object)", False),
    11: ("kick football (object)", False),
    81: ("push box (object)", False),
}

MAX_TRIAL = 20

#: Pause between requests. Probing every subject's trials is hundreds of
#: requests; fired back-to-back, CMU starts timing them out and the script
#: silently concludes the files do not exist. It is also simply rude.
REQUEST_DELAY_S = 0.4


def fetch(url: str, dest: Path) -> bool:
    """Download one file, skipping if already present.

    Uses `curl` rather than `urllib` deliberately. mocap.cs.cmu.edu serves a
    Let's Encrypt certificate without its intermediate; curl recovers the
    missing link via AIA fetching, Python's `ssl` module does not, so urllib
    fails verification even against a current certifi bundle. The server is
    misconfigured, not the local trust store -- verified by checking that
    other hosts verify fine and that upgrading certifi changes nothing.
    """
    if dest.exists() and dest.stat().st_size > 100:
        return True
    for attempt in range(3):
        r = subprocess.run(
            ["curl", "-sfL", "--max-time", "90", "-o", str(dest), url],
            capture_output=True,
        )
        ok = r.returncode == 0 and dest.exists() and dest.stat().st_size > 100
        if ok:
            return True
        dest.unlink(missing_ok=True)
        # curl 22 is a clean HTTP 4xx -- the file genuinely is not there, so
        # retrying wastes time. Anything else (28 timeout, 52 empty reply) is
        # the server throttling and is worth another go.
        if r.returncode == 22:
            return False
        time.sleep(1.5 * (attempt + 1))
    return False


def main() -> int:
    out = Path("data/mocap/cmu")
    out.mkdir(parents=True, exist_ok=True)
    total = 0

    for subj, (label, paired) in SUBJECTS.items():
        if not fetch(f"{BASE}/{subj}/{subj}.asf", out / f"{subj}.asf"):
            print(f"S{subj:<4} {label:<26} SKELETON FAILED")
            continue

        got = 0
        misses = 0
        for trial in range(1, MAX_TRIAL + 1):
            name = f"{subj}_{trial:02d}.amc"
            if fetch(f"{BASE}/{subj}/{name}", out / name):
                got += 1
                misses = 0
            else:
                misses += 1
                # Trial numbering is contiguous; three misses means the end.
                if misses >= 3 and got:
                    break
            time.sleep(REQUEST_DELAY_S)
        total += got
        tag = " (matched pair)" if paired else ""
        print(f"S{subj:<4} {label:<26} {got:>3} trials{tag}", flush=True)

    size = sum(f.stat().st_size for f in out.glob("*")) / 2**20
    print(f"\n{total} motion files, {size:.0f} MiB in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
