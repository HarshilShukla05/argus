#!/usr/bin/env bash
# Quick status check for the UCF-Crime velocity probe (see STATUS.md).
# Usage: bash scripts/ucf_probe_status.sh
set -u
cd "$(dirname "$0")/.."

echo "=== process ==="
if pgrep -f ucf_velocity_probe.py > /dev/null; then
    echo "running (pid $(pgrep -f ucf_velocity_probe.py | tr '\n' ' '))"
else
    echo "NOT RUNNING"
fi
tmux has-session -t ucf_probe 2>/dev/null && echo "tmux session 'ucf_probe' alive" || echo "no tmux session"

echo
echo "=== last 15 log lines ==="
tail -15 data/ucf_probe/run.log 2>/dev/null || echo "no run.log yet"

echo
echo "=== results so far ==="
python3 - <<'EOF'
import json
from pathlib import Path
p = Path("data/ucf_probe/results.json")
if not p.exists():
    print("no results.json yet")
else:
    d = json.load(open(p))
    from collections import Counter
    print(f"{len(d)}/60 clips measured", dict(Counter(r["label"] for r in d)))
    if d:
        last = d[-1]
        print(f"latest: {last['clip_id']} peak_wrist_tl={last['peak_wrist_tl']:.2f}")
EOF
