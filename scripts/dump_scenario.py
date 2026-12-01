#!/usr/bin/env python3
"""Write the browser protocol for each CPython frame without OpenCV."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from argus.apps.scenarios import SCENARIOS
from web.bridge import scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", required=True, choices=SCENARIOS)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("w", encoding="utf-8") as output:
        for frame in scenario(args.demo):
            output.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
