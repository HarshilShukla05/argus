"""Compare browser MoveNet and native YOLO on identical media timestamps.

Match the two backend IDs by maximizing overlap of both bounding boxes.
Only matches with at least 0.25 IoU for each person enter the score comparison.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import mean, median
import sys

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from argus.core.pose import YoloPose
from web.bridge import Pipeline


def iou(a, b):
    area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return shared / max(1e-12, area(a) + area(b) - shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("browser_trace", type=Path)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.video))
    pose = YoloPose(weights=args.weights, device="cpu")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError("Input has no frame rate")
    native = Pipeline()
    rows = []
    browser = json.loads(args.browser_trace.read_text())
    for step in browser:
        frame = step["frame"]
        t = frame["t"]
        capture.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, image = capture.read()
        if not ok:
            raise IOError(f"Could not decode frame at {t}")
        desktop = native.frame(pose.infer(image, frame["frame"], t))
        browser_boxes = {person["id"]: person["bbox"] for person in frame["people"]}
        native_boxes = {person["id"]: person["bbox"] for person in desktop["people"]}
        for pair in frame["pairs"]:
            matches = []
            for candidate in desktop["pairs"]:
                for order in permutations(candidate["ids"]):
                    overlaps = [
                        iou(browser_boxes[a], native_boxes[b])
                        for a, b in zip(pair["ids"], order)
                    ]
                    if min(overlaps) >= 0.25:
                        matches.append((sum(overlaps), candidate, order, overlaps))
            choice = max(matches, default=None, key=lambda match: match[0])
            rows.append({
                "t": t,
                "browser_pair": pair["ids"],
                "browser_score": pair["evidence"]["score"],
                "browser_tier": frame["scene"]["tier"],
                "native_pair": choice[2] if choice else None,
                "native_score": choice[1]["evidence"]["score"] if choice else None,
                "native_tier": desktop["scene"]["tier"],
                "ious": choice[3] if choice else None,
            })
    capture.release()
    matched = [row for row in rows if row["native_score"] is not None]
    errors = [abs(row["browser_score"] - row["native_score"]) for row in matched]
    report = {
        "sampled_frames": len(browser),
        "browser_candidate_pairs": len(rows),
        "matched_pairs": len(matched),
        "mean_abs_score_difference": mean(errors) if errors else None,
        "max_abs_score_difference": max(errors, default=None),
        "median_browser_pose_ms": median(x["metrics"]["inferenceMs"] for x in browser),
        "median_browser_python_round_trip_ms": median(x["metrics"]["pythonMs"] for x in browser),
        "analyzed_frames_per_media_second": (len(browser) - 1) / (browser[-1]["frame"]["t"] - browser[0]["frame"]["t"]),
        "rows": rows,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
