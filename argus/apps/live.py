"""Live visualiser -- watch the detection pipeline think.

This runs the real `pose -> track -> normalize -> dyad` stack on a webcam, video
file or RTSP stream and draws everything it computes. No trained model is
involved: what you see is the geometry layer the model will consume.

It exists to make the pipeline falsifiable by eye. Every number on screen is the
number actually fed to the classifier, so if the wrist-to-head distance looks
wrong, the model is being fed something wrong -- and that is far easier to catch
here than in a confusion matrix.

    python -m argus.apps.live                      # webcam
    python -m argus.apps.live --source clip.mp4    # file
    python -m argus.apps.live --source rtsp://...  # camera
    python -m argus.apps.live --features           # numeric feature panel

Keys: q quit · f feature panel · s skeletons · SPACE pause · [ / ] threshold
"""

from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np

from argus.core.dyad import DyadExtractor, DyadState
from argus.core.heuristic import score_dyad
from argus.core.normalize import PersonState, TrackStore
from argus.core.pose import YoloPose
from argus.apps.scenarios import SCENARIOS
from argus.core.scene import Pattern, SceneAggregator, SceneVerdict
from argus.core.schema import KP, SKELETON_EDGES, Tier
from argus.core.source import LiveSource, VideoFileSource

# BGR. Track colour is keyed off id so a person keeps their colour across frames.
PALETTE = [
    (255, 178, 60), (94, 200, 120), (200, 130, 255),
    (80, 200, 250), (250, 140, 160), (160, 220, 90),
]
RED = (60, 60, 255)
AMBER = (0, 190, 255)
GREY = (140, 140, 140)
WHITE = (245, 245, 245)


def _colour(track_id: int) -> tuple[int, int, int]:
    return PALETTE[abs(track_id) % len(PALETTE)]


def draw_skeleton(img: np.ndarray, s: PersonState) -> None:
    col = _colour(s.track_id)
    for a, b in SKELETON_EDGES:
        pa, pb = s.xy_px[a], s.xy_px[b]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            cv2.line(img, tuple(pa.astype(int)), tuple(pb.astype(int)), col, 2, cv2.LINE_AA)

    # Wrists scale with speed: the eye picks up a growing dot far faster than a
    # number, and wrist speed is the feature that drives the strike predictor.
    for w in (KP.L_WRIST, KP.R_WRIST):
        p = s.xy_px[w]
        if not np.isfinite(p).all():
            continue
        speed = float(np.linalg.norm(s.vel_tl[w]))
        r = int(np.clip(3 + speed * 1.6, 3, 22))
        c = RED if speed >= 4.0 else col
        cv2.circle(img, tuple(p.astype(int)), r, c, -1 if speed >= 4.0 else 2, cv2.LINE_AA)

    head = s.head_px
    if np.isfinite(head).all():
        cv2.putText(img, f"#{s.track_id}", tuple((head + [-14, -18]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)


def draw_dyad(img: np.ndarray, d: DyadState, a: PersonState, b: PersonState) -> None:
    pa, pb = a.mid_hip.astype(int), b.mid_hip.astype(int)
    dist, closing = float(d.features[0]), float(d.features[1])

    # Closing pairs are the interesting ones; separating pairs fade back.
    if d.strike is not None:
        col, thick = RED, 3
    elif closing < -0.5:
        col, thick = AMBER, 2
    else:
        col, thick = GREY, 1
    cv2.line(img, tuple(pa), tuple(pb), col, thick, cv2.LINE_AA)

    mid = ((pa + pb) // 2)
    arrow = "v" if closing < -0.2 else ("^" if closing > 0.2 else "-")
    cv2.putText(img, f"{dist:.1f}TL {arrow}", tuple(mid - [30, 6]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    if d.strike is not None:
        st = d.strike
        att = a if st.attacker == a.track_id else b
        tgt = b if st.attacker == a.track_id else a
        limb, head = att.xy_px[st.limb], tgt.head_px
        if np.isfinite(limb).all() and np.isfinite(head).all():
            cv2.arrowedLine(img, tuple(limb.astype(int)), tuple(head.astype(int)),
                            RED, 2, cv2.LINE_AA, tipLength=0.18)
            cv2.putText(img, f"STRIKE {st.time_to_contact*1000:.0f}ms  {st.speed:.1f}TL/s",
                        tuple((limb + [8, -12]).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2, cv2.LINE_AA)


def draw_feature_panel(img: np.ndarray, d: DyadState) -> None:
    """The relational block, verbatim. These are the model's actual inputs."""
    from argus.core.dyad import RELATIONAL_FEATURE_NAMES

    rows = [(n, float(d.features[i])) for i, n in enumerate(RELATIONAL_FEATURE_NAMES)]
    w, h = 300, 18 * len(rows) + 34
    x0, y0 = img.shape[1] - w - 12, 40  # below the HUD bar

    panel = img[y0:y0 + h, x0:x0 + w]
    cv2.addWeighted(panel, 0.25, np.zeros_like(panel), 0.75, 0, panel)

    cv2.putText(img, f"dyad {d.key[0]}-{d.key[1]}", (x0 + 10, y0 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    for i, (name, val) in enumerate(rows):
        y = y0 + 38 + i * 18
        hot = abs(val) > 3.0
        cv2.putText(img, name[:26], (x0 + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    WHITE if hot else GREY, 1, cv2.LINE_AA)
        cv2.putText(img, f"{val:+7.2f}", (x0 + w - 68, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    AMBER if hot else GREY, 1, cv2.LINE_AA)


TIER_STYLE = {
    Tier.NORMAL: ((90, 90, 90), "NORMAL"),
    Tier.WATCH: (AMBER, "WATCH"),
    Tier.IMMINENT: ((0, 140, 255), "IMMINENT"),
    Tier.CONFIRMED: (RED, "CONFIRMED"),
}


class ModelScorer:
    """Scores dyads with a trained `DyadNet`, buffering one window per pair.

    Buffers whole windows rather than carrying GRU hidden state per dyad. The
    streaming path is ~40x cheaper per frame, but a mismanaged hidden state on a
    track that flickers in and out corrupts scores silently, and in a live demo
    correctness is worth more than the few milliseconds.
    """

    def __init__(self, path: str) -> None:
        import torch

        from argus.core.model import DyadNet
        from argus.core.schema import WINDOW_FRAMES

        self.torch = torch
        self.window = WINDOW_FRAMES
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net = DyadNet()
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.threshold = float(ck.get("eval", {}).get("threshold", 0.5))
        self.buffers: dict[tuple[int, int], deque] = {}

    def score(self, dyads: dict) -> dict[tuple[int, int], float]:
        out: dict[tuple[int, int], float] = {}
        batch: list[np.ndarray] = []
        keys: list[tuple[int, int]] = []
        for key, d in dyads.items():
            buf = self.buffers.setdefault(key, deque(maxlen=self.window))
            buf.append(d.features)
            if len(buf) == self.window:
                batch.append(np.stack(buf))
                keys.append(key)
            else:
                out[key] = 0.0          # not enough history yet
        if batch:
            x = self.torch.from_numpy(np.stack(batch).astype(np.float32))
            with self.torch.no_grad():
                p = self.net(x, symmetrize=True).p_now.numpy()
            out.update(dict(zip(keys, p.tolist())))

        for stale in [k for k in self.buffers if k not in dyads]:
            del self.buffers[stale]
        return out


def draw_scene(img: np.ndarray, v: SceneVerdict, reasons: list[str]) -> None:
    """Tier banner, pattern, and the reasons behind the current verdict."""
    col, name = TIER_STYLE[v.tier]
    h, w = img.shape[:2]

    if v.tier >= Tier.IMMINENT:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 6)

    label = name if v.pattern is Pattern.NONE else f"{name}  |  {v.pattern.name}"
    cv2.rectangle(img, (0, h - 92), (w, h), (18, 18, 18), -1)
    cv2.putText(img, label, (12, h - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)

    stat = f"score {v.score:.2f}   dyads {v.n_active_dyads}   in-deg {v.max_in_degree}   onlookers {v.onlookers}"
    cv2.putText(img, stat, (12, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)

    if v.victims:
        cv2.putText(img, f"victim(s) {v.victims}  aggressors {v.aggressors}",
                    (12, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)
    elif reasons:
        cv2.putText(img, " | ".join(reasons[:3])[:110], (12, h - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, AMBER, 1, cv2.LINE_AA)


def run_demo(args) -> None:
    """Drive the pipeline from a scripted scenario instead of a camera.

    Everything above pose estimation is the real code path -- only the source of
    skeletons differs.
    """
    W, H = 960, 620
    store, extractor = TrackStore(), DyadExtractor()
    aggregator = SceneAggregator()
    peak = Tier.NORMAL

    while True:
        store.reset()
        extractor.reset()
        aggregator.reset()
        for t, people in SCENARIOS[args.demo](W, H):
            states = store.update(people, t)
            dyads = extractor.extract(states, t)
            evidence = {k: score_dyad(d) for k, d in dyads.items()}
            verdict = aggregator.aggregate(
                dyads, {k: e.score for k, e in evidence.items()}, states, t
            )
            peak = max(peak, verdict.tier)

            img = np.full((H, W, 3), 20, np.uint8)
            for s in states.values():
                draw_skeleton(img, s)
            for d in dyads.values():
                draw_dyad(img, d, states[d.key[0]], states[d.key[1]])
            if args.features and dyads:
                draw_feature_panel(img, min(dyads.values(), key=lambda x: x.features[0]))
            top = max(evidence.values(), key=lambda e: e.score, default=None)
            draw_scene(img, verdict, top.reasons if top else [])

            cv2.rectangle(img, (0, 0), (W, 30), (20, 20, 20), -1)
            cv2.putText(img, f"DEMO: {args.demo}   people {len(states)}   dyads {len(dyads)}",
                        (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
            cv2.imshow("Argus -- scenario", img)
            if cv2.waitKey(int(1000 / 15)) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                print(f"[argus] peak tier: {peak.name}")
                return
        if not args.loop:
            break

    cv2.destroyAllWindows()
    print(f"[argus] peak tier reached: {peak.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Argus live pipeline visualiser")
    ap.add_argument("--source", default="0", help="webcam index, file path or rtsp:// url")
    ap.add_argument("--fps", type=float, default=30.0, help="target capture rate")
    ap.add_argument("--weights", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--features", action="store_true", help="start with the feature panel on")
    ap.add_argument("--model", default=None,
                    help="trained checkpoint, e.g. runs/ntu120/dyadnet.pt. "
                         "Without it, scoring falls back to the physics heuristic.")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the checkpoint's operating threshold")
    ap.add_argument("--demo", choices=sorted(SCENARIOS), help="synthetic scenario, no camera")
    ap.add_argument("--loop", action="store_true", help="repeat the demo scenario")
    args = ap.parse_args()

    if args.demo:
        run_demo(args)
        return

    src = (
        LiveSource(int(args.source), target_fps=args.fps)
        if args.source.isdigit()
        else (VideoFileSource(args.source) if "://" not in args.source
              else LiveSource(args.source, target_fps=args.fps))
    )

    pose = YoloPose(weights=args.weights, imgsz=args.imgsz, device=args.device)
    store, extractor = TrackStore(), DyadExtractor()
    scorer = ModelScorer(args.model) if args.model else None
    thr = args.threshold if args.threshold is not None else (
        scorer.threshold if scorer else 0.60
    )
    aggregator = SceneAggregator(active_threshold=thr, confirm_threshold=thr)
    print(f"[argus] device={pose.device}  source={args.source}")
    if scorer:
        print(f"[argus] scoring: trained model {args.model}  threshold {thr:.3f}")
        print("[argus] NOTE: this model was trained on NTU only. Measured on real"
              " motion capture it false-fires on 51% of benign pairs -- expect"
              " alerts on people simply standing close. Raise the threshold with"
              " [ and ] to see the ranking rather than the decision.")
    else:
        print("[argus] scoring: physics heuristic (pass --model for the trained net)")

    show_features, show_skel, paused = args.features, True, False
    latencies: deque[float] = deque(maxlen=60)
    strike_count = 0
    last: np.ndarray | None = None

    for raw in src:
        if not paused:
            t0 = time.perf_counter()
            frame = pose.infer(raw.bgr, raw.index, raw.t)
            states = store.update(frame.people, frame.t)
            dyads = extractor.extract(states, frame.t)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            evidence = {k: score_dyad(d) for k, d in dyads.items()}
            scores = (
                scorer.score(dyads) if scorer
                else {k: e.score for k, e in evidence.items()}
            )
            verdict = aggregator.aggregate(dyads, scores, states, frame.t)

            img = raw.bgr.copy()
            if show_skel:
                for s in states.values():
                    draw_skeleton(img, s)
            for d in dyads.values():
                draw_dyad(img, d, states[d.key[0]], states[d.key[1]])
                if d.strike is not None:
                    strike_count += 1

            if show_features and dyads:
                # Show the closest pair -- the one most likely to matter.
                draw_feature_panel(img, min(dyads.values(), key=lambda x: x.features[0]))

            top = max(evidence.values(), key=lambda e: e.score, default=None)
            draw_scene(img, verdict, top.reasons if top else [])

            ms = float(np.median(latencies)) if latencies else 0.0
            top = max(scores.values(), default=0.0)
            hud = (f"{ms:5.1f} ms  people {len(states)}  dyads {len(dyads)}  "
                   f"strikes {strike_count}  p={top:.2f} thr={aggregator.active_threshold:.2f}")
            cv2.rectangle(img, (0, 0), (img.shape[1], 30), (20, 20, 20), -1)
            cv2.putText(img, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
            last = img

        if last is not None:
            cv2.imshow("Argus -- live pipeline", last)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            show_features = not show_features
        if key == ord("s"):
            show_skel = not show_skel
        if key == ord(" "):
            paused = not paused
        if key in (ord("["), ord("]")):
            step = -0.05 if key == ord("[") else 0.05
            new = float(np.clip(aggregator.active_threshold + step, 0.05, 0.99))
            aggregator.active_threshold = aggregator.confirm_threshold = new
            print(f"[argus] threshold -> {new:.2f}")

    src.close()
    cv2.destroyAllWindows()
    if latencies:
        arr = np.array(latencies)
        print(f"[argus] latency median {np.median(arr):.1f} ms  p90 {np.percentile(arr, 90):.1f} ms")


if __name__ == "__main__":
    main()
