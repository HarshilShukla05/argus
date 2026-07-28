"""Webcam capture CLI for building Argus's labelled eval set.

The hard negatives that decide this product -- hugs, handshakes, high-fives,
dancing, jogging, waving -- are not in any downloadable violence dataset. They
have to be staged and recorded. This tool does that, and it records the one
piece of metadata nobody else will: **strike onset**, marked live by the
operator. Without onset marks, detection latency is not measurable at all.

Example:
    python -m argus.apps.capture --action hug --clips 20 --seconds 4 --out data/staged/
    python -m argus.apps.capture --action staged_punch --label positive --clips 15 --seconds 6

Keys during a session:
    SPACE  mark a strike onset (positive clips only)
    d      discard the clip just recorded
    r      redo -- abort the clip in progress and re-record it
    n      pause after this clip to type an operator note on the terminal
    q/ESC  abort the session (keeps clips already saved)

Outputs, per clip, into ``--out``:
    <action>_<session>_<nnn>.mp4    raw video
    <action>_<session>_<nnn>.json   sidecar (label, fps, per-frame timestamps,
                                    strike onsets, operator notes)

Dependencies: cv2 only, plus two constants from ``argus.core.schema``. This
module must never import pose or model code -- the person recording clips
should not need torch installed, and capture must keep working while the model
is being rewritten.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from argus.core.schema import SCHEMA_VERSION, TARGET_FPS

__all__ = ["ActionSpec", "ACTIONS", "ClipRecord", "resolve_action", "main"]

CAPTURE_VERSION = 1

#: Key codes. cv2.waitKey returns -1 when nothing was pressed.
_KEY_SPACE = 32
_KEY_ESC = 27


# --------------------------------------------------------------------------
# Action catalogue
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ActionSpec:
    """A recordable action and how it is labelled.

    Attributes:
        label: ``"negative"`` or ``"positive"``.
        hint: On-screen direction for the performers, so clips recorded by
            different operators on different days are actually comparable.
        wants_onset: Whether the operator should mark strike onsets.
    """

    label: str
    hint: str
    wants_onset: bool = False


#: The negatives here are not arbitrary. Each one shares a specific geometric
#: feature with an assault: fast hand-to-head approach (high-five, wave),
#: sustained torso contact (hug, grapple), squared-up stance (handshake), high
#: limb velocity (dance, jog). A detector that separates violence from an empty
#: corridor is worthless; separating it from these is the whole problem.
ACTIONS: dict[str, ActionSpec] = {
    # ---- hard negatives ----
    "hug": ActionSpec("negative", "Approach, embrace 2s, separate. Vary speed and height."),
    "handshake": ActionSpec("negative", "Squared up, firm shake, hold, release."),
    "high_five": ActionSpec("negative", "Fast overhead clap. Make it snappy -- this is the hard one."),
    "fist_bump": ActionSpec("negative", "Extend fast, contact, retract."),
    "back_pat": ActionSpec("negative", "Side-on approach, 2-3 firm pats on the shoulder/back."),
    "dance": ActionSpec("negative", "Fast limbs, close proximity, partner or solo."),
    "jog": ActionSpec("negative", "Jog through frame, both directions, one past the other."),
    "wave": ActionSpec("negative", "Wave at a friend across the frame. Big arm, above shoulder."),
    "point": ActionSpec("negative", "Point at each other while talking, animated."),
    "horseplay": ActionSpec("negative", "Play-shoving between friends, laughing. Deliberately ambiguous."),
    "sports": ActionSpec("negative", "Mock catch/throw/kick, no contact."),
    "crowd_pass": ActionSpec("negative", "Two people pass close by, brush shoulders, keep walking."),
    "reach_pocket": ActionSpec("negative", "Reach into pocket/bag quickly and pull something out."),
    # ---- staged positives ----
    "staged_punch": ActionSpec("positive", "Pulled punch to head or torso. MARK EACH STRIKE.", True),
    "staged_push": ActionSpec("positive", "Two-hand shove to the chest. MARK EACH SHOVE.", True),
    "staged_kick": ActionSpec("positive", "Pulled kick. MARK EACH STRIKE.", True),
    "staged_grapple": ActionSpec("positive", "Clinch and wrestle. MARK the first takedown attempt.", True),
    "staged_slap": ActionSpec("positive", "Open-hand strike. MARK EACH STRIKE.", True),
}


def resolve_action(action: str, label_override: str | None) -> ActionSpec:
    """Resolve an action name to its :class:`ActionSpec`.

    An unknown action is allowed -- new hard negatives get invented in the
    field -- but only with an explicit ``--label``. There is deliberately no
    default: a clip filed under the wrong label silently corrupts every metric
    computed from it, so we fail loudly instead of guessing.

    Args:
        action: Action name, e.g. ``"hug"``.
        label_override: ``"positive"``/``"negative"``, or None to use the
            catalogue entry.

    Returns:
        The resolved :class:`ActionSpec`.

    Raises:
        ValueError: If the action is unknown and no label was given, or the
            override is not one of the two valid labels.
    """
    if label_override is not None and label_override not in ("positive", "negative"):
        raise ValueError(f"--label must be 'positive' or 'negative', got {label_override!r}")
    spec = ACTIONS.get(action)
    if spec is None:
        if label_override is None:
            known = ", ".join(sorted(ACTIONS))
            raise ValueError(
                f"unknown action {action!r} and no --label given. Pass "
                f"--label positive|negative to record a new action, or pick a known one:\n  {known}"
            )
        return ActionSpec(
            label_override,
            "custom action -- describe it in --notes",
            wants_onset=(label_override == "positive"),
        )
    if label_override is not None and label_override != spec.label:
        return ActionSpec(label_override, spec.hint, wants_onset=(label_override == "positive"))
    return spec


# --------------------------------------------------------------------------
# Clip record
# --------------------------------------------------------------------------
@dataclass(slots=True)
class ClipRecord:
    """Everything known about one recorded clip; serialised to the sidecar.

    Timestamps follow ``schema.Frame.t``: seconds since the first frame of the
    clip, measured on a monotonic clock. They are the authoritative timing for
    this clip. Do **not** reconstruct time from ``frame_index / fps`` -- webcam
    delivery jitters and drops frames, exactly like the RTSP streams this
    system runs on in production, and the whole point of storing real
    timestamps is that latency numbers survive that.
    """

    clip_id: str
    action: str
    label: str
    index: int
    fps_requested: float
    width: int
    height: int
    codec: str
    camera: str
    video_filename: str
    started_utc: str
    frame_timestamps_s: list[float] = field(default_factory=list)
    strike_onsets_s: list[float] = field(default_factory=list)
    operator_notes: str = ""

    @property
    def n_frames(self) -> int:
        """Frames actually written."""
        return len(self.frame_timestamps_s)

    @property
    def duration_s(self) -> float:
        """Wall-clock span of the clip, 0.0 for a clip with <2 frames."""
        ts = self.frame_timestamps_s
        return float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0

    @property
    def fps_effective(self) -> float:
        """Frames actually captured per second of wall clock."""
        d = self.duration_s
        return (self.n_frames - 1) / d if d > 0 else float("nan")

    def to_sidecar(self, onset_reaction_offset_s: float) -> dict[str, Any]:
        """Build the sidecar JSON payload.

        Args:
            onset_reaction_offset_s: Seconds subtracted from every raw onset
                mark to compensate for operator reaction time. Both the raw and
                the corrected marks are written, and the correction applied is
                recorded, so a later re-analysis can undo or replace it.

        Returns:
            A JSON-serialisable dict.
        """
        raw = list(self.strike_onsets_s)
        corrected = [max(0.0, t - onset_reaction_offset_s) for t in raw]
        return {
            "capture_version": CAPTURE_VERSION,
            "schema_version": SCHEMA_VERSION,
            "clip_id": self.clip_id,
            "index": self.index,
            "action": self.action,
            "label": self.label,
            "video": self.video_filename,
            "started_utc": self.started_utc,
            "camera": self.camera,
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "fps_requested": self.fps_requested,
            "fps_effective": self.fps_effective,
            "n_frames": self.n_frames,
            "duration_s": self.duration_s,
            # Authoritative timing. See the class docstring.
            "timing_authority": "frame_timestamps_s",
            "frame_timestamps_s": [round(t, 6) for t in self.frame_timestamps_s],
            # Strike onsets, seconds from the first frame.
            "strike_onsets_s": [round(t, 6) for t in corrected],
            "strike_onsets_raw_s": [round(t, 6) for t in raw],
            "onset_source": "live_keypress",
            "onset_reaction_offset_s": onset_reaction_offset_s,
            "onsets_missing": bool(self.label == "positive" and not raw),
            # Live keypresses trail the event by human reaction time (~200-300ms),
            # which is the same order as the 250ms latency target. Any clip used
            # for the latency gate must have its onsets refined by frame-stepping,
            # after which this flag flips to true and onset_source is updated.
            "onset_frame_verified": False,
            "operator_notes": self.operator_notes,
        }


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, s: str, org: tuple[int, int], scale: float = 0.6,
          colour: tuple[int, int, int] = (255, 255, 255), thick: int = 2) -> None:
    """Draw text with a dark outline so it is readable on any background."""
    cv2.putText(img, s, org, _FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, _FONT, scale, colour, thick, cv2.LINE_AA)


def _draw_hud(
    frame,
    *,
    spec: ActionSpec,
    action: str,
    clip_index: int,
    total_clips: int,
    saved: int,
    elapsed: float,
    seconds: float,
    onsets: list[float],
    recording: bool,
    flash: bool,
) -> None:
    """Overlay the recording HUD on a frame (in place)."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 62), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, h - 34), (w, h), (0, 0, 0), -1)

    if recording:
        # Pulsing red dot + border so it is unmistakable that we are rolling.
        on = int(time.monotonic() * 2) % 2 == 0
        cv2.circle(frame, (24, 30), 11, (0, 0, 255) if on else (0, 0, 120), -1)
        cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
        _text(frame, "REC", (44, 38), 0.8, (0, 0, 255))
    else:
        _text(frame, "READY", (16, 38), 0.8, (0, 200, 255))

    _text(frame, f"{action} [{spec.label}]", (130, 26), 0.6,
          (120, 255, 120) if spec.label == "negative" else (120, 200, 255))
    _text(frame, f"clip {clip_index}/{total_clips}   saved {saved}", (130, 52), 0.55)

    if recording:
        remain = max(0.0, seconds - elapsed)
        _text(frame, f"{remain:4.1f}s", (w - 110, 38), 0.9, (255, 255, 255))
        bar_w = int(w * min(elapsed / seconds, 1.0)) if seconds > 0 else 0
        cv2.rectangle(frame, (0, 62), (bar_w, 68), (0, 0, 255), -1)

    if spec.wants_onset:
        colour = (0, 255, 255) if onsets else (0, 140, 255)
        _text(frame, f"onsets: {len(onsets)}"
              + (f"  last @{onsets[-1]:.2f}s" if onsets else "  <- PRESS SPACE ON EACH STRIKE"),
              (16, h - 12), 0.6, colour)
    else:
        _text(frame, spec.hint[:70], (16, h - 12), 0.5, (200, 200, 200))

    if flash:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 255, 255), -1)
        cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)
        _text(frame, "STRIKE MARKED", (w // 2 - 130, h // 2), 1.1, (0, 0, 0), 3)


def _draw_countdown(frame, n: int, spec: ActionSpec, action: str, clip_index: int, total: int) -> None:
    """Overlay the pre-roll countdown (in place)."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    label = str(n) if n > 0 else "GO"
    size = cv2.getTextSize(label, _FONT, 5.0, 8)[0]
    _text(frame, label, ((w - size[0]) // 2, (h + size[1]) // 2), 5.0, (0, 255, 255), 8)
    _text(frame, f"clip {clip_index}/{total}   {action} [{spec.label}]", (16, 40), 0.8)
    _text(frame, spec.hint, (16, h - 46), 0.6, (200, 255, 200))
    if spec.wants_onset:
        _text(frame, "PRESS SPACE THE INSTANT EACH STRIKE LANDS", (16, h - 16), 0.7, (0, 200, 255))


# --------------------------------------------------------------------------
# Codec helpers
# --------------------------------------------------------------------------
def _fourcc(code: str) -> int:
    """FourCC integer, tolerant of the OpenCV 4 -> 5 API move."""
    fn = getattr(cv2, "VideoWriter_fourcc", None) or cv2.VideoWriter.fourcc
    return int(fn(*code))


def _open_camera(source: str, width: int, height: int, fps: float):
    """Open a camera or video source and apply the requested format.

    Args:
        source: Device index as a string (``"0"``) or a path/URL.
        width, height: Requested capture size; the driver may ignore it.
        fps: Requested capture rate; the driver may ignore it.

    Returns:
        An opened ``cv2.VideoCapture``.

    Raises:
        RuntimeError: If the source cannot be opened, or opens but delivers no
            frames (a black/greyed-out camera permission dialog looks exactly
            like a successful open on macOS, so we read a probe frame).
    """
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(
            f"cannot open camera source {source!r}. On macOS, check "
            "System Settings > Privacy & Security > Camera for your terminal."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(
            f"camera source {source!r} opened but delivered no frames. "
            "Check camera permissions and that no other app holds the device."
        )
    return cap


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------
def _record_one(
    cap,
    out_dir: Path,
    *,
    spec: ActionSpec,
    action: str,
    clip_index: int,
    total_clips: int,
    saved: int,
    seconds: float,
    fps: float,
    countdown: int,
    session: str,
    codec: str,
    camera: str,
    notes: str,
    window: str,
) -> tuple[str, ClipRecord | None]:
    """Record a single clip.

    Returns:
        ``(outcome, record)`` where outcome is one of ``"saved"``, ``"redo"``,
        ``"abort"`` or ``"camera_lost"``. ``record`` is None unless saved.
    """
    # ---- countdown -------------------------------------------------------
    for n in range(countdown, -1, -1):
        t_end = time.monotonic() + (1.0 if n > 0 else 0.35)
        while time.monotonic() < t_end:
            ok, frame = cap.read()
            if not ok:
                return "camera_lost", None
            frame = cv2.flip(frame, 1)
            _draw_countdown(frame, n, spec, action, clip_index, total_clips)
            cv2.imshow(window, frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), _KEY_ESC):
                return "abort", None

    # ---- record ----------------------------------------------------------
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    clip_id = f"{action}_{session}_{clip_index:03d}"
    video_name = f"{clip_id}.mp4"
    writer = cv2.VideoWriter(str(out_dir / video_name), _fourcc(codec), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(
            f"cannot open a VideoWriter for {out_dir / video_name} with codec {codec!r}. "
            "Try --codec avc1 or --codec MJPG."
        )

    rec = ClipRecord(
        clip_id=clip_id,
        action=action,
        label=spec.label,
        index=clip_index,
        fps_requested=fps,
        width=w,
        height=h,
        codec=codec,
        camera=camera,
        video_filename=video_name,
        started_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        operator_notes=notes,
    )

    t0: float | None = None
    flash_until = 0.0
    outcome = "saved"
    while True:
        ok, frame = cap.read()
        if not ok:
            outcome = "camera_lost"
            break
        now = time.monotonic()
        if t0 is None:
            t0 = now
        elapsed = now - t0

        # Write the clean frame; the HUD is display-only and never baked in.
        writer.write(frame)
        rec.frame_timestamps_s.append(elapsed)

        shown = cv2.flip(frame, 1)
        _draw_hud(
            shown, spec=spec, action=action, clip_index=clip_index, total_clips=total_clips,
            saved=saved, elapsed=elapsed, seconds=seconds, onsets=rec.strike_onsets_s,
            recording=True, flash=now < flash_until,
        )
        cv2.imshow(window, shown)

        k = cv2.waitKey(1) & 0xFF
        if k == _KEY_SPACE:
            if spec.wants_onset:
                rec.strike_onsets_s.append(elapsed)
                flash_until = now + 0.25
                print(f"    onset marked @ {elapsed:.3f}s (mark #{len(rec.strike_onsets_s)})")
            else:
                print("    [!] onset marks are only meaningful on positive clips; ignored")
        elif k == ord("r"):
            outcome = "redo"
            break
        elif k in (ord("q"), _KEY_ESC):
            outcome = "abort"
            break
        elif k == ord("d"):
            outcome = "discard"
            break

        if elapsed >= seconds:
            break

    writer.release()
    path = out_dir / video_name
    if outcome in ("redo", "abort", "discard", "camera_lost"):
        path.unlink(missing_ok=True)
        return outcome, None
    return "saved", rec


def _prompt_notes(default: str) -> str:
    """Read an operator note from the terminal, falling back to the default."""
    try:
        entered = input("    note (blank to keep default): ").strip()
    except EOFError:
        return default
    return entered or default


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector, defaults to ``sys.argv[1:]``.

    Returns:
        Exit code: 0 if at least one clip was saved and the requested count was
        met, 1 on an early abort or camera failure, 2 on a usage error.
    """
    p = argparse.ArgumentParser(
        prog="python -m argus.apps.capture",
        description="Record labelled hard-negative / staged-positive clips for Argus eval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="known actions:\n  "
        + "\n  ".join(f"{k:<16} [{v.label}] {v.hint}" for k, v in sorted(ACTIONS.items())),
    )
    p.add_argument("--action", required=True, help="action to record, e.g. hug")
    p.add_argument("--label", choices=("positive", "negative"), default=None,
                   help="override/declare the label (required for a new action)")
    p.add_argument("--clips", type=int, default=20, help="number of clips to record")
    p.add_argument("--seconds", type=float, default=4.0, help="length of each clip")
    p.add_argument("--out", type=Path, default=Path("data/staged"), help="output directory")
    p.add_argument("--camera", default="0", help="camera index or video path/URL")
    p.add_argument("--fps", type=float, default=TARGET_FPS,
                   help=f"requested capture fps (default {TARGET_FPS}, the schema's TARGET_FPS)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--countdown", type=int, default=3, help="pre-roll seconds before each clip")
    p.add_argument("--codec", default="mp4v", help="fourcc, e.g. mp4v or avc1")
    p.add_argument("--notes", default="", help="operator note applied to every clip")
    p.add_argument("--prompt-notes", action="store_true",
                   help="ask for a per-clip note on the terminal after each clip")
    p.add_argument("--onset-reaction-offset-s", type=float, default=0.0,
                   help="seconds subtracted from each live onset mark to compensate for "
                        "operator reaction time. Default 0.0: we store what was actually "
                        "pressed and correct offline. See protocol.md.")
    args = p.parse_args(argv)

    if args.clips < 1:
        p.error("--clips must be >= 1")
    if args.seconds <= 0:
        p.error("--seconds must be > 0")
    if args.fps <= 0:
        p.error("--fps must be > 0")
    if args.countdown < 0:
        p.error("--countdown must be >= 0")

    try:
        spec = resolve_action(args.action, args.label)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    session = uuid.uuid4().hex[:6]
    window = f"argus capture -- {args.action}"

    print(f"\n  action   : {args.action}  [{spec.label}]")
    print(f"  direction: {spec.hint}")
    print(f"  plan     : {args.clips} clips x {args.seconds}s -> {out_dir}  (session {session})")
    print(f"  keys     : SPACE mark strike onset | d discard last | r redo | n note | q abort")
    if spec.wants_onset:
        print("  NOTE     : mark EVERY strike with SPACE. Latency cannot be measured without it.")
    print()

    try:
        cap = _open_camera(args.camera, args.width, args.height, args.fps)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    saved: list[ClipRecord] = []
    aborted = False
    clip_index = 1

    try:
        while clip_index <= args.clips:
            outcome, rec = _record_one(
                cap, out_dir,
                spec=spec, action=args.action, clip_index=clip_index, total_clips=args.clips,
                saved=len(saved), seconds=args.seconds, fps=args.fps, countdown=args.countdown,
                session=session, codec=args.codec, camera=str(args.camera), notes=args.notes,
                window=window,
            )
            if outcome == "abort":
                aborted = True
                print("  aborted by operator; clips already saved are kept.")
                break
            if outcome == "camera_lost":
                aborted = True
                print("error: camera stopped delivering frames.", file=sys.stderr)
                break
            if outcome in ("redo", "discard"):
                print(f"  clip {clip_index}: {outcome}, re-recording")
                continue
            assert rec is not None

            if spec.wants_onset and not rec.strike_onsets_s:
                print(f"  [!] clip {clip_index} is a POSITIVE with NO onset marks -- it cannot be "
                      "used for the latency gate.")
                print("      press d to discard and re-record, any other key to keep it anyway")
                k = cv2.waitKey(0) & 0xFF
                if k == ord("d"):
                    (out_dir / rec.video_filename).unlink(missing_ok=True)
                    print(f"  clip {clip_index}: discarded, re-recording")
                    continue

            if args.prompt_notes:
                rec.operator_notes = _prompt_notes(args.notes)

            sidecar = out_dir / f"{rec.clip_id}.json"
            sidecar.write_text(
                json.dumps(rec.to_sidecar(args.onset_reaction_offset_s), indent=2)
            )
            saved.append(rec)
            print(f"  clip {clip_index}/{args.clips} saved: {rec.video_filename}  "
                  f"{rec.n_frames} frames, {rec.duration_s:.2f}s, "
                  f"{rec.fps_effective:.1f} fps effective, {len(rec.strike_onsets_s)} onset(s)")

            # Between-clip pause: last chance to discard what was just recorded.
            print("      [d] discard this clip  [q] finish  [any] next")
            k = cv2.waitKey(700) & 0xFF
            if k == ord("d"):
                (out_dir / rec.video_filename).unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                saved.pop()
                print(f"  clip {clip_index}: discarded after review, re-recording")
                continue
            if k in (ord("q"), _KEY_ESC):
                aborted = True
                print("  session ended by operator.")
                break
            if k == ord("n"):
                rec.operator_notes = _prompt_notes(rec.operator_notes)
                sidecar.write_text(
                    json.dumps(rec.to_sidecar(args.onset_reaction_offset_s), indent=2)
                )
            clip_index += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # ---- session summary -------------------------------------------------
    n_onsets = sum(len(r.strike_onsets_s) for r in saved)
    fps_eff = [r.fps_effective for r in saved if r.fps_effective == r.fps_effective]
    print(f"\n  saved {len(saved)}/{args.clips} clips to {out_dir}")
    if fps_eff:
        print(f"  effective fps: min {min(fps_eff):.1f}  median "
              f"{sorted(fps_eff)[len(fps_eff) // 2]:.1f}  max {max(fps_eff):.1f} "
              f"(requested {args.fps})")
    if spec.wants_onset:
        missing = [r.clip_id for r in saved if not r.strike_onsets_s]
        print(f"  strike onsets marked: {n_onsets} across {len(saved)} clips")
        if missing:
            print(f"  [!] {len(missing)} clip(s) have no onset marks and are unusable for "
                  f"latency: {', '.join(missing)}")
        print("  [!] live keypress marks trail the real strike by operator reaction time "
              "(~200-300ms),")
        print("      which is the same size as the 250ms latency target. Before using these "
              "for the")
        print("      latency gate, refine onsets by frame-stepping and set "
              "onset_frame_verified=true.")
    if not saved:
        print("  [!] nothing was saved.")
    return 1 if (aborted or not saved) else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
