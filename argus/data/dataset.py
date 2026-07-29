"""Index, filter and split a directory of converted `.npz` clips.

`ClipIndex.scan` reads only the small header arrays out of each npz -- label,
action, source, shapes -- so indexing a 400k-clip corpus costs seconds and a few
megabytes. Keypoints are loaded lazily, one clip at a time.

Splitting
---------
Splits are assigned by hashing a *group key*, never by shuffling a list. Two
consequences that both matter:

* **Stable.** A clip's split depends only on its group key and the salt, so
  adding a new dataset does not silently reshuffle the old one and invalidate
  every result you have.
* **Leak-proof by construction.** Every clip sharing a group key lands in the
  same split. The default key is `Clip.group_id`, which the converters set to
  the *source recording*, not the output clip: all six synthetic camera views of
  one NTU take share a group, as do the three real Kinect views of it, as do
  several windows cut from one video. Splitting on `clip_id` would put
  near-identical renderings of the same performance on both sides of the
  boundary and quietly inflate every metric.

For NTU specifically, `GroupKey.NTU_SUBJECT` reproduces the cross-subject
protocol, which is stricter still: no subject appears in two splits.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np

from argus.core.schema import SCHEMA_VERSION
from argus.data.clip import Clip

log = logging.getLogger(__name__)

DEFAULT_SPLITS: Final[tuple[str, str, str]] = ("train", "val", "test")
DEFAULT_RATIOS: Final[tuple[float, float, float]] = (0.7, 0.15, 0.15)


@dataclass(frozen=True, slots=True)
class ClipMeta:
    """Everything about a clip except its keypoints.

    Attributes:
        path: Location of the npz.
        clip_id: Unique id.
        group_id: Leakage group; see the module docstring.
        source: "ntu120" | "rwf2000" | "rlvs" | "staged".
        label: 0 non-violent, 1 violent.
        action: Fine-grained action name.
        n_frames: T.
        n_slots: P, the width of the person axis including padding.
        n_people: Occupied slots.
        fps: Frame rate.
        width: Frame width in pixels.
        height: Frame height in pixels.
        duration_s: Seconds from first to last frame.
        schema_version: As written.
        meta: Converter-specific extras, decoded from `meta_json`.
    """

    path: Path
    clip_id: str
    group_id: str
    source: str
    label: int
    action: str
    n_frames: int
    n_slots: int
    n_people: int
    fps: float
    width: int
    height: int
    duration_s: float
    schema_version: int
    meta: dict[str, Any]

    def load(self) -> Clip:
        """Read the full clip, keypoints included."""
        return Clip.load(self.path)


class GroupKey(StrEnum):
    """Built-in group-key strategies for `ClipIndex.split`."""

    #: `Clip.group_id` -- the source recording. The right default.
    GROUP = "group"
    #: `Clip.clip_id`. Only correct when no two clips share a source recording.
    CLIP = "clip"
    #: NTU performer id, i.e. the cross-subject protocol. Falls back to
    #: `group_id` for clips that carry no subject (everything non-NTU).
    NTU_SUBJECT = "ntu_subject"
    #: NTU setup id, i.e. the cross-setup protocol.
    NTU_SETUP = "ntu_setup"


def _group_key_fn(key: GroupKey | str | Callable[[ClipMeta], str]) -> Callable[[ClipMeta], str]:
    if callable(key):
        return key
    key = GroupKey(key)
    if key is GroupKey.CLIP:
        return lambda m: m.clip_id
    if key is GroupKey.NTU_SUBJECT:
        return lambda m: (
            f"ntu_subject:{m.meta['subject']}" if "subject" in m.meta else m.group_id
        )
    if key is GroupKey.NTU_SETUP:
        return lambda m: f"ntu_setup:{m.meta['setup']}" if "setup" in m.meta else m.group_id
    return lambda m: m.group_id


def read_meta(path: str | Path) -> ClipMeta:
    """Read a clip's header without touching its keypoint arrays.

    `np.load` on an npz is lazy: only the members actually indexed are
    decompressed. Reading `xy` for an index scan would be ~1000x the IO.

    Args:
        path: The npz.

    Returns:
        The parsed `ClipMeta`.

    Raises:
        ValueError: If the file is not an Argus clip or was written by a newer
            schema version.
    """
    import json

    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        missing = {"xy", "conf", "label", "action", "source"} - set(z.files)
        if missing:
            raise ValueError(f"{path.name} is not an Argus clip: missing {sorted(missing)}")
        version = int(z["schema_version"])
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"{path.name} was written by schema_version {version}, "
                f"this build understands at most {SCHEMA_VERSION}"
            )
        # `.zip.NpzFile` exposes shapes only by loading; `t` is (T,) floats and
        # tiny, so this stays cheap while `xy` is never touched.
        t = z["t"]
        n_frames = int(t.shape[0])
        duration = float(t[-1] - t[0]) if n_frames else 0.0
        n_slots = int(z["track_ids"].shape[0])
        clip_id = str(z["clip_id"]) if "clip_id" in z.files else path.stem
        group_id = str(z["group_id"]) if "group_id" in z.files else clip_id
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z.files else {}
        return ClipMeta(
            path=path,
            clip_id=clip_id,
            group_id=group_id,
            source=str(z["source"]),
            label=int(z["label"]),
            action=str(z["action"]),
            n_frames=n_frames,
            n_slots=n_slots,
            n_people=int(z["n_people"]),
            fps=float(z["fps"]),
            width=int(z["width"]),
            height=int(z["height"]),
            duration_s=duration,
            schema_version=version,
            meta=meta,
        )


def _split_fraction(key: str, salt: str) -> float:
    """Map a group key to a stable float in [0, 1).

    blake2b rather than `hash()`: Python randomises string hashing per process,
    so `hash()` would give a different split on every run.
    """
    digest = hashlib.blake2b(f"{salt}\x00{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2.0**64


@dataclass(slots=True)
class ClipIndex:
    """An immutable-ish view over a set of clips.

    Filtering returns a new `ClipIndex` sharing the same `ClipMeta` objects, so
    chaining filters is cheap.
    """

    clips: list[ClipMeta]
    root: Path | None = None

    # ---- construction ----------------------------------------------------
    @classmethod
    def scan(
        cls,
        root: str | Path,
        *,
        recursive: bool = True,
        on_error: str = "warn",
    ) -> ClipIndex:
        """Index every `.npz` clip under `root`.

        Args:
            root: Directory to scan.
            recursive: Descend into subdirectories.
            on_error: "warn" logs and skips unreadable files, "raise" propagates,
                "ignore" skips silently.

        Returns:
            A `ClipIndex` sorted by `clip_id`, so iteration order is stable
            across filesystems.

        Raises:
            FileNotFoundError: If `root` does not exist.
            ValueError: On a bad file when `on_error="raise"`, or on an unknown
                `on_error` value.
        """
        if on_error not in {"warn", "raise", "ignore"}:
            raise ValueError(f"on_error must be warn|raise|ignore, got {on_error!r}")
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(root)

        paths = sorted(root.rglob("*.npz") if recursive else root.glob("*.npz"))
        metas: list[ClipMeta] = []
        for path in paths:
            try:
                metas.append(read_meta(path))
            except (ValueError, OSError, KeyError) as exc:
                if on_error == "raise":
                    raise
                if on_error == "warn":
                    log.warning("skipping %s: %s", path, exc)
        metas.sort(key=lambda m: m.clip_id)
        return cls(metas, root=root)

    # ---- sequence protocol ----------------------------------------------
    def __len__(self) -> int:
        return len(self.clips)

    def __iter__(self) -> Iterator[ClipMeta]:
        return iter(self.clips)

    def __getitem__(self, i: int | slice) -> ClipMeta | ClipIndex:
        if isinstance(i, slice):
            return ClipIndex(self.clips[i], root=self.root)
        return self.clips[i]

    def load(self, i: int) -> Clip:
        """Load the i-th clip's full arrays."""
        return self.clips[i].load()

    def iter_clips(self) -> Iterator[Clip]:
        """Load every clip in index order, one at a time."""
        for meta in self.clips:
            yield meta.load()

    # ---- filtering -------------------------------------------------------
    def filter(
        self,
        *,
        source: str | Iterable[str] | None = None,
        label: int | Iterable[int] | None = None,
        action: str | Iterable[str] | None = None,
        min_people: int | None = None,
        max_people: int | None = None,
        min_frames: int | None = None,
        predicate: Callable[[ClipMeta], bool] | None = None,
    ) -> ClipIndex:
        """Return a new index containing only clips matching every criterion.

        Args:
            source: One source or a collection of them.
            label: 0, 1, or a collection.
            action: One action name or a collection.
            min_people: Keep clips with at least this many occupied slots.
            max_people: Keep clips with at most this many occupied slots.
            min_frames: Keep clips with at least this many frames.
            predicate: Arbitrary extra test.

        Returns:
            A new `ClipIndex`.
        """
        sources = _as_set(source)
        labels = _as_set(label)
        actions = _as_set(action)

        def ok(m: ClipMeta) -> bool:
            if sources is not None and m.source not in sources:
                return False
            if labels is not None and m.label not in labels:
                return False
            if actions is not None and m.action not in actions:
                return False
            if min_people is not None and m.n_people < min_people:
                return False
            if max_people is not None and m.n_people > max_people:
                return False
            if min_frames is not None and m.n_frames < min_frames:
                return False
            return not (predicate is not None and not predicate(m))

        return ClipIndex([m for m in self.clips if ok(m)], root=self.root)

    # ---- splitting -------------------------------------------------------
    def split(
        self,
        ratios: Sequence[float] = DEFAULT_RATIOS,
        *,
        names: Sequence[str] = DEFAULT_SPLITS,
        group_by: GroupKey | str | Callable[[ClipMeta], str] = GroupKey.GROUP,
        salt: str = "argus-v1",
    ) -> dict[str, ClipIndex]:
        """Deterministically partition clips into named splits, without leakage.

        Assignment is a pure function of ``(salt, group_key)``. Nothing is
        shuffled, so the split is reproducible across machines, Python versions
        and runs, and is unchanged when unrelated clips are added or removed.

        Args:
            ratios: Fractions per split; must be positive and sum to ~1.
            names: Split names, same length as `ratios`.
            group_by: A `GroupKey`, its string value, or a callable taking a
                `ClipMeta` and returning the key.
            salt: Change this to draw a different (but equally deterministic)
                split -- for a second seed in an experiment, say.

        Returns:
            ``{name: ClipIndex}``. A split may legitimately be empty when there
            are fewer groups than splits; that is reported, not hidden.

        Raises:
            ValueError: On mismatched lengths, non-positive ratios, or ratios
                that do not sum to 1 within 1e-6.
        """
        if len(ratios) != len(names):
            raise ValueError(f"{len(ratios)} ratios but {len(names)} names")
        if not ratios:
            raise ValueError("need at least one split")
        if any(r <= 0 for r in ratios):
            raise ValueError(f"ratios must be positive, got {tuple(ratios)}")
        total = float(sum(ratios))
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ratios must sum to 1, got {total}")

        edges = np.cumsum(np.asarray(ratios, np.float64))
        key_fn = _group_key_fn(group_by)
        buckets: dict[str, list[ClipMeta]] = {n: [] for n in names}

        for meta in self.clips:
            frac = _split_fraction(key_fn(meta), salt)
            i = int(np.searchsorted(edges, frac, side="right"))
            buckets[names[min(i, len(names) - 1)]].append(meta)

        out = {n: ClipIndex(buckets[n], root=self.root) for n in names}
        empty = [n for n, idx in out.items() if not idx and self.clips]
        if empty:
            log.warning("split produced empty partitions: %s", empty)
        return out

    def groups(self, group_by: GroupKey | str | Callable[[ClipMeta], str] = GroupKey.GROUP) -> set[str]:
        """The distinct group keys present, for auditing a split."""
        key_fn = _group_key_fn(group_by)
        return {key_fn(m) for m in self.clips}

    # ---- reporting -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        """Aggregate statistics over the indexed clips.

        Returns:
            Counts by source/label/action, plus totals and frame/people
            distributions. All plain Python types, so it json-dumps cleanly.
        """
        if not self.clips:
            return {
                "n_clips": 0, "n_groups": 0, "n_frames": 0, "duration_s": 0.0,
                "by_source": {}, "by_label": {}, "by_action": {},
                "by_source_label": {}, "people": {}, "frames": {},
            }

        frames = np.array([m.n_frames for m in self.clips], np.int64)
        people = np.array([m.n_people for m in self.clips], np.int64)
        by_source_label = Counter((m.source, m.label) for m in self.clips)

        return {
            "n_clips": len(self.clips),
            "n_groups": len(self.groups()),
            "n_frames": int(frames.sum()),
            "duration_s": round(float(sum(m.duration_s for m in self.clips)), 2),
            "by_source": dict(sorted(Counter(m.source for m in self.clips).items())),
            "by_label": dict(sorted(Counter(m.label for m in self.clips).items())),
            "by_action": dict(sorted(Counter(m.action for m in self.clips).items())),
            "by_source_label": {
                f"{s}/{lab}": c for (s, lab), c in sorted(by_source_label.items())
            },
            "people": {
                "min": int(people.min()), "max": int(people.max()),
                "mean": round(float(people.mean()), 3),
                "hist": dict(sorted(Counter(people.tolist()).items())),
            },
            "frames": {
                "min": int(frames.min()), "max": int(frames.max()),
                "mean": round(float(frames.mean()), 2),
                "total": int(frames.sum()),
            },
        }

    def class_balance(self) -> dict[str, float]:
        """Fraction of clips per binary label, the number to check before training."""
        if not self.clips:
            return {}
        counts = Counter(m.label for m in self.clips)
        n = len(self.clips)
        return {str(k): round(v / n, 4) for k, v in sorted(counts.items())}


def _as_set(value: Any) -> set[Any] | None:
    """Normalise scalar-or-iterable filter arguments to a set (or None)."""
    if value is None:
        return None
    if isinstance(value, (str, bytes, int)) and not isinstance(value, bool):
        return {value}
    if isinstance(value, bool):
        return {value}
    return set(value)


def assert_no_leakage(
    splits: dict[str, ClipIndex],
    *,
    group_by: GroupKey | str | Callable[[ClipMeta], str] = GroupKey.GROUP,
) -> None:
    """Raise if any group key appears in more than one split.

    Cheap enough to run on every training start, and the one invariant whose
    violation is invisible in the metrics until deployment.

    Args:
        splits: Output of `ClipIndex.split`.
        group_by: The same key used to build the splits.

    Raises:
        AssertionError: With the offending keys named.
    """
    key_fn = _group_key_fn(group_by)
    seen: dict[str, str] = {}
    collisions: dict[str, tuple[str, str]] = {}
    for name, index in splits.items():
        for meta in index:
            key = key_fn(meta)
            other = seen.setdefault(key, name)
            if other != name:
                collisions[key] = (other, name)
    if collisions:
        sample = list(collisions.items())[:10]
        raise AssertionError(
            f"{len(collisions)} group(s) span multiple splits, e.g. {sample}"
        )


__all__ = [
    "ClipIndex",
    "ClipMeta",
    "DEFAULT_RATIOS",
    "DEFAULT_SPLITS",
    "GroupKey",
    "assert_no_leakage",
    "read_meta",
]
