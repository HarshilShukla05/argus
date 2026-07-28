"""Dyad construction and relational features.

The central architectural decision of Project Argus lives here: **the unit of
inference is a pair of people, not a frame.**

A frame-level classifier is asked an impossible question. "Is this frame
violent?" has no answer grounded in the image -- violence is a *relation*: this
person's fist accelerating toward that person's head. Encoding one skeleton, or
a whole crowd's worth of skeletons averaged together, destroys exactly the
information that distinguishes a punch from a high-five.

Working per-dyad also buys three things for free:
  * the alert can name and box *who* was involved,
  * hugging and striking become separable, because the features are relational,
  * hard negatives (handshake, high-five) become learnable classes rather than
    noise.

Ordering
--------
A dyad (A, B) and (B, A) describe the same physical event. Concatenating
per-person blocks in arbitrary order would present the model with two different
vectors for one situation, forcing it to learn every concept twice from half the
data. Pairs are therefore canonically ordered by track id, and training augments
with swaps so the model is symmetric by construction rather than by luck.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from argus.core.normalize import N_PERSON_FEATURES, PERSON_FEATURE_NAMES, PersonState
from argus.core.schema import ANKLES, DYAD_MAX_DIST_TL, KP, WRISTS

RELATIONAL_FEATURE_NAMES: tuple[str, ...] = (
    "dist", "dist_rate", "dist_accel",
    "squared_up_a", "squared_up_b", "mutual_facing",
    "log_scale_ratio", "vertical_offset",
    "wrist_a_to_head_b", "wrist_a_to_head_b_rate",
    "wrist_b_to_head_a", "wrist_b_to_head_a_rate",
    "wrist_a_to_torso_b", "wrist_b_to_torso_a",
    "ankle_a_to_torso_b", "ankle_b_to_torso_a",
    "bbox_iou",
)
N_RELATIONAL_FEATURES = len(RELATIONAL_FEATURE_NAMES)

#: Full per-frame dyad vector: relational block, then person A, then person B.
N_DYAD_FEATURES = N_RELATIONAL_FEATURES + 2 * N_PERSON_FEATURES

DYAD_FEATURE_NAMES: tuple[str, ...] = (
    *RELATIONAL_FEATURE_NAMES,
    *(f"a_{n}" for n in PERSON_FEATURE_NAMES),
    *(f"b_{n}" for n in PERSON_FEATURE_NAMES),
)


# --------------------------------------------------------------------------
# Fast path: ballistic strike prediction
# --------------------------------------------------------------------------
@dataclass(slots=True)
class StrikePrediction:
    """A limb on a collision course with another person.

    This is pure geometry -- no network, no temporal window, no inference
    latency. It fires on the frame the fist starts moving, which is how the
    system reacts while a punch is still in flight rather than after it lands.
    It is deliberately high-recall/low-precision and is never trusted alone; it
    escalates a dyad the temporal model is already watching.
    """

    attacker: int
    target: int
    limb: int
    time_to_contact: float   # seconds
    miss_distance: float     # torso-lengths at closest approach
    speed: float             # torso-lengths / second


def predict_strike(
    a: PersonState,
    b: PersonState,
    horizon_s: float = 0.30,
    min_speed_tl: float = 4.0,
    hit_radius_tl: float = 0.55,
) -> StrikePrediction | None:
    """Closest-approach test between A's limbs and B's head/torso.

    Solves for the time of closest approach in closed form rather than sampling
    the trajectory -- exact, and cheaper.

    Defaults are grounded in human kinematics: an adult torso is ~0.5 m, a
    thrown punch reaches 5-9 m/s at the fist (10-18 torso-lengths/s) while a
    casual reach is ~1 m/s (~2 TL/s), so 4 TL/s cleanly separates intent from
    gesture. A head is ~0.2 m across, hence a ~0.55 TL capture radius.
    """
    scale = 0.5 * (a.torso_len + b.torso_len)
    if scale <= 0:
        return None

    targets = [b.head_px, b.mid_shoulder, (b.mid_shoulder + b.mid_hip) * 0.5]
    best: StrikePrediction | None = None

    for limb in (*WRISTS, *ANKLES):
        p = a.xy_px[limb]
        v_tl = a.vel_tl[limb]
        speed = float(np.linalg.norm(v_tl))
        if not np.isfinite(p).all() or speed < min_speed_tl:
            continue
        v_px = v_tl * a.torso_len  # back to a shared frame for the geometry

        for target in targets:
            if not np.isfinite(target).all():
                continue
            rel = target - p
            closing = float(rel @ v_px)
            if closing <= 0:  # moving away, not a strike
                continue
            tca = closing / max(float(v_px @ v_px), 1e-6)
            if tca > horizon_s:
                continue
            miss = float(np.linalg.norm(rel - v_px * tca)) / scale
            if miss > hit_radius_tl:
                continue
            if best is None or tca < best.time_to_contact:
                best = StrikePrediction(
                    attacker=a.track_id, target=b.track_id, limb=int(limb),
                    time_to_contact=float(tca), miss_distance=miss, speed=speed,
                )
    return best


# --------------------------------------------------------------------------
# Relational features
# --------------------------------------------------------------------------
def _bbox_iou(p: tuple[float, ...], q: tuple[float, ...]) -> float:
    ix1, iy1 = max(p[0], q[0]), max(p[1], q[1])
    ix2, iy2 = min(p[2], q[2]), min(p[3], q[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_p = max(0.0, p[2] - p[0]) * max(0.0, p[3] - p[1])
    area_q = max(0.0, q[2] - q[0]) * max(0.0, q[3] - q[1])
    union = area_p + area_q - inter
    return float(inter / union) if union > 0 else 0.0


def _min_limb_distance(a: PersonState, limbs: tuple, target: np.ndarray, scale: float) -> float:
    if not np.isfinite(target).all():
        return np.nan
    ds = [
        float(np.linalg.norm(a.xy_px[l] - target)) / scale
        for l in limbs
        if np.isfinite(a.xy_px[l]).all()
    ]
    return min(ds) if ds else np.nan


def _squared_up(a: PersonState, toward: np.ndarray) -> float:
    """How square-on A stands to a direction, in [0, 1].

    A shoulder line perpendicular to the line of approach means A has turned to
    face (or turn their back on) the other person. Friends walking together sit
    near 0; a confrontation sits near 1. Sign is intentionally discarded --
    front/back is not reliably recoverable from a single 2D view, and claiming
    otherwise would inject noise dressed up as a feature.
    """
    axis = a.shoulder_axis()
    d = toward - a.mid_shoulder
    na, nd = np.linalg.norm(axis), np.linalg.norm(d)
    if na < 1e-6 or nd < 1e-6:
        return 0.0
    cross = abs(float(axis[0] * d[1] - axis[1] * d[0]))
    return float(np.clip(cross / (na * nd), 0.0, 1.0))


@dataclass(slots=True)
class DyadState:
    """Rolling relational state for one ordered pair.

    Both strike directions are kept. Collapsing them to a single "the" strike
    loses the case where each person is striking the other, which is not a rare
    edge case -- it is what an actual fight looks like -- and would report the
    exchange as one-sided aggression by whichever track id happened to sort
    first.
    """

    key: tuple[int, int]
    t: float
    features: np.ndarray
    strike_ab: StrikePrediction | None = None
    strike_ba: StrikePrediction | None = None

    @property
    def strike(self) -> StrikePrediction | None:
        """The more imminent of the two, for display and single-strike logic."""
        if self.strike_ab is None:
            return self.strike_ba
        if self.strike_ba is None:
            return self.strike_ab
        return min(self.strike_ab, self.strike_ba, key=lambda s: s.time_to_contact)

    @property
    def mutual_strike(self) -> bool:
        return self.strike_ab is not None and self.strike_ba is not None


class DyadExtractor:
    """Builds per-frame dyad feature vectors, keeping the derivatives it needs.

    Only pairs within `max_dist_tl` torso-lengths are formed. Two people ten
    torso-lengths apart cannot strike each other, so admitting that pair would
    spend compute and dilute training data with guaranteed negatives.
    """

    def __init__(self, max_dist_tl: float = DYAD_MAX_DIST_TL) -> None:
        self.max_dist_tl = max_dist_tl
        self._prev: dict[tuple[int, int], tuple[float, np.ndarray]] = {}

    def extract(self, states: dict[int, PersonState], t: float) -> dict[tuple[int, int], DyadState]:
        out: dict[tuple[int, int], DyadState] = {}
        ids = sorted(states)

        for id_a, id_b in combinations(ids, 2):  # canonical order: id_a < id_b
            a, b = states[id_a], states[id_b]
            scale = 0.5 * (a.torso_len + b.torso_len)
            if scale <= 0:
                continue
            dist = float(np.linalg.norm(a.mid_hip - b.mid_hip)) / scale
            if not np.isfinite(dist) or dist > self.max_dist_tl:
                continue

            key = (id_a, id_b)
            f = self._relational(a, b, scale, dist, key, t)
            vec = np.concatenate([f, a.features, b.features]).astype(np.float32)

            out[key] = DyadState(
                key=key,
                t=t,
                features=vec,
                strike_ab=predict_strike(a, b),
                strike_ba=predict_strike(b, a),
            )

        # Forget pairs that no longer exist so their stale derivatives cannot be
        # resurrected if the same ids reappear later.
        self._prev = {k: v for k, v in self._prev.items() if k in out}
        return out

    def _relational(
        self,
        a: PersonState,
        b: PersonState,
        scale: float,
        dist: float,
        key: tuple[int, int],
        t: float,
    ) -> np.ndarray:
        f = np.zeros(N_RELATIONAL_FEATURES, np.float32)
        prev = self._prev.get(key)
        dt = max(t - prev[0], 1e-3) if prev else 1.0 / 15.0
        pf = prev[1] if prev else None

        f[0] = dist
        if pf is not None:
            f[1] = (dist - pf[0]) / dt          # closing velocity
            f[2] = (f[1] - pf[1]) / dt

        f[3] = _squared_up(a, b.mid_shoulder)
        f[4] = _squared_up(b, a.mid_shoulder)
        f[5] = f[3] * f[4]

        # Very different apparent sizes mean very different depths: two people
        # who merely overlap in the image are not necessarily near each other.
        f[6] = float(np.log(max(a.torso_len, 1e-3) / max(b.torso_len, 1e-3)))
        f[7] = float(a.mid_hip[1] - b.mid_hip[1]) / scale

        f[8] = _min_limb_distance(a, WRISTS, b.head_px, scale)
        f[10] = _min_limb_distance(b, WRISTS, a.head_px, scale)
        if pf is not None:
            f[9] = (np.nan_to_num(f[8]) - pf[8]) / dt
            f[11] = (np.nan_to_num(f[10]) - pf[10]) / dt

        torso_a = (a.mid_shoulder + a.mid_hip) * 0.5
        torso_b = (b.mid_shoulder + b.mid_hip) * 0.5
        f[12] = _min_limb_distance(a, WRISTS, torso_b, scale)
        f[13] = _min_limb_distance(b, WRISTS, torso_a, scale)
        f[14] = _min_limb_distance(a, ANKLES, torso_b, scale)
        f[15] = _min_limb_distance(b, ANKLES, torso_a, scale)
        f[16] = _bbox_iou(a.bbox, b.bbox)

        f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self._prev[key] = (t, f)
        return f

    def reset(self) -> None:
        self._prev.clear()
