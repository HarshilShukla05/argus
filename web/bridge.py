"""Serialization boundary for the browser. Scoring stays in the Argus core."""
from dataclasses import asdict
import json
import math

import numpy as np

from argus.apps.scenarios import SCENARIOS
from argus.core.dyad import DyadExtractor, RELATIONAL_FEATURE_NAMES
from argus.core.heuristic import score_dyad
from argus.core.normalize import TrackStore
from argus.core.scene import SceneAggregator
from argus.core.schema import (
    COCO17_TO_ARGUS13, HIPS, MIN_KP_CONF, SHOULDERS, Frame, Person, SKELETON_EDGES, WRISTS,
)

WIDTH, HEIGHT = 960, 620


def clean(value):
    """Missing joints become JSON nulls. Finite values retain full precision."""
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def schema():
    return json.dumps({
        "edges": SKELETON_EDGES, "wrists": WRISTS,
        "features": RELATIONAL_FEATURE_NAMES,
    })


class Pipeline:
    def __init__(self):
        self.store = TrackStore()
        self.extractor = DyadExtractor()
        self.scene = SceneAggregator()

    def frame(self, frame: Frame):
        states = self.store.update(frame.people, frame.t)
        dyads = self.extractor.extract(states, frame.t)
        evidence = {key: score_dyad(dyad) for key, dyad in dyads.items()}
        verdict = self.scene.aggregate(
            dyads, {key: item.score for key, item in evidence.items()}, states, frame.t
        )
        top = max(evidence.values(), key=lambda item: item.score, default=None)
        focus = min(dyads, key=lambda key: dyads[key].features[0], default=None)
        return clean({
            "frame": frame.index,
            "t": frame.t,
            "width": frame.width,
            "height": frame.height,
            "people": [
                {
                    "id": state.track_id, "joints": state.xy_px, "confidence": state.conf,
                    "hip": state.mid_hip, "head": state.head_px, "bbox": state.bbox,
                    "wrist_speed": [np.linalg.norm(state.vel_tl[k]) for k in WRISTS],
                }
                for state in states.values()
            ],
            "pairs": [
                {
                    "ids": key, "features": dyad.features,
                    "evidence": asdict(evidence[key]),
                    "strike": asdict(dyad.strike) if dyad.strike else None,
                    "strikes": [asdict(s) for s in (dyad.strike_ab, dyad.strike_ba) if s],
                }
                for key, dyad in dyads.items()
            ],
            "thresholds": [self.scene.active_threshold, self.scene.confirm_threshold],
            "focus": focus,
            "scene": {**asdict(verdict), "tier": verdict.tier.name, "pattern": verdict.pattern.name},
            "reasons": top.reasons if top else [],
        })


def scenario(name):
    pipeline = Pipeline()
    for index, (t, people) in enumerate(SCENARIOS[name](WIDTH, HEIGHT)):
        yield pipeline.frame(Frame(index, t, people, WIDTH, HEIGHT))


def scenario_json(name):
    return json.dumps(list(scenario(name)), allow_nan=False, separators=(",", ":"))


def video_frame(pipeline, payload):
    data = json.loads(payload)
    people = []
    for item in data["people"]:
        joints = np.asarray(item["joints"], dtype=np.float32)[COCO17_TO_ARGUS13]
        xy, conf = joints[:, :2].copy(), joints[:, 2].copy()
        xy[conf < MIN_KP_CONF] = np.nan
        if not np.isfinite(xy[[*HIPS, *SHOULDERS]]).all():
            continue
        people.append(Person(item["id"], xy, conf, tuple(item["bbox"])))
    frame = Frame(data["index"], data["time"], people, data["width"], data["height"])
    return json.dumps(pipeline.frame(frame), allow_nan=False, separators=(",", ":"))
