# Reading the Argus codebase

A guided path through what exists, in the order that makes it make sense. Budget
about an hour for the whole thing; the first three items are the load-bearing 20
minutes.

## First — see it run

```bash
python -m argus.apps.live --features
```

Webcam, real pipeline, everything it computes drawn on screen. Wave at the
camera and watch the wrist dots grow with speed. Get a second person in frame
and watch the dyad link appear, the distance readout in torso-lengths, and the
arrow when the ballistic predictor thinks a limb is on a collision course.

Keys: `q` quit · `f` feature panel · `s` skeletons · `SPACE` pause.

The numbers in the right-hand panel are **verbatim the model's inputs**. If
something on screen looks wrong, the model is being fed something wrong — which
is the entire reason this app exists.

---

## The reading path

### 1. `docs/DECISIONS.md` — start here (10 min)
Seventeen decisions, each with its reasoning and what would reverse it. Nothing else
in the codebase makes sense without D1 (dyads, not frames) and D2 (no pixels,
ever). Read it first even though it's documentation, not code.

### 2. `argus/core/schema.py` — the contract (~200 lines)
The 13-keypoint skeleton, `Person` / `Frame`, the `Tier` escalation enum, and
the constants every module agrees on. Everything upstream produces these types
and everything downstream consumes them. Note `Person.torso_length` — that one
property is the unit the entire system measures in.

### 3. `tests/test_core_geometry.py` — the executable spec (~180 lines)
Read the tests before the implementation; they state what the geometry is
*supposed* to do. In particular:

- `test_identical_motion_at_different_scales_gives_identical_features` — the
  single most important test in the repo. It asserts that the same punch at a
  120 px torso and a 38 px torso produces the same feature vector. That property
  is what lets one model serve cameras it has never seen. If it ever fails,
  stop and fix it before anything else.
- `TestStrikePrediction` — what should and should *not* count as an imminent
  strike. The negative cases (slow reach, receding limb, fist pump aimed away)
  matter more than the positive one.

---

### 4. `argus/core/normalize.py` — per-person kinematics (~250 lines)
Turns pixel keypoints into 18 scale-free features per person: wrist speed and
acceleration, elbow angle and angular velocity, torso twist, centre-of-mass
jerk, fall velocity, stance width.

Read `PersonTracker._compute_features` — it's the whole file. The comment on
torso twist explains why hip rotation is the best pre-flight signal available.
`TrackStore` handles a subtle failure: ByteTrack recycles track ids, so a
reused id must not inherit the previous person's velocity history.

### 5. `argus/core/dyad.py` — the heart of the system (~280 lines)
Relational features for a *pair* of people: 17 of them, covering closing
velocity, how squared-up the two are, wrist-to-head distance and its rate,
ankle-to-torso for kicks, bbox overlap. Plus `predict_strike`, the zero-latency
ballistic fast path.

Read the module docstring, then `predict_strike`, then `_relational`. The
closed-form closest-approach solve in `predict_strike` is what fires 240 ms
before a punch lands, with no neural network involved.

Full vector width: **53** = 17 relational + 18 × 2 per-person.

### 6. `argus/core/filters.py`, `pose.py`, `source.py` — the plumbing
- `filters.py` — 1-Euro adaptive smoothing. The docstring explains why a moving
  average is the wrong tool here (it buys smoothness with lag, and lag is the
  one thing we cannot spend). Note the `scale` argument; without it the filter
  is secretly resolution-dependent.
- `pose.py` — YOLO11-pose + ByteTrack. Returns *every* person, not just the
  most confident one.
- `source.py` — webcam / file / RTSP behind one interface. Live sources drop to
  the newest frame rather than queueing: a late alert about a punch that already
  landed is worth nothing.

---

### 7. `argus/eval/protocol.md` — what "working" means
The six gates, how each is computed, and the judgement calls behind them. §1.1
argues that G6 (false alerts per camera per day) outranks every other gate, and
§1.2 resolves how a 1.6 s window can still meet a 250 ms latency target.

Then skim `argus/eval/metrics.py` — specifically `detection_latency`, which
refuses to let a model hide missed events by dropping them from the median.

### 8. `argus/data/` — getting real data in
- `ACQUISITION.md` — how to actually obtain NTU RGB+D 120, RWF-2000, RLVS, and
  what their licences permit. Several need a signed request form.
- `reproject.py` — synthetic pinhole camera. NTU's Kinects sit at subject
  height; CCTV looks down from above. This orbits a virtual camera to CCTV-like
  elevations and re-renders, closing the viewpoint gap and multiplying the
  dataset. Verified against the cosine foreshortening law.
- `ntu.py` — the 26 mutual-action classes (A050–A060, A106–A120), which are our
  positives *and* our hard negatives, and the 25-joint → 13-joint mapping.
- `video.py`, `clip.py`, `dataset.py` — RGB video → skeletons, the unified npz
  format, and leak-free splits.

---

### 9. `argus/core/model.py` — the classifier (~230 lines)
Dual-head GRU: `p_now` and `p_anticipate`. A GRU rather than a temporal CNN for
one deployment reason — it streams, so live inference is O(1) per frame instead
of re-convolving a 24-frame window (0.09 ms vs 3.5 ms for 20 live dyads).

Read `swap_features` first. A dyad (A,B) and (B,A) are the same event, but the
swap is not a plain permutation: `log_scale_ratio` and `vertical_offset` are
antisymmetric and must *negate*. Getting that wrong is silent — the model still
trains, on a corrupted notion of symmetry.

### 10. `argus/core/scene.py` — group violence (~290 lines)
Dyads decide *whether*; the scene graph decides *how bad* and *who*. In-degree
(many aggressors, one victim) identifies a mob assault. Note `AggressionTracker`
and `EngagementTracker` — both exist because reading an instantaneous value was
wrong where the phenomenon is temporal.

### 11. `argus/core/params.py` — every empirical constant, with provenance
`MEASURED` / `PHYSICAL` / `ASSERTED`. Ten are currently guesses. Read this before
changing any threshold.

## Not yet built

- `argus/core/engine.py` — the incident state machine and tier escalation.
- Ring buffer for pre-roll clips, alerting shim.

## Running things

```bash
pytest tests/ -q                        # 344 tests, ~5s
python -m argus.apps.live --features    # watch the pipeline
python -m argus.apps.capture --help     # record labelled clips
```

`legacy/` holds the original prototype (`vision.py`, `trainer.py`,
`synthetic_trainer.py`) — kept for reference, not imported by anything.
