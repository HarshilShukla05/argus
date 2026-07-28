# Argus evaluation protocol

**Status:** v1. Changing any definition in this document invalidates every number
previously reported against it. Bump the version and say what changed.

The metric that decides whether this product ships is not accuracy on a
benchmark. It is **how often the detector fires on a hug, a handshake, a
high-five, dancing, jogging, or someone waving at a friend.** Everything below
exists to measure that honestly, and to stop a bad model from looking good.

---

## 1. The target table

| # | Gate | Target | Measured on |
|---|------|--------|-------------|
| G1 | Recall @ FPR <= 3% | **>= 92%** | real-world fight data (held-out, cross-subject / scene-level) |
| G2 | Hard-negative fire rate, **worst action** | **<= 1%** | public mutual-action negatives (>= 381/action) |
| G2b | Hard-negative fire rate, staged | *reported, not gated* | staged clips — domain realism, wide CIs |
| G3 | Median strike-onset detection latency | **<= 250 ms** | positive clips with frame-verified onsets |
| G4 | p90 strike-onset detection latency | **<= 600 ms** | as G3 |
| G5 | Strike censoring rate (never fires at all) | **<= 8%** | as G3 |
| **G6** | **False alerts per camera per 24 h** | **<= 0.5** | **unedited idle footage, shadow mode** |

G1–G3 are the targets as handed down. G4 and G5 were added by this harness
(§7) — without them G3 is trivially gameable. **G6 was added after review and
is the single most important gate in this table.**

A gate passes only when the point estimate *and* the unfavourable end of its
95% confidence interval clear the target. See §5.

### 1.1 Why G6 outranks everything above it

G1–G5 are all measured on *curated* sets, where something interesting happens in
every clip. No deployment looks like that. A camera watching a corridor sees
roughly zero violence for weeks at a time, and the number that decides whether
the system is still switched on after a month is not recall — it is how many
times it cried wolf during a night shift.

At 8 cameras, G6 allows ~4 false alerts per day across the site. Above roughly
ten, guards mute the system, and every other number in this table becomes
irrelevant. G6 is measured in shadow mode (alerts logged, nobody paged) on
continuous unedited footage from the deployment site, never on curated clips.

### 1.2 Ruling: how a 1.6 s window can meet a 250 ms latency gate

This harness raised the objection that `WINDOW_FRAMES = 24` at 15 fps implies a
1.6 s window, making G3 unreachable by construction. Ruling, in two parts:

1. **The window slides and is always full.** At onset + 250 ms it spans
   `[onset - 1.35 s, onset + 0.25 s]` — complete, but containing only 250 ms of
   the event. There is no "waiting for the buffer to fill" delay.
2. **Whether the model can fire on 250 ms of evidence is a labelling decision,
   not an architectural limit.** Training therefore uses **onset-aligned window
   labels** — a window is positive from the *first* window containing any
   post-onset frame — never clip-level labels. Clip-level labels teach the model
   to wait for abundant evidence, which is precisely the failure mode feared.

Additionally, G3 is measured on the **fused** verdict, `fast_path OR model`. The
ballistic strike predictor has no window requirement at all (it needs two frames
of velocity) and is expected to carry most of the sub-250 ms mass. G3 is
therefore a system-level gate, not a model-only one.

---

## 2. Data

Three distinct sets. They are never pooled, and a number computed on one is
never reported as if it came from another.

**A. Fight set (G1).** Real-world violence footage plus non-violent footage from
the same cameras. Held out from training by *scene*, not by clip: two clips from
the same camera and the same fight are the same sample for our purposes, and
splitting them across train/test inflates recall.
Unit of scoring: one **window** (`WINDOW_FRAMES = 24` frames at
`TARGET_FPS = 15`, i.e. 1.6 s) per dyad. Label 1 iff the window overlaps a
ground-truth violence interval.

**B. Hard-negative set (G2).** Staged clips recorded with `argus.apps.capture`,
one action per clip, ~4 s each. These do not exist in any downloadable dataset;
they have to be recorded. The catalogue in `capture.py` is not arbitrary — each
action shares a specific geometric feature with an assault:

| Action | Shared feature with assault |
|---|---|
| `high_five`, `wave` | fast hand travelling towards head height |
| `hug`, `staged_grapple` | sustained torso-to-torso contact |
| `handshake` | squared-up stance, closing distance |
| `dance`, `jog` | high limb velocity |
| `horseplay`, `back_pat` | actual contact between people |
| `crowd_pass` | close proximity, converging tracks |
| `reach_pocket` | fast hand out of frame-of-body |

Unit of scoring: one **clip**. See §3.2.

**C. Latency set (G3–G5).** Staged positive clips where the operator marked
strike onset live during recording. Without onset marks latency is not
measurable at all — a clip with no marks is excluded, and `capture.py` writes
`onsets_missing: true` so it is excluded explicitly rather than by accident.

### 2.1 Sample sizes actually required

Reporting a rate without enough clips to resolve it is the most common way an
eval lies. The report prints these and flags any action that falls short.

| Target rate | Clips needed for a *clean* run to clear the gate |
|---|---|
| 1% | **381 per action** |
| 3% | 125 per action |
| 8% (G5, censoring) | 45 events |

Derivation: the gate is graded against the two-sided Wilson upper bound, which
for `k = 0` fires is `z² / (n + z²)`. Setting that `<= t` gives
`n >= z²(1-t)/t`. `metrics.min_clips_for_rate` computes it. The familiar
"rule of three" (`n ≈ 3/t`, 299 clips for 1%) is the one-sided version and is
*not* what the gate uses; `metrics.rule_of_three_n` returns it for reference
only.

**Consequence: 20 clips per action cannot demonstrate a 1% fire rate.** A clean
run on 20 hugs bounds the rate at 16%, not 1%. Such a run is graded
`INCONCLUSIVE`, never `PASS`.

---

## 3. Definitions

### 3.0 Threshold convention

A sample is predicted positive iff **`score >= threshold`**. Everywhere, without
exception. `+inf` means "predict nothing".

### 3.1 G1 — recall @ FPR <= 3%

```
op = metrics.recall_at_fpr(y_true, y_score, max_fpr=0.03)
recall = op.recall
```

Over all thresholds realisable on the data, take the one with the highest TPR
subject to `FPR <= 0.03`. Report the FPR it *actually* achieves (always `<=`
the budget) alongside the recall.

- **No interpolation.** ROC vertices are the only operating points a threshold
  can reach. Interpolating between them invents a point the model cannot be
  configured to sit at; on a small set this overstates recall by several points.
- **Ties are all-or-nothing.** Samples sharing a score cannot be separated by
  any threshold, so the curve collapses them into one vertex. A model emitting a
  constant score therefore scores AUC 0.5 and cannot be rescued by input order.
- No positives in the set → recall is `NaN`, not `0`. No negatives → FPR is
  `NaN` and the gate is `UNMEASURABLE`, not `PASS`.

`metrics.fpr_at_recall` is the mirror image and is reported next to it, so the
cost of insisting on 92% recall is visible.

### 3.2 G2 — hard-negative fire rate

```
clip_scores = metrics.reduce_clip_scores(windows_by_clip, how="max")
rates = metrics.hard_negative_rate({action: clip_scores}, threshold)
gate  = metrics.worst_action(rates).rate
```

- **Unit is the clip, not the window.** A single spurious window in a four-second
  hug is one false alarm that an operator sees. The clip score is therefore the
  **max** over its windows. Averaging over windows would divide a real alarm by
  60 and report it as 1.7%.
- **The gate is the worst action, not the pooled rate.** "1% overall" routinely
  hides "12% on handshakes", and handshakes are not rare in the deployment. The
  pooled number is still printed, below the per-action table and explicitly
  labelled *not a gate*.
- An action with zero clips has rate `NaN`, never `0%`.
- The threshold used is the one that satisfies G1 — i.e. the point we would
  actually ship at — unless the caller names one explicitly.

### 3.3 G3–G5 — detection latency

```
res = metrics.detection_latency(onsets, verdict_series, threshold,
                                min_sustain_samples=3,       # 200 ms @ 15 fps
                                credit="confirmation",
                                anticipation_horizon_s=3.0)
```

**Sustained positive.** The first run of consecutive samples with
`score >= threshold` that lasts at least `min_sustain_samples` samples and
`min_sustain_s` seconds. Standard configuration for this eval:
`min_sustain_samples = 3` (200 ms at `TARGET_FPS = 15`), which suppresses
single-window blips.

**Where the run is credited (judgement call, see §6.1).** `credit="confirmation"`
— latency is measured to the sample at which the sustain condition is *met*, not
to the first sample over threshold. A real system cannot alert before it has
confirmed.

**Every event lands in exactly one bucket:**

| Bucket | Condition | Contributes to quantiles |
|---|---|---|
| `detected` | first sustained fire at or after onset, within `max_latency_s` | its latency |
| `anticipated` | fire in `[onset - 3 s, onset)` | **`0.0`** |
| `premature` | fire more than 3 s before onset | `+inf` |
| `late` | fire later than `max_latency_s` after onset | `+inf` |
| `censored` | never fires | `+inf` |

**Quantiles are computed over every event, never over the subset that fired.**
Censored events enter as `+inf`. A median over a set where 60% never fired
therefore comes back `inf` — which is the honest answer, not a bug.
`censoring_rate` is printed on the same line, always.

**Quantile definition:** inverse-CDF (type 1) — the smallest `v` with
`F(v) >= q`. No interpolation, because interpolating against `+inf` is
meaningless. This is also the standard definition of a median survival time, so
our medians mean what everyone else's medians mean.

**Mean latency is `NaN` whenever anything is censored.** A mean over a set
containing unbounded values does not exist, and substituting the observed subset
would flatter the model.

---

## 4. What the operator must do for latency to mean anything

`argus.apps.capture` records strike onsets from a live SPACE keypress. **Those
marks trail the real strike by human reaction time, roughly 200–300 ms — the
same size as the entire 250 ms target in G3.**

Therefore:

1. Live marks are written to `strike_onsets_raw_s` and are **never** treated as
   ground truth for the latency gate. The sidecar carries
   `onset_frame_verified: false`.
2. Before a clip is admitted to the latency set, a human frame-steps it, sets
   the onset to the first frame of forward motion of the striking limb, and sets
   `onset_frame_verified: true` with `onset_source: "manual_frame_review"`.
3. `--onset-reaction-offset-s` applies a blanket correction. It is a stopgap for
   triage, not a substitute for step 2 — reaction time varies by more than the
   target does. It defaults to `0.0` and the raw marks are always preserved so
   any correction is reversible.

**Any latency number computed from unverified onsets must be reported with that
caveat attached.** A 250 ms target measured against onsets that are themselves
250 ms uncertain is not a measurement.

Also: the sidecar's `frame_timestamps_s` is the authoritative clock
(`timing_authority` field), matching `schema.Frame.t`. Never reconstruct time
from `frame_index / fps` — webcams and RTSP both drop frames, and `fps_effective`
in the sidecar routinely differs from `fps_requested`.

---

## 5. What counts as a pass

Each gate is graded `PASS` / `FAIL` / `INCONCLUSIVE` / `UNMEASURABLE`:

- **FAIL** — the point estimate violates the target.
- **PASS** — the point estimate *and* the unfavourable end of the 95% interval
  both satisfy the target.
- **INCONCLUSIVE** — the point estimate satisfies the target but the interval
  does not. We have not measured it well enough to claim it. This is the
  expected outcome of a small clean run and it is **not** a pass.
- **UNMEASURABLE** — undefined on this data (no positives, no clips, no onsets).

Overall verdict: **SHIP** only if every gate is `PASS`. Any `FAIL` → `NO-SHIP`.
Otherwise `INCONCLUSIVE`. The CLI exit code is `0` / `1` / `2` respectively, so
CI can block on it.

**Intervals.** Proportions (fire rates, censoring rate) use the Wilson score
interval — the normal approximation collapses to `[0, 0]` at zero fires and lies
about how much we know. Everything else uses a paired percentile bootstrap
(`n_boot = 2000`, `seed = 0` for reproducibility), stratified by label for
ROC-type statistics so resamples do not degenerate to a single class. Degenerate
resamples are counted and reported, never silently coerced to a number.

**AUC and average precision are reported but are not gates**, and are labelled
as such in the output. They average over operating points we would never deploy
at. A model can gain AUC while getting worse at the only threshold that matters.

---

## 6. Judgement calls

Where a definition was ambiguous, the conservative reading was taken. Each of
these is a real fork where a different choice would produce a friendlier number.

### 6.1 Latency is credited at confirmation, not at first crossing
A 3-sample sustain requirement means a real system alerts on the 3rd sample.
Crediting the 1st understates latency by the whole sustain window (200 ms — most
of the 250 ms budget). `credit="onset_of_run"` exists for diagnosis; the gate
uses `"confirmation"`.

### 6.2 Anticipation contributes 0.0, not its negative latency
A detector that fires 500 ms *before* the strike has anticipated it — that is a
success, but it is not a fast detection, and letting `-0.5 s` into the mean would
subsidise a slow detection elsewhere in the set. Anticipated events contribute
`0.0` (the alert was already up when the strike landed) and their lead times are
reported separately as `anticipation_lead_s`. They are never netted off latency.

### 6.3 Pre-onset fires beyond 3 s are `premature`, not anticipation
Counting a fire 30 s before a strike as "anticipation" would let a permanently
alarming model score perfect latency. The horizon is 3 s, matching
`DyadVerdict.p_anticipate`'s stated ~3 s look-ahead. Beyond it, the alert is not
attributable to the event and the event is treated as undetected.

### 6.4 Censored events are `+inf`, not dropped
The alternative — median over the events that fired — is the single most common
way a latency number lies. A model detecting 40% of strikes in 100 ms would
report "100 ms median". Here it reports `inf`, plus a 60% censoring rate.

### 6.5 The median alone does not catch censoring — hence G5
At exactly 50% censoring the inverse-CDF median is the slowest *detection*, not
`inf`. So a model that detects 50% of strikes fast and misses the rest passes
G3. That is a property of the median, not a bug, and the fix is a separate
explicit censoring gate rather than distorting the median's definition. This
behaviour is pinned by
`tests/test_eval_metrics.py::test_latency_median_at_exactly_50pct_censoring_is_the_last_detection`.

### 6.6 Hard-negative clip score is `max`, not `mean`
See §3.2. `mean` is available in `reduce_clip_scores` for diagnosis only.

### 6.7 No ROC interpolation
See §3.1.

### 6.8 "Predict nothing" has undefined precision, not 1.0
The conventional PR-curve endpoint `(recall=0, precision=1)` claims perfect
precision for a model that has predicted nothing. We report `NaN`.

### 6.9 Underpowered sample sizes are quoted against the Wilson bound
`min_clips_for_rate` (381 for a 1% target), not the rule of three (299).
Quoting the smaller number would let an action be declared adequately sampled
and then fail the gate anyway.

---

## 7. What is wrong or missing in the target table

Raised deliberately; these are not editorial.

1. **G3 as originally stated is gameable.** A median latency gate alone says
   nothing about the other half of the distribution. A model that detects 51% of
   strikes in 100 ms and never fires on the other 49% passes a 250 ms median.
   G4 (p90) and G5 (censoring rate) were added to close this. If they are
   rejected, G3 should at minimum be restated as "median over all
   ground-truth strikes, censored events counted as infinite".

2. **250 ms is below the noise floor of our onset labels.** See §4. Live
   keypress marks carry 200–300 ms of operator reaction time. Until onsets are
   frame-verified, a measured 250 ms median and a measured 500 ms median are not
   distinguishable. Either the onset-labelling process gets tightened, or the
   target should be stated as a bound on *verified* onsets only.

3. **G3 also has a floor set by the architecture.** `WINDOW_FRAMES = 24` at
   `TARGET_FPS = 15` is a 1.6 s window. If a verdict requires the window to be
   filled after onset, the minimum achievable latency is ~1.6 s, and a 250 ms
   target is unreachable by construction. It is only reachable if a partially
   filled window can fire — most likely via `DyadVerdict.fast_path`. **Someone
   needs to confirm which, because it determines whether G3 is a model problem
   or an architecture problem.** This is the single most important open question
   in the table.

4. **"<= 1% hard-negative fire rate" has no stated sample size**, and at the
   20-clips-per-action scale in the capture command it is unmeasurable. The
   target needs "on >= 381 clips per action" attached, or it will be reported
   as met on evidence that cannot support it.

5. **The hard-negative action list is not weighted by base rate.** A 1% fire
   rate on handshakes and a 1% fire rate on cartwheels are not equally
   expensive, because one happens thousands of times a day per camera and the
   other does not. The worst-action gate is the right conservative default, but
   a deployment-weighted alarms-per-camera-per-day figure is what an operator
   actually experiences, and we cannot compute it without base rates from the
   deployment. **We should get those.**

6. **No gate on alerts-per-hour on genuinely idle footage.** All three sets are
   curated. The number that determines whether operators keep the system
   switched on is the false-alarm rate over a full unedited shift, where the
   base rate of violence is ~0. This is a different measurement from G1 and G2
   and it is currently missing entirely.

7. **G1 says "real-world fight data" without naming the dataset or the split.**
   Recall at 92% means nothing until the split rule is fixed. §2 specifies
   scene-level holdout; that needs to be ratified, and the dataset named, before
   any G1 number is quotable.

---

## 8. Running it

```bash
# Record hard negatives (20 clips is a triage sample, not a gate sample -- see §2.1)
python -m argus.apps.capture --action hug        --clips 20 --seconds 4 --out data/staged/
python -m argus.apps.capture --action handshake  --clips 20 --seconds 4 --out data/staged/

# Record staged positives, marking each strike with SPACE
python -m argus.apps.capture --action staged_punch --clips 15 --seconds 6 --out data/staged/

# Report
python -m argus.eval.report predictions.json --json out/report.json
```

`predictions.json`:

```json
{
  "dataset": "rwf2000-test + staged-2026-07",
  "y_true":  [0, 1, 0, 1],
  "y_score": [0.02, 0.91, 0.11, 0.77],
  "hard_negatives": {
    "hug":       [0.03, 0.11, 0.07],
    "handshake": [0.44, 0.09, 0.02]
  },
  "latency_events": [
    {"event_id": "staged_punch_ab12cd_001",
     "onset_t": 2.13,
     "t":     [0.0, 0.066, 0.133],
     "score": [0.01, 0.42, 0.88]}
  ]
}
```

All three blocks are optional, but a report missing one says so loudly and marks
the corresponding gates `UNMEASURABLE`. Exit code: `0` SHIP, `1` NO-SHIP,
`2` INCONCLUSIVE.
