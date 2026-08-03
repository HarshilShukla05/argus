# Argus — decision log

Append-only. Each entry records what was decided, why, and what would reverse it.
If a decision turns out wrong, add a superseding entry rather than editing history.

---

## D1 — The unit of inference is a dyad, not a frame
**Status:** active · **Date:** 2026-07-27

Violence is a *relation between two bodies*. A frame-level or single-skeleton
classifier is asked a question the image cannot answer, and cannot separate a
punch from a high-five because the distinguishing information is relational.

Every model input is a pair of tracked people over a temporal window. Pairs are
canonically ordered by track id, with swap augmentation at training time so the
model is symmetric by construction rather than by luck.

**Reverses if:** dyad enumeration becomes a compute bottleneck in dense crowds
(>30 simultaneous people per camera) that pruning cannot fix.

---

## D2 — Nothing is measured in pixels
**Status:** active · **Date:** 2026-07-27

All distances and velocities are expressed in **torso-lengths** (‖mid_shoulder −
mid_hip‖) and torso-lengths/second. A pixel is not a unit of anything physical:
the same punch is 200 px/s at 3 m and 20 px/s at 30 m, so a pixel-trained model
learns the camera rather than the behaviour and fails on the first lens,
mounting height or resolution it has not seen.

This is what allows one model to serve cameras it was never trained on, and it
is enforced by a scale-invariance test (`tests/test_core_geometry.py`).

**Reverses if:** never. Any code introducing a raw pixel threshold is a bug.

---

## D3 — Anticipation primes, it never alerts
**Status:** active · **Date:** 2026-07-27

Predicting a fight ~5 s ahead cannot be precise enough to page a human. The
limit is base rates, not model quality: pre-fight posture (pointing, crowding,
chest-bumping, shoving) is common in arguments that never escalate, so even 99%
specificity buries an operator in false alarms.

The anticipation head therefore drives **Tier 1 (Watch)** only: start the
pre-roll buffer, raise the camera's frame rate, and lower the Tier 2
confirmation threshold. It can never raise an alert alone. The speed benefit is
still real — a primed dyad confirms in ~60 ms instead of ~200 ms.

**Reverses if:** measured Tier-1 precision on real idle footage turns out high
enough to gate on directly. Do not assume it will.

---

## D4 — Decouple pose rate from model rate
**Status:** active · **Date:** 2026-07-27

Instrumenting the ballistic predictor showed a 9 TL/s punch crosses a realistic
gap in **~2 frames at 15 fps**. A 150–250 ms strike simply cannot be caught
mid-flight when sampled twice.

- Pose + ballistic fast path: **30 fps** (5–8 samples per punch)
- Temporal dyad model: **15 fps** (every other frame)

Measured headroom supports this: 10.5 ms/frame on MPS against a 33 ms budget.

**Reverses if:** on target edge hardware pose inference exceeds ~28 ms/frame, in
which case drop the fast path to 20 fps before dropping the model.

---

## D5 — G6 (false alerts per camera per day) is the primary ship gate
**Status:** active · **Date:** 2026-07-27 · **Raised by:** eval harness review

Every other gate is measured on curated sets where something happens in each
clip. No deployment looks like that. Adoption is decided by how often the system
cries wolf on a quiet night shift, and that number was missing from the original
target table entirely.

**Target: ≤ 0.5 false alerts per camera per 24 h**, measured in shadow mode on
continuous unedited site footage. At 8 cameras that is ~4/day site-wide; past
~10/day operators mute the system and every other metric stops mattering.

**Reverses if:** the deployment site's operators state a different tolerance.
Ask them; do not guess on their behalf.

---

## D6 — Training uses onset-aligned window labels, never clip labels
**Status:** active · **Date:** 2026-07-27 · **Raised by:** eval harness review

The harness argued a 1.6 s window makes a 250 ms latency target unreachable.
Half right. The window *slides* and is always full — at onset + 250 ms it spans
`[onset − 1.35 s, onset + 0.25 s]`, so there is no fill delay. But whether the
model can fire on 250 ms of evidence inside that window is decided by labelling:

- **Clip-level labels** teach the model to wait for abundant evidence. Rejected.
- **Onset-aligned window labels** — positive from the *first* window containing
  any post-onset frame — train it to fire on minimal evidence. Adopted.

G3 latency is measured on the **fused** verdict (`fast_path OR model`), since the
ballistic path has no window requirement and carries the sub-250 ms mass.

---

## D7 — Statistical power for hard negatives comes from public data
**Status:** active · **Date:** 2026-07-27 · **Raised by:** eval harness review

Claiming a ≤1% fire rate requires ~381 clips per action (Wilson bound); 0/20
staged clips only bounds the rate at 16%. We cannot stage 381 hugs.

Resolution: NTU RGB+D 120 carries hundreds of samples per mutual-action class
(hug, handshake, high-five, pat-on-back, give-object) across many subjects.

- **G2 (gated)** is computed on public negatives with adequate n.
- **G2b (reported, not gated)** is computed on staged clips for domain realism,
  always with its confidence interval shown so nobody quotes 0/20 as "0%".

---

## D8 — Dataset splits: cross-subject for NTU, scene-level for video
**Status:** active · **Date:** 2026-07-27 · **Ratifies eval §2**

- **NTU RGB+D 120**: standard **cross-subject** split. Stricter than cross-view
  and the comparable benchmark number.
- **RWF-2000 / RLVS / staged**: **scene-level** holdout. Two clips of the same
  fight from the same camera are one sample; splitting them across train/test
  inflates recall.
- Frames from one clip never span splits, under any protocol.

---

## D9 — Onset labels need a frame-verified refinement pass
**Status:** open · **Date:** 2026-07-27 · **Raised by:** eval harness review

Live keypress onset marks trail the true strike by 200–300 ms of operator
reaction time — the same magnitude as the entire G3 target. A 250 ms and a
500 ms median are currently indistinguishable.

`argus.apps.capture` writes `onset_frame_verified: false` and preserves raw
marks, so the correction is reversible. **No G3 number is quotable until an
offline frame-stepping refinement tool exists and has been run.**

**Owner:** unassigned. Blocks G3 reporting, not G3 development.

---

## D18 — Fine-tuning on mocap halves benign false-fire, and overfits 23 dyads
**Status:** active · **Date:** 2026-07-30 · **Measured**

Mixing mocap into a from-scratch run does not work: 2,704 mocap windows cannot
outvote 113,364 NTU windows whatever the sampling weights, they are simply
averaged away. Fine-tuning does work. Starting from the NTU checkpoint with the
encoder **frozen** (12,546 of 129,474 params trainable) and mocap at 40% of each
batch, the scarce data no longer has to outvote the abundant data -- the encoder
keeps the relational structure NTU taught it, and mocap only moves the decision
boundary.

Measured on mocap dyads, split so held-out *dyads* (not views) are unseen:

| split | class | n | before | after |
|---|---|---|---|---|
| seen | benign | 56 | 50% fire | **5%** |
| **held-out** | benign | 24 | 54% fire | **25%** |
| seen | violent | 48 | 92% | 94% |
| held-out | violent | 56 | 100% | **100%** |

Per class, the headline case: `idle_pair` -- two people standing still, wrists at
1.7 TL/s -- went from scoring **0.868 to 0.224**, and from firing 56% of the time
to 0%. The NTU model had learned *proximity*, because every NTU mutual action
puts two people close together and ~27% are violent. Mocap supplies what NTU
structurally cannot: people close together and benign.

Cross-subject NTU metrics also improved: AUC 0.879 -> 0.910, recall @ FPR<=3%
54.2% -> 59.3%.

**Two honest limits.**

1. **It overfits.** 5% on seen dyads against 25% on held-out is a 5x gap on 23
   compositions. Real generalisation happened -- held-out benign false-fire
   halved with no recall cost -- but a large part of the seen-split gain is
   memorisation.
2. **25% is not 1%.** G2 remains far from met, and n=24 gives that figure a
   confidence interval of roughly 11-45%.

Both limits share one fix: more mocap dyads. 23 is too few to learn from and
hold out simultaneously. This is now the top item in `docs/NEEDS.md`.

**Reverses if:** a larger mocap set fails to narrow the seen/held-out gap, which
would indicate the composition itself is the limitation rather than its volume.

---

## D17 — Mocap confirms D16 and supplies the kinematics NTU lacks
**Status:** active · **Date:** 2026-07-28 · **Measured**

Rokoko Combat pack (11 FBX) extracted via `argus/data/mocap.py` (bpy 5.2).
Peak limb speeds, torso-lengths/second:

| clip | action | wrist | ankle | onset |
|---|---|---|---|---|
| KnockOut_Winner | knock_over | **18.8** | 7.0 | 9.00 s |
| RoundHouseKick | kick | 14.9 | **18.3** | 6.62 s |
| BigFrontKick | kick | 12.3 | 9.8 | 2.92 s |
| Boxing | punch | 7.7 | 7.1 | 5.08 s |
| FightingIdle | stance | 2.6 | 0.8 | — |
| SwordIdleLight | idle | 0.7 | 0.7 | — |

**The ordering is correct**: violent 7.7–18.8 TL/s (matching real-punch
biomechanics of 10–18), idle and stance 0.7–2.6. Against NTU's punch 7.2 /
hug 8.1, this is the discrimination the model could not previously learn, and it
confirms `STRIKE_MIN_SPEED_TL = 4.0` was right to leave alone.

Onsets are frame-exact (2.92, 5.08, 6.62, 9.00 s), so **D9 becomes closeable** —
latency is measurable against a ruler with no error for the first time.

### Three bugs found extracting it

1. **Blender returns the bind pose on the first evaluated frame.** Frame 0 sat
   at the world origin while the clip is 3 m away: a 6.4 TL step, an apparent
   154 TL/s punch (~73 m/s, four times a world record). Priming the depsgraph
   with another frame does *not* reliably fix it, so `_drop_rest_pose` detects
   the artefact in the data instead — a first step many times the median is not
   human motion. Conservative enough to keep a genuinely explosive opening.
2. **Substring classification matched in declaration order**, so `boxing`
   matched `ShadowBoxing` and a strike-at-nothing clip was labelled real
   violence. Now longest-pattern-wins.
3. **Pattern keys with underscores never matched** stripped filenames, so the
   `KnockOut_Winner`/`Loser` pair fell through to `unknown`.

Weapon clips (`SwordFight`, `KnifeFight`) stay `unknown`/negative: the weapon is
not in the skeleton, so labelling them violent asks the model to separate
"slash" from "reach" using information the features do not contain.

---

## D16 — NTU cannot teach velocity discrimination; in it, a hug is faster than a punch
**Status:** active · **Date:** 2026-07-28 · **Measured** · **Most important finding so far**

First trained model (NTU-60, cross-subject, 25 epochs, 72k train windows):

- AUC **0.970**
- Recall @ FPR ≤3%: **88.1%** (G1 target 92%)
- **G2 fails on all 8 negative classes**: touch_pocket 10.9%, give_object 6.8%,
  walk_apart 6.7%, point_finger 5.9%, pat_back 4.2%, hug 2.8%, handshake 2.1%,
  walk_towards 1.9%. Target is ≤1%.

Every worst case is *a hand approaching another person's body* — precisely what
`wrist_to_torso` and `wrist_to_head` encode. The model learned "arm toward
person = violence" and did **not** learn the velocity discrimination that
separates a punch from a reach.

Measured why. Peak wrist speed per clip, torso-lengths/second:

| action | p50 | p90 |
|---|---|---|
| **hug** | **8.11** | **13.55** |
| punch | 7.21 | 12.81 |
| push | 6.75 | 11.45 |
| give_object | 5.43 | 8.56 |
| point_finger | 4.68 | 8.42 |
| touch_pocket | 4.10 | 9.44 |
| handshake | 3.77 | 6.89 |

**In NTU a hug has a faster wrist than a punch.** The velocity signal is not
merely weak, it is inverted. NTU is lab-acted: subjects pull their punches
(nobody truly strikes anyone in a Kinect lab) and perform hugs with large
theatrical arm swings. Real punches reach 10-18 TL/s; real hugs are slow closing
motions.

Consequences:

1. `STRIKE_MIN_SPEED_TL = 4.0` (PHYSICAL, from real biomechanics) is close to
   meaningless on NTU — nearly every action clears it. **Do not retune it to fit
   NTU**; that would fit a real-world constant to a lab artefact.
2. NTU is good for **spatial/relational** structure (AUC 0.97 proves the dyad
   features carry signal) and unusable for **kinematic** discrimination.
3. This failure mode should improve on real footage, where punches are fast and
   hugs are slow — **but that is a hypothesis, not a result, until tested.**
4. It raises the priority of mocap (real strike kinematics, frame-exact onsets)
   and real CCTV above everything else in `docs/DATA_STRATEGY.md`.

**Reverses if:** real-data evaluation shows the same per-action failures, which
would mean the cause is architectural rather than the dataset.

---

## D14 — NTU onsets are approximated from motion energy, not annotated
**Status:** active, with a known limit · **Date:** 2026-07-28

D6 requires onset-aligned window labels. NTU carries no onset annotation — clips
are trimmed and labelled at clip level — so a true onset cannot be recovered.

`argus/data/featurize.py` derives an **action interval** from whole-body motion
energy and labels windows by overlap with it. Two properties keep this from
being circular:

- Motion energy comes from raw joint displacement, **not** from the dyad
  features the model reads, so the label is not a function of the input.
- It is conservative: the interval is the contiguous span above 35% of peak
  energy, so quiet lead-in and lead-out frames stay negative even inside a
  positive clip.

**What this means for the numbers.** NTU results are trustworthy for
*discrimination* — can it tell a punch from a hug — and only **indicative for
latency**. No G3/G4/G5 figure derived from NTU alone is quotable.

This is the concrete reason mocap matters (see `docs/NEEDS.md`): mocap has
frame-exact onsets and can satisfy D6 properly. Until then D9 stays open.

---

## D15 — Cross-subject split, and 22% of NTU mutual-action files are unusable
**Status:** active · **Date:** 2026-07-28 · **Measured**

Training uses NTU's standard **cross-subject** protocol (D8): the 20 training
subject ids from Shahroudy et al., CVPR 2016. People in test never appear in
train, so the model cannot memorise how one individual throws a punch and have
that scored as generalisation.

Of 10,428 mutual-action files, **2,296 (22%) yield only one tracked body** and
cannot form a dyad. Investigated rather than accepted:

- Not a bug in our code — the Kinect simply failed to record the second person.
- **Not systematically biased by camera**: C001 78%, C002 76%, C003 70% usable,
  so we are not losing a viewpoint wholesale.
- Worst-affected actions are `walk_towards` (61%), `point_finger`, `give_object`,
  `touch_pocket`, `handshake` — close-proximity actions where one body occludes
  the other. The positives (punch/kick/push) are **not** over-represented in the
  losses, which was the check that mattered.

Net: 8,051 files → 32,204 clips after 4-view CCTV reprojection. Acceptable.

---

## D13 — Group violence: dyads decide *whether*, the scene graph decides *how bad*
**Status:** active · **Date:** 2026-07-28 · **Raised by:** user

Concern: the dyad unit (D1) cannot represent a gang beating one or two people.

It largely can. Five attackers on one victim decomposes into five dyads, each
independently showing a limb accelerating toward that victim. Group violence
produces *more* evidence than a one-on-one, not less. The dyad stays the unit of
inference and needs no change.

What a per-pair view genuinely cannot express is the *configuration*, so
`argus/core/scene.py` adds an aggregation layer over dyad verdicts:

- **In-degree** — how many aggressors share one target. `>= 3` classifies
  `MOB_ASSAULT`, which is a categorically more severe event than three separate
  fights and is confirmed on configuration rather than waiting for a single
  dyad to clear a high score.
- **Onlooker ring** — near-stationary people oriented toward the hotspot. One of
  the most reliable fight discriminators in CCTV, and invisible to any pair.
  Requires *low* motion, or every busy corridor becomes a permanent fight.
- **Dispersal** — outward radial motion of uninvolved people, sometimes
  detectable when the violence itself is occluded by the crowd around it.
- **Patterns**: `ONE_ON_ONE` / `BRAWL` / `MOB_ASSAULT`, with victims and
  aggressors named for the alert payload.

**Reverses if:** never for the aggregation layer. The mob threshold of 3 is a
guess and should be re-tuned once real group-violence footage is available.

### Two root-cause bugs this surfaced

**Direction inversion on retraction.** Aggressor direction was read from the
instantaneous wrist-closing rate. A punch retracts as fast as it extends, so the
frame after impact the rate inverts and the victim is labelled the aggressor.
Across an exchange of blows the assignment oscillates and in-degree becomes
noise. Fixed with `AggressionTracker`: evidence is integrated with an
exponential decay (1.5 s half-life) so a burst of strikes outweighs the
retraction that necessarily follows each one, while roles can still genuinely
reverse when a victim fights back. The accumulator is **bias-corrected** — a
zero-initialized EMA needs many samples to clear the deadband, and at 15 fps a
whole punch would land first.

**Mutual strikes were being discarded.** `DyadExtractor` computed
`predict_strike(a, b) or predict_strike(b, a)`, so when both people were
striking, only the lower track id was ever recorded as aggressor. `DyadState`
now carries `strike_ab` and `strike_ba` separately; simultaneous strikes cancel
to "no aggressor", which is the correct reading of a scuffle.

---

## D11 — Training data is stored as skeletons; source video is discarded
**Status:** active · **Date:** 2026-07-28

We classify joint trajectories, never pixels (D2), so the pipeline for any
scraped or third-party footage is: fetch → run pose → store npz → **delete the
video**. Better on three axes simultaneously:

- **Legal.** Deriving statistics from footage is far more defensible than
  holding and redistributing a corpus of other people's video. The law is
  unsettled and jurisdiction-dependent — needs review before commercial ship.
- **Privacy.** A skeleton is not biometrically identifying the way a face is. We
  retain no imagery of people who never consented to be in a training set, which
  is also the posture DPDP compliance wants.
- **Storage.** ~1000× smaller. Hours become megabytes.

**Reverses if:** we ever need appearance features (clothing, weapons, objects),
which would be a fundamental change to D1/D2 and should be treated as such.

---

## D12 — Minimum usable subject size is 25 px torso
**Status:** active · **Date:** 2026-07-28 · **Measured**

`MIN_TORSO_PX` was originally 12.0, chosen by guesswork. Benchmarked keypoint
localization error against a full-resolution reference across a downscale sweep,
expressed in torso-lengths, against the 0.6 TL a wrist covers between frames
during a 9 TL/s punch at 15 fps:

| torso px | kp error (TL) | punch SNR |
|---|---|---|
| 106 | 0.011 | 56 |
| 71 | 0.012 | 52 |
| 53 | 0.022 | 27 |
| 36 | 0.031 | 19 |
| 18 | 0.061 | 10 |

Detection survives to ~18 px; *precision* degrades sharply below ~25 px, where
jitter starts consuming the signal the strike predictor reads.

- `MIN_TORSO_PX = 24.0` — reject below this
- `GOOD_TORSO_PX = 48.0` — full confidence above this; between the two, admit
  but flag degraded and require a longer confirmation window rather than
  discarding a distant fight outright

Doubles as the triage filter for candidate scraped footage: no point spending
pose compute on wide-angle shots where nobody clears 25 px.

**Reverses if:** we move to a higher-resolution pose backend (RTMO, or YOLO at
imgsz=1280 with tiling), which would shift these numbers and should be
re-measured rather than assumed.

---

## D10 — Deferred from MVP
**Status:** active · **Date:** 2026-07-27 · **Per user, 2026-07-27**

Cut: bystander crowd broadcast, PostGIS responder registry, cloud control plane,
hardware deterrence (strobe/siren), SMS/DLT integration. Guard-only alerting,
and even that comes after the detection engine meets its gates.

The product is the **detection engine**. A campus or society is a test venue,
not the product boundary. Deployment concerns stay behind interfaces so they
never contaminate detection logic.

---

## D20 — Corrected baseline: every prior number was computed against a bug
**Status:** active · **Date:** 2026-07-31 · **Measured** · **Supersedes the metrics in D16 and D18**
**Revised 2026-08-03 after review — see "Corrections" below.**

`featurize.py` encoded frames containing no dyad as a zero vector. Every distance
in the relational block is in torso-lengths, so zero read as *bodies touching,
wrist at head* -- the most alarming state the model can represent. "Nothing is
happening" was training signal for imminent violence, in every run to date.

Retrained from scratch with that fixed and with the mocap set expanded from 23 to
**91** dyads (68 from CMU: 36 native matched two-person captures, 11 composed
strikes, 21 object-directed and squared-up negatives).

| metric | D16 (NTU only) | D18 (fine-tune) | **corrected** |
|---|---|---|---|
| AUC, cross-subject | 0.879 | 0.910 | **0.925** |
| Recall @ FPR<=3% | 54.2% | 59.3% | **69.7%** |
| `high_five` fire rate | 25.4% | 27.2% | **13.8%** |

The **D16 comparison is clean** -- D16 used no mocap at all, so the improvement is
attributable to the fix plus the data. The **D18 comparison is confounded**: D18
was trained with `--minor-share 0.4` and this run used the 0.25 default, so the
source-balancing recipe differs and the delta cannot be cleanly attributed.

### Benign false-fire on held-out mocap dyads

| held-out (unseen dyads) | D18 | **corrected** |
|---|---|---|
| benign false-fire rate | 45.5% | **12.7%** |
| seen-dyad benign rate | 36.2% | **0.0%** |

A 3.6x reduction on dyads the model has never seen, and the memorisation gap
narrowed from 36.2/45.5 to 0.0/12.7 (seen % / held-out %).

**No recall trade-off is claimed.** An earlier version of this entry reported
"91% -> 85%, a 6-point recall cost". That does not survive scrutiny: the sign
depends on an arbitrary evaluation choice. Measured on the same held-out dyads,
violent recall is 91.2% -> 85.0% at eval stride 6, 91.2% -> **95.0%** at stride 4
(which is what the model was trained at), and 100% -> 100% per-dyad. The
defensible readings show no cost; the one that showed a cost used a stride that
did not match training.

### G2 status

**24 of 26 hard-negative classes fail.** Two pass: `at_play` and `idle_pair`,
both at 0.0%. Of the 18 classes with adequate sample size (>=381 clips, per D7's
Wilson bound), **18/18 fail**.

The worst adequately-sampled failures are **not** the ones previously headlined:

| class | fired/clips | rate |
|---|---|---|
| `take_photo` | 117/524 | 22.3% |
| `grab_stuff` | 107/536 | 20.0% |
| `touch_pocket` | 132/868 | 15.2% |
| `high_five` | 64/464 | 13.8% |

`high_five` was headlined in earlier entries because it was the running narrative,
not because it is the worst. `take_photo` and `grab_stuff` -- both people reaching
toward another person without violence -- are worse and had gone unmentioned.

**Small-denominator rows are not evidence.** `squared_up` 5/16, `kick_object`
4/14, `push_object` 1/4 and `shadow_boxing_pair` 1/8 are held-out mocap dyads;
`push_object` at "25%" is one clip of four, a 95% interval of roughly 1-70%. They
top the raw ranking only because they are now in the test split at all. Note also
that `shadow_boxing_pair` at 12.5% is *below* `high_five` and several
adequately-sampled classes, so it does not belong in a "worst" list.

`step_on_foot` (55/212, 25.9%) sits between the two groups -- n is small for the
<=1% bar but far from noise, and it is a real failure that deserves attention.

### Corrections applied after review (2026-08-03)

A Sonnet review of this entry found five substantive errors, all confirmed:

1. The "6-point recall cost" was methodology-dependent and flipped sign with eval
   stride. Removed.
2. "All 22 classes fail" -- there are 26 classes and 2 of them pass.
3. "23 -> 106 dyads, 48 native" -- actually 23 -> 91, with 36 native. The
   original figures were lifted from a commit message describing *intended*
   output, before FK validation and 2D-clearance filtering dropped some.
4. The "worst rows" caveat omitted `take_photo` and `grab_stuff`, both worse than
   the headlined class with ample n.
5. "Same source balancing" was false: `--minor-share` was 0.4 for D18 and 0.25
   here.

The headline table (AUC, recall, high_five) reproduced exactly and stands.

**Reverses if:** nothing. This is the first uncontaminated measurement and is the
baseline all future runs compare against -- which is precisely why the errors
above mattered enough to fix rather than footnote.

---

## D19 — Real CCTV restores the velocity ordering NTU inverted
**Status:** active · **Date:** 2026-07-30 · **Measured**

D16 found NTU inverts punch vs. hug wrist speed (lab-acted subjects pull
punches and swing theatrically through hugs). D17 showed mocap has the
correct ordering. Open question: does *real, unedited CCTV* — noisy pose,
real occlusion, no lab -- agree with mocap or with NTU?

Measured on 60 UCF-Crime clips (30 Fighting/Assault, 30 Normal; ~1 min/clip,
capped at 1800 frames, through the production pipeline —
`argus.core.pose` → `normalize` → `dyad`, not a parallel extractor), sampled
directly from the public Dropbox source via HTTP Range requests against each
category zip's central directory, so the ~96 GB whole-dataset archive and the
~5.8-6.7 GB per-category zips were never downloaded whole (`scripts/ucf_velocity_probe.py`).

**Peak wrist speed, torso-lengths/second:**

| source | violent p50 | violent p90 | violent max | idle/normal p50 | idle/normal max |
|---|---|---|---|---|---|
| **UCF-Crime (real CCTV)** | **18.74** | 23.24 | 24.89 | **8.23** | 21.25 |
| Mocap (D17) | ~13.6* | — | 18.8 | 0.7-2.6 | 2.6 |
| NTU (D16, inverted) | 7.21 (punch) | 12.81 | — | 8.11 (hug) | 13.55 |

*mocap has only 4 non-idle clips; no p50 was computed in D17, this is the
median of {7.7, 12.3, 14.9, 18.8}.

**Answer: yes.** Real CCTV restores the correct ordering, decisively — violent
median (18.74) is 2.3x normal median (8.23), the same direction as mocap and
the reverse of NTU. This is not a marginal result: it holds across 30
independently-sampled Assault/Fighting clips against 30 independently-sampled
Normal clips, not a handful of cherry-picked examples.

**But the tails overlap, and that is expected, not a problem.** Normal's p90
(16.15) and max (21.25) reach into violent's range — ordinary fast arm motion
(a wave, a jog, a ball being thrown) can hit high instantaneous wrist speed.
This is exactly why D1 makes the dyad+temporal-window the unit of inference
rather than a single-feature threshold: peak wrist speed alone was never
meant to be sufficient, only necessary. What NTU could not supply is now
supplied — a real signal in the right direction for the model to combine with
the relational features that already carry AUC 0.97 (D16).

**Correction (review, 2026-07-30).** The normal-split figures originally read
p50 7.78 / p90 16.15, computed with the 4 pose-failed clips included at
`peak_wrist_tl = 0.0`. A failed clip scores zero because nothing could be
measured, not because the subject moved slowly, so counting it as an observation
is censoring treated as data -- and it drags the normal median down, widening the
gap in the direction that favours the conclusion. All 4 failures fell in the
normal split, so the bias was entirely one-directional. Excluding them gives
p50 **8.23** / p90 **17.18**, a ratio of **2.3x** rather than 2.4x.

The finding is unchanged: the ordering is still decisively correct and still the
reverse of NTU. Only the margin was overstated.

Note the *opposite* judgement applies to the dyad-yield figure: 14.2% correctly
includes the failed clips, because a clip where pose failed genuinely yielded no
dyads. Excluding them would give a flattering 15.3% that no deployment would
see. Censoring and zero are different things, and which one applies depends on
whether the quantity is a measurement or a count.

**Sanity bounds did their job.** 25/90,258 frames (0.03%) exceeded 25 TL/s and
18 (0.02%) showed a >3x torso-ratio jump (tracker swapping a near/far
person) — both excluded from the numbers above. Left unfiltered, the reported
max would have been 66.3 TL/s (violent) and **145.2 TL/s** (normal, i.e. a
clearly non-human artifact on an supposedly-idle clip) — a direct
confirmation that occlusion/crowd-driven track-id swaps are a real,
non-negligible failure mode on real CCTV that any production deployment must
filter for, not just this probe.

**Viability is marginal, not comfortable.** 12,857/90,258 frames (14.2%)
yielded a usable dyad — just *under* the ~15% floor this probe was told to
stop at. Breaking it down: violent clips (inherently two-person) cleared
14.3% median per-clip dyad yield; Normal clips (mostly single-person activity)
cleared only **0.2%**, and 17/60 clips overall (28%) had zero dyad frames at
all. Median detected torso size was 25.1 px against the `MIN_TORSO_PX = 24`
floor (D12) — half of all individual person-detections don't clear the
usable-subject bar at all. Pose failed outright (zero people detected, ever)
on 4/60 clips (6.7%, well under the 30% stop condition). None of this
contradicts the velocity answer above — wrist speed is a per-person feature,
computed regardless of whether a dyad formed — but it does mean a full
extraction will yield far fewer *dyad* training windows per hour of footage
than the raw hour-count suggests, especially from the Normal split.

**Throughput.** 11.78 frames/sec, single stream, CPU-only (8 vCPU,
`yolo11n-pose.pt` @ imgsz=640, no GPU — matches this VM's entire budget).
Projected for the full 74 h target extraction at ~30 fps source video:
**~188 hours (~7.9 days) single-stream**, or **~24 hours (~1 day) with 8-way
parallelism across independent files** (not measured directly — an upper-bound
estimate from embarrassingly-parallel file-level scaling, not a validated
number).

**Consequence for `docs/DATA_STRATEGY.md` item 1 (UCF-Crime → G6 baseline).**
The data thesis is right: worth the days of compute. But go in with the
Normal-split dyad-yield problem already known, budget for it (a much larger
Normal sample than Fighting/Assault to reach the same dyad-window count), and
keep the sanity-bound filtering from this probe in the production extractor —
it caught two real bugs (145 TL/s "idle" and 66 TL/s "violent" artifacts) that
would otherwise have poisoned training data silently.

**Reverses if:** a larger sample changes the median split materially, or if
the Normal-split dyad yield turns out to be salvageable with a different
sampling strategy (e.g. weighting toward UCF-Crime's rarer multi-person Normal
clips) rather than treated as a fixed cost.
