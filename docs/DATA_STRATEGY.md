# Data strategy — getting to a real model without staging footage

## The structural advantage

Argus classifies **skeleton trajectories**, not pixels (D2). That single choice
changes what counts as usable training data.

A pixel-space video model needs its training footage to look like its deployment
footage: same lighting, same compression, same camera height, same skin tones,
same weather. Getting that is expensive, and it is why most violence-detection
papers overfit to their benchmark.

We need none of it. We need 2D joint positions over time. Anything that can
produce plausible human joint trajectories — a motion-capture rig, a Kinect in a
lab, a 3D animation, a YouTube clip run through a pose model — is a valid
source, and the domain gap between them is far smaller than it would be in pixel
space.

**Consequence: staging our own footage is not on the critical path.** It is
worth doing eventually as a domain-realism smoke test (G2b), but it blocks
nothing.

---

## Tier 1 — sources that need no labelling at all

### A. Mocap → reproject (the biggest unlock)

We already have `argus/data/reproject.py`: feed it 3D joints, orbit a synthetic
camera to CCTV elevations, get 2D pixel tracks. Verified correct against the
cosine foreshortening law. That module was built for NTU, but it works on *any*
3D skeleton source.

- **CMU Motion Capture Database** — 2,600+ sequences, free, no commercial
  restriction, BVH with full joint hierarchy. Includes an interaction category
  and martial-arts/physical-activity captures.
- **Rokoko free fight pack** — 13 fight animations, FBX, Mixamo skeleton, 30 fps.
- **Mixamo** — free punch/kick/fight animations with a consistent rig.

Why this is worth more than it looks:

1. **Frame-exact onsets.** Mocap knows precisely when the fist starts moving.
   This *dissolves* D9 — the open blocker where operator keypress reaction time
   (200–300 ms) is the same magnitude as our entire 250 ms latency target. You
   cannot measure a 250 ms target with a ±250 ms ruler; mocap hands us a ruler
   with no error at all.
2. **Unlimited viewpoints.** One capture becomes N training clips by orbiting
   the camera. Directly attacks the CCTV-angle domain gap.
3. **Perfect occlusion control.** We can synthesise the occlusion patterns that
   break pose estimators, with ground truth for what was occluded.

**Honest caveat:** most mocap is single-person. Two-person fight capture is
rare, so dyads must be *composed* — two tracks placed in a shared world frame.
Composition is only valid if contact timing and reach are physically plausible;
naively overlapping two clips produces punches that land 30 cm short. Treat
composed dyads as a distinct source with its own eval slice, and never let them
dominate the training mix.

### B. UCF-Crime — the G6 unlock

1,900 untrimmed real-CCTV videos, ~129 hours, 13 crime categories including
**Fighting** and **Assault**, plus a **Normal** category.

The Normal split is the thing we were missing entirely: hours of continuous,
unedited, real surveillance footage where the base rate of violence is zero.
That is precisely what G6 (≤0.5 false alerts per camera per 24 h) must be
measured on, and it needs **no labelling** — "normal" is the label.

It is also the ideal hard-negative mining pool (see below).

**Risk to test early:** UCF-Crime is ~320×240. Pose estimation on small, distant
figures at that resolution may simply fail, and if it does, skeleton-space
training on this source is impossible. *This is the single biggest open
technical risk in the data plan and should be measured before any other data
work.* It is a 30-minute experiment: run `YoloPose` over a sample and report
the fraction of frames yielding usable skeletons.

### C. NTU RGB+D 120 — statistical power for hard negatives

Already in the pipeline (`argus/data/ntu.py`). 26 mutual-action classes
(A050–A060, A106–A120), hundreds of samples each, 3D skeletons included. Carries
our positives (punch, kick, push, knock-over) *and* our hard negatives (hug,
handshake, high-five, pat-on-back, give-object) with labels already attached.

This is what makes the G2 ≤1% gate measurable at all — it needs ~381 clips per
action, which we can never stage but NTU already has.

### D. AVA / AVA-Kinetics — dyad-level labels

80 atomic actions, spatio-temporally localised: every person gets a bounding box
in the middle frame of each 3-second segment, with up to 3 person-person
interaction labels. Person-person interactions are one of AVA's three label
groups.

This is the only public source whose annotation unit matches **our** unit of
inference — a labelled interaction between two specific, boxed people, rather
than a whole-clip label. Worth the integration effort for that reason alone.

### E. Scraped real-world CCTV — the domain-match source

Beyond curated datasets there is a large volume of genuine surveillance footage
publicly available: CCTV and road-rage compilations, news and bodycam footage,
dashcam uploads. This is worth pursuing for one reason curated datasets cannot
offer — **domain match**.

Our deployment is India. Indian street and campus CCTV has characteristics no
Western benchmark reproduces: crowd density, two-wheeler traffic, clothing,
typical camera makes and mounting heights, monsoon and low-light conditions.
A model tuned on RWF-2000 and NTU will meet its gates and still be surprised by
the first real Indian intersection. Region-matched footage is the cheapest fix.

**Keep skeletons, discard video.** We only ever need joint trajectories, so the
pipeline should be: fetch → run pose → store the npz → **delete the source
video**. This is not a compliance dodge dressed up as engineering; it is
genuinely better on three axes at once:

- *Legal.* Using footage to derive statistics is a far more defensible position
  than holding and redistributing a corpus of other people's video. The law here
  is unsettled and jurisdiction-dependent — get it reviewed before anything
  ships commercially, not after.
- *Privacy.* A skeleton is not biometrically identifying the way a face is. We
  retain no imagery of people who never consented to appear in a training set.
  This also matches the DPDP-friendly posture the product needs anyway.
- *Storage.* Skeletons are ~1000× smaller than video. Hours of footage become
  megabytes.

**Selection criterion, now that it is measured:** only footage where subjects
present a torso of **≥25 px** is usable at all, and **≥48 px** for full-confidence
features. That is a concrete filter for triaging candidate footage before
spending pose compute on it — and it rules out the wide-angle car-park shots
that make up a lot of what is available.

**Caveat on selection bias.** Compilation videos are selected *because* a fight
happened, and usually cut to start seconds before it. Training on them teaches
"this framing means violence is imminent" rather than the kinematics. Use them
for positives, and take negatives from continuous unedited footage (UCF-Crime
Normal) so the model cannot exploit editing artefacts.

---

## Tier 2 — the labelling playbook

How this is actually done at scale. Roughly in order of value for us.

### 1. Never label from scratch — pre-label, then correct
Creating a label is expensive; *correcting* one is cheap. Run a weak model (or
heuristics) over the data first and have humans fix the output. Routinely a
10–50× throughput difference, and it is the default mode of every serious
labelling operation.

We are unusually well set up for this: `predict_strike` is already a working
pre-labeller that needs no training.

### 2. Weak supervision — write labelling *functions*, not labels
Instead of labelling 10,000 clips, write 20 noisy heuristics and let a label
model learn their individual accuracies and correlations, then emit
probabilistic labels over unlimited unlabelled video (the Snorkel pattern).

This suits Argus better than almost any other project, because our features are
physically interpretable and we already have the heuristics:

- wrist speed > 6 TL/s toward another person's head → likely violent
- ballistic trajectory intersects head box within 300 ms → likely violent
- centre-of-mass vertical velocity spike + height collapse → knockdown
- high spectral peak in wrist-velocity FFT → rhythmic, likely dance
- sustained low distance + low velocity after contact → likely hug
- symmetric, brief, above shoulder height → likely high-five

Each is individually mediocre. Combined, they label at a scale no human can.

### 3. Hard-negative mining — the highest-value loop for G6
Run the current model over hundreds of hours of UCF-Crime **Normal** footage.
Every alert it raises is, by construction, a false positive. Harvest them,
add them to training as negatives, retrain, repeat.

This is how detectors have been made to work since Viola-Jones, and it targets
G6 — our primary ship gate — directly. It requires no human labelling at all,
because the source is already known to be violence-free.

### 4. Active learning — label what is uncertain, not what is random
Sample for annotation where the model's score sits near the decision boundary,
or where an ensemble disagrees. Typically 5–10× more label-efficient than random
sampling. Add a diversity/core-set term so you don't collect 500 near-identical
uncertain clips.

### 5. Cross-modal supervision — get temporal labels free
Two sources of nearly-free temporal localisation in untrimmed video:

- **Audio.** Fights have impact sounds, shouting, and crowd reaction. An audio
  classifier can localise the violent segment inside a 15-minute clip, turning
  an unusable untrimmed video into a labelled window.
- **VLM pre-labelling.** Modern vision-language models can answer "is there
  physical violence between two people here, and when does the first strike
  occur?" well enough for coarse localisation. Use them to narrow to a few
  seconds; use frame-stepping for the onset precision D9 requires.

### 6. Label quality discipline
The part everyone skips and then pays for:

- A written labelling guideline with **edge cases pre-resolved** — is
  play-shoving violent? is a single shove? is grabbing a collar? If two
  annotators can't agree, the model cannot learn it.
- Multiple annotators on an overlapping sample, with **Cohen's / Fleiss' kappa**
  reported. Inter-annotator agreement is the ceiling on achievable accuracy —
  if humans agree only 80% of the time, a model scoring 95% is measuring
  something other than the task.
- Gold-standard honeypot items seeded into the queue to detect drifting
  annotators.
- Adjudication pass on disagreements, by one consistent person.

### 7. The data engine
Deploy → collect failures → label → retrain → deploy. In production, every guard
dismissal is a free, perfectly-targeted hard negative. Build the plumbing for
this from day one; it is what compounds.

---

## Recommended order of work

| # | Action | Labelling cost | Unblocks |
|---|--------|----------------|----------|
| ~~0~~ | ~~Pose-viability vs resolution~~ | none | **Done** — usable ≥25 px torso, full confidence ≥48 px |
| 1 | UCF-Crime Normal → G6 baseline | none | Primary ship gate, hard-negative pool |
| 2 | NTU-120 mutual actions | none | G2 statistical power, first real model |
| 3 | Mocap → reproject → composed dyads | none | Frame-exact onsets, **closes D9** |
| 4 | Scraped India-domain CCTV → skeletons | none (positives are pre-selected) | Domain match |
| 5 | AVA person-person | none | Dyad-level supervision |
| 6 | Weak supervision over RWF/RLVS | write ~20 functions | Scale beyond curated sets |
| 7 | Hard-negative mining loop | none | Drives G6 down over time |
| 8 | Active learning on residual uncertainty | small, targeted | Final accuracy push |

Staged recording appears nowhere in the critical path. It stays useful as a
domain-realism check (G2b) and as a way to probe specific failure modes once we
know what they are — which we don't yet.

## Licence note

Most of these are research-use datasets, several requiring a signed request form
(NTU in particular). Terms differ on redistribution and commercial use, and a
campus pilot may or may not count as commercial. See
`argus/data/ACQUISITION.md`, and get this checked before anything ships
commercially rather than after.
