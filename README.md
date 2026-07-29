# Argus

Real-time detection of physical violence between people, from ordinary CCTV.

Argus classifies **skeleton trajectories**, not pixels. Everything it measures is
expressed in torso-lengths rather than pixels, which is what lets one model serve
cameras it has never seen — different lenses, mounting heights and resolutions.

**Status: pre-alpha.** The architecture is validated (AUC 0.970 cross-subject on
NTU-60) but the shipping gate is not met (see
[Where it stands](#where-it-stands)). Not deployable.

---

## The core idea

The unit of inference is a **dyad** — a pair of tracked people — not a frame.

"Is this frame violent?" has no answer grounded in the image. Violence is a
*relation*: this person's fist accelerating toward that person's head. A
frame-level or single-skeleton classifier is asked an impossible question and
cannot separate a punch from a high-five, because the information that
distinguishes them is relational.

```
frame → multi-person pose → tracker (persistent ids)
      → dyads (every pair within striking range)
      → 53 relational + kinematic features per pair per frame
      → dual-head GRU: "violence now" + "violence in ~3 s"
      → scene graph: one-on-one / brawl / mob assault
```

Two things run in parallel:

- A **ballistic fast path** — closed-form closest-approach geometry, no network,
  which fires ~240 ms before a punch lands.
- A **temporal model** whose anticipation head only ever *primes* the system; it
  is structurally barred from raising an alert alone, because pre-fight posture
  is far too common for its precision to survive real base rates.

## Quick start

```bash
pip install -r requirements.txt
python -m argus.apps.live --features       # webcam, watch the pipeline think
python -m argus.apps.live --demo mob       # synthetic scenarios, no camera
pytest tests/ -q                            # 344 tests
```

The right entry point for reading the code is **[docs/READING.md](docs/READING.md)**.

## Training from a fresh clone

The datasets are not committed — their licences forbid redistribution and the
working set is ~19 GB — so acquisition is scripted instead. One command takes a
clean checkout to a trainable state:

```bash
python scripts/prepare_ntu.py        # fetch, extract, convert (~1 h, mostly download)
python -m argus.train                 # cross-subject, ~40 min on an M-series laptop
```

Every stage is resumable and skips work already done. Add `--clean` to drop the
~17 GB of archives and raw skeletons once the ~1.2 GB of clips exists; only the
clips are consumed by training, and the rest regenerates.

Training needs no GPU — `DyadNet` is 129k parameters. A GPU is only worth
renting for pose extraction over raw video.

## Where it stands

First trained model, NTU cross-subject, zero parameter tuning:

| gate | target | NTU-60 (11 cls) | NTU-120 (26 cls) |
|---|---|---|---|
| AUC | — | 0.970 | 0.879 |
| G1 recall @ FPR ≤3% | ≥92% | 88.1% | 54.2% |
| G2 hard-negative fire | ≤1% | fails 8/8 | fails 17/19 |

**Why it fails, and it is not the architecture.** NTU is lab-acted: subjects pull
their punches and swing their arms theatrically through hugs. Measured, a hug's
wrist moves *faster* than a punch's there (7.2 vs 8.1 TL/s). The strongest
physical discriminator we have is not merely weak in that data, it is inverted,
so the model cannot learn "fast strike vs slow reach" from it.

Motion capture confirms this: real strikes run 7.7–18.8 TL/s against 0.7–2.6 for
idle and stance — the correct ordering. See
[D16](docs/DECISIONS.md) and [D17](docs/DECISIONS.md).

## Documentation

| | |
|---|---|
| [docs/READING.md](docs/READING.md) | Guided tour of the codebase — start here |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Every design decision, its reasoning, and what would reverse it |
| [docs/DATA_STRATEGY.md](docs/DATA_STRATEGY.md) | How training data is obtained and labelled |
| [docs/NEEDS.md](docs/NEEDS.md) | What currently needs a human |
| [argus/eval/protocol.md](argus/eval/protocol.md) | What "working" means — the six gates |
| [argus/data/ACQUISITION.md](argus/data/ACQUISITION.md) | Dataset sources, access, licences |

## Two working rules

**Nothing is measured in pixels.** A pixel is not a unit of anything physical.
Any code introducing a raw pixel threshold is a bug.

**Empirical constants are not tuned against synthetic data.**
[`argus/core/params.py`](argus/core/params.py) tags every constant `MEASURED`,
`PHYSICAL` or `ASSERTED`. Ten are currently `ASSERTED` — guesses that must be
fitted on real footage before any performance claim means anything. Synthetic
scenarios are for finding logic errors, never for setting thresholds; a constant
tuned until a scripted scene passes has been fitted to its author's assumptions
and validates nothing.

## Privacy

Video never leaves the premises. Only a clip of a confirmed incident is
transmitted. Training data is stored as skeletons and the source video is
discarded — a skeleton is not biometrically identifying the way a face is.
No face recognition, by design.

## Licence

Not yet determined. Note that the datasets used carry research-use terms that
forbid redistribution; none of them are included in this repository.
