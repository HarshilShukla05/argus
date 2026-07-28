# UCF-Crime pose extraction on GCP

Runbook for turning UCF-Crime video into skeleton clips on a rented T4, then
deleting everything. Roughly 16 GPU-hours and **$4–13** of the $300 credit.

## What this is for, and what it is not for

**Not training.** `DyadNet` is 129k parameters and trains on CPU or MPS in
minutes; a GPU buys nothing. The only step here that needs one is running the
pose model over ~1,100 videos.

**The point is G6.** UCF-Crime's `Normal` split is ~950 videos of continuous
real surveillance where the base rate of violence is zero. That is the only
thing we have that can measure false alerts per camera per 24 h — the primary
ship gate — and it needs no labelling, because "normal" *is* the label. It is
also the hard-negative mining pool: every alert the model raises on it is by
construction a false positive.

Per [D16](../../docs/DECISIONS.md), the NTU model's failures are a property of
NTU (a lab-acted hug has a *faster* wrist than a lab-acted punch), not of the
architecture. Retraining harder on NTU cannot fix an inverted feature. Different
data can.

## Before you start

**GPU quota is the usual blocker.** A new project has `NVIDIA_T4_GPUS = 0`, and
raising it is a human-reviewed request. A *trial* account cannot use GPUs at all
until it is upgraded to a paid account — the $300 credit still applies, it just
stops being a trial. `launch.sh` checks both and tells you which one you hit.

**Use a project set aside for Argus.** `launch.sh` refuses a `PROJECT_ID`
ending in `-prod` unless you set `ARGUS_ALLOW_PROD=1`. This job creates an
instance, creates a bucket, and enables APIs; none of that belongs in a
production project by accident.

**`UCF_SOURCE_URL` is blank on purpose.** Fill it from
`argus/data/ACQUISITION.md`, which is where each dataset's access terms and
licence are recorded, so what we downloaded stays traceable to what we are
permitted to use.

## Running it

From Cloud Shell, or anywhere with an authenticated `gcloud`:

```bash
git clone -b claude/model-training-gcp-vm-8q1129 \
  https://github.com/HarshilShukla05/argus.git
cd argus/infra/gcp

cp config.env.example config.env
nano config.env            # PROJECT_ID, BUCKET, UCF_SOURCE_URL

./launch.sh --dry-run      # preflight: auth, billing, quota, name collisions
./launch.sh
```

Then leave it. The VM installs, downloads, extracts, uploads, and deletes
itself.

```bash
# progress
gcloud compute instances get-serial-port-output argus-pose-extract \
  --zone us-central1-a --project "$PROJECT_ID" | tail -40

# results so far
gcloud storage ls gs://$BUCKET/clips/ | wc -l

# stop it now, and check nothing is still billing
./teardown.sh
```

When it is done, pull the skeletons down — about 100 MB:

```bash
gcloud storage rsync -r gs://$BUCKET/clips/ data/ucf/clips/
```

## Smoke test first

The `.npz` layout `extract_ucf.py` writes was inferred from how
`argus.train.build_dataset` consumes it, and could not be checked against
`argus/data/clip.py` because that file is not in the repo yet (see *Known gaps*).
Before committing 16 hours to it, run a short job and confirm the output loads:

```bash
# on the VM, or locally against a handful of videos
python3 infra/gcp/extract_ucf.py --source-url "$UCF_SOURCE_URL" \
  --classes Fighting --work-dir /mnt/work --bucket "$BUCKET" --limit 20
```

Then load one through `clip_to_windows` and check it returns windows rather than
`None`. If the shapes disagree, fix `extract_clip` before the full run.

## Cost

| | spot | on-demand |
|---|---|---|
| n1-standard-8 + T4 | ~$0.19/h | ~$0.73/h |
| 200 GB pd-balanced | ~$0.03/h | ~$0.03/h |
| **16 h run** | **~$4** | **~$13** |

Spot is the default. It can be reclaimed mid-run, which costs progress and not
correctness — the runner treats the bucket as the source of truth and skips
clips already uploaded, so a relaunch resumes. Set `USE_SPOT=0` if you would
rather it just finish.

Three independent things stop a forgotten VM from draining the credit: the
runner's `EXIT` trap, a detached watchdog that force-deletes at
`MAX_RUNTIME_HOURS`, and `--instance-termination-action=DELETE` on preemption.
`./teardown.sh` also reports unattached disks, which are the one resource that
survives a deleted instance and keeps billing.

## Privacy

Video is deleted on the VM as each file is processed and is never uploaded
anywhere ([D11](../../docs/DECISIONS.md)). Only skeletons leave. This is the
same discipline the deployment runs under: a skeleton is not biometrically
identifying the way a face is.

## The measurement that might invalidate all of this

UCF-Crime is ~320×240 and `MIN_TORSO_PX = 24`. If most figures are too small or
too distant, the pose model returns nothing usable and skeleton-space training
on this source is impossible.

`extract_ucf.py` therefore reports the torso-pixel distribution it actually
observed, writes it to `gs://$BUCKET/extraction_report.json`, and warns if more
than half of detected torsos fall below the floor. Read that before treating any
of these clips as training data — `DATA_STRATEGY.md` calls this the single
biggest open technical risk in the data plan, and the smoke-test run answers it
in twenty minutes.

## Known gaps

- **`argus/data/` is not in the repo.** An unanchored `data/` rule in
  `.gitignore` matched it at every depth, so the converters, featurizer and
  synthetic-fixture generator were never committed. The rule is fixed; the files
  still need pushing from the machine that has them. Extraction does not need
  them. **Training does** — `argus/train.py` imports `argus.data.featurize`, and
  five test modules import five more.
- **`train.py` cannot split UCF clips.** `parse_subject` matches `P(\d{3})`,
  which is an NTU filename convention. UCF clips have no such token, so
  `build_dataset` drops every one of them as `skipped`. Protocol §2 requires a
  *scene-level* holdout for this data anyway. A UCF split rule needs writing
  before these clips can train anything.
