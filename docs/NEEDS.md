# Things that need a human

Running list of what cannot be done from this machine, in the order it becomes
blocking. Everything not on this list, assume is handled.

Status key: 🔴 blocking now · 🟡 needed soon · ⚪ later

---

## ⚪ Nothing is blocking right now

NTU-60 mutual actions are converted (32,204 clips) and the first model is
training. Archive 2 (A106–A120) still downloading.

**Resolved:** gcloud is authenticated on this machine, and UCF-Crime processing
on the $300 GCP credit is approved. Deliberately not started yet — see below.

---

## 🟡 Accounts I cannot create

### Mixamo / Rokoko — mocap fight animations
**Why it matters:** this is what closes **D9**, the open blocker where operator
keypress reaction time (200–300 ms) is the same size as the entire 250 ms
latency target. Mocap has frame-exact onsets, so it gives us a ruler with no
error. Highest-value item on this list.

- Mixamo — <https://www.mixamo.com> — free, needs an Adobe account. Search
  "punch", "kick", "fight". Download as **FBX with skeleton**, 30 fps.
- Rokoko — <https://www.rokoko.com/resources/rokoko-mocap-13-free-fight-animations>
  — 13 free fight animations, FBX, needs signup.

Drop the FBX files anywhere and point me at them.

*(CMU MoCap needs no account — verified reachable, I'll fetch that myself.)*

### Kaggle — RLVS dataset
Needs a Kaggle account and an API token. If you want it:

1. Create/log in at <https://www.kaggle.com>
2. Account → Settings → API → **Create New Token**
3. Save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json`, then
   `chmod 600 ~/.kaggle/kaggle.json`

Lower priority than mocap — RLVS is real-world video, so it needs pose
extraction, whereas mocap arrives as skeletons already.

---

## ⚪ UCF-Crime on GCP — approved, deliberately deferred

Approved and gcloud is authenticated, so no action needed from you. Holding
until the NTU model has been evaluated, on purpose: **spending credit on data
before knowing what the model actually gets wrong is buying a cure for an
undiagnosed illness.** The NTU failure modes decide which UCF subset is worth
processing.

**Scope, once the failures are known.** UCF-Crime's classes are *anomaly*
categories, and most are not human-on-human violence:

- Wanted: **Normal** (950 videos — the only source for G6, our primary ship
  gate, and the hard-negative mining pool), plus Fighting, Assault, Abuse.
- Excluded: Robbery, Burglary, Shoplifting, Stealing, Arson, Explosion,
  RoadAccidents, Vandalism, Arrest. Using these as positives would *degrade*
  precision — a robbery with no violence would teach the model that standing
  near a till is violent.
- Note: UCF's `RoadAccidents` is collisions, not road rage. Different thing.

**Plan.** Pose extraction is the only step that needs a GPU; training does not
(`DyadNet` is 129k params and trains on MPS). So: VM with a T4 → fetch subset →
extract skeletons → pull down ~100 MB → delete VM. Roughly 16 GPU-hours,
**~$20–25 of the $300**. Video is discarded after extraction (**D11**).

---

## ⚪ Legal, before this goes anywhere near a product

### NTU Release Agreement
We are using the public Google Drive skeleton archives, which works technically
but means **no Release Agreement has been signed**. The terms still bind us.

If this becomes a product, register with an institutional email at
<https://rose1.ntu.edu.sg/register/> and submit the request form. Only you can
sign it.

### Dataset licence review
NTU, RLVS and UCF-Crime are research-use datasets with differing terms on
commercial use and redistribution. A campus pilot may or may not count as
commercial. `argus/data/ACQUISITION.md` records what each one says; it needs a
human with authority to decide, **before** deployment rather than after.

---

## ⚪ Needs other people

### Staged clips — two willing people, ~20 minutes
Not on the critical path (that was my error earlier — NTU covers the statistical
power). Still worth it for **G2b**, domain realism: our camera, our lighting,
our angles.

```bash
python -m argus.apps.capture --action high_five   --clips 20 --seconds 4 --out data/staged/
python -m argus.apps.capture --action horseplay   --clips 20 --seconds 4 --out data/staged/
python -m argus.apps.capture --action staged_punch --clips 20 --seconds 4 --out data/staged/
```

Press SPACE at each strike on the positive ones.

### Deployment site
Eventually, for **G6**: a real site, real cameras, and — importantly — a
conversation with whoever monitors them about **how many false alerts per day
they would actually tolerate**. That number is currently my guess (0.5/camera/day)
and it should be theirs.

---

## ⚪ Infrastructure

### Anthropic spend limit
A background agent was killed mid-run by the monthly cap, so I have stopped
spawning them and work inline — slower, but nothing gets lost halfway. Raise it
at <https://claude.ai/settings/usage> if you would rather I parallelise again.

### Compute
Not needed. `DyadNet` is 129k parameters and trains fine on your MPS device;
inference is 0.09 ms for 20 live dyads. No GPU rental required.
