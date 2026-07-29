# Dataset acquisition

How to obtain each corpus Argus trains on, what the licence permits, and what is
blocked. **Every URL below was fetched and confirmed to resolve on 2026-07-27.**
Claims that could not be verified from a primary source are marked
**[UNVERIFIED]** — treat those as things to check before relying on them, not as
facts.

Nothing in this repository redistributes any of these datasets. `argus/data/synth.py`
generates fixtures in each source's native format so the converters can be
tested without them.

---

## Summary

| Dataset | What we want from it | Obtainable today? | Redistribution |
|---|---|---|---|
| NTU RGB+D 120 | 3D skeletons, 26 mutual actions | **Yes — skeletons only, no form** | Prohibited |
| RWF-2000 | Real surveillance fight footage | **No — authors withdrew the videos** | Prohibited |
| RLVS | Real-world fight/non-fight video | Yes — Kaggle account | Unclear **[UNVERIFIED]** |
| Staged | Our own controlled clips | Yes — we shoot it | Ours |

The headline: **NTU-120 skeleton data is directly downloadable right now**, and
it is exactly the part we need. RWF-2000 is the one hard blocker.

---

## 1. NTU RGB+D 120

**Primary sources**
- Landing page — <https://rose1.ntu.edu.sg/dataset/actionRecognition/> (HTTP 200)
- Official code/metadata repo — <https://github.com/shahroudy/NTURGB-D> (HTTP 200)
- Dataset papers — [arXiv:1604.02808](https://arxiv.org/abs/1604.02808) (NTU-60,
  CVPR 2016) and [arXiv:1905.04757](https://arxiv.org/abs/1905.04757) (NTU-120,
  TPAMI 2019). Both required for citation.

### 1a. Skeletons only — the route that actually works

The official README publishes two Google Drive links for the skeleton modality,
outside the request-form flow. Both were resolved end-to-end and the file sizes
and ZIP headers confirmed:

| File | Drive id | Size | Setups |
|---|---|---|---|
| `nturgbd_skeletons_s001_to_s017.zip` | `1CUZnBtYwifVXS21yVg62T-vrPVayso5H` | 6,181,024,200 B (5.76 GiB) | S001–S017 (NTU-60) |
| `nturgbd_skeletons_s018_to_s032.zip` | `1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w` | 4,780,938,300 B (4.45 GiB) | S018–S032 (NTU-120 extension) |

Verified: the first archive's bytes begin `PK\x03\x04` with a root entry
`nturgb+d_skeletons/`, so it is a genuine ZIP of `.skeleton` files, and the
combined ~10.2 GiB matches the "3D skeletons ≈ 10.3 GB" figure on the ROSE Lab
page. **Both archives are needed** — the mutual actions we want span A050–A060
(present from S001) and A106–A120 (only in the S018+ archive).

These are large-file Drive downloads, so a plain `curl` gets an HTML virus-scan
interstitial rather than the payload. Either use a browser, or:

```bash
pip install gdown
gdown 1CUZnBtYwifVXS21yVg62T-vrPVayso5H -O nturgbd_skeletons_s001_to_s017.zip
gdown 1tEbuaEqMxAV7dNc4fqu1O4M7mC6CJ50w -O nturgbd_skeletons_s018_to_s032.zip
unzip -q 'nturgbd_skeletons_*.zip' -d data/ntu120/     # -> data/ntu120/nturgb+d_skeletons/
```

Then fetch the exclusion lists, which NTU ships precisely so you can drop the
bad samples:

```bash
curl -O https://raw.githubusercontent.com/shahroudy/NTURGB-D/master/Matlab/NTU_RGBD120_samples_with_missing_skeletons.txt
```

535 of the 114,480 NTU-120 samples have missing or incomplete skeletons (302 of
the 56,880 in NTU-60). Pass the file to
`argus.data.ntu.convert_directory(..., missing_list=...)`.

Using the Drive route means you have **not** signed the Release Agreement. The
terms below still bind anyone who uses the data; if this is going anywhere near
a product, take route 1b as well.

### 1b. Full dataset — the official request flow

Needed for RGB video, depth or IR. Argus does not currently use any of them.

1. Register at <https://rose1.ntu.edu.sg/register/> (HTTP 200). Institutional
   email; personal domains are commonly refused.
2. Log in at <https://rose1.ntu.edu.sg/login/> (HTTP 200).
3. Go to <https://rose1.ntu.edu.sg/dataset/actionRecognition/>, open the
   download section (<https://rose1.ntu.edu.sg/dataset/actionRecognition/download>,
   which redirects to login when unauthenticated), submit the request form and
   accept the Release Agreement.
4. Wait for ROSE Lab to validate the request manually. **This is a
   human-in-the-loop step with no published SLA** — plan on days to weeks.
5. One LoginID covers both NTU RGB+D and NTU RGB+D 120.

Full dataset ≈ 2.3 TB (RGB ≈ 260 GB, masked depth ≈ 147 GB, full depth ≈ 1.4 TB,
IR ≈ 389 GB, skeletons ≈ 10.3 GB).

### Licence and constraints

From the ROSE Lab dataset page:

- **Academic, non-commercial use only.**
- *"Without expressed permission, redistribution, derivation, or commercial
  usage constitutes illegal activity."*
- Privacy restrictions apply to publishing imagery of the subjects.
- Citation of both Shahroudy et al. (CVPR 2016) and Liu et al. (TPAMI 2019) is
  mandatory.

**What this means for Argus.** "Derivation" is broad. Converted `.npz` clips are
a derivative work, and so are model weights trained on them. Treat both as
non-redistributable, keep NTU-derived artefacts out of any shipped build, and
get written permission from ROSE Lab before any commercial deployment. This is
a real commercial blocker, not paperwork — raise it early.

### Format notes the converter depends on

- Filenames are `SsssCcccPpppRrrrAaaa` (setup, camera, performer, replication,
  action). NTU-60 is S001–S017; NTU-120 is S001–S032.
- `.skeleton` is a flat whitespace-token stream; see `read_skeleton_file` for
  the exact field order, transcribed from the official
  [`read_skeleton_file.m`](https://github.com/shahroudy/NTURGB-D/blob/master/Matlab/read_skeleton_file.m).
- 25 Kinect v2 joints; ordering from arXiv:1604.02808 Figure 1.
- Coordinates are Kinect camera space: **X to the sensor's left**, Y up, Z out
  along the view direction, 1 unit = 1 m (Microsoft `CameraSpacePoint` docs).
- The three cameras sit at the **same height** as each other, at horizontal
  angles −45°, 0°, +45° (CVPR 2016 §3). None of them is a CCTV viewpoint, which
  is why `argus.data.reproject` exists.

---

## 2. RWF-2000

**Primary sources**
- Official repo — <https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection> (HTTP 200)
- Lab page — <https://sites.duke.edu/dkusmiip/datasets/> (SMIIP Lab, Duke Kunshan) (HTTP 200)
- Paper — [arXiv:1911.05913](https://arxiv.org/abs/1911.05913), ICPR 2020,
  DOI `10.1109/ICPR48806.2021.9412502`

### Status: blocked

The README states verbatim:

> *Due to the privacy requirements, video files are currently not available on
> this website.*

and under **Download**:

> *For privacy issues with the dataset, video files are currently not available
> on this website.*

There is **no request form, no application link and no contact address** in the
repo or on the SMIIP Lab page — the lab page lists RWF-2000 with nothing but a
citation and a link back to the same GitHub repo. The repo ships only the
preprocessing scripts, the Keras networks and a pre-trained model. This is a
withdrawal, not a gated release.

### The only route: ask the authors

From the ICPR paper's author block:

- Ming Cheng (first author), Duke Kunshan University — `ming.cheng@dukekunshan.edu.cn`
- Ming Li (senior author, SMIIP Lab) — `ming.li369@dukekunshan.edu.cn`
- Kunjing Cai, Sun Yat-sen University — `caikj3@mail2.sysu.edu.cn`

Ask for SMIIP Lab approval, stating institution, purpose and that the use is
non-commercial. Expect a low response rate on a six-year-old withdrawn dataset;
**do not put RWF-2000 on the critical path.**

### Licence

Four terms, verbatim from the README:

1. Without SMIIP Lab approval, the database may not be modified or redistributed.
2. Without SMIIP Lab approval, it may not be used for commercial purposes.
3. It may not be used in a way that damages mental health or personal privacy.
4. Citation of the ICPR 2020 paper is required.

### On the third-party mirrors

Re-uploads exist on Kaggle (e.g. `kaggle.com/datasets/vulamnguyen/rwf2000`,
HTTP 200) and elsewhere. **Every one of them violates term 1.** Using a mirror
puts us downstream of a licence breach on data the authors deliberately pulled
for privacy reasons, on a project that will face security-vendor due diligence.
Do not use them without written approval from SMIIP Lab, which is the same
approval that would let us take the dataset directly.

### If we get it

Layout is `<split>/<Fight|NonFight>/<clip>.avi`, 2,000 clips, 5 s at 30 fps,
1,600 train / 400 val. `argus.data.video.label_from_directory` already
understands that layout, and stride 2 takes 30 fps to Argus's `TARGET_FPS` 15.

---

## 3. RLVS — Real Life Violence Situations

**Primary sources**
- Kaggle — <https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset> (HTTP 200)
- IEEE DataPort — <https://ieee-dataport.org/documents/real-life-violence-situations-dataset> (HTTP 200)
- Paper — M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab,
  *"Violence Recognition from Videos using Deep Learning Techniques"*, ICICIS'19,
  Cairo, pp. 79–84, 2019.

### Access

Obtainable, with a free account. Kaggle is the canonical host.

```bash
pip install kaggle
# Kaggle -> Settings -> API -> Create New Token, save to ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d mohamedmustafa/real-life-violence-situations-dataset
unzip -q real-life-violence-situations-dataset.zip -d data/rlvs/
```

Contents: 2,000 clips, ~3 h total — 1,000 `Violence` (bare-hand fights, fights
with sticks/knives/thrown objects) and 1,000 `NonViolence` (handshakes,
conversation, sport, eating, walking). Directory names vary slightly between
re-packagings; `argus.data.video.label_from_directory` matches
`Violence`/`NonViolence` and `Fight`/`NonFight` case- and separator-insensitively,
and `convert_directory` raises rather than guessing when it cannot tell.

### Licence — **[UNVERIFIED]**

**This is the biggest open question in this document.** The Kaggle page is
JavaScript-rendered and bot-gated (a scripted fetch gets a reCAPTCHA
interstitial), so the License field could not be read from the primary source.

- Secondary sources report **CC BY-SA 4.0**. **[UNVERIFIED]**
- IEEE DataPort hosts an entry under a *different* uploader (Aparna Bhonde, DOI
  `10.21227/94hb-6871`, 2025-07-08) that is **subscription-gated and has no
  files uploaded**. It is a third-party re-listing, not the authors' release —
  do not cite it as the source.

**Before RLVS is used for anything shipped:** open the Kaggle page in a browser,
read the License box, and record the exact string here. If it really is CC BY-SA,
note the share-alike obligation — it is viral over derivative works, and
converted clips are derivative works. Confirm with counsel what that implies for
weights before shipping.

The videos are also scraped from YouTube, so the underlying footage carries
third-party copyright regardless of what the dataset licence says. Same
consideration as RWF-2000.

---

## 4. Staged clips (ours)

Our own recordings, shot on cameras at deployment-like heights and angles.
No licence constraints; we own them.

- `source="staged"`, converted by `argus.data.video`.
- Use `action` for the fine-grained label and `group_id` for the **source
  recording**, not the cut clip. Several windows cut from one take share a
  `group_id`, which is what stops `ClipIndex.split` putting near-duplicate
  windows on both sides of the train/test boundary.
- Get signed consent from everyone on camera before a single frame is recorded.

---

## Redistribution rules for this repository

1. **No dataset media in git.** No `.skeleton`, no video, no frames.
2. **No converted `.npz` from NTU, RWF-2000 or RLVS in git.** Converted clips are
   derivative works and are covered by the same restrictions as the originals.
3. Test fixtures come from `argus/data/synth.py`, which generates them.
4. Model weights trained on NTU inherit NTU's non-commercial restriction.
   Track which corpora each checkpoint saw; a checkpoint with no provenance
   record cannot be cleared for release.

---

## Verification log — 2026-07-27

**Verified against primary sources**

- All URLs in this document return HTTP 200 (checked with `curl -L`).
- NTU action names A001–A120 — official `NTURGB-D` README.
- 26 mutual actions = A050–A060 (11) + A106–A120 (15) — count cross-checked
  against the "26 mutual actions" figure on the ROSE Lab page.
- NTU 25-joint ordering — arXiv:1604.02808 Figure 1 caption, read from the PDF.
- NTU camera geometry (same height, −45°/0°/+45°) — same paper, §3.
- `.skeleton` field layout — official `read_skeleton_file.m`.
- NTU filename grammar and the missing-skeleton counts (302 / 535) — README.
- NTU skeleton Drive archives — filenames, byte sizes and ZIP magic confirmed by
  resolving the Drive confirm-token download to a `content-length` and reading
  the first 160 bytes.
- NTU licence text — ROSE Lab dataset page.
- RWF-2000 withdrawal notice, four licence terms and absence of any request
  form — repo README and SMIIP Lab page.
- RWF-2000 author emails — the ICPR paper PDF hosted by SMIIP Lab.
- Kinect v2 camera-space axes and metre units — Microsoft `CameraSpacePoint` /
  "Coordinate Spaces" documentation.

**Not verified**

- RLVS licence string (Kaggle page is bot-gated). Marked **[UNVERIFIED]** above.
- RLVS on-disk directory names in the current Kaggle packaging — inferred from
  the paper's description and third-party usage, not from the archive itself.
- NTU capture rate of 30 fps — Kinect v2's sensor rate, not a figure quoted in
  the papers. It is the default in `NtuConfig.fps` and is configurable; if a
  downloaded sample says otherwise, change it there.
- Whether the ROSE Lab request queue is currently being serviced.
