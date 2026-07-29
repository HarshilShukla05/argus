# Cloud training

A VM you SSH into and drive the same way as a laptop, except it keeps running
when the laptop closes.

| | |
|---|---|
| Project | `argus-vision-260729` |
| Instance | `argus-trainer`, `us-central1-a` |
| Machine | `e2-standard-8` — 8 vCPU, 32 GB, 200 GB disk |
| Cost | ~$0.27/hr running, ~$0.02/hr stopped (disk only) |

No GPU, deliberately. Pose extraction is the only GPU-bound step, and Phase 0 of
the UCF-Crime work does not reach it. New GCP projects also start with GPU quota
of zero and an approval request that can take days, so requesting one before the
feasibility gate has passed would block on paperwork for capacity we may never
need.

## Connect

```bash
gcloud compute instances start argus-trainer --zone=us-central1-a --project=argus-vision-260729
gcloud compute ssh argus-trainer --zone=us-central1-a --project=argus-vision-260729
```

## First SSH — two authenticated steps

Everything else is preinstalled. These need your credentials, which is why they
are not in the startup script: a deploy key or API token in instance metadata is
a long-lived secret readable by anything that can reach the metadata server.

```bash
gh auth login
git clone https://github.com/HarshilShukla05/argus.git /opt/argus/repo
claude login
```

## Working session

```bash
tmux new -s argus
cd /opt/argus/repo && claude
```

Detach `ctrl-b d`, reattach `tmux attach -t argus`. tmux is what makes the
session survive an SSH drop or a closed laptop — without it, the shell dies with
the connection and takes any running job with it.

## Stop it when idle

```bash
gcloud compute instances stop argus-trainer --zone=us-central1-a --project=argus-vision-260729
```

Billing is per second while running. Stopped, only the 200 GB disk bills
(~$0.40/day). There is no auto-shutdown configured — an idle week is about $45.

## Adding a GPU later

Only after the Phase 0 feasibility gate passes. Requires a quota increase
(Console → IAM & Admin → Quotas → `NVIDIA_T4_GPUS`, region `us-central1`),
which is an approval request, not a setting. Then stop the instance and:

```bash
gcloud compute instances attach-disk ...   # no: recreate with
gcloud compute instances create argus-gpu \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --maintenance-policy=TERMINATE \
  --image-family=common-cu124-ubuntu-2204 --image-project=deeplearning-platform-release
```

The deep-learning image ships CUDA and drivers; installing them by hand on a
stock Ubuntu image is a reliable way to lose an afternoon.

## What runs where

- **Laptop** — the 1.2 GB of NTU clips, iteration, this repo.
- **VM** — UCF-Crime extraction (large download, long pose runs), long training
  jobs, anything that must outlive a closed lid.
- **Never on either** — raw video after skeletons are extracted (D11). Skeletons
  are ~1000× smaller, are not biometrically identifying, and are the only thing
  the model consumes.
