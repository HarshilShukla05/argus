#!/usr/bin/env bash
#
# Runs on the VM at boot, as root, via the startup-script metadata key.
# Output goes to the serial console:
#   gcloud compute instances get-serial-port-output <instance> --zone <zone>
#
# Contract: everything this needs arrives as instance metadata, so the script
# is identical for every run and holds no configuration of its own.

set -uo pipefail   # deliberately not -e: a failure must still reach teardown

log() { printf '[argus %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

meta() {
  curl -sf -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"
}

BUCKET="$(meta argus-bucket)"
CLASSES="$(meta argus-classes)"
SOURCE_URL="$(meta argus-source-url)"
REPO="$(meta argus-repo)"
BRANCH="$(meta argus-branch)"
MAX_HOURS="$(meta argus-max-hours)"
ZONE="$(meta argus-zone)"
INSTANCE="$(meta argus-instance)"

log "bucket=$BUCKET classes=$CLASSES branch=$BRANCH ceiling=${MAX_HOURS}h"

# --------------------------------------------------------------- self-delete
# Registered before any work starts, so every exit path leads to the instance
# going away. A GPU VM left running is the one failure mode that costs real
# money after everyone has stopped paying attention.
self_delete() {
  log "deleting self"
  gcloud compute instances delete "$INSTANCE" --zone "$ZONE" --quiet
}
trap self_delete EXIT

# Independent watchdog: if the job wedges, the trap above never fires, so a
# detached timer force-deletes at the ceiling regardless of what the job is doing.
setsid bash -c "sleep $(( MAX_HOURS * 3600 )); \
  echo '[argus] runtime ceiling reached, force delete'; \
  gcloud compute instances delete '$INSTANCE' --zone '$ZONE' --quiet" </dev/null >/dev/null 2>&1 &

# ------------------------------------------------------------------- driver
# The Deep Learning image ships the driver but installs it on first boot.
log "waiting for GPU driver"
for i in $(seq 1 60); do
  if nvidia-smi >/dev/null 2>&1; then
    log "GPU ready: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    break
  fi
  [[ $i -eq 60 ]] && { log "FATAL: no GPU after 10 min"; exit 1; }
  sleep 10
done

# ---------------------------------------------------------------------- repo
log "cloning repo"
cd /opt || exit 1
git clone --depth 1 --branch "$BRANCH" "$REPO" argus 2>&1 | tail -2 || { log "FATAL: clone failed"; exit 1; }
cd /opt/argus || exit 1

# Extraction needs only argus/core (pose + source), which is committed, so it
# runs whether or not argus/data/ has been pushed yet. Training afterwards does
# need argus/data/featurize.py — note its absence here so the gap is visible in
# the log rather than discovered later.
if [[ -f argus/data/featurize.py ]]; then
  log "data package present — clips will be trainable directly"
else
  log "NOTE: argus/data/ is absent from this checkout (excluded by the old"
  log "      unanchored 'data/' ignore rule). Extraction does not need it."
  log "      Training does: push argus/data/ before running argus.train."
fi

log "installing dependencies"
python3 -m pip install --quiet --upgrade pip
# bpy is ~500 MB and is only used for FBX mocap parsing, which has nothing to do
# with video extraction. Dropping it saves several minutes per boot.
grep -v '^bpy' requirements.txt > /tmp/req-novm.txt
python3 -m pip install --quiet -r /tmp/req-novm.txt 2>&1 | tail -5

python3 - <<'PY'
import torch
print(f"[argus] torch {torch.__version__}  cuda={torch.cuda.is_available()}", flush=True)
assert torch.cuda.is_available(), "CUDA not visible to torch"
PY
[[ $? -ne 0 ]] && { log "FATAL: torch cannot see the GPU"; exit 1; }

# ------------------------------------------------------------------ dataset
mkdir -p /mnt/work/video /mnt/work/clips
log "fetching dataset from source"
if ! python3 infra/gcp/extract_ucf.py \
      --source-url "$SOURCE_URL" \
      --classes "$CLASSES" \
      --work-dir /mnt/work \
      --bucket "$BUCKET" 2>&1; then
  log "FATAL: extraction run failed — see above"
  exit 1
fi

log "uploading run log"
gcloud storage cp /var/log/syslog "gs://$BUCKET/logs/startup-$(date -u +%Y%m%dT%H%M%SZ).log" 2>/dev/null || true

log "done — skeletons are in gs://$BUCKET/clips/"
# EXIT trap deletes the instance from here.
