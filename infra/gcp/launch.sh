#!/usr/bin/env bash
#
# Provision a GPU VM, run UCF-Crime pose extraction on it, and delete it.
#
#   ./launch.sh              # preflight, then create the instance
#   ./launch.sh --dry-run    # preflight only, create nothing
#
# Run this from Cloud Shell or any machine with an authenticated gcloud. It
# never handles a credential itself — it shells out to gcloud, which already
# holds one.
#
# What lands on the VM: the repo, the dataset subset, a GPU. What comes back:
# skeleton .npz files in GCS, roughly 100 MB. The source video is deleted on
# the VM as each file is processed and never leaves it (D11).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

die() { printf '\n  error: %s\n\n' "$*" >&2; exit 1; }
note() { printf '  %s\n' "$*"; }
step() { printf '\n=== %s\n' "$*"; }

# ------------------------------------------------------------------- config
[[ -f "$HERE/config.env" ]] || die "no config.env — run: cp config.env.example config.env, then edit it"
# shellcheck disable=SC1091
source "$HERE/config.env"

: "${PROJECT_ID:?set PROJECT_ID in config.env}"
: "${BUCKET:?set BUCKET in config.env}"
: "${UCF_SOURCE_URL:?set UCF_SOURCE_URL in config.env — see argus/data/ACQUISITION.md}"

# Guard against the production project. This is not hypothetical: the first
# token offered for this job came from a Cloud Shell sitting in `trex-lmk-prod`.
# Creating instances and enabling APIs inside a production project is not
# something a dataset job should be able to do by accident.
if [[ "$PROJECT_ID" == *-prod || "$PROJECT_ID" == *-production ]]; then
  [[ "${ARGUS_ALLOW_PROD:-0}" == "1" ]] || die \
"PROJECT_ID '$PROJECT_ID' looks like a production project.

  This job creates a GPU instance, a GCS bucket, and enables the Compute API.
  If that really is the project you want, re-run with ARGUS_ALLOW_PROD=1.
  Otherwise point PROJECT_ID at a project set aside for Argus."
fi

step "config"
note "project   $PROJECT_ID"
note "zone      $ZONE"
note "machine   $MACHINE_TYPE + ${GPU_COUNT}x ${GPU_TYPE}"
note "bucket    gs://$BUCKET"
note "classes   $UCF_CLASSES"
note "spot      $([[ "$USE_SPOT" == "1" ]] && echo "yes (preemptible; runner resumes)" || echo "no (on-demand)")"
note "ceiling   ${MAX_RUNTIME_HOURS}h then self-delete"

# ---------------------------------------------------------------- preflight
# Every check here is one that otherwise fails ~20 minutes in, on the VM, with
# an error only visible in the serial console.
step "preflight"

command -v gcloud >/dev/null || die "gcloud not on PATH"

ACCOUNT="$(gcloud config get-value account 2>/dev/null || true)"
[[ -n "$ACCOUNT" && "$ACCOUNT" != "(unset)" ]] || die "gcloud is not authenticated — run: gcloud auth login"
note "authenticated as $ACCOUNT"

gcloud projects describe "$PROJECT_ID" >/dev/null 2>&1 \
  || die "cannot see project '$PROJECT_ID' as $ACCOUNT — wrong project id, or no access"
note "project reachable"

# Billing. A project on the $300 free credit must still have billing linked, and
# GPUs are unavailable on a trial account until it is upgraded to a paid one —
# the single most common reason this job cannot start.
BILLING="$(gcloud beta billing projects describe "$PROJECT_ID" \
  --format="value(billingEnabled)" 2>/dev/null || echo "unknown")"
case "$BILLING" in
  True) note "billing enabled" ;;
  False) die "billing is not enabled on '$PROJECT_ID' — GPUs cannot be allocated" ;;
  *)    note "billing state unknown (needs billing.viewer; continuing)" ;;
esac

# GPU quota. A fresh project has GPU quota of zero, and the increase is a
# human-reviewed request that can take hours. Better to learn that here.
QUOTA="$(gcloud compute regions describe "${ZONE%-*}" --project "$PROJECT_ID" \
  --format="value(quotas[metric=NVIDIA_T4_GPUS].limit)" 2>/dev/null || echo "")"
if [[ -z "$QUOTA" || "$QUOTA" == "0.0" || "$QUOTA" == "0" ]]; then
  die "NVIDIA_T4_GPUS quota in ${ZONE%-*} is ${QUOTA:-0}.

  Request an increase before this can run:
    https://console.cloud.google.com/iam-admin/quotas?project=$PROJECT_ID
  Filter for 'NVIDIA T4 GPUs', region ${ZONE%-*}, request 1.
  Approval is usually minutes to a day. Trial accounts must be upgraded to a
  paid account first — the credit still applies, it just stops being a trial."
fi
note "T4 quota in ${ZONE%-*}: $QUOTA"

if gcloud compute instances describe "$INSTANCE" --zone "$ZONE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  die "instance '$INSTANCE' already exists in $ZONE — ./teardown.sh first, or rename INSTANCE"
fi
note "instance name free"

[[ -n "${REPO_URL:-}" ]] || die "REPO_URL is empty"
note "repo      $REPO_URL @ ${REPO_BRANCH}"

if [[ "$DRY_RUN" == "1" ]]; then
  printf '\n  dry run — preflight passed, nothing created\n\n'
  exit 0
fi

# ------------------------------------------------------------------- set up
step "enabling APIs"
gcloud services enable compute.googleapis.com storage.googleapis.com \
  --project "$PROJECT_ID" --quiet

step "bucket"
if gcloud storage buckets describe "gs://$BUCKET" --project "$PROJECT_ID" >/dev/null 2>&1; then
  note "gs://$BUCKET exists — the runner will resume, skipping clips already there"
else
  gcloud storage buckets create "gs://$BUCKET" \
    --project "$PROJECT_ID" --location "${ZONE%-*}" --uniform-bucket-level-access
  note "created gs://$BUCKET"
fi

# ---------------------------------------------------------------- create VM
step "creating instance"

SPOT_ARGS=()
if [[ "$USE_SPOT" == "1" ]]; then
  # DELETE rather than STOP: a stopped preempted instance keeps billing for its
  # disk and needs manual cleanup. Deleting loses nothing the bucket does not
  # already have.
  SPOT_ARGS=(--provisioning-model=SPOT --instance-termination-action=DELETE)
fi

# cloud-platform scope so the VM can write to GCS and delete itself when done.
gcloud compute instances create "$INSTANCE" \
  --project "$PROJECT_ID" \
  --zone "$ZONE" \
  --machine-type "$MACHINE_TYPE" \
  --accelerator "type=${GPU_TYPE},count=${GPU_COUNT}" \
  --maintenance-policy TERMINATE \
  --image-family "$IMAGE_FAMILY" \
  --image-project "$IMAGE_PROJECT" \
  --boot-disk-size "${BOOT_DISK_GB}GB" \
  --boot-disk-type pd-balanced \
  --scopes cloud-platform \
  --metadata-from-file "startup-script=$HERE/startup.sh" \
  --metadata "argus-bucket=$BUCKET,argus-classes=$UCF_CLASSES,argus-source-url=$UCF_SOURCE_URL,argus-repo=$REPO_URL,argus-branch=$REPO_BRANCH,argus-max-hours=$MAX_RUNTIME_HOURS,argus-zone=$ZONE,argus-instance=$INSTANCE" \
  "${SPOT_ARGS[@]}"

cat <<EOF

=== running

  The VM installs, downloads, extracts, uploads, and then deletes itself.
  Nothing further is needed from you unless it reports a failure.

  watch progress   gcloud compute instances get-serial-port-output $INSTANCE \\
                     --zone $ZONE --project $PROJECT_ID | tail -40
  results so far   gcloud storage ls gs://$BUCKET/clips/ | wc -l
  is it still up   gcloud compute instances list --project $PROJECT_ID
  stop it now      ./teardown.sh

  Cost: ~\$$([[ "$USE_SPOT" == "1" ]] && echo "4" || echo "13") expected for a full run.
  The ${MAX_RUNTIME_HOURS}h ceiling caps the worst case at
  ~\$$([[ "$USE_SPOT" == "1" ]] && echo "6" || echo "19").

EOF
