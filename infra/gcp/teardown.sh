#!/usr/bin/env bash
#
# Delete the extraction VM and confirm nothing is still billing.
#
#   ./teardown.sh              # delete the instance named in config.env
#   ./teardown.sh --check      # report only, delete nothing
#
# The VM deletes itself on success and on hitting its runtime ceiling, so this
# is for the cases where it did not: an interrupted launch, a hung job, or
# simply wanting it gone now. Safe to run when there is nothing to delete.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$HERE/config.env" ]] || { echo "no config.env"; exit 1; }
# shellcheck disable=SC1091
source "$HERE/config.env"

CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

echo "=== instances in $PROJECT_ID"
gcloud compute instances list --project "$PROJECT_ID" 2>/dev/null || true

if gcloud compute instances describe "$INSTANCE" --zone "$ZONE" --project "$PROJECT_ID" >/dev/null 2>&1; then
  if [[ "$CHECK_ONLY" == "1" ]]; then
    echo "  '$INSTANCE' is running (--check: not deleting)"
  else
    echo "=== deleting $INSTANCE"
    gcloud compute instances delete "$INSTANCE" --zone "$ZONE" --project "$PROJECT_ID" --quiet
    echo "  deleted"
  fi
else
  echo "  '$INSTANCE' does not exist — nothing to delete"
fi

# A deleted instance can leave its boot disk behind if it was created detached.
# An orphaned 200 GB disk is ~$20/month of silent spend.
echo "=== unattached disks"
ORPHANS="$(gcloud compute disks list --project "$PROJECT_ID" \
  --filter="-users:*" --format="value(name,zone,sizeGb)" 2>/dev/null || true)"
if [[ -n "$ORPHANS" ]]; then
  echo "$ORPHANS"
  echo "  ^ attached to nothing and still billing. Delete with:"
  echo "    gcloud compute disks delete NAME --zone ZONE --project $PROJECT_ID"
else
  echo "  none"
fi

echo "=== results"
N="$(gcloud storage ls "gs://$BUCKET/clips/" 2>/dev/null | grep -c '\.npz$' || echo 0)"
echo "  $N clips in gs://$BUCKET/clips/"
echo "  the bucket is cheap (~\$0.02/GB/month) and is deliberately left in place"
echo "  pull them down with:"
echo "    gcloud storage rsync -r gs://$BUCKET/clips/ data/ucf/clips/"
