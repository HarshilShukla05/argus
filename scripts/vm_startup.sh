#!/usr/bin/env bash
# Bootstrap for the Argus training VM.
#
# Runs once at first boot as root. Installs everything that needs no
# credentials; the two authenticated steps (GitHub, Claude) are left for the
# operator's first SSH, deliberately -- putting a deploy key or an API token in
# instance metadata leaves a long-lived secret readable by anything that can
# reach the metadata server.
set -euxo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  python3 python3-pip python3-venv git tmux htop ffmpeg jq curl unzip \
  libgl1 libglib2.0-0          # OpenCV runtime deps, absent on minimal images

# Node 20 for the Claude Code CLI.
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y -qq nodejs
npm install -g @anthropic-ai/claude-code

WORK=/opt/argus
mkdir -p "$WORK"
chmod 777 "$WORK"

python3 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install -q --upgrade pip
# CPU torch: pose extraction is the only GPU-bound step and Phase 0 does not
# reach it. A CUDA build here would pull ~2.5 GB for nothing.
"$WORK/venv/bin/pip" install -q \
  torch --index-url https://download.pytorch.org/whl/cpu
"$WORK/venv/bin/pip" install -q \
  numpy scipy opencv-python-headless ultralytics gdown pytest

mkdir -p "$WORK/ultralytics-config"
chmod 777 "$WORK/ultralytics-config"

cat > /etc/profile.d/argus.sh <<'PROFILE'
export ARGUS_HOME=/opt/argus
export PATH="$ARGUS_HOME/venv/bin:$PATH"
# Ultralytics writes settings and downloads weights to a config dir. Without
# this it finds ~/.config unwritable, silently falls back to /tmp, and loses
# both settings and any cached weights on every reboot.
export YOLO_CONFIG_DIR="$ARGUS_HOME/ultralytics-config"
cd "$ARGUS_HOME" 2>/dev/null || true
PROFILE
chmod +x /etc/profile.d/argus.sh

cat > "$WORK/FIRST_RUN.md" <<'DOC'
# First SSH — two authenticated steps

Everything else is installed. These need your credentials, which is why they are
not in the startup script.

    gh auth login                 # or: git clone with a PAT
    git clone https://github.com/HarshilShukla05/argus.git /opt/argus/repo
    claude login                  # or: export ANTHROPIC_API_KEY=...

Then, so work survives disconnection:

    tmux new -s argus
    cd /opt/argus/repo && claude

Detach with ctrl-b d. Reattach later with `tmux attach -t argus`.
The VM keeps running with your laptop closed; tmux keeps the session alive
across SSH drops.

Stop the VM when idle — it bills by the second:
    gcloud compute instances stop argus-trainer --zone=us-central1-a
DOC

touch "$WORK/.bootstrap-complete"
echo "argus bootstrap finished"
