#!/bin/bash
# Runs ONCE on each server's first boot (as root). Takes about 10 minutes. Log: /var/log/edge_setup.log
# Installs the Python packages for the live edge servers, downloads every AI model, then writes ~/SETUP_DONE.
exec > /var/log/edge_setup.log 2>&1
set -x
export DEBIAN_FRONTEND=noninteractive

if [ -x /opt/pytorch/bin/python ]; then PY=/opt/pytorch/bin/python; else PY=python3; fi
echo "$PY" > /home/ubuntu/PYTHON_PATH
for i in 1 2 3 4 5; do apt-get -o DPkg::Lock::Timeout=600 update && break; sleep 20; done
apt-get -o DPkg::Lock::Timeout=600 install -y tmux ffmpeg || true

$PY -m pip install --upgrade pip
$PY -m pip install "transformers>=4.56" diffusers accelerate lpips compressai pillow opencv-python-headless numpy matplotlib huggingface_hub \
  || { touch /home/ubuntu/SETUP_FAILED; exit 1; }

sudo -u ubuntu -H $PY - <<'PYEOF'
from huggingface_hub import snapshot_download
for repo in ["s3nh/SegFormer-b0-person-segmentation", "florence-community/Florence-2-base",
             "madebyollin/taesd", "stabilityai/sd-vae-ft-mse",
             "masterful/gligen-1-4-generation-text-box", "openai/whisper-base.en"]:
    print("downloading", repo, flush=True)
    snapshot_download(repo)
print("all models downloaded", flush=True)
PYEOF

sudo -u ubuntu -H $PY -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0))" > /home/ubuntu/GPU_CHECK.txt 2>&1
mkdir -p /home/ubuntu/vc_edge /home/ubuntu/final_eval/eval
chown -R ubuntu:ubuntu /home/ubuntu/vc_edge /home/ubuntu/final_eval /home/ubuntu/GPU_CHECK.txt /home/ubuntu/PYTHON_PATH
touch /home/ubuntu/SETUP_DONE && chown ubuntu:ubuntu /home/ubuntu/SETUP_DONE
echo "SETUP FINISHED"
