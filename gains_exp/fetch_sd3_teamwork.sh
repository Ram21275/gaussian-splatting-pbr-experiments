#!/usr/bin/env bash
# Separate env for the Teamwork albedo prior (needs newer diffusers than GAINS). Token is read from .env, never printed.
cd /media/kavinder/hdd3/RAM/gaussian-splatting; . ./gains_env.sh; export UV_CACHE_DIR=$R/pkgs/uv UV_CONCURRENT_DOWNLOADS=1 UV_LINK_MODE=copy
export HF_TOKEN=$(sed -nE 's/^(export )?HF_TOKEN *= *//p' /home/kavinder/RAM/gaussian-splatting/.env | tail -1 | tr -d "\"' \r")
renice -n 15 $$ >/dev/null; ionice -c3 -p $$
T=$R/envs/teamwork
[ -x $T/bin/python ] || uv venv -q --python 3.11 $T || exit 1
uv pip install -q --python $T/bin/python "./third_party/teamwork[diffusers]" torchvision pyexr "OpenEXR>=3.3" tqdm || { echo TEAMWORK ENV FAILED; exit 1; }
$T/bin/python - <<'P' || { echo TEAMWORK WEIGHTS FAILED; exit 1; }
import torch; print(torch.__version__, torch.cuda.is_available())
from huggingface_hub import snapshot_download, hf_hub_download
print(hf_hub_download("samsartor/teamwork-release","decomposition_heterogeneous_sd3.safetensors"))
print(snapshot_download("stabilityai/stable-diffusion-3-medium-diffusers", ignore_patterns=["*.fp16*","*.png","*.bin"], max_workers=1))
P
uv pip freeze --python $T/bin/python > logs/teamwork_pip_freeze.txt; echo TEAMWORK READY
