#!/usr/bin/env bash
# usage: run_sens.sh <script.py> args...   Runs a script in the GAINS env from inside the GAINS clone.
. /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh; cd $GAINS; E=$R/envs/gains
export PATH=$E/bin:$PATH CUDA_HOME=$E HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1 CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ NVCC_PREPEND_FLAGS="-ccbin $E/bin/x86_64-conda-linux-gnu-g++" TORCH_CUDA_ARCH_LIST=8.9
exec python ~/RAM/gaussian-splatting/gains_exp/"$@"
