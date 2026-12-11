#!/usr/bin/env bash
S2=/media/kavinder/hdd3/RAM/gaussian-splatting/logs/setup3.log; /media/kavinder/hdd3/RAM/gaussian-splatting/setup_gains3.sh > $S2 2>&1
until grep -qE "SETUP STAGE 2 DONE|FAILED" $S2; do sleep 10; done; tail -4 $S2; grep -q "SETUP STAGE 2 DONE" $S2 || exit 1
. /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh; cd $GAINS; E=$R/envs/gains
export PATH=$E/bin:$PATH CUDA_HOME=$E HF_HUB_OFFLINE=1 CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ NVCC_PREPEND_FLAGS="-ccbin $E/bin/x86_64-conda-linux-gnu-g++" TORCH_CUDA_ARCH_LIST=8.9
mkdir -p $R/outputs/gains_smoke
python train.py -m $R/outputs/gains_smoke/hotdog -s data/Synthetic4Relight/hotdog --initial 1 -r 1 --full_sparse 1 --sparse 8 --scope 20 70 --srgb \
  --iterations 2000 --init_until_iter 1500 --geo_diff_at_iter 1300 --diff_at_iter 1700 --densify_until_iter 1500 --seg_views 10 > $R/logs/smoke.log 2>&1
rc=$?; echo "smoke rc=$rc"; [ $rc = 0 ] || { tr '\r' '\n' < $R/logs/smoke.log | tail -30; exit 1; }
tr '\r' '\n' < $R/logs/smoke.log | grep -v "^$" | tail -2 | cut -c1-400
exec ~/RAM/gaussian-splatting/gains_exp/run_scene.sh hotdog all
