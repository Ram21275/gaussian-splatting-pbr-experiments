#!/usr/bin/env bash
# usage: run_scene.sh <scene> [train|eval|all]   Official GAINS Synthetic4Relight commands plus resource logging.
S=$1; W=${2:-all}
. /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh; cd $GAINS
E=$R/envs/gains; export PATH=$E/bin:$PATH CUDA_HOME=$E PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 HF_HUB_OFFLINE=1
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ NVCC_PREPEND_FLAGS="-ccbin $E/bin/x86_64-conda-linux-gnu-g++" TORCH_CUDA_ARCH_LIST=8.9
M=output/syn4r/$S; D=data/Synthetic4Relight/$S; L=$R/logs/gains_$S; mkdir -p $M $L
if [ $W != eval ]; then
  for k in depth_npy normals_npy iid_teamwork; do n=$(ls $D/$k 2>/dev/null | wc -l); [ $n -ge 8 ] || { echo "PRIOR MISSING: $S/$k has $n files"; exit 2; }; done
  date +%s > $L/t_start
  python train.py -m $M -s $D --initial 1 -r 1 --full_sparse 1 --sparse 8 --scope 20 70 --srgb --checkpoint_iterations 5000 9000 12000 15000 18000 20000 24000 > $L/train.log 2>&1 &
  P=$!
  echo "unix,proc_mib,other_procs_mib,util" > $L/gpu.csv
  while kill -0 $P 2>/dev/null; do
    nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$P -v t=$(date +%s) -v u=$(nvidia-smi -i 0 --query-gpu=utilization.gpu --format=csv,noheader,nounits) '{if($1==p)m=$2; else o+=$2} END{print t","m+0","o+0","u}' >> $L/gpu.csv; sleep 5
  done
  wait $P; RC=$?; date +%s > $L/t_end; echo "train $S rc=$RC, $(( ($(cat $L/t_end)-$(cat $L/t_start))/60 )) min"; [ $RC = 0 ] || { tr '\r' '\n' < $L/train.log | tail -25; exit 3; }
fi
if [ $W != train ]; then
  O="-m $M -s $D --eval --srgb --skip_train --align_albedo --align_relighting --test_relight envmaps/syn4r"
  python render.py $O > $L/eval_official.log 2>&1; echo "eval official rc=$?"
  python render.py $O --scale_id 0 > $L/eval_unscaled.log 2>&1; echo "eval unscaled rc=$?"
  for f in official unscaled; do echo "-- $f"; grep -aoE "^(psnr_avg|mse_rough|Envmap).*" $L/eval_$f.log; done
fi
