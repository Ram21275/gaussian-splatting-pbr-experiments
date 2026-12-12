#!/usr/bin/env bash
# run_dev.sh: Stage 2 development phase only (training scenes bicycle, garden, room).
# Fail-fast: the first failing step writes 'FAIL ...' to $R2/status and the script exits non-zero; DEVDONE is written only when
# every job and choose.py succeeded. Resumable: rerun after fixing; finished work is verified and skipped, train.py resumes
# from its last checkpoint (and refuses a checkpoint whose configuration or training data differ).
set -uo pipefail
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1
R2=${S2_ROOT:-$S1/runs2}; export S2_ROOT=$R2; mkdir -p logs $R2/logs   # status, job lists and Stage 2 logs live under the output root
st(){ echo "$(date +%T) $*" >> $R2/status; }
die(){ st FAIL "$@"; echo "FAIL $*" >&2; exit 1; }
# The GPU is shared: before each GPU step wait until >= NEED_MB is free; retry only when the step died with a
# CUDA out-of-memory error (no attempt limit: the user asked to continue whenever memory frees up). Every step is resumable/skip-verified, so a retry continues rather than repeats. Other errors fail fast.
NEED_MB=${NEED_MB:-12000}
waitgpu(){ while :; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0); [ "$f" -ge $NEED_MB ] && return; sleep 60; done; }
gpu(){ local log=$1; shift; local a=0; while :; do a=$((a+1)); waitgpu; echo "=== attempt $a $(date +%T)" >> $log
  "$@" >> $log 2>&1 < /dev/null && return 0
  tail -n 5 $log | grep -q "OutOfMemoryError\|CUDA out of memory" || return 1
  st "oom retry $a: $(basename $log)"; sleep 120; done; }
for s in bicycle garden room; do
  python s2/prep.py $s --target > $R2/logs/s2_prep_$s.log 2>&1 < /dev/null || die prep $s
done
st ok prep dev
python s2/grid.py loso > $R2/loso_jobs.txt || die grid
[ $(wc -l < $R2/loso_jobs.txt) -eq 48 ] || die "grid has $(wc -l < $R2/loso_jobs.txt) jobs, expected 48"
while read -u 3 fam m T lr w tr out model pred; do
  name=$(basename $(dirname $model))_$(basename $model)
  gpu $R2/logs/s2_train_$name.log python s2/train.py --method $m --T $T --lr $lr --weight $w --train $tr --out $model || die train $name
  gpu $R2/logs/s2_pred_$name.log python s2/predict.py $model $out $pred || die predict $name
  shopt -s nullglob; plys=($pred/$out/*/point_cloud.ply); shopt -u nullglob
  [ ${#plys[@]} -gt 0 ] || die "no predictions for $name"
  gpu $R2/logs/s2_eval_$name.log python s2/eval2.py $out "${plys[@]}" || die eval $name
  st ok $name
done 3< $R2/loso_jobs.txt
python s2/choose.py > $R2/logs/s2_select.log 2>&1 < /dev/null || die select
st DEVDONE
