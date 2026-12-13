#!/usr/bin/env bash
# gpu_retry.sh <log> <cmd...>: wait for >= NEED_MB free on GPU 0, run; on a CUDA out-of-memory error wait and retry (no limit,
# shared GPU). Any other failure returns non-zero. Every step called through this is resumable or idempotent.
log=$1; shift; NEED_MB=${NEED_MB:-12000}; a=0
while :; do a=$((a+1))
  while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0) -lt $NEED_MB ]; do sleep 60; done
  echo "=== attempt $a $(date +%T)" >> $log
  "$@" >> $log 2>&1 < /dev/null && exit 0
  tail -n 5 $log | grep -q "OutOfMemoryError\|CUDA out of memory" || exit 1
  echo "$(date +%T) oom retry $a: $(basename $log)" >> $(dirname $log)/status; sleep 120
done
