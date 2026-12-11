#!/usr/bin/env bash
# Phase 7 for the given objects. Waits for 14 GB of free GPU memory, retries up to 5 times.
# Status in logs/phase7.status (last line DONE or FAILED ...). Start in tmux session gains_p7.
L=/media/kavinder/hdd3/RAM/gaussian-splatting/logs; D=$(dirname "$(readlink -f "$0")"); S=$L/phase7.status; : > $S; bad=; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in ${@:-jugs hotdog air_baloons chair}; do ok=
  for t in 1 2 3 4 5; do
    until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -ge 14000 ]; do sleep 60; done
    echo "start $s try $t $(date +%H:%M)" >> $S; bash $D/run_sens.sh light7.py $s > $L/p7_${s}_$t.log 2>&1 && { echo "ok $s" >> $S; ok=1; break; } || echo "fail $s try $t" >> $S
  done; [ -n "$ok" ] || bad="$bad $s"; done
[ -z "$bad" ] && echo DONE >> $S || echo "FAILED$bad" >> $S
