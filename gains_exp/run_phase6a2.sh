#!/usr/bin/env bash
# Phase 6 Part A, amendment 2: error split again with less Monte Carlo noise. Status in logs/phase6a2.status
L=/media/kavinder/hdd3/RAM/gaussian-splatting/logs; D=$(dirname "$(readlink -f "$0")"); S=$L/phase6a2.status; : > $S; bad=; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in hotdog air_baloons chair jugs; do for t in 1 2 3; do bash $D/run_sens.sh decomp6.py $s 4000 > $L/p6v2_decomp6_$s.log 2>&1 && { echo "ok $s try $t" >> $S; break; } || { echo "fail $s try $t" >> $S; sleep 120; [ $t = 3 ] && bad="$bad $s"; }; done; done
for s in hotdog air_baloons; do bash $D/run_sens.sh resid6.py $s 59 > $L/p6v2_resid_$s.log 2>&1 || bad="$bad resid:$s"; done
[ -z "$bad" ] && echo DONE >> $S || echo "FAILED$bad" >> $S
