#!/usr/bin/env bash
# Phase 6 Part A for all objects. Writes $L/phase6a.status (last line DONE or FAILED ...). Start in tmux session gains_p6.
L=/media/kavinder/hdd3/RAM/gaussian-splatting/logs; D=$(dirname "$(readlink -f "$0")"); S=$L/phase6a.status; : > $S; bad=
step() { echo "start $*" >> $S; bash $D/run_sens.sh "$@" > $L/p6_$(basename $1 .py)_$2.log 2>&1 && echo "ok $*" >> $S || { echo "fail $*" >> $S; bad="$bad $1:$2"; return 1; }; }
for s in ${@:-hotdog air_baloons chair jugs}; do step geom6.py $s 20000 && step decomp6.py $s 4000; done
[ -z "$bad" ] && echo DONE >> $S || echo "FAILED$bad" >> $S
