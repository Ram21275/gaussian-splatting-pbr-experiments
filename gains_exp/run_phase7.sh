#!/usr/bin/env bash
# Phase 7 for all objects. Status in logs/phase7.status (last line DONE or FAILED ...). Start in tmux session gains_p7.
L=/media/kavinder/hdd3/RAM/gaussian-splatting/logs; D=$(dirname "$(readlink -f "$0")"); S=$L/phase7.status; : > $S; bad=
for s in ${@:-jugs hotdog air_baloons chair}; do echo "start $s" >> $S; bash $D/run_sens.sh light7.py $s > $L/p7_$s.log 2>&1 && echo "ok $s" >> $S || { echo "fail $s" >> $S; bad="$bad $s"; }; done
[ -z "$bad" ] && echo DONE >> $S || echo "FAILED$bad" >> $S
