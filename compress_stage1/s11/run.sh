#!/usr/bin/env bash
# run.sh : from compress_stage1/. Nine decodes (one process each), then held-out evaluation and figures per scene.
source env.sh; M=$S1/backward; mkdir -p $M/logs
for s in room garden bicycle; do
  K25=$(head -c 300 $S1/runs/$s/A_0.25/point_cloud.ply | grep -a "^element vertex" | awk '{print $3}')
  for sel in longest real cost; do
    python -W ignore s11/decode.py $S1/runs/$s/A_0.1/point_cloud.ply $K25 $sel $M/$s/$sel/point_cloud.ply > $M/logs/decode_${s}_$sel.log 2>&1 || echo FAIL $s $sel
    grep RESULT $M/logs/decode_${s}_$sel.log
  done
  python -W ignore s11/evaluate.py $s > $M/logs/eval_$s.log 2>&1 || echo FAIL eval $s
  grep -E "^$s " $M/logs/eval_$s.log
done
