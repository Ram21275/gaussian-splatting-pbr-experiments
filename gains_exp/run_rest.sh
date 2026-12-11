#!/usr/bin/env bash
# remaining scenes, one at a time; one automatic retry if training dies
H=~/RAM/gaussian-splatting/gains_exp; . /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh
for s in air_baloons chair jugs; do
  echo "=== $s $(date +%T)"; $H/run_scene.sh $s all; rc=$?
  if [ $rc = 3 ]; then echo "$s RETRY"; mv $R/logs/gains_$s $R/logs/gains_${s}_crash1; mv $R/outputs/gains/syn4r/$s $R/outputs/gains/${s}_crash1; $H/run_scene.sh $s all; fi
done; echo ALL SCENES FINISHED
