#!/usr/bin/env bash
# usage: retry_scene.sh <scene> <max_attempts>   Same settings every attempt; each failed attempt is kept as _crashN.
H=~/RAM/gaussian-splatting/gains_exp; . /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh; s=$1
for i in $(seq $2); do
  if [ -e $R/logs/gains_$s ]; then n=1; while [ -e $R/logs/gains_${s}_crash$n ]; do n=$((n+1)); done
    mv $R/logs/gains_$s $R/logs/gains_${s}_crash$n; mv $R/outputs/gains/syn4r/$s $R/outputs/gains/${s}_crash$n; fi
  echo "=== $s attempt $i $(date +%T)"; $H/run_scene.sh $s all; rc=$?
  [ $rc = 3 ] || { echo "$s FINISHED rc=$rc"; exit $rc; }
done; echo "$s FAILED after $2 attempts"; exit 3
