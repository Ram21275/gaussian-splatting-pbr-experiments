#!/usr/bin/env bash
# Phase 5, all runs in the protocol. Two attempts each because training on this machine has crashed at random before.
H=~/RAM/gaussian-splatting/gains_exp; L=/media/kavinder/hdd3/RAM/gaussian-splatting/logs
run() { for a in 1 2; do $H/run_sens.sh oracle5.py "$@" > $L/oracle5_$(echo "$*" | tr -d ' ').log 2>&1 && { echo "$* ok"; return; }; echo "$* attempt $a failed"; done; }
for s in hotdog air_baloons chair jugs; do run $s --native-orient; done                                # primary (amendment 1)
for s in hotdog air_baloons chair jugs; do [ -s $L/../outputs/gains/phase5/$s.json ] || run $s; done   # as shipped
for s in hotdog air_baloons chair jugs; do run $s --native-orient --no-align; done                     # sensitivity
echo ALL DONE
