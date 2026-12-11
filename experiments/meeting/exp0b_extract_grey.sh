#!/usr/bin/env bash
# Experiment 0B protocol P2-grey: re-extract normals + IID features with grey background (labelled *_grey).
cd /home/kavinder/RAM/gaussian-splatting
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
( for s in val test; do CUDA_VISIBLE_DEVICES=1 ./py -m gsm.exp0_extract --split $s --bs 2 --bg grey --models normals iid > outputs/exp0/logs/extract_${s}_grey.log 2>&1; done ) &
( CUDA_VISIBLE_DEVICES=0 ./py -m gsm.exp0_extract --split train --bs 6 --bg grey --models normals iid > outputs/exp0/logs/extract_train_grey.log 2>&1 ) &
wait
