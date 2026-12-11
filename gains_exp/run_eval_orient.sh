#!/usr/bin/env bash
# Official relighting scores with the corrected environment orientation. Writes to a separate folder of links to the models.
R=/media/kavinder/hdd3/RAM/gaussian-splatting; O=$R/outputs/gains/phase5/eval_orient; L=$R/logs
for s in hotdog air_baloons chair jugs; do
  mkdir -p $O/$s; for f in $R/outputs/gains/syn4r/$s/*; do case $(basename $f) in test_*) ;; *) ln -sfn $f $O/$s/;; esac; done
  ~/RAM/gaussian-splatting/gains_exp/run_sens.sh eval_orient.py -m $O/$s -s $R/data/syn4r_raw/Synthetic4Relight/$s --eval --srgb --skip_train --align_albedo --align_relighting --test_relight envmaps/syn4r > $L/eval_orient_$s.log 2>&1
  echo "$s rc=$?"; grep -aoE "^(Envmap).*" $L/eval_orient_$s.log
done
