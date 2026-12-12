#!/usr/bin/env bash
# run_dev.sh: Stage 2 development phase only (training scenes bicycle, garden, room). Resumable: every step skips finished
# work (prep cache, done.json, predict.json, eval.json), and train.py resumes from its last checkpoint.
# 1) caches with targets  2) leave-one-scene-out grid: train -> predict left-out dev scene -> evaluate  3) select.py
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1; mkdir -p logs runs2
st(){ echo "$(date +%T) $*" >> logs/status2; }
for s in bicycle garden room; do
  python s2/prep.py $s --target > logs/s2_prep_$s.log 2>&1 < /dev/null && st ok prep $s || { st FAIL prep $s; exit 1; }
done
python s2/grid.py loso > runs2/loso_jobs.txt
while read -u 3 fam m T lr w tr out model pred; do
  name=$(basename $(dirname $model))_$(basename $model)
  python s2/train.py --method $m --T $T --lr $lr --weight $w --train $tr --out $model >> logs/s2_train_$name.log 2>&1 < /dev/null || { st FAIL train $name; continue; }
  python s2/predict.py $model $out $pred >> logs/s2_pred_$name.log 2>&1 < /dev/null || { st FAIL predict $name; continue; }
  python s2/eval2.py $out $pred/$out/*/point_cloud.ply >> logs/s2_eval_$name.log 2>&1 < /dev/null && st ok $name || st FAIL eval $name
done 3< runs2/loso_jobs.txt
python s2/select.py > logs/s2_select.log 2>&1 && st DEVDONE || st FAIL select
