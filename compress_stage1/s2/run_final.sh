#!/usr/bin/env bash
# run_final.sh: Stage 2 final phase, run once after runs2/selected.json exists. Resumable (same skip rules as run_dev.sh).
# 1) fetch held-out scenes  2) retrain the 4 chosen configurations on all dev scenes  3) per held-out scene: Stage 1 baseline
# pipeline (dense, NanoGS 10%, refinement 500/5000, eval), cache, predictions from every final model, evaluation  4) report
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1; mkdir -p logs runs2
st(){ echo "$(date +%T) $*" >> logs/status2; }
[ -f runs2/selected.json ] || { echo "run select.py first"; exit 1; }
grep -q "ok fetch2" logs/status2 2>/dev/null || s2/fetch2.sh || exit 1
python s2/grid.py final > runs2/final_jobs.txt
while read -u 3 fam m T lr w tr out model pred; do
  python s2/train.py --method $m --T $T --lr $lr --weight $w --train $tr --out $model >> logs/s2_final_train_$fam.log 2>&1 < /dev/null && st ok final train $fam || { st FAIL final train $fam; exit 1; }
done 3< runs2/final_jobs.txt
for s in stump flowers treehill counter kitchen bonsai truck train drjohnson playroom; do
  [ -f runs/$s/G.json ] || { python s1.py base $s > logs/$s.base.log 2>&1 < /dev/null && st ok base $s || { st FAIL base $s; continue; }; }
  [ -f runs/$s/A_0.1/merge.json ] || { python s1.py merge $s 0.1 > logs/$s.merge_0.1.log 2>&1 < /dev/null && st ok merge $s || { st FAIL merge $s; continue; }; }
  [ -f runs/$s/B_0.1/refine.json ] || { python s1.py refine $s 0.1 > logs/$s.refine_0.1.log 2>&1 < /dev/null && st ok refine $s || { st FAIL refine $s; continue; }; }
  [ -f runs/$s/eval_0.1.json ] || { python s1.py eval $s 0.1 > logs/$s.eval_0.1.log 2>&1 < /dev/null && st ok eval $s || { st FAIL eval $s; continue; }; }
  python s2/prep.py $s > logs/s2_prep_$s.log 2>&1 < /dev/null || { st FAIL prep $s; continue; }
  while read -u 3 fam m T lr w tr out model pred; do
    python s2/predict.py $model $s $pred >> logs/s2_final_pred_$s.log 2>&1 < /dev/null || { st FAIL predict $s $fam; continue; }
    python s2/eval2.py $s $pred/$s/*/point_cloud.ply >> logs/s2_final_eval_$s.log 2>&1 < /dev/null || st FAIL eval2 $s $fam
  done 3< runs2/final_jobs.txt
  st ok heldout $s
done
python s2/report2.py > logs/s2_report.log 2>&1 && st FINALDONE || st FAIL report
