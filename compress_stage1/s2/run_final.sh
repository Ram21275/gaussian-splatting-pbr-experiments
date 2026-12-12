#!/usr/bin/env bash
# run_final.sh --go: Stage 2 final phase, run once after $R2/selected.json exists and the user has approved the final run.
# Fail-fast (first failure -> 'FAIL ...' in $R2/status, exit 1; FINALDONE only after a complete 10-scene report). Resumable.
# 1) fetch held-out scenes  2) retrain the 4 chosen configurations on all dev scenes  3) per held-out scene: Stage 1 baseline
# pipeline (dense, NanoGS 10%, refinement 500/5000, eval), cache, predictions from every final model, evaluation
# 4) completeness check over all 10 scenes, then report2.py
set -uo pipefail
[ "${1:-}" = "--go" ] || { echo "paused: run with --go once the final phase is approved"; exit 2; }
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1
R2=${S2_ROOT:-$S1/runs2}; export S2_ROOT=$R2; mkdir -p logs $R2/logs   # status, job lists and Stage 2 logs live under the output root
st(){ echo "$(date +%T) $*" >> $R2/status; }
die(){ st FAIL "$@"; echo "FAIL $*" >&2; exit 1; }
[ -f $R2/selected.json ] || die "no $R2/selected.json (run_dev.sh not finished)"
grep -q DEVDONE $R2/status || die "development phase not complete"
[ -f data/FETCH2_OK ] || s2/fetch2.sh || die fetch2
python s2/grid.py final > $R2/final_jobs.txt || die grid final
[ $(wc -l < $R2/final_jobs.txt) -eq 4 ] || die "expected 4 final jobs"
while read -u 3 fam m T lr w tr out model pred; do
  python s2/train.py --method $m --T $T --lr $lr --weight $w --train $tr --out $model >> $R2/logs/s2_final_train_$fam.log 2>&1 < /dev/null || die final train $fam
  st ok final train $fam
done 3< $R2/final_jobs.txt
HELD="stump flowers treehill counter kitchen bonsai truck train drjohnson playroom"
for s in $HELD; do
  [ -f runs/$s/G.json ] || { python s1.py base $s > logs/$s.base.log 2>&1 < /dev/null || die base $s; }
  [ -f runs/$s/A_0.1/merge.json ] || { python s1.py merge $s 0.1 > logs/$s.merge_0.1.log 2>&1 < /dev/null || die merge $s; }
  [ -f runs/$s/B_0.1/refine.json ] || { python s1.py refine $s 0.1 > logs/$s.refine_0.1.log 2>&1 < /dev/null || die refine $s; }
  [ -f runs/$s/eval_0.1.json ] || { python s1.py eval $s 0.1 > logs/$s.eval_0.1.log 2>&1 < /dev/null || die eval $s; }
  python s2/prep.py $s > $R2/logs/s2_prep_$s.log 2>&1 < /dev/null || die prep $s
  while read -u 3 fam m T lr w tr out model pred; do
    python s2/predict.py $model $s $pred >> $R2/logs/s2_final_pred_$s.log 2>&1 < /dev/null || die predict $s $fam
    shopt -s nullglob; plys=($pred/$s/*/point_cloud.ply); shopt -u nullglob
    [ ${#plys[@]} -gt 0 ] || die "no predictions $s $fam"
    python s2/eval2.py $s "${plys[@]}" >> $R2/logs/s2_final_eval_$s.log 2>&1 < /dev/null || die eval2 $s $fam
  done 3< $R2/final_jobs.txt
  st ok heldout $s
done
# completeness: every held-out scene must have finished above (report2.py re-checks every file)
for s in $HELD; do grep -q "ok heldout $s" $R2/status || die "held-out scene $s incomplete"; done
python s2/report2.py > $R2/logs/s2_report.log 2>&1 < /dev/null || die report
st FINALDONE
