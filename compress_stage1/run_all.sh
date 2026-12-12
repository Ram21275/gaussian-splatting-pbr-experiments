#!/usr/bin/env bash
# run_all.sh: (data fetched by fetch.sh) then base -> merge (2 budgets) -> refine -> eval for bicycle, garden, room. Status lines in logs/status.
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1; mkdir -p data logs runs
st(){ echo "$(date +%T) $*" >> logs/status; }
for s in room bicycle garden; do
  [ -f runs/$s/G.json ] || { python s1.py base $s > logs/$s.base.log 2>&1 && st ok base $s || { st FAIL base $s; continue; }; }
  for f in 0.25 0.1; do
    [ -f runs/$s/A_$f/merge.json ] || { python s1.py merge $s $f > logs/$s.merge_$f.log 2>&1 && st ok merge $s $f || { st FAIL merge $s $f; continue; }; }
    [ -f runs/$s/B_$f/refine.json ] || { python s1.py refine $s $f > logs/$s.refine_$f.log 2>&1 && st ok refine $s $f || { st FAIL refine $s $f; continue; }; }
    [ -f runs/$s/eval_$f.json ] || { python s1.py eval $s $f > logs/$s.eval_$f.log 2>&1 && st ok eval $s $f || st FAIL eval $s $f; }
  done
done
st ALLDONE
