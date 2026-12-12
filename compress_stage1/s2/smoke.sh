#!/usr/bin/env bash
# smoke.sh: development-only smoke test under runs2/smoke (production outputs untouched). Uses only Stage 1 dev assets.
# Per path (one-step, iterative T=4, flow): 300 steps at the production batch (8,192) on bicycle+garden (largest fold), a second
# identical run killed after its step-200 checkpoint (--stop_after) and resumed, a config-mismatch resume attempt that must be
# refused, prediction on room (left-out dev scene), PLY reload and rendering of room's held-out photos. Iterative T=2: timing only.
set -uo pipefail
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1
export S2_ROOT=$S1/runs2/smoke; R=$S2_ROOT; mkdir -p $R/logs
fail(){ echo "SMOKE FAIL: $*" | tee -a $R/status; exit 1; }
for s in bicycle garden room; do python s2/prep.py $s --target > $R/logs/prep_$s.log 2>&1 < /dev/null || fail prep $s; done
TR=bicycle,garden; C="--lr 3e-4 --weight mass --train $TR --steps 300 --save_every 100"
for spec in "one 1" "iter 4" "flow 1"; do
  set -- $spec; m=$1; T=$2; n=${m}${T}
  python s2/train.py --method $m --T $T $C --out $R/$n/cont > $R/logs/train_${n}_cont.log 2>&1 < /dev/null || fail train cont $n
  python s2/train.py --method $m --T $T $C --out $R/$n/res --stop_after 200 > $R/logs/train_${n}_res1.log 2>&1 < /dev/null; rc=$?
  [ $rc -eq 3 ] || fail "stop_after expected exit 3, got $rc ($n)"
  [ -f $R/$n/res/ckpt.pt ] && [ ! -f $R/$n/res/done.json ] || fail "no mid-run checkpoint ($n)"
  python s2/train.py --method $m --T $T --lr 1e-3 --weight mass --train $TR --steps 300 --save_every 100 --out $R/$n/res > $R/logs/train_${n}_mismatch.log 2>&1 < /dev/null && fail "config mismatch was accepted ($n)"
  grep -q "configuration differs" $R/logs/train_${n}_mismatch.log || fail "mismatch refused for the wrong reason ($n)"
  python s2/train.py --method $m --T $T $C --out $R/$n/res > $R/logs/train_${n}_res2.log 2>&1 < /dev/null || fail resume $n
  grep -q "resumed at step 200" $R/logs/train_${n}_res2.log || fail "did not resume from step 200 ($n)"
  python s2/train.py --method $m --T $T $C --out $R/$n/res > $R/logs/train_${n}_skip.log 2>&1 < /dev/null || fail skip $n
  grep -q "configuration verified" $R/logs/train_${n}_skip.log || fail "finished-run skip not verified ($n)"
  t0=$SECONDS
  python s2/predict.py $R/$n/cont room $R/pred/$n > $R/logs/pred_$n.log 2>&1 < /dev/null || fail predict $n
  python s2/eval2.py room $R/pred/$n/room/*/point_cloud.ply > $R/logs/eval_$n.log 2>&1 < /dev/null || fail eval $n
  echo "predict_eval_sec $n $((SECONDS-t0))" >> $R/status
  python s2/eval2.py room $R/pred/$n/room/*/point_cloud.ply > $R/logs/eval_${n}_again.log 2>&1 < /dev/null || fail "eval rerun $n"
  echo "ok $n" >> $R/status
done
python s2/train.py --method iter --T 2 --lr 3e-4 --weight mass --train $TR --steps 60 --save_every 60 --out $R/iter2_timing > $R/logs/train_iter2_timing.log 2>&1 < /dev/null || fail iter2 timing
python s2/smoke_check.py > $R/report.txt 2>&1 || { cat $R/report.txt; fail check; }
echo SMOKEDONE >> $R/status; cat $R/report.txt
