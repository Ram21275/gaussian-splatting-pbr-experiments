#!/bin/bash
# full 4-bit follow-up run (after amendment A1); sequential on the shared GPU
cd /media/kavinder/hdd3/RAM/compress_stage1; . ./env.sh; G=s3/gpu_retry.sh; S=q4/logs/status
die(){ echo "FAIL $*" >> $S; exit 1; }
for s in bicycle room; do
  [ -f q4/$s/clip.json ] || $G q4/logs/clip_$s.log python s5/clip.py $s || die clip $s
  for m in single pair; do [ -f q4/$s/round_$m/round.json ] || $G q4/logs/round_${m}_$s.log python s5/round4.py $s --method $m || die round $m $s; done
done
echo "ok training-only stages" >> $S
for s in bicycle garden room; do $G q4/logs/evalB_$s.log python s5/eval4.py $s --stage B || die evalB $s; done
python - <<'PY' > q4/trigger.json || die trigger
import json; SC=['bicycle','garden','room']; E={s: json.load(open(f'q4/{s}/eval_B.json')) for s in SC}
gap = sum(E[s]['variants']['A*6 reference']['psnr'] - E[s]['variants']['A*4 clipped nearest']['psnr'] for s in SC) / 3
print(json.dumps(dict(mean_gap_clipped_to_6bit_dB=gap, threshold=0.2, stageC=bool(gap >= 0.2))))
PY
cat q4/trigger.json >> $S
if grep -q '"stageC": true' q4/trigger.json; then
  for s in bicycle garden room; do $G q4/logs/evalC_$s.log python s5/eval4.py $s --stage C || die evalC $s; done
fi
echo Q4DONE >> $S
