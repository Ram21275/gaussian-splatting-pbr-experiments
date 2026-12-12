#!/usr/bin/env bash
# fetch2.sh: range-fetch the 10 held-out scenes (models: iteration_30000 only; photos: the folder named in cfg_args, plus sparse/).
# Resumable: zipget.py skips files already complete. Runs from run_final.sh only, after selection (protocol).
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd $S1; mkdir -p logs data/models data/360_v2 data/tandt_db
M=https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip
D=https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
X=https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip
TD=https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
for s in stump flowers treehill counter kitchen bonsai truck train drjohnson playroom; do
  python zipget.py $M data/models $s/cfg_args $s/cameras.json $s/point_cloud/iteration_30000 > logs/fetch2_m_$s.log 2>&1 &
done
python zipget.py $D data/360_v2 stump/images_4 stump/sparse counter/images_2 counter/sparse kitchen/images_2 kitchen/sparse bonsai/images_2 bonsai/sparse > logs/fetch2_d.log 2>&1 &
python zipget.py $X data/360_v2 flowers/images_4 flowers/sparse treehill/images_4 treehill/sparse > logs/fetch2_x.log 2>&1 &
python zipget.py $TD data/tandt_db tandt/truck tandt/train db/drjohnson db/playroom > logs/fetch2_t.log 2>&1 &
wait
# s1.py looks for every scene under data/360_v2/<scene>: link the Tanks&Temples / Deep Blending folders there
for s in tandt/truck tandt/train db/drjohnson db/playroom; do ln -sfn ../tandt_db/$s data/360_v2/$(basename $s); done
# every scene must have cfg_args, the model and a sparse folder
ok=1; for s in stump flowers treehill counter kitchen bonsai truck train drjohnson playroom; do
  [ -f data/models/$s/point_cloud/iteration_30000/point_cloud.ply ] || { echo "missing model $s"; ok=0; }
done
for s in stump flowers treehill counter kitchen bonsai; do [ -d data/360_v2/$s/sparse ] || { echo "missing data $s"; ok=0; }; done
for s in tandt/truck tandt/train db/drjohnson db/playroom; do [ -d data/tandt_db/$s/sparse ] || { echo "missing data $s"; ok=0; }; done
[ $ok = 1 ] && echo "$(date +%T) ok fetch2" >> logs/status2 || { echo "$(date +%T) FAIL fetch2" >> logs/status2; exit 1; }
