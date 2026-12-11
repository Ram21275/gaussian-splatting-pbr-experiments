#!/usr/bin/env bash
# Official iid_scripts/teamwork_infer.py on the 8 selected views per scene (staged by symlink), torch seed fixed to 0.
. /media/kavinder/hdd3/RAM/gaussian-splatting/gains_env.sh; cd $R; export HF_HUB_OFFLINE=1
SRC=$R/data/syn4r_raw/Synthetic4Relight; ST=$R/data/syn4r_sel/Synthetic4Relight
for s in hotdog air_baloons chair jugs; do mkdir -p $ST/$s/train
  for f in $SRC/$s/depth_npy/*_rgb_depth.npy; do n=$(basename $f _rgb_depth.npy); ln -sfn $SRC/$s/train/${n}_rgb.exr $ST/$s/train/${n}_rgb.exr; done; done
$R/envs/teamwork/bin/python -c "
import sys,runpy,torch,time; torch.manual_seed(0); t=time.time()
sys.argv=['teamwork_infer.py','--input_dir','$ST','--output_dir','unused']
runpy.run_path('$GAINS/iid_scripts/teamwork_infer.py',run_name='__main__')
print(f'{time.time()-t:.0f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB')" || exit 1
for s in hotdog air_baloons chair jugs; do ln -sfn $ST/$s/iid_teamwork $SRC/$s/iid_teamwork; ls $SRC/$s/iid_teamwork/ | wc -l; done
