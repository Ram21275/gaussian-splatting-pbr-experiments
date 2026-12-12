# Reproduce Stage 1

All heavy files live in `/media/kavinder/hdd3/RAM/compress_stage1`. It reuses the GAINS conda env read-only (torch 2.5.1+cu121, Python 3.10).

```bash
cd /media/kavinder/hdd3/RAM/compress_stage1
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting third_party/gs_official   # 54c035f
git clone https://github.com/saliteta/NanoGS third_party/nanogs_saliteta                              # cc64a75
. env.sh
for s in diff-gaussian-rasterization simple-knn fused-ssim; do pip install --no-build-isolation --no-deps --target pkgs third_party/gs_official/submodules/$s; done
./fetch.sh            # range-fetches 3 scenes (models: point_cloud/iteration_30000, cfg_args, cameras.json; data: images_4|images_2, sparse) from the official zips
./run_all.sh          # per scene: s1.py base -> merge 0.25/0.1 -> refine -> eval ; status in logs/status
python fps2.py        # controlled FPS pass -> report/fps.csv
python report.py --crops   # report/results.csv, curve.csv, tables.md, crops_*.png
```

Single steps: `python s1.py base|merge|refine|eval <scene> [0.25|0.1]`.

## Configuration (fixed in protocol.md)
- NanoGS: k=16, merge_cap 0.5, opacity_threshold 0.1, lam_geo 1, lam_sh 1, ratio=(K-0.5)/N with K=round(frac*N); CPU.
- Refinement: Adam (eps 1e-15). Position lr 1.6e-4·extent decaying exponentially to 1.6e-6·extent over 5000 steps (delay mult 0.01). SH DC lr 0.0025, SH rest 0.000125, opacity 0.025, scale 0.005, rotation 0.001.
  - Loss 0.8·L1 + 0.2·(1−fused SSIM) against G_N renders of the training cameras (clamped, fp16). One random camera per step, reshuffled each epoch, seed 0, SH degree 3.
  - No densification or pruning. Checkpoints at 0/500/2000/5000.
- Evaluation: official LLFF hold (every 8th sorted image is test), PSNR (official), LPIPS VGG (official lpipsPyTorch), black background, no antialiasing, model resolution from cfg_args.
