# Stage 1: how much does fixed-count refinement recover after NanoGS merging? (2026-12-12)

**Answer.** It recovers a lot, and quickly. On all three scenes at both budgets, 5,000 fixed-count updates against dense-model renders added **+2.6 to +5.2 dB PSNR** and **0.06 to 0.20 LPIPS** on real held-out photos. That closes 83–94% of the PSNR gap the merge opened. Refinement took **1.0–2.7 min** on the GPU, compared with 0.5–2.4 min for the CPU merge. The screening rule passes at both budgets in 3/3 scenes, so **the recommendation is to proceed to Stage 2**. Quality was still rising at 5,000 updates everywhere (+0.17 to +0.36 dB between 2,000 and 5,000), so these gains likely underestimate what longer refinement would recover.

Protocol: `../protocol.md` (frozen before any model was loaded; Amendment 1 written after the dense check and before any merge). Data: `results.csv` (per scene and budget), `curve.csv` (quality vs refinement time), `fps.csv` (controlled FPS pass), `tables.md` (all tables), `crops_{bicycle,garden,room}.png`. Commands and configs: `commands.md`. Cleanup: `../cleanup/manifest.csv`.

## Setup
- **Scenes:** Mip-NeRF 360 bicycle, garden and room.
  - Official pretrained 3DGS models (iteration 30,000) and the matching photos: images_4 for the outdoor scenes, images_2 for room, as given in each model's `cfg_args`.
  - Official LLFF split: every 8th image is a test view (bicycle 25, garden 24, room 39). Camera names are in `runs/<scene>/split.json`.
  - Black background, no exposure compensation, no antialiasing.
  - Official renderer (graphdeco-inria `54c035f`) for every model and every measurement.
- **Merger:** official NanoGS (saliteta/NanoGS `cc64a75`), default settings, on CPU. Count read back from the exported PLY:

  | Scene | N | K at 25% | K at 10% |
  |---|---|---|---|
  | bicycle | 6,131,954 | 1,532,988 | 613,195 |
  | garden | 5,834,784 | 1,458,696 | 583,478 |
  | room | 1,593,376 | 398,344 | 159,338 |

  - NanoGS targets ceil(ratio·N), so I passed ratio = (K − 0.5)/N; every budget was hit exactly.
  - NanoGS first drops splats with opacity below 0.1: about 47% in each scene. Merging then starts from the remainder.
- **Refinement:**
  - The official optimizer groups and learning rates, with the position schedule compressed to 5,000 steps.
  - Loss 0.8·L1 + 0.2·(1 − SSIM) against G_N renders of the training cameras only.
  - One camera per step, seed 0.
  - No densify, split, clone, prune or opacity-reset call. The count was checked at initialisation, at each checkpoint (0/500/2,000/5,000), and after reloading every exported PLY: all equal K.
  - Re-exporting A_K unchanged (checkpoint 0) reproduces A_K's PSNR exactly.

## Validation
- **Dense baseline:**

  | Scene | PSNR (paper) | LPIPS (paper) |
  |---|---|---|
  | bicycle | 25.20 (25.25) | 0.212 (0.205) |
  | garden | 27.32 (27.41) | 0.109 (0.103) |
  | room | 31.39 (30.63) | 0.223 (0.220) |

  The paper values are from Tables 5 and 6 of arXiv 2308.04079. (Corrected 2026-12-12: the LPIPS references for bicycle and garden were first written from memory as 0.214 and 0.107; the paper gives 0.205 and 0.103. Both scenes still pass the check.) Room scores 0.76 dB *above* the paper, so the two-sided ±0.5 dB check as first written flags it. Amendment 1 made the check one-sided before any merge was run, because a broken pipeline cannot beat the published run while matching its LPIPS. Under the original wording, room would be inconclusive. The decision does not depend on room: bicycle and garden alone pass at both budgets.
- **Merger:** my 10% numbers reproduce the NanoGS paper's own per-scene table (arXiv 2603.16103, Table 5):

  | Scene | Mine (PSNR / LPIPS) | NanoGS paper (PSNR / LPIPS) |
  |---|---|---|
  | bicycle | 20.19 / 0.456 | 20.17 / 0.456 |
  | garden | 21.20 / 0.403 | 21.01 / 0.405 |
  | room | 26.22 / 0.376 | 26.19 / 0.373 |

  The merge-only baseline is therefore the merger as published, not a weakened version.

## Results (held-out photos; positive gain = better)
| scene | budget | PSNR G_N | PSNR A_K | PSNR B_K | **gain dB** | gap G−B dB | LPIPS G_N | LPIPS A_K | LPIPS B_K | **gain LPIPS** | gap B−G |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | 25% | 25.20 | 22.10 | 24.99 | **+2.89** | 0.21 | 0.212 | 0.346 | 0.242 | **+0.104** | 0.030 |
| garden | 25% | 27.32 | 23.33 | 27.06 | **+3.74** | 0.25 | 0.109 | 0.280 | 0.134 | **+0.146** | 0.026 |
| room | 25% | 31.39 | 28.41 | 30.99 | **+2.59** | 0.39 | 0.223 | 0.307 | 0.246 | **+0.062** | 0.022 |
| bicycle | 10% | 25.20 | 20.19 | 24.59 | **+4.40** | 0.60 | 0.212 | 0.456 | 0.301 | **+0.155** | 0.089 |
| garden | 10% | 27.32 | 21.20 | 26.43 | **+5.23** | 0.89 | 0.109 | 0.403 | 0.207 | **+0.196** | 0.098 |
| room | 10% | 31.39 | 26.22 | 30.52 | **+4.30** | 0.86 | 0.223 | 0.376 | 0.278 | **+0.098** | 0.054 |

Mean over scenes:
- 25%: +3.07 dB, +0.104 LPIPS. B_K sits 0.28 dB below G_N.
- 10%: +4.64 dB, +0.150 LPIPS. B_K sits 0.79 dB below G_N.

The 10% refined models beat the 25% merge-only models on every scene.

**Quality against refinement time** (test PSNR at 0 / 500 / 2,000 / 5,000 updates; seconds of refinement in brackets):

| scene / budget | 0 | 500 | 2,000 | 5,000 |
|---|---|---|---|---|
| bicycle 25% | 22.10 | 23.43 (10 s) | 24.74 (57 s) | 24.99 (163 s) |
| garden 25% | 23.33 | 26.28 (10 s) | 26.90 (39 s) | 27.06 (100 s) |
| room 25% | 28.41 | 30.12 (7 s) | 30.79 (29 s) | 30.99 (75 s) |
| bicycle 10% | 20.19 | 22.93 (11 s) | 24.23 (47 s) | 24.59 (101 s) |
| garden 10% | 21.20 | 25.25 (5 s) | 26.12 (21 s) | 26.43 (59 s) |
| room 10% | 26.22 | 29.47 (6 s) | 30.26 (22 s) | 30.52 (60 s) |

46–79% of the final gain arrives in the first 500 updates (5–11 s), which is the window a learned predictor would have to beat. The gain from 2,000 to 5,000 updates is 0.17–0.36 dB, above the 0.1 dB flag in every pair.

## Cost
| scene | budget | merge (CPU) | refine 5,000 (GPU) | peak GPU mem | PLY size | FPS G / A / B (controlled pass) |
|---|---|---|---|---|---|---|
| bicycle | 25% | 128 s | 163 s | 6.5 GB | 1,521 → 380 MB | 30 / 100 / 100 |
| garden | 25% | 119 s | 100 s | 6.4 GB | 1,447 → 362 MB | 34 / 102 / 104 |
| room | 25% | 31 s | 75 s | 11.5 GB | 395 → 99 MB | 164 / 172 / 167 |
| bicycle | 10% | 143 s | 101 s | 5.3 GB | 1,521 → 152 MB | 30 / 176 / 567* |
| garden | 10% | 126 s | 59 s | 5.2 GB | 1,447 → 145 MB | 34 / 180 / 180 |
| room | 10% | 32 s | 60 s | 11.2 GB | 395 → 40 MB | 164 / 199 / 190 |

- **Peak memory** includes the cached dense-model training renders held on the GPU (room has 272 images at 1557×1038).
- **Exported size:** refinement does not change file size; size scales with K.
- **Rendering speed:** at the same count, A_K and B_K render at about the same speed.
- **The GPU was shared during this measurement:** another user's job held it at ~91% utilisation. The small-model FPS values seem to hit a ceiling around 170–200 FPS, likely from that load, and *bicycle B 10% (567 FPS) is an outlier from a quieter moment. The first in-pipeline FPS readings (in `results.csv`) were noisier still. Treat absolute FPS as indicative only.
- **Refinement times** were measured under the same sharing and are probably pessimistic.

## Decision (rule fixed before running)
- Recommend Stage 2 if, at the same budget, at least 2 of 3 scenes each gain ≥ 0.5 dB and ≥ 0.01 LPIPS.
- **25%: 3/3 pass. 10%: 3/3 pass.** Every scene clears both thresholds by 5–20×. Gains are larger at 10% (+4.3 to +5.2 dB) than at 25% (+2.6 to +3.7 dB).
- Recommendation: **proceed to Stage 2 at both budgets, with the stronger case for aggressive compression.**

What this does and does not establish:
- It shows there is a large, cheap-to-reach correction on top of a strong training-free merger. That makes a learned compressor worth testing.
- It does not show that a learned model can predict that correction, nor that a rectified flow beats direct prediction.
- The bar for Stage 2: a learned predictor must beat what 500 refinement updates achieve, which is 46–79% of the gain in 5–11 s on this GPU. Otherwise per-scene refinement is the simpler choice.
- Refinement here needs the training camera poses and dense renders (not the photos). A predictor that needs neither would remove that requirement; that is the practical case for Stage 2.

## Limits
- One seed, three scenes, one schedule. The schedule was not tuned, and a longer one would likely raise every gain.
- Refinement targets are dense-model renders (fp16 cache), not photos. Evaluation is on photos.
- One dense check needed Amendment 1 (room above the paper value).
- Timing and FPS were measured on a GPU shared with another user's job.
