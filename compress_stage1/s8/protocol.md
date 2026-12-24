# Learned merge ranking from render-edit labels: protocol

Frozen before any label is computed. Source plan: the user's text of 2026-12-24 ("Learn which cheap merges actually damage
rendering"). This file records that plan's open choices. Code `compress_stage1/s8/`; heavy data
`/media/kavinder/hdd3/RAM/compress_stage1/mrank/`. Scenes: bicycle, garden, room. Reserved scenes are not touched.

## Fixed by the plan
Official candidate graph (kNN 16), merge operator, opacity filtering, refresh schedule and disjoint greedy (NanoGS cc64a75);
only the score changes. Leave-one-scene-out: the scorer for a scene is fitted on the other two. Label
t_e = mean_c [ |R_c(G_e) - R_c(G)|^2 + 0.25 |grad R_c(G_e) - grad R_c(G)|^2 ] / (3HW).

## Choices made here
- **Snapshots.** S100 = after opacity filtering; S25 and S12 = the official NanoGS output at exactly round(0.25 N) and
  round(0.125 N) splats.
- **Frontier.** c* = 90th percentile of the costs of the pairs the official greedy would accept on the snapshot in a pass toward
  10% (P = min(N - K10, floor(0.5 N0))). The max is not used because saturated passes accept edges far into the cost tail.
  F = cost CDF rank among finite edges; frontier band F in [0.75 F*, 1.25 F*].
- **Sample per scene.** 3 snapshots x 64 edges = 192: 32 quantile-stratified (8 equal F strata x 4) and 32 from the frontier band.
  Seed 20261224. Smoke: 32 edges, room only, seed 7, not used for fitting.
- **Cameras.** Training cameras only. One fixed permutation per scene (seed 20261224); an edge takes the first cameras in that
  order whose frustum holds both centres (depth > 0.2, inside the image). Labels use the first 4; the first 8 are also rendered
  for every edge to measure stability. No camera: label 0, flagged invisible.
- **Label details.** "Linear RGB" = the clamped render passed through the inverse sRGB transfer function. Sobel kernels
  divided by 8, replicate padding, x and y both summed. Full-frame renders only (no ROI shortcut). Photo-error and
  dense-render-error changes of each edit are recorded for diagnosis and never used for fitting.
- **Features (16, symmetric).** asinh official geometric cost; log1p SH cost; log1p centre distance / sqrt(mean trace);
  log1p Mahalanobis with mean covariance; log log-det bound; log volume ratio; log mass ratio; opacity min, max;
  min and max over the two splats of log(l2/l1) and of log(l3/l1); |dot| of thin axes; log1p DC and higher-SH squared differences.
  Scaling: median and IQR of the source scenes, clipped to +-10. No positions, absolute sizes or scene identity.
- **Models.** Target log(t_e + 1e-8). Huber (delta 1) + lambda * sum of squared weights. Ridge = linear; MLP = 16-32-32-1, SiLU.
  Both full-batch Adam, 3000 steps, lr 0.01 (linear) / 0.003 (MLP), seed 0. lambda from {1e-4,1e-3,1e-2,1e-1,1}, chosen by
  inner leave-one-source-scene-out mean per-snapshot Spearman. Seeds 1-4 are reported as variability only.
- **Controls.** official (1-sample MC KL + SH); analytic = 0.5[logdet Sm - pi_i logdet Si - pi_j logdet Sj] + SH cost
  (Sm moment-matched, 1e-8 variance jitter); ridge. High-sample KL: the official cost with n_mc = 256 on the labelled edges.
- **Ranking metrics.** Per snapshot: Spearman(score, t_e) and overlap of the lowest-20% sets (ties by edge ID); per scene =
  mean over the 3 snapshots. Also on the frontier subset and on visible edges only. "Gain" per scene = MLP minus the best of
  official, analytic and ridge in that scene; the criterion is median gain >= 0.10.
- **Rollout.** 10% of N, exact K. Arms: official, analytic, ridge, MLP. Held-out test views: PSNR and LPIPS-VGG against
  photos, and PSNR against the dense render, reported separately.
- **Model-only comparators** = official and analytic (no render supervision).

## Decision
- **GO**: ranking criterion AND (MLP PSNR - best model-only comparator PSNR >= +0.25 dB on at least 2 of 3 scenes) AND
  mean LPIPS(MLP) <= mean LPIPS(that comparator) AND MLP encode time <= 1.5 x official on every scene. 25% is then run.
- **Ridge instead**: ridge passes the same rollout test and matches the MLP (median per-scene Spearman within 0.02 and mean
  rollout PSNR within 0.05 dB): advance only the linear scorer.
- **HOLD**: ranking criterion met, rollout not: one diagnostic on learned trajectories with source-only labels, then STOP if
  the gap persists.
- **STOP**: ranking criterion not met and no ridge pass.
- If KL with 256 samples recovers at least half of the MLP's Spearman gain over official, the finding is reported as estimator
  noise, not learned perceptual merit.

## Amendment A1 (after the 32-edge smoke test, before any full label or fit)
Smoke labels (room): median 5e-10, max 8e-8, so log(t_e + 1e-8) is nearly constant for most edges. The plan's offset 1e-8
stays the **decision arm** (ridge, mlp). A second, secondary pair (ridge_eps, mlp_eps) is identical except the offset is
1e-3 x the median non-zero label of the two source scenes. Both are reported and rolled out; only the decision arm enters the
rule. The smoke labels are not used for fitting.
