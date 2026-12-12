# Stage 2: learned correction of NanoGS-merged splats at a 10% budget. Frozen protocol (2026-12-12, written before any Stage 2 code ran and before any held-out scene was downloaded)

**Question.** Starting from the same NanoGS merge A_K (K = round(0.10 N)), can a learned predictor produce the fixed-count correction that per-scene refinement finds, without cameras or optimisation? Does a conditional rectified flow add value over simpler learned predictors?

## Scenes
- **Development (training and all tuning):** Mip-NeRF 360 bicycle, garden, room.
- **Held out (final evaluation only; reserved now, never used for any choice):**
  - Mip-NeRF 360 stump, flowers, treehill, counter, kitchen, bonsai;
  - Tanks & Temples truck, train;
  - Deep Blending drjohnson, playroom.

  All ten use the official pretrained 3DGS models (iteration 30000) and their official photos (360_v2.zip, 360_extra_scenes.zip, tandt_db.zip), with image folder and resolution from each model's cfg_args. The baseline refinements and predictor evaluations on these scenes run once, after every method is frozen. If a held-out scene fails the Stage 1 dense check (PSNR more than 0.5 dB below the 3DGS paper, or LPIPS more than 0.02 above it), it is reported and excluded from the decision, and nothing is re-tuned.
- **Split, renderer and metrics:** as in Stage 1 (official LLFF hold, official renderer, PSNR, LPIPS-VGG on real held-out photos, black background).

## Common input to every method
- The same A_K file, made once per scene by NanoGS exactly as in Stage 1.
- The predictor sees A_K and the dense model G_N. It sees no cameras and no photos.

## Targets (development only)
- The Stage 1 refined models B_K after 5,000 updates (already produced; 10% budget).
- Per-splat residual Δ = B − A in raw parameter space: position, log-scale, raw quaternion, opacity logit, SH DC and rest (59 numbers).
- Position residual is expressed in the splat's local frame (rotation of A) and divided by the splat's mean scale.
- Every dimension is z-scored with statistics from the training scenes only.

## Shared network (identical for every method)
- **Tokens:**
  - 16 nearest dense splats and 8 nearest other merged splats to each merged splat (KD-tree on centres).
  - Each token carries position relative to the splat in its local frame divided by its mean scale, log-scale difference, quaternion, opacity logit, and SH difference.
- **Encoder:** token MLP (→128), attention pooling with a query from the splat's own features.
- **Trunk:** own features + pooled context + state (59) + time embedding (16), 3 residual MLP blocks of width 256, SiLU, output 59. About 0.3 M parameters.
- **Output:** the residual is added to A's raw parameters, which leaves the count exactly K. The count is verified on the exported PLY.

## Methods (same network, same data, same training budget: 20,000 Adam steps × 8,192 splats, cosine lr decay)
1. **One-step residual:** state = 0, t = 0; regress Δ (MSE in z-scored space). 1 network evaluation (NFE).
2. **Iterative residual, compute-matched:** T steps, state = current residual estimate, t = k/T. Each step adds an increment. Unrolled training with loss on every step. Trained separately for T = 2 and T = 4, to match the flow's NFE.
3. **Conditional rectified flow:** source z ~ N(0, I) in z-scored residual space, x_t = (1 − t) z + t Δ, target velocity Δ − z, t ~ U(0, 1). Sampling uses Euler with 1, 2 and 4 steps from one fixed noise draw (seed 0). One trained model serves all three step counts.

## Tuning (development only, leave-one-scene-out)
- **Grid, the same for every method:** learning rate {3e-4, 1e-3} × loss weighting {uniform, mass-weighted (opacity × scale volume, normalised to mean 1)}.
- **Folds:** for each, train on two development scenes, write the corrected third scene, and render its held-out photos.
- **Selection score:** mean test PSNR over the three folds, with LPIPS breaking ties within 0.05 dB.
- **What gets selected on development:** each method's configuration; the flow's step count; and the best simpler predictor (one-step, iterative-2 or iterative-4).
- **Final models:** retrained with the chosen configuration on all three development scenes, then frozen.

## Baselines on every held-out scene
- A_K (merge only).
- Stage 1 refinement from A_K, 500 updates (practical baseline) and 5,000 updates (quality target), schedule unchanged.

## Reported per held-out scene
- PSNR, LPIPS, and actual splat count (read back from the exported PLY).
- End-to-end compression time from the dense PLY on disk to the exported K-splat PLY:
  - learned methods: load + NanoGS merge (CPU) + neighbour search + inference + export;
  - refinement: load + merge + rendering the dense training targets + updates + export.

  Times are reported both with and without the shared NanoGS part. Refinement also needs the training cameras; the learned methods do not.
- Development-fold numbers are reported separately and never mixed with held-out results.

## Decision (fixed now)
- **The flow formulation advances only if** the flow (at the step count chosen on development) beats the best simpler predictor (chosen on development) on held-out scenes by **≥ 0.2 dB mean PSNR**, wins PSNR on **at least 7 of 10 scenes**, and its mean LPIPS is **not worse by more than 0.002**. Otherwise it does not advance, and the simpler predictor is the recommended Stage 3 path.
- **Reported separately:** whether the best learned predictor matches or beats 500-step refinement in PSNR and LPIPS, and how much faster it is end to end.
- **Limits fixed now:** one seed per model, three training scenes, one target per training scene (a single refinement run).
