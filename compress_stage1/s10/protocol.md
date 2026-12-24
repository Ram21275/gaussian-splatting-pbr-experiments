# Training-free inverse-NanoGS pilot: protocol

Frozen before any comparative result. Source: the user's plan of 2026-12-24. Branch `inverse-split-pilot`; code
`compress_stage1/s10/`; heavy data `/media/kavinder/hdd3/RAM/compress_stage1/invsplit/`. Seed **20261224**. Scenes bicycle,
garden, room. Reserved scenes are not touched. No training, flow model or image-guided refinement. Asset hashes are in
`assets.sha256`, written together with the hash of this file before the first run.

## Assets
Dense checkpoints, the official NanoGS (cc64a75) 10% and 25% PLYs from Stage 1, the official renderer and camera splits, and the
recorded 10% merge traces `assign/<scene>/tree.npz`. Before use, each trace is replayed with the official operator and must
export a PLY whose stored values equal the 10% asset.

## Split (as specified)
r = 0.65. d = r S u, mu +- d, Sigma - d d^T, alpha_c = alpha / (1 + sqrt(1 - alpha)), same appearance.
Sigma = R diag(s^2) R^T from the stored quaternion and scales. Principal frame: columns of R ordered by scale descending
(stable, ties by stored index), each signed so its largest-magnitude component is positive, third = cross of the first two.
Bank in that frame: e1, e2, e3 and 13 fixed axes from seeded greedy farthest-point sampling on the projective sphere (20,000
random candidates, given e1-e3), the same for every parent. Candidate children are written to PLY and read back with the
official I/O before any selector or renderer sees them.

## Selectors
1 random bank index (seeded per parent). 2 e1. 3 lowest official forward cost `full_cost_pairs` (1 MC sample, seed 0, the
official setting; ties by bank index); spread across the bank reported, and 200 parents rechecked with 4096 samples.
4 real-neighbour G (16 nearest other 10% centres, uniform, Sigma_j from stored s and q). 5 the same after one random rotation per
parent of the whitened neighbour set (offsets and covariances together), three seeds, E averaged over the seeds.
G is evaluated in the parent's whitened principal frame (the ratio is unchanged by that affine map); every component there has
covariance Sigma_j' + I - r^2 v v^T, eigenvalues >= 0.5775. Batched and scalar world-frame references are compared.

## Local diagnostic
- **Parents:** 128 merge outputs (not untouched originals) per scene. Strata = 4x4x4 blocks over the 1st-99th percentile box x
  quartile of parent volume; round-robin over non-empty strata in seeded order. Smoke: 12 bicycle parents.
- **Cameras:** one seeded permutation of training cameras per scene; the first four that hold the parent centre (depth > 0.2,
  inside the image). Full frames (so the region trivially covers every footprint).
- **Alternatives**, each in the unchanged rest of the 10% scene: parent, true last binary children from the trace, 16 candidates.
  A parent is **invisible** if removing it changes no pixel in any of its cameras; kept in the sums, counted.
- **E** = mean over cameras of the mean squared linear-RGB difference (inverse sRGB of the clamped render) from the true-child
  render. Secondary: the same for Sobel/8 gradient images. **Tie:** |E_a - E_b| <= 1e-15.
- **Aggregate** = sum of E over the scene's parents. Uncertainty: 2000-draw bootstrap over spatial blocks of paired differences.

## Decision rules (frozen; r and thresholds are not tuned)
- **Headroom:** 1 - sum E_oracle / sum E_parent >= 0.10 on at least 2 scenes (oracle = lowest E in the bank per parent).
- **Neighbour signal:** on at least 2 scenes, sum E_real < sum E of longest-axis, official-cost and rotated control, AND on
  those scenes (sum E_long - sum E_real) / (sum E_long - sum E_oracle) >= 0.20 (denominator > 1e-12 x parents).
- Headroom fails: stop, the family is too limited under this test. Headroom passes, neighbour rule fails: stop, selection
  failure, with examples where the oracle succeeded and the selector did not.

## Decoder (only if both pass)
Input: the 10% PLY and K25 = round(0.25 N). Batch 1 splits every root; batch 2 splits both children of a seeded set of
(K25 - 2 K10) // 2 roots, and one further child of one more root if the remainder is odd. Schedule identical for all selectors;
neighbour index rebuilt at the batch boundary. Held-out test views: PSNR, SSIM, LPIPS-VGG, fidelity to the direct-25% renders,
bytes, decoder time, peak memory, count after reload. Advance only if the real-neighbour decode beats unchanged 10% and the
strongest parent-only selector (chosen once, by three-scene mean PSNR, among random, longest, official cost) in PSNR on at
least 2 scenes, by at least 0.25 dB over that selector there, with mean LPIPS no worse than both.

## Images
Diagnostic: crops around parents where the oracle gains most and the real-neighbour choice does worst, showing true children,
parent, oracle, real, longest, official-cost and one rotated choice; plus typical (median) cases.
