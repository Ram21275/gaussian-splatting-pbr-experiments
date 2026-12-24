# Many-to-one fusion with stored leaf moments: protocol

Frozen before any arm is scored. Source: the user's plan of 2026-12-24 ("Direct many-to-one fusion..."). Code
`compress_stage1/s9/`; heavy data `/media/kavinder/hdd3/RAM/compress_stage1/mfuse/`. Scenes bicycle, garden, room.
These three scenes have been used by earlier pilots; reserved scenes are not touched.

## Fixed by the plan
Official kNN index (k = 16), low-opacity filter, per-round cap floor(0.5 N0), refresh cadence, exact K. Leaf statistics W, m, M,
F, S, l in float64; output mu = m/W, Sigma = M/W - mu mu^T, f = F/W, alpha = -expm1(l). E = E_g + lambda E_f with
E_g = 0.5 (W logdet Sigma_A - sum w_i logdet Sigma_i), E_f = S - |F|^2/W. Proposal score [E(union) - sum E(parts)] / (b - 1).
No global pair matrix, no image optimization, no opacity pruning or padding to reach K.

## Choices made here
- **Leaf.** w = (2 pi)^1.5 alpha prod(s) + 1e-12 and Sigma = R diag(s^2) R^T + 1e-8 I, the official values.
  Alpha is clipped to <= 1 - 1e-12 inside log(1 - alpha). Exported eigenvalues are floored at 1e-18.
- **Centered updates.** Stored per group: W, m (the mean), centered second moment C, mean appearance f, appearance scatter T
  (= E_f), l. Unions use the parallel-axis update, so no large terms cancel.
- **lambda.** Median positive dE_g / median positive dE_f over 200,000 first-round kNN edges (seed 20261224; values <= 1e-30
  excluded). Computed once per scene from the k = 16 graph and shared by B, C, D.
- **Extra proposals (C).** For every current item as anchor, grow Prim-like along kNN edges, always taking the lowest
  binary E-score edge leaving the group ("original edge-score ordering" = the pair scores, not recomputed; ties by edge ID):
  one size-3 and one size-4. Deduplicated by member set.
- **Selection.** All candidates ordered by (score, size, candidate ID). Greedy: take a candidate if its members are unused and
  its |A| - 1 fits the remaining reduction of the round, min(N - K, cap). If a round accepts nothing the run fails (no
  fallback exists or is needed).
- **A** = unmodified official NanoGS. **B** = pairs only. **C** = pairs + size 3/4. **D** = pairs only on a kNN graph with
  k_D > 16. k_D = the smallest of 17..32 whose bicycle first-round candidate member count (sum of |A| over candidates) is at least
  C's; work only, no quality, then frozen for all scenes and fractions.
- **Traces.** Per round: candidate counts by size, accepted by size, removals by size, timings, score rank of the best
  rejected extra; accepted groups are saved. Verification on the final model of every B/C/D run: 2,000 random output groups
  recomputed directly from their leaves and in permuted leaf order.
- **Group-score check.** First-round proposals, 64 per size 2/3/4 per scene (uniform over deduplicated candidates): Spearman of
  the E score with a 4096-sample leaf-mixture KL per removed primitive, and with single-edit render error per removed
  primitive (training cameras, the s8 label definition).
- **Drift and overlap** (final models): share of alpha > 0.99; sum of implied mass (2 pi)^1.5 alpha sqrt(det Sigma) over sum
  of leaf W; median log scale; overlap = mean number of 16 nearest neighbours within Mahalanobis distance 1 under the summed
  covariance.
- **Evaluation.** Held-out test views: PSNR, LPIPS-VGG, PSNR against dense renders. Encode time end to end (PLY read to
  write). A runs on CPU as published; B, C, D compute scores on the GPU, so the time ratio is not like-for-like.
- **Image comparisons** (always in the results): per scene a panel of photo, dense, A, B, C, D on the full median-C-minus-B
  view, and 128 px crops: the window with the highest photo edge density in that view (thin structure), and the windows where
  C is most better and most worse than B over all test views.
- **25%** is run if C's PSNR is at least official minus 0.1 dB on two of three scenes at 10%.

## Decision (10%)
- **GO**: C >= B + 0.25 dB and C >= official + 0.25 dB on at least 2 of 3 scenes; mean LPIPS(C) <= mean LPIPS of B and of
  official; C time <= 1.5 x official on every scene; removals from accepted size-3/4 groups >= 10% of all merge removals.
- **HOLD**: D closes the gap (D >= C - 0.05 dB mean) after C otherwise passes: candidate coverage explains it.
- **Only B passes** (the same rollout margins against official, C not beating B): separate leaf-statistics result; STOP
  many-to-one.
- Otherwise **STOP**. If all extra proposals are rejected, report their score ranks and end.

## Related work
GHAP (Wang et al., arXiv:2506.09534): group-level global Gaussian reduction for 3DGS by optimal transport over KD-tree
blocks of centres (geometry only), followed by image-based fine-tuning of opacity and colour. Different partitioning, objective
and appearance protocol; group aggregation itself is not new here.
