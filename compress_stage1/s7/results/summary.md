# Adaptive-merge pilot, bicycle: diagnostic result (frozen protocol 230ad32, amendment A1 6ac3b98)

**Outcome under the frozen rule: ADVANCE.**
- Both pooled 95% intervals for C − A and C − B are above 0.
- C beats both A and B in all 3 rounds.
- Primary target: D, the full-image RGB change of the current model's render.

## Comparisons
- 600 sampled competing pairs: 200 in each round. Every comparison had at least one visible training camera.
- 562 are above the damage floor (one 8-bit step in one pixel channel, 1.29e-9); 38 fall below it and are excluded.
- **Cameras.** Both members of every comparison were rendered with the same camera list. That list is drawn once per comparison from the shared splat and stored once per comparison.
  - 566 comparisons used 4 cameras, 6 used 3, 4 used 2 and 24 used only 1.
  - 138 distinct training cameras were used. No held-out test views were used.
- **Uncertainty.** Cluster bootstrap over spatial cells: 53 cells pooled and 49–52 per round, 2,000 resamples.

## Paired accuracy (primary target D, above-floor comparisons)
| | n | A (official cost) | B (existing detail) | C (merge damage) | C − A [95% CI] | C − B [95% CI] |
|---|---|---|---|---|---|---|
| pooled | 562 | 0.488 | 0.559 | 0.657 | **+0.169** [0.114, 0.221] | **+0.098** [0.057, 0.142] |
| early (round 0) | 177 | 0.424 | 0.565 | 0.701 | +0.277 [0.175, 0.378] | +0.136 [0.056, 0.217] |
| middle (round 1) | 190 | 0.500 | 0.579 | 0.647 | +0.147 [0.047, 0.245] | +0.068 [−0.005, 0.143] |
| late (round 2) | 195 | 0.533 | 0.533 | 0.626 | +0.092 [−0.005, 0.189] | +0.092 [0.016, 0.169] |

Per-round intervals are reported only (amendment A1). In two cases a single round's interval touches 0: C − B in the middle round and C − A in the late round. The decision uses the pooled intervals and the per-round point estimates.

**Secondary analyses:**
- Gradient-image target: C − A = +0.180 [0.129, 0.232] and C − B = +0.111 [0.070, 0.155], with C ahead in all rounds.
- Counting below-floor comparisons as half credit: A 0.488, B 0.555, C 0.647.
- **C components alone:**
  - The opacity term alone scores 0.655 and the colour-gradient term alone 0.620, against 0.657 for full C.
  - So nearly all of C's advantage comes from the opacity term; adding the colour term changes accuracy by +0.002.

## 32×32 stability
On the fixed sample of 40 early-round comparisons:
- the Spearman correlation of C between 16×16 and 32×32 is 0.991;
- pair order agrees in 36 of 40 comparisons (0.90).

This meets the descriptive bar of ≥ 0.9 for both, but only just on pair order.

## Runtime
- B and C share one probe call per pair: median 12.5 ms, p90 13.3 ms (float64 on the GPU, Python loop, single pair).
- The official cost takes 1.4 µs per edge (CPU numpy).
- Scoring every edge this way would be impractical (32M edges in round 0). A full pipeline would score only the contested near-tie edges, about 41k competing pairs in round 0, and would need a batched probe.

## What this does and does not show
- **Shown:** among near-tied competing merges that NanoGS treats as equivalent, the official cost is at chance (0.488). A camera-free probe of the pair and its exact replacement picks the merge that changes the current render less about 66% of the time. It beats both the cost and a sharpness-only control.
- **Not shown:**
  - held-out photo quality (not measured here; that is the next prompt);
  - effects on the final model when such choices compound over the full pipeline;
  - other scenes;
  - whether the colour term is needed (it adds essentially nothing over the opacity term here).
