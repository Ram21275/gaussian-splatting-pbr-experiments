# Assignment pilot: protocol (written 2026-12-13, before any new held-out score exists)

**Question.** At exactly 10% of the original splat count (K = round(0.1·N), as in Stage 1), can changing *which* original splats are
merged improve held-out rendering over official NanoGS, using the same merge operator? This is the feasibility test for a future
assignment predictor / assignment flow. No flow training, no predictor grid, and none of the ten reserved scenes are used here.

**Scenes.** bicycle, garden, room (development scenes). Reused unchanged: dense checkpoints (iteration 30000), LLFF-hold camera split,
official renderer (no antialiasing, black background), cached fp16 dense renders of the training cameras, Stage 1 evaluator
(`s1.metrics`: official PSNR, LPIPS-VGG vs the real held-out photos). Large artefacts on hdd3 (`compress_stage1/assign/`).

## 1. Baseline replay (must pass before the search is interpreted)
- Instrument pinned NanoGS (saliteta/NanoGS cc64a75, settings as Stage 1: k=16, merge_cap 0.5, opacity_threshold 0.1, lam_geo 1,
  lam_sh 1, ratio = (K−0.5)/N) by re-running its `simplify` loop with id tracking, calling the official functions
  (`knn_indices`, `knn_undirected_edges`, `edge_costs`, `greedy_pairs_from_edges`, `merge_pairs`) unchanged. Saved: opacity-pruning
  mask, original splat IDs of the kept leaves, the pairs chosen at every pass (as node IDs), the resulting binary merge trees and the
  final group of every kept splat.
- Replay: recompute every tree node with the official pairwise operator `moment_matching`, level by level, then the official
  `store_ply` (clip opacity to [0,1] first, as `simplify` does). No one-shot group pooling.
- Pass criteria: replayed PLY reloads with exactly K splats; its 59 stored parameters equal the cached official `A_0.1` PLY
  (report max |difference|); renders of all held-out cameras agree with renders of the cached official PLY (report max pixel
  difference) and the held-out PSNR / LPIPS match Stage 1 `eval_0.1.json` `A` to within 0.01 dB / 0.001. If not, stop and resolve.
- The pruning mask is fixed in every arm.

## 2. Search space: exchanges only
- A move exchanges two kept original splats u ∈ group g1 and v ∈ group g2 (g1 ≠ g2): u takes v's leaf slot in g2's tree and v takes
  u's slot in g1's tree. Both tree structures are kept, so group sizes and K are fixed (**this pilot holds group sizes fixed**). Only
  the ancestors of the two slots are recomputed, with the same operator. With no exchanges the result is the exact replay (identity
  control).
- Output splat attributes (position, scale, rotation, opacity, SH) come entirely from the assigned members through the fixed operator;
  source attributes are never changed.
- Candidate neighbourhood (sparse): the k_c = 8 nearest kept splats of each kept splat (Euclidean on means, fixed). A candidate is a
  kNN pair (u, v) currently in different groups.

## 3. Search (per scene, frozen across scenes; seed 0)
Objective: the Stage 1 image loss, 0.8·L1 + 0.2·(1 − fused SSIM), of the merged model's renders against the cached dense renders,
averaged over **all training cameras**. Held-out views are never used during the search.

Each round:
1. Gradient of the objective with respect to the stored (raw) parameters of all K output splats at the current assignment.
2. Sample C = 262,144 candidates uniformly without replacement from the eligible kNN pairs (rng seed 0 + round). For each, compute the
   two new output splats exactly (official operator) and score the first-order predicted loss change Σ grad·Δraw (new quaternion
   sign aligned with the old one; rendering is sign-invariant).
3. Keep candidates with predicted change < 0; greedily pick up to M = 16,384 by predicted gain with every group used at most once.
4. Measure: split the picked moves into S = 8 chunks (round-robin by rank). For each chunk, render all training cameras with only
   that chunk applied and compute the objective. Chunks with a measured decrease are accepted. Their union is then measured; it is
   applied if it decreases the objective and is not worse than the best single accepted chunk, otherwise only the best chunk is applied.
5. Log: eligible groups, candidates scored, moves measured, moves accepted, objective.

Budget: R rounds. **R is fixed after the smoke test (training views and timing only) by a dated amendment below, before any held-out
evaluation of a searched model, and is the same for all three scenes.** Endpoint: the assignment after round R (no early stopping),
exported through the official operator replay and `store_ply`.

Smoke test (garden, 2 rounds, small M): an accepted move changes membership; the in-loop objective of the accepted state equals the
objective of a fresh render of the exported, reloaded PLY.

## 4. Evaluation and reporting
Per scene and equal-scene mean, held-out photos, existing evaluator: official NanoGS (Stage 1 `A`), unchanged-assignment replay,
optimized assignments; context rows: Stage 2 exploratory "predicted opacity only" and 500-step refinement. Also: K after reload,
search wall time, peak GPU memory, training-objective change, eligible groups, moves tested and accepted, fraction of kept splats
whose group changed. The fixed endpoint is scored whatever the outcome. Shared-GPU contention is flagged.

## 5. Decision (screening rule, fixed)
**Advance** if optimized assignments gain ≥ 0.5 dB PSNR over official NanoGS on at least 2 of 3 scenes **and** improve the
equal-scene mean LPIPS. A pass justifies comparing a direct assignment predictor with an assignment flow. A completed search that
misses the gate closes this tested variant (exchange search with fixed trees and group sizes). If the replay fails, or the search
changes almost no assignments (< 1% of kept splats change group), the pilot is **inconclusive** and the limitation is reported.

## Amendments
**A1 (2026-12-13, after the smoke test; no held-out score of any searched model exists yet).** Smoke test, garden, 2 rounds,
M = 2048, seed 0 (`assign/smoke/garden/result.json`): every round accepted moves that changed membership (0.26% of kept splats
after 2 rounds; group sizes unchanged); in-loop objective of the final state = objective of a fresh render of the exported,
reloaded PLY (difference 0.0); full official replay = in-loop values (max diff 0.0); K after reload = K. Training objective
0.134327 -> 0.133801. Time 50 s and 41 s per round, peak 2.6 GB (shared GPU). A round's cost is dominated by the 1 gradient pass
and 9 objective passes, which do not depend on M, so the full M = 16,384 round costs about the same.
**R = 100 rounds for every scene**, all other settings as in section 3 (C = 262,144, M = 16,384, S = 8, k_c = 8, seed 0).
Chosen from timing only (about 1.5 h per scene on an idle GPU; each move exchanges 2 splats, so up to ~1% of kept splats in the
large scenes per round, well above the 1% inconclusive threshold). The endpoint is the assignment after round 100. The three
scenes run concurrently on the shared GPU; wall times are flagged as contended.
