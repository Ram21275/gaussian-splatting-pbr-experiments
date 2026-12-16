# Adaptive-merge pilot (bicycle): protocol

Branch `adaptive-merge-pilot` (worktree, from b7b593b). Code `compress_stage1/s7/`; heavy data `/media/kavinder/hdd3/RAM/compress_stage1/amp/`.
Frozen 2026-12-16, before any score-versus-damage comparison was computed. Only bicycle, garden and room assets are eligible;
this pilot uses bicycle only. The ten reserved evaluation scenes and held-out test views are not touched; flow training stays paused;
no existing job was stopped.

## 1. Pinned official NanoGS

- Code: saliteta/NanoGS `cc64a752b5def8d17f9992216bfbb9e533f8364f`, imported from `third_party/nanogs_saliteta/src`. Not modified.
  The instrumented loop (`mlib.run`) re-runs `nanogs.simplification.simplify` step by step and calls the official
  `read_ply`, `prune_by_opacity`, `knn_indices`, `knn_undirected_edges`, `edge_costs`, `greedy_pairs_from_edges`, `merge_pairs`
  (which calls `moment_matching`) and `store_ply`.
- Parameters, the same as Stage 1: k = 16, merge_cap = 0.5, opacity_threshold = 0.1, lam_geo = lam_sh = 1.0, CPU.
- Conventions: activated attributes. Means (3); linear scales = exp(raw) (3); unit quaternion wxyz (4); alpha = sigmoid(raw) (1); raw SH (48: f_dc, then f_rest channel-major).
- **Opacity pruning.** Before any merge, drop splats with alpha < min(0.1, median alpha). For bicycle the threshold is 0.1, and the count goes 6,131,954 → 3,225,924.
- **Target count K.**
  - `ratio = (K − 0.5)/N0` with K = round(0.1·N0) = 613,195; the official target is ceil(N0·ratio) = K.
  - Each round merges P = min(N − K, floor(0.5·N0)) pairs at most.
  - Bicycle runs 3 rounds:

    | round | N | P | pairs merged |
    |---|---|---|---|
    | 0 | 3,225,924 | 2,612,729 | 1,562,959 |
    | 1 | 1,662,965 | 1,049,770 | 805,381 |
    | 2 | 857,584 | 244,389 | 244,389 |

  - Final count: 613,195.
- **Candidate ranking.**
  - Candidates are the union of each splat's 16 nearest neighbours as undirected edges u < v, deduplicated by `np.unique`, so the edge list is lexicographically sorted.
  - Cost c_e = KL(two-component mixture ‖ moment-matched Gaussian) (1-sample MC, seed 0) + ‖SH_u − SH_v‖².
  - Non-finite costs are dropped.
- **Conflict resolution.**
  - Greedy over edges in a stable mergesort of cost.
  - An edge is taken when both endpoints are still unused.
  - Equal costs are ordered by edge index, which serves as the stable pair ID.
  - The greedy stops at P pairs.
- **Merged primitive.**
  - m_e = `moment_matching(i, j)`, with i < j in that operand order.
  - Weight w = (2π)^1.5·α·∏s.
  - Mean and covariance are moment-matched, scales are √eig and the rotation is a right-handed eigenbasis.
  - Opacity is α_i + α_j − α_iα_j, clipped to [0, 1] only at export.
  - SH is the w-weighted mean.
- **Output order.** merge_pairs writes the untouched splats in their original order, then the merged ones in pair order.
- **Count check.** G_e = (G \ {i, j}) ∪ {m_e} through the official merge_pairs with one pair always has N − 1 splats. `mlib.run` asserts that each round removes exactly |pairs| splats.

## 2. Reproduction and determinism (bicycle, completed before this protocol was frozen)

- `repro.py official`: the instrumented loop writes a PLY byte-identical to the Stage 1 NanoGS file `runs/bicycle/A_0.1/point_cloud.ply` (sha256 equal). That file was produced by the official `simplify` on Dec 12, so the result is reproducible across runs and days.
- `repro.py binned`: the binned greedy (section 3) with the scorer disabled selects identical pairs in all 3 rounds (sha256 of each round's pair array) and writes a byte-identical PLY.
- Recomputing round-0 costs for 1M edges is bitwise identical to the snapshot.
- No pre-existing nondeterminism was found.
- `repro.py fields`: for 4 random merged pairs in each round (12 in total), every field of m_e from `moment_matching` on the single pair, and the last row of G_e from `apply_one`, is bitwise equal to the production merge_pairs row. All other splats are unchanged, and the count is N − 1.
- Snapshots of each round's input state, edges, costs and pairs: `amp/bicycle/snap/round{0,1,2}` (2.0 GB).

## 3. Near-tie bins (frozen; also used later by the full pipeline)

- Within each round, F(c_e) = (number of finite costs strictly below c_e) / (number of finite costs). This is the empirical CDF using the lower rank, so equal costs always share a bin.
- Bin = floor(F / h), with **h = 10⁻³**. Bicycle bins hold about 32,309 / 16,489 / 8,436 edges in rounds 0 / 1 / 2.
- Bins are monotone in cost.
- Full-pipeline order: (bin, key, stable pair ID), where key is the official cost (scorer disabled) or the score (lower merges first).
- With the scorer disabled this order equals the official order exactly; verified in section 2.

## 4. Candidates that can change a decision; sampling

- Designated rounds: early = 0, middle = 1, late = 2 (bicycle has exactly 3).
- **Competing pair.** For an officially selected edge e = (x, y), a competing pair f = (x, k) is an unselected finite edge that:
  - shares x with e;
  - lies in the same bin as e;
  - has k still unused when e was accepted (k is never used this round, or is used later in the order).
- Demoting e within its bin could let f be selected instead. Such pairs always come after e in the order.
- Available:

  | round | selected edges with a competitor | competing pairs |
  |---|---|---|
  | early | 28,927 | 41,086 |
  | middle | 13,282 | 17,618 |
  | late | 5,756 | 7,360 |

- **Sampling.**
  - Pick one competitor uniformly per selected edge.
  - Assign each comparison to a spatial cell of the shared splat x: 4×4×4 cells over the 1st–99th percentile box of the round-0 means. The same cells are used in every round.
  - Sample 200 comparisons per round, round-robin over the non-empty cells in random order, so sampling spans the scene.
  - Seed **20261216**. The smoke test used seed 7, with 3 comparisons per round.
- **Normalization reference.** 2,000 uniformly drawn finite edges per round.

## 5. Scores (lower = safer to merge)

- **A. Official cost:** A_e = c_e.
- **Probe settings shared by B and C** (`probe.py`):
  - Directions V = {+x, −x, +y, −y, +z, −z} (world axes). Grid 16×16, orthographic.
  - The grid is placed once per pair and direction: the square covering the union of the projected 3σ footprints (per-axis ±3√Σ₂) of i, j and m_e, enlarged by a fixed 10% margin.
  - The before and after images are never recentred or resized independently.
  - Because the grid scales with the pair's own footprint, **both scores measure damage relative to the local footprint (scale-free), not in physical units.**
- **Compositing:**
  - Per splat and pixel, α = min(0.99, o·exp(−q/2)), where q uses the projected covariance plus a 0.3 px² low-pass; α < 1/255 is set to 0. These are the 3DGS conventions.
  - Depth order is front first along v (ascending v·μ, stable sort).
  - Composite front to back over transparent: a = Σ T_kα_k and C = Σ T_kα_kc_k, so opacity is applied exactly once.
  - c = max(SH₃(v) + 0.5, 0) uses the 3DGS eval_sh basis with view direction v, the same clamping as the renderer. It matches the official `eval_sh` to 1e-16.
- **Before and after:** before = {i, j}; after = {m_e} alone. No context splats.
- **Gradient operator ∇:** forward differences along both grid axes, flattened together. The same operator is used in every arm.
- **Valid pixels:** all grid pixels.
- **C (merge damage):** C_e = mean_v [ MAE(a⁻, a⁺)/n_a + λ·MAE(∇C⁻, ∇C⁺)/n_C ], with MAE averaged over pixels (and channels).
- **B (existing detail):** B_e = mean_v [ mean|∇a⁻|/n_∇a + λ·mean|∇C⁻|/n_∇C ], computed on the same grid as C.
- **Normalization:**
  - Each of the four raw terms is divided by its median over the round's 2,000-edge reference sample.
  - The two terms within each score get equal weight, **λ = 1**.
  - Smoke-test medians (20 edges, informational only) were about n_a ≈ 0.017–0.034 and n_C ≈ 0.006–0.014.
- Only splat parameters are used. No camera or photo enters A, B or C.
- **Runtime:** about 13 ms per pair for B and C together (one call, float64, GPU, Python loop). The official cost takes about 1.4 µs per edge on CPU.

## 6. Numerical checks (`diag.py checks`, all pass; `amp/bicycle/checks.json`)

| check | result |
|---|---|
| SH colour vs official `eval_sh` | max diff 1.1e-16 |
| hand-calculated two-layer pixel (a = a₁ + (1−a₁)a₂, C = a₁c₁ + (1−a₁)a₂c₂) | max diff 1.1e-16 |
| identical before/after images (both same-image and same-set paths) | C = 0 exactly |
| dark pair (colour 0) 12σ apart, official merge fills the gap | opacity term 0.034, colour term exactly 0 |
| colour boundary at constant opacity | opacity term exactly 0, colour-gradient term 0.0127 |
| swap input order with depth order preserved (6 real pairs) | identical terms (max diff 0) |

Colour-boundary details:
- **Deviation:** the after image is the same two splats recoloured to their average colour.
- The official merge of a red/green pair (1σ apart) cannot keep opacity constant. Two composited layers and one Gaussian with opacity α₁ + α₂ − α₁α₂ differ in their tails. That case was therefore recorded for information only: opacity term 0.049, colour term 0.0141, compared with 0.0062 for the same pair in uniform colour.

Equal-depth ties are broken by input order (stable sort). This is the only way swapping can change a score.

**32×32 repeat:** after the run, the first 40 scored early-round comparisons are rescored at 32×32. The report gives the Spearman correlation of C (each resolution normalized by its own medians over those 80 candidates) and pair-order agreement. "Stable" means both are ≥ 0.9. This is descriptive and not part of the rule.

## 7. Measured damage (independent of the scorer)

- **Development cameras Q:** the 4 nearest training cameras (by camera-centre distance) whose frustum contains the shared splat x (view depth > 0.2, inside the image).
  - The same Q is used for both members of a comparison.
  - Comparisons with no such camera are dropped and counted.
  - Held-out test views are never used.
- **Renders:**
  - I_q = R_q(G) and I_{q,e} = R_q(G_e) use the official rasterizer (SH degree 3, black background, no antialiasing, output clamped to [0, 1]) on the full round snapshot, with all surrounding splats present.
  - G_e is built by setting the opacity of i and j to 0 (α < 1/255 is skipped by the rasterizer) and filling one spare slot with m_e.
  - The whole snapshot buffer is restored before every intervention.
  - The smoke test showed explicit-G_e renders (N − 1 splats) and buffer renders to be bitwise identical (max pixel diff 0, 6 cases), and the restored render equal to the original.
  - Images are full resolution; there is no cropping.
- **Primary target:** D_e = mean_q ‖I_{q,e} − I_q‖₁ / (3·H_q·W_q).
- **Secondary target:** gradient-image damage, mean over cameras of mean |∇I_{q,e} − ∇I_q| (same forward-difference operator).
- D_e measures change from the current model's render. Held-out photo quality is a later prompt.

## 8. Analysis and decision rule (`report.py`)

- **Correctness.** For a comparison (e, f), predictor S is correct when (S_e − S_f)(D_e − D_f) > 0. A predicted tie S_e = S_f gets half credit.
- **Floor.** |D_e − D_f| < 1/(255·3HW), one 8-bit step in one pixel channel (1.29e-9 for bicycle), counts as indistinguishable.
  - These comparisons are excluded from the primary accuracies and counted.
  - Accuracy with them as half credit is also reported.
- **Reported:**
  - pooled and per-round accuracy of A, B and C;
  - the opacity-only and colour-only C components;
  - paired differences C − A and C − B;
  - the same on the gradient target;
  - scorer runtime and the 32×32 stability.
- **Uncertainty.**
  - Cluster bootstrap over spatial cells: all comparisons in a cell, across rounds, form one cluster; 2,000 resamples, seed 99, 95% percentile CIs.
  - Comparisons sharing splats or cameras sit in the same neighbourhood and so in the same cluster; they are not treated as independent.
- **Decision on the primary target, all rounds pooled, above-floor comparisons:**
  - **INCONCLUSIVE** if fewer than 150 above-floor comparisons.
  - **ADVANCE** if the 95% CI lower bounds of both (C − A) and (C − B) are > 0, AND C's point accuracy exceeds both A and B in at least 2 of the 3 rounds.
  - **CLOSE** otherwise, if the 95% CI upper bound of (C − A) or of (C − B) is < 0.05 (an advantage of 5 points over either control is ruled out).
  - **INCONCLUSIVE** otherwise.
- The pilot stops after reporting; there is no full adaptive pipeline yet.

## Deviations

1. **Probe definition superseded.** The earlier draft (context splats, fixed window 3·max scale of m_e, colour MAE without gradients) was superseded by the user's exact A/B/C specification before any score was compared with damage. The earlier definition was never run.
2. **Colour-boundary check:** see section 6.
3. **Normalisers.** Computed from a uniform reference sample of the round, not from the compared candidates. They are fixed per round, so A/B/C rankings within a round do not depend on the sampled comparisons.

## Amendments

**A1 (2026-12-17, during the diagnostic run, before any accuracy was computed; reporting only).** At the user's request the report adds:
- per-round 95% intervals for A, B, C, C − A and C − B, using the same cluster bootstrap restricted to each round's comparisons;
- an explicit record that both members of every comparison were rendered with the same camera list.

The decision rule in section 8 is unchanged.

## 9. Full-scene comparison (Prompt 3), frozen 2026-12-17 before any full-scene encode or score

**Gate history.** Prompt 1 asked for a full-scene gate to be committed, but none was: sections 1–8 cover only the ranking diagnostic. The gate below is the first full-scene rule. It is committed before any full-scene model is encoded or scored.

### Arms
All arms run at the Stage 1 10% target on bicycle, garden and room, with the bicycle settings unchanged:
- **A (official):** the unmodified official greedy on cost.
- **B (sharpness-only):** key (bin, B_e, c_e, edge ID).
- **C (frozen full damage score):** key (bin, C_e, c_e, edge ID). This is the primary arm.
- **Calpha (secondary ablation):** key (bin, opacity-change term MAE(a⁻, a⁺), c_e, edge ID).

Shared settings for B, C and Calpha:
- The key is a lexicographic sort key, not a closeness comparator.
- Bins are the frozen h = 1e-3 CDF bins; ordering between bins is unchanged.
- **Normalisers:** per round, the medians of the four raw terms over a fixed uniform sample of 2,000 finite edges, drawn with numpy default_rng(20261216 + round).
- **Selection and merge:** the official `greedy_pairs_from_edges` with cap P = min(N − K, ⌊0.5·N0⌋), then the official `merge_pairs`. Each accepted merge consumes two live splats and emits one. The final count is exactly K: 613,195 / 583,478 / 159,338.
- **Not used:** colour refitting, quantization changes, post-merge optimization and context splats.

### Batched scoring (`bprobe.py`, `pipe.py`)
- **Batched scorer.** The batched implementation of the frozen terms matches the scalar `probe.terms` to max abs 2.8e-17 on 300 random edges.
- **Contested edges.** Only contested edges get scored keys, plus every accepted edge:
  - A contested edge shares a splat with another edge of the same bin.
  - This is exact. A greedy matching's accepted set depends only on the relative order of edges that share a splat, and bins fix every cross-bin order.
  - Accepted edges are scored so that the official greedy emits them in the reference order. That order sets merge_pairs' storage order and the first P under the cap.
- **Reference equivalence (`equiv.py`).** Tested on a 20,000-splat bicycle crop, 3 rounds to 10%, for arms C, B and Calpha at h = 1e-3 and at a 10× wider stress width.
  - The optimized pipeline selects identical pairs in every round and writes byte-identical PLYs to a reference that scores every edge.
  - Changed merges in this test: 2–19% per round, so it includes conflicts that arise after earlier choices change and the capped final round.
  - Found and fixed during this check, before any full-scene run: scoring only contested edges gave the right round-0 set but a different emission order. That permuted the next round's splat indices, and therefore its edge IDs and tie-breaks.

### Encoder reporting
Per arm and scene:
- wall time, both end to end and excluding the bookkeeping official greedy run used for the changed-merge fraction;
- scoring and greedy time;
- peak RSS and peak GPU memory;
- hardware and load average.

Changed merges per round: the fraction of the arm's accepted pairs not selected by the official greedy on the same snapshot. Raw pair IDs are compared only within one snapshot, never across rounds or arms.

### File checks (each PLY reloaded independently)
- count = K;
- vertex property names, order and types identical to the official file, all float32;
- actual bytes equal to the official file's;
- all values finite;
- the official arm's file must be byte-identical to Stage 1 A_0.1.

### Held-out evaluation
- **Views:** real held-out test photos (LLFF every-8th split), rendered with the official renderer as in Stage 1.
- **Metrics:** PSNR and LPIPS-VGG per view, averaged per scene.
- **Edge masks:** defined once per test photo from the photo only.
  - Luminance Y = 0.299R + 0.587G + 0.114B at evaluation resolution.
  - 3×3 Sobel magnitude with replicate padding.
  - E = pixels at or above that photo's 90th percentile of magnitude.
  - Saved with sha256; the identical masks are used for every arm.
- **Edge and off-edge error:**
  - MAE_E = Σ E_p‖Î_p − I_p‖₁ / (3 Σ E_p);
  - MAE_¬E is the same over 1 − E;
  - both averaged over views.
- **Sign conventions:**
  - ΔLPIPS = LPIPS_arm − LPIPS_ref; negative favours the arm.
  - ΔPSNR = PSNR_arm − PSNR_ref; **positive** favours the arm.
- **Reported:**
  - C − A (primary), C − B, Calpha − A and B − A;
  - per scene, with garden and room separately (bicycle supplied the diagnostic);
  - edge and off-edge MAE.

### Figures (`fig_full.py`, rule fixed now)
**Splat retention.** A 2D histogram of final splat centres in the plane of the two leading principal axes of the training camera centres, 128 bins over the 1st–99th percentiles, showing count(C) − count(A):
- positive: C retained more splats there;
- negative: extra merges paid for them.

**Crops (128×128 windows, stride 32, on held-out views), each showing photo, A, B and C:**
- **Failure case:** the window over all test views with the largest mean(err_C − err_A), where err is the per-pixel channel-mean |Î − I|.
- **Smooth region:** the window with the lowest edge-mask density in the view with median ΔLPIPS(C − A). Ties go to the first window in raster order.
- **Success case:** the window with the smallest mean(err_C − err_A).

### Decision rule (primary: ΔL = LPIPS_C − LPIPS_A; mean ΔL over the 3 scenes)
- **PASS** if all of the following hold:
  - mean ΔL < 0;
  - ΔL < 0 on garden and on room individually;
  - mean ΔLPIPS(C − B) < 0;
  - mean ΔPSNR(C − A) ≥ −0.05 dB (no PSNR collapse);
  - exact two-sided sign test on per-view ΔLPIPS(C − A), pooled over the garden and room test views (24 + 39), gives p < 0.05 with the majority favouring C.
- **FAIL** if mean ΔL ≥ 0, or if ΔL ≥ 0 on both garden and room.
- **INCONCLUSIVE** otherwise.

Calpha and B − A are secondary and do not enter the rule. Reserved scenes are not used. The pilot stops after this report.

### Deviation D-full-1 (after the full-scene run; no score changed)
`eval_full.check_file` compared plyfile's property dtype against the string `'float'`, but plyfile reports `'f4'`, so
`all_float32` came out False for every file, including the unmodified official arm. Every property is `<f4`; size =
62 × 4 × N + 1,531-byte header in all 12 files. The check was corrected to accept `'f4'`, and `recheck.py` recomputed only the
check fields (sha asserted unchanged). LPIPS, PSNR and MAE values were not recomputed or changed. The decision rule did not involve this field.
