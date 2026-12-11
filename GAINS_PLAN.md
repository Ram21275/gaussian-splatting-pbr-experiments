# Observability-guided normal and material analysis using GAINS

**Active plan since 2026-12-10.** Replaces `Meeting_Experiment_Agent_Prompt.md` and `experiments/meeting/EXP0*.md` (all marked deprecated).
Phases are supplied one at a time; only phases listed here are in scope.

## Objective
Reproduce GAINS (ECCV 2026) and investigate whether coupled perturbations of surface normals and PBR material parameters can preserve observed-view appearance while producing significantly different results under unseen illumination. The aim is to establish whether observability-guided refinement is feasible for sparse-view Gaussian inverse rendering.

- Paper: https://arxiv.org/html/2512.09925v2
- Code: https://github.com/patrickbail/gains (used at commit `d75b5af`)
- Hardware: RTX 6000 Ada, 48 GB
- Everything heavy: `/media/kavinder/hdd3/RAM/gaussian-splatting` (`source gains_env.sh` there sets all caches)

## Phase status
| Phase | Scope | Status |
|---|---|---|
| 1 | Baseline reproduction | complete (relighting matches the paper after the Phase 5 orientation fix; roughness below paper) |
| 2 | Rendering sensitivity: patch parameterisation in the GAINS renderer | complete |
| 3 | Local rendering Jacobian and SVD | complete |
| 4 | Perturbation strategies under captured and unseen light | complete |
| 4 audit | Corrected masks, solved radius, per-object and leave-one-out ratios | complete; Phase 4 verdict unchanged |
| 5 | Relighting-aware directions and correction oracle ([protocol](experiments/PHASE5_PROTOCOL.md)) | complete: little to gain, refiner not started |
| 6+ | To be provided | not started |

## Phase 1: baseline reproduction

### Requested
1. Set up GAINS from its official implementation and recommended dependencies.
2. Synthetic4Relight, official eight-view configuration, starting with one object with glossy or mixed materials.
3. Complete geometry estimation (Stage I) and material estimation (Stage II).
4. Save the reconstructed Gaussian checkpoint for later phases.
5. Record NVS PSNR/SSIM/LPIPS, relighting PSNR/SSIM/LPIPS, albedo and roughness errors, normal angular error where ground truth exists, runtime, peak GPU memory and Gaussian count.
6. Compare with the numbers reported in the paper.

### Official configuration (read from the code, not changed)
`train.py --initial 1 -r 1 --full_sparse 1 --sparse 8 --scope 20 70 --srgb`, seed 0.
23,000 iterations: Stage I to 16,000, Stage II after that with geometry frozen. SDS from 10,000 in Stage I, multi-illumination SDS from 19,000 in Stage II. Densification is capped at 500k Gaussians.
Evaluation: `render.py --eval --srgb --skip_train --align_albedo --align_relighting --test_relight envmaps/syn4r`, lighting `envmap6` and `envmap12`.

### Paper targets (Table 1, 8 views, **mean over the 4 scenes**)
| | PSNR | SSIM | LPIPS |
|---|---|---|---|
| Novel view | 29.32 | 0.94 | 0.08 |
| Albedo | 22.34 | 0.91 | 0.10 |
| Relighting | 28.16 | 0.93 | 0.09 |

Roughness MSE 0.04. Runtime about 1h20m on an RTX A4500. The paper gives **no per-scene numbers**, so a one-object result cannot be judged against it directly; the like-for-like comparison needs all four scenes.

### Metric caveats found in the official code
- Albedo and relighting are scaled per RGB channel by the **median ground-truth/prediction ratio over all test pixels** before scoring. The paper's text describes a least-squares scale instead. Unaligned scores will be reported beside the official ones.
- Image metrics cover the whole frame, background included.
- The official code has no normal metric for Synthetic4Relight.

### Priors
| Prior | Used in | Source |
|---|---|---|
| Depth, normals | Stage I | Marigold v1-1 |
| Albedo | Stage II | Teamwork (heterogeneous SD3) |
| Segmentation | Stage II | SAM ViT-H, CLIP, DINOv2 |
| SDS | both | `Manojb/stable-diffusion-2-1-base` (default in the code) |

### Log
- 2026-12-10: Teamwork needs `stabilityai/stable-diffusion-3-medium-diffusers` (licence-gated). Access confirmed with the token in the untracked `.env`.
- 2026-12-10: First object is **hotdog** (plate roughness ~0.12, buns ~0.78). Views 020, 030, 040, 050, 059, 069, 079, 089.
- 2026-12-10: Synthetic4Relight has no ground-truth normals, so normal angular error is **not measurable** here. Shiny Blender has a paper reference (MAE 11.64).
- 2026-12-10: Marigold priors use v1-1 models, default steps, no ensembling, sRGB-encoded input with background. GAINS does not state its settings, so this is an assumption.
- 2026-12-10: Teamwork priors come from the official script, limited to the 8 views, seed 0. On hotdog the plate colour varies between views and gains a ring that is absent from the ground truth. Left unedited.
- 2026-12-10: GPU is shared with unrelated jobs (user's decision), so runtime is not comparable with the paper.
- 2026-12-10: Environment fixes outside the GAINS source: linked `libcuda.so` into the env for the renderutils plugin; omitted the unimported packages `backend` and `dearpygui`. GAINS source is unmodified.
- 2026-12-11: hotdog attempt 1 **crashed** at iteration ~12,950 of 23,000 (13 min): segmentation fault inside `libcuda.so.595.112.07`, not out of memory. Kept as `outputs/gains/hotdog_crash1`. Attempt 2 uses identical settings and seed, with Python fault tracing and extra checkpoints.
- 2026-12-11: hotdog attempt 2 completed.
- 2026-12-11: **The crash is recurrent.** Across the first two attempts at each scene, 5 of 8 died with a segmentation fault, all between iterations 12,560 and 13,970 (Stage I with SDS on), at different Python lines. hotdog, chair and jugs completed on attempt 2; air_baloons failed both times and completed on attempt 3 (`gains_exp/retry_scene.sh`, identical settings, GPU otherwise idle). In total 5 of 9 full attempts crashed. Cause unknown; the one kernel record is inside `libcuda.so.595.112.07`. Failed attempts are kept as `*_crashN`.

### Results: hotdog (seed 0, iteration 23,000, official scoring)
| | PSNR | SSIM | LPIPS | PSNR without ground-truth scaling |
|---|---|---|---|---|
| Novel view | 28.53 | 0.934 | 0.096 | n/a |
| Albedo | 22.35 | 0.913 | 0.132 | 19.77 |
| Relighting (mean of 2 lights) | 25.36 | 0.912 | 0.105 | 24.48 |

Roughness MSE 0.059. Normal error not measurable. 47,411 Gaussians; training 54 min on a shared GPU; peak 14.9 GB.
Checkpoint: `/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/syn4r/hotdog/chkpnt23000.pth` (end of Stage I: `chkpnt16000.pth`).

**Roughness collapsed.** 5th to 95th percentile of learned roughness is 0.0007 to 0.003; ground truth is ~0.12 (plate) and ~0.78 (buns). Reference MSEs on every 5th test view: predicting zero 0.056, best single constant on the object 0.025. Suspected cause (untested): the specular-bias term in `get_seg_intra_error` always rewards lower roughness, and the environment lookup is clamped below 0.08. This matters for later phases that perturb materials.

### Results: all four scenes (seed 0, iteration 23,000, official scoring)
Each cell is PSNR / SSIM / LPIPS. Relighting is the mean of envmap6 and envmap12.

| Scene | Novel view | Albedo | Relighting | Roughness MSE |
|---|---|---|---|---|
| hotdog | 28.53 / 0.934 / 0.096 | 22.35 / 0.913 / 0.132 | 25.36 / 0.912 / 0.105 | 0.059 |
| air_baloons | 28.02 / 0.934 / 0.106 | 18.82 / 0.895 / 0.141 | 25.07 / 0.900 / 0.131 | 0.033 |
| chair | 29.47 / 0.931 / 0.080 | 23.38 / 0.903 / 0.097 | 26.68 / 0.918 / 0.084 | 0.069 |
| jugs | 31.89 / 0.960 / 0.054 | 25.06 / 0.935 / 0.084 | 29.81 / 0.941 / 0.067 | 0.037 |
| **Mean (ours)** | **29.48 / 0.940 / 0.084** | **22.40 / 0.911 / 0.114** | **26.73 / 0.918 / 0.097** | **0.049** |
| Paper | 29.32 / 0.94 / 0.08 | 22.34 / 0.91 / 0.10 | 28.16 / 0.93 / 0.09 | 0.04 |

Without ground-truth scaling, mean albedo PSNR is 21.38 and mean relighting PSNR 25.94. On air_baloons the official scaling lowers albedo PSNR (20.12 to 18.82).

| Scene | Training (min) | Peak GPU (GB) | Gaussians | GPU shared |
|---|---|---|---|---|
| hotdog | 54 | 14.9 | 47,411 | yes |
| air_baloons | 36 | 14.9 | 41,165 | no |
| chair | 52 | 14.9 | 59,200 | yes |
| jugs | 36 | 14.9 | 37,990 | yes |

**Roughness collapsed in all four scenes** (`gains_exp/rough_stats.py`; baselines use every 5th test view, full frame).

| Scene | Learned median | True median | MSE (ours) | MSE predicting 0 | MSE best constant |
|---|---|---|---|---|---|
| hotdog | 0.002 | 0.118 | 0.059 | 0.056 | 0.025 |
| air_baloons | 0.002 | 0.298 | 0.033 | 0.027 | 0.001 |
| chair | 0.003 | 0.498 | 0.069 | 0.067 | 0.007 |
| jugs | 0.013 | 0.498 | 0.037 | 0.041 | 0.001 |
| Mean | | | 0.049 | 0.048 | 0.008 |

**Reading.** Novel view and albedo PSNR and SSIM match the paper. Relighting PSNR is 1.43 dB lower and roughness MSE is higher. One seed, so run-to-run spread is unknown. Candidate causes, none tested: our Marigold settings (unstated in the paper), the Teamwork sampling, or a difference between the released code and the paper's version.

Comparison sheet: `/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains/phase1_sheet.png` (test view 040; columns: GT image, render, GT albedo, albedo without scaling, two blank, GT roughness, roughness, normals, reflection strength). Final checkpoints: `outputs/gains/syn4r/<scene>/chkpnt23000.pth`; end of Stage I: `chkpnt16000.pth`.

air_baloons albedo: the cream balloons come out partly green. The Teamwork priors disagree between views (cream, gold, grey, brown) but contain no green, so the cast arises during optimisation, not directly from the prior. Not investigated further.

## Phases 2 and 3: patch perturbation and local Jacobian
Design and decision rules written 2026-12-11, **before any Jacobian was computed**.

**Renderer.** The official `render_pbr` source is loaded and patched in memory (`gains_exp/sens.py`); the GAINS clone stays unmodified. Each patched line must match exactly once or the script stops. The independent shading-normal offset is carried by the 8-channel feature blend's `normals` slot, which official code rasterises but never uses, and is added to the normal map before shading. Geometry, opacity, depth, alpha, cameras and fitted light are untouched.

**Parameters.** s = (n1, n2, albedo R, G, B, roughness, metallic), one 7-vector shared by all Gaussians in a patch. GAINS calls metallic `refl_strength`.
- One unit = **0.1 rad (5.7 deg)** of normal rotation, or **0.1** in linear albedo, roughness or metallic. Same units for every patch and scene.
- Normals: rigid rotation of the patch's Gaussian normals about an axis in the tangent plane of the patch's mean normal, so each stays unit length. Materials are clamped to [0, 1].

**Patches.** Gaussians within a radius of a seed, with normals within 45 deg of it, covering at least 100 pixels in at least 2 of the 8 captured views. Region label from ground-truth roughness (used only for labelling, never for directions): glossy <= 0.35, semi 0.35 to 0.7, diffuse >= 0.7, mixed = at least 20% of Gaussians on each side of a gap over 0.3.

**Operating points.** (A) trained materials. (B) trained except roughness set to 0.3 for the whole object. B exists because trained roughness sits under the 0.08 clamp of the environment lookup, which could make roughness look unobservable for a purely software reason. B is not a fitted solution.

**Jacobian.** Autodiff, sRGB output as used in the training loss, all 8 captured views, fitted light. Scaled so a singular value is the RMS image change over the patch per unit step. Checked against reverse autodiff through the whole renderer and central finite differences.

**Decision rule for the weakest direction v7**
- *Single parameter*: one of {normal plane, albedo, roughness, metallic} holds >= 90% of squared weight.
- *Material only*: normals hold < 10%, no block >= 90%.
- *Normal and material*: normals hold 10 to 90%. It counts as **genuine compensation** only if the two image changes cancel: |Jv| <= 0.5 sqrt(|J_N v_N|^2 + |J_M v_M|^2). Otherwise both are merely weak together.
- If sigma6/sigma7 < 1.5, v7 alone is not well defined; this is reported.
- Also reported because it does not depend on the unit choice: the smallest principal angle between the normal and material column spaces. And v7 with roughness held fixed, and under alternative units.

### Phase 2 results (2026-12-11)
- **Zero perturbation reproduces the official renderer exactly**: maximum difference 0.0 on 8 output maps, all 8 captured views, all 4 scenes.
- A one-unit normal step changes the image only; alpha, depth, geometric normals, albedo and roughness maps change by 0.0.
- 54 patches: hotdog 18 (6 diffuse, 6 glossy, 6 mixed), air_baloons 12 (6 glossy, 6 semi), chair 18 (6 diffuse, 6 semi, 6 mixed), jugs 6 (semi). Overlay: `outputs/gains/phase23/patches_all.png` (red glossy, blue diffuse, yellow semi, green mixed).

### Phase 3 results
**Derivative checks.** Reverse autodiff through Gaussians and rasteriser agrees to ~1e-6 relative (36 patch/operating-point cases). One-sided finite differences (0.002 unit) have median column cosine >= 0.996 for everything except roughness at point A (0.55), whose signal is essentially zero. Central differences halve the metallic column because metallic sits at its lower bound of 0.

| | Trained (A) | Roughness 0.15* | Roughness 0.3 (B) | Roughness 0.5* |
|---|---|---|---|---|
| v7 is roughness alone | 53 | 19 | 5 | 5 |
| v7 is metallic alone | 0 | 23 | 26 | 25 |
| v7 is a material-only mix | 1 | 12 | 17 | 7 |
| v7 is normals alone | 0 | 0 | 0 | 2 |
| v7 mixes normal and material, no cancellation | 0 | 0 | 4 | 9 |
| **v7 is genuine normal-material compensation** | **0** | **0** | **2** | **6** |
| Genuine in any of v5 to v7 | 0 | 0 | 4 | 18 |
| cos(normal, material) median / max | 0.18 / 0.64 | 0.31 / 0.77 | 0.65 / 0.95 | 0.79 / 0.97 |
| Patches where materials can hide >= 50% of the most maskable tilt | 0 | 0 | 5 | 19 |

Counts out of 54. *Exploratory: added after seeing A and B.

- **At the trained solution the weakest direction is roughness alone, not a coupled one.** A one-unit step along v7 changes the patch by 0.0007 RMS (median); 53 of 54 are below one 8-bit level. With roughness held fixed, the weakest direction is metallic (49 of 54; the other 5 are material mixes). This holds under all five alternative unit choices (at least 50 of 54 roughness alone).
- Cause of the zero roughness signal: trained roughness is below the 0.08 clamp in `EnvLight.get_mip`, so only the BRDF table still depends on it. At roughness 0.3 the column is 0.005 per unit.
- **Coupling grows with roughness.** Rougher shading blurs the light, so a tilt looks more like a smooth brightness change that materials can imitate.
- At B, v7 is often not unique (sigma6/sigma7 < 1.5 in 21 of 54) and its class changes with units: halving the normal unit raises normal-material mixes from 6 to 19. The principal-angle rows do not depend on units.
- All v7 steps at A and B are below the existing fit error (RMS 0.034 to 0.036).

**Limits.** B and the starred columns are not fitted solutions. One shift is shared per patch, with light and geometry fixed. At A the normal derivative is valid only for very small tilts: a full 5.7 deg step gives about 0.3 of the linear prediction, because the trained surface is mirror-like. Relighting has not been tested.

Code: `gains_exp/{sens.py,sens_analyze.py,sens_extra.py,run_sens.sh}`. Data: `outputs/gains/phase23/` on hdd3 (7x7 JtJ per patch, patches, overlays).

## Phase 4: perturbation experiments
Written 2026-12-11, **before any Phase 4 result was computed**. Same 54 patches as Phase 3.

**Radius.** 0.05, 0.10 and 0.20 are physical: radians of tilt, or absolute change in a [0, 1] material value (0.5, 1 and 2 of the Phase 3 units). The mixing between normal and material coordinates is unchanged from Phase 3. Values are clamped to [0, 1], so a requested step can be partly or fully blocked; the realised fraction is reported.

**Strategies**
| ID | Direction |
|---|---|
| P0 | none (reference) |
| P1 | 16 random unit directions, averaged |
| P2 | the single parameter with the smallest Jacobian column |
| P3 | weakest direction within the 5 material parameters |
| P4 | weakest direction within the 2 normal parameters |
| P5 | weakest singular direction of the full 7-parameter Jacobian (v7) |
| P5j | *added*: weakest direction with half its squared length in normals and half in materials |

P5j is added because Phase 3 found v7 to be roughness alone at the trained solution, which would make P5, P3 and P2 the same direction and leave no truly joint perturbation in the test.

Directions use only the 8 captured views and the fitted light. They are recomputed in **linear RGB** to match this phase's error measure (Phase 3 used sRGB output).

**Lights.** Original: fitted light. Unseen (6): `envmap6`, `envmap12`, `sunset_000`, and Poly Haven `studio_small_08`, `kloofendal_48d_partly_cloudy_puresky`, `brown_photostudio_02`. The other 7 maps shipped with GAINS are excluded because its material stage trained with them. All go through the official loader, which clips light at 1; no exposure adjustment.

**Views.** 8 captured; 16 held-out test cameras, evenly spaced.

**Errors.** RMS change in linear RGB against P0. *Local*: pixels where the patch has over half the blend weight. *Full image*: all foreground pixels (P0 alpha > 0.5) in the view set. Masks come from P0 and are identical for all strategies.

**Matched budgets.** Each signed direction is swept over radii 0.0125 to 0.4; the relighting error is read by interpolation where the local captured-view error first reaches the budget. Budgets 0.002, **0.005 (primary)** and 0.01. Directions that never reach a budget are counted, not dropped silently. Signs that reach it are averaged.

**Primary comparison.** Relighting error (captured views, mean over the 6 unseen lights) at budget 0.005, as a per-patch ratio. The joint direction is said to give greater relighting variation only if the median ratio against **each** of P1, P3 and P4 is above 1.1, the 95% bootstrap interval over patches excludes 1, and the median is above 1 in at least 3 of 4 scenes. P5 and P5j are judged separately.

**Operating points.** Trained model (primary). Roughness set to 0.3 and 0.5 (secondary, hypothetical: not fitted solutions).

### Phase 4 results (2026-12-11)
The perturbed shading calls the official GAINS functions on patch pixels only; it matches the full renderer to 1.4e-6.

**Fixed radius.** Local RMS change in linear RGB x1000, trained model: captured light / mean of 6 unseen lights, 8 captured views, median over 54 patches.

| Strategy | Sign | 0.05 | 0.10 | 0.20 | Share of requested step realised (0.10) |
|---|---|---|---|---|---|
| P1 random | + | 12.63 / 10.33 | 23.09 / 18.85 | 43.03 / 34.88 | 0.87 |
| P1 random | - | 12.61 / 10.39 | 22.82 / 18.67 | 42.86 / 34.33 | 0.87 |
| P2, P3, P5 (same direction: roughness) | + | 0.01 / 0.01 | 0.46 / 0.30 | 3.1 / 3.1 | 1.00 |
| P2, P3, P5 | - | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.02 (blocked at 0) |
| P4 normal only | + | 5.79 / 8.03 | 8.74 / 12.48 | 14.05 / 20.06 | 1.00 |
| P4 normal only | - | 5.91 / 7.68 | 8.43 / 12.20 | 12.97 / 21.20 | 1.00 |
| P5j forced joint | + | 4.26 / 6.27 | 6.57 / 9.94 | 9.36 / 15.57 | 1.00 |
| P5j forced joint | - | 4.65 / 6.22 | 6.87 / 10.24 | 10.32 / 16.18 | 0.74 |

**Held-out views and full image.** Trained model, radius 0.10, mean of both signs, RMS x1000, captured light / unseen lights.

| Strategy | Captured views, local | Held-out views, local | Captured views, full image | Held-out views, full image |
|---|---|---|---|---|
| P1 | 23.5 / 18.9 | 24.0 / 18.7 | 1.49 / 1.32 | 1.67 / 1.38 |
| P2, P3, P5 | 0.23 / 0.15 | 0.30 / 0.17 | 0.017 / 0.010 | 0.021 / 0.011 |
| P4 | 8.9 / 12.5 | 12.2 / 14.9 | 0.53 / 0.89 | 0.81 / 1.07 |
| P5j | 7.1 / 9.9 | 9.2 / 11.4 | 0.42 / 0.68 | 0.61 / 0.86 |

**Matched budget (primary test).** Relighting change x1000 on captured views when the captured-light change is 0.005 (5.0 on this scale). In brackets: patches with at least one sign reaching the budget within radius 0.4.

| Strategy | Trained | Roughness 0.3 | Roughness 0.5 |
|---|---|---|---|
| P1 random | 4.52 (54) | 3.83 (54) | 3.65 (54) |
| P2 single parameter | 5.06 (44) | 6.00 (50) | 7.85 (51) |
| P3 material only | 5.12 (43) | 5.51 (49) | 4.63 (48) |
| **P4 normal only** | 7.50 (54) | 9.13 (54) | **9.82** (51) |
| P5 joint singular direction | 5.12 (43) | 6.99 (50) | 7.29 (49) |
| P5j forced joint | **8.14** (54) | **9.81** (53) | 7.44 (51) |

Per-patch ratios of relighting change at that budget, median [95% interval]. Strategies reach the budget on different patches, so use these ratios, not the table above, to compare.

| Ratio | Trained | Roughness 0.3 | Roughness 0.5 |
|---|---|---|---|
| P5 / P1 | 1.19 [1.02, 1.39] | 1.63 [1.36, 2.16] | 1.89 [1.45, 2.36] |
| P5 / P3 | 1.00 (same direction) | 1.06 [1.04, 1.12] | 1.31 [1.09, 1.62] |
| **P5 / P4** | **0.74 [0.59, 0.78]** | **0.75 [0.65, 0.84]** | **0.77 [0.57, 0.87]** |
| P5j / P1 | 1.66 [1.55, 1.81] | 2.61 [2.17, 2.72] | 2.00 [1.84, 2.40] |
| P5j / P3 | 1.49 [1.32, 1.81] | 1.72 [1.53, 1.84] | 1.62 [1.48, 1.76] |
| **P5j / P4** | **1.03 [1.02, 1.05]** | **1.10 [0.96, 1.21]** | **0.86 [0.74, 0.97]** |

**Verdict under the pre-set rule: the joint direction does not give greater relighting variation.** P5 and P5j both fail, because neither beats normal-only perturbation (P4) by the required margin at any operating point.

- **At the trained solution P5 is not joint.** It equals the material-only direction in all 54 patches (roughness). It is hidden in the captured views, but nearly as hidden under new light, so it is a harmless direction.
- **Normals drive the relighting change.** For the same change in captured views, normal-only changes relighting about 1.5 times (trained) to 2 times (roughness 0.5) as much as the captured views. Adding a compensating material change gains 3% at the trained solution.
- **Closest to a pass:** at roughness 0.3 and the smaller budget 0.002, P5j beats P1, P3 and P4 (P5j/P4 = 1.11 [1.05, 1.20]). This is not the primary budget, and 0.005 and 0.01 do not confirm it.

**Limits**
- P5 minimises the captured-view change per unit of parameter. It was never designed to maximise the relighting change, so this does not prove that no harmful joint direction exists. Finding the worst case needs the unseen-light Jacobian.
- P2, P3 and P5 reach the primary budget in only 43 to 44 of 54 patches at the trained solution, and only with positive roughness steps.
- One shift per patch, one seed, light and geometry fixed. Roughness 0.3 and 0.5 are not fitted solutions. The official loader clips light at 1, which weakens bright highlights.

Code: `gains_exp/{perturb.py,perturb_analyze.py}`. Full tables for every budget, light and region class: `results/gains/phase4_analysis.txt`. Every measurement: `outputs/gains/phase4/phase4_long.csv` on hdd3.

## Phase 4 audit and Phase 5
Protocol and amendment: [experiments/PHASE5_PROTOCOL.md](experiments/PHASE5_PROTOCOL.md). Results: the Phase 4 audit and Phase 5 sections of [experiment_results.md](experiment_results.md).

- Audit: two mask errors confirmed and corrected; the Phase 4 verdict stands.
- Phase 5 decision under the frozen rule: **little to gain**. The seven-coordinate oracle gains -0.3% under held-out light, against a 5% line. The learned refiner is not started.
- Found on the way: official relighting scoring turns the light 90 degrees away from the reference images. Corrected, Phase 1 relighting is 28.26 dB (paper 28.16).
- Suggested next: separate the remaining relighting error into normals, shadows and interreflections, and light model.

## Phases 6 and 7
Protocols: [Phase 6](experiments/PHASE6_PROTOCOL.md), [Phase 7](experiments/PHASE7_PROTOCOL.md). Results: [experiment_results.md](experiment_results.md).

- Phase 6: normals are a small part of the relighting error; materials and light encoding dominate together, and shadows matter once those are right. Hotdog is not interpretable.
- Phase 7 decision under the frozen rule: **closed**. The full oracle gains 1.5% under a third light against a 5% line, and two lights are no better than one.
- The learned refiner is not started.
