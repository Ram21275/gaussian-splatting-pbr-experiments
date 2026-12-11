# Experiment results and status

Last updated: 2026-12-11. Plans and decision rules are in the linked plan files; this file records status and results.

## Status

| Experiment | Question | Status | Outcome |
|---|---|---|---|
| [GAINS Phase 1](#gains-phase-1-baseline-reproduction) | Does official GAINS reproduce the paper on Synthetic4Relight, 8 views? | **Complete** | Partly reproduced: novel view and albedo match; relighting is 1.4 dB low as shipped, but matches (28.26 against 28.16 dB) once a light-orientation error is corrected (found in Phase 5); roughness collapses |
| [GAINS Phase 2](#gains-phase-2-rendering-sensitivity) | Can normals and materials be perturbed independently in the real renderer? | **Complete** | Yes; zero perturbation is identical to the official output |
| [GAINS Phase 3](#gains-phase-3-local-jacobian) | Are the least-observable directions coupled normal-material ones? | **Complete** | No at the trained solution (roughness alone, 53 of 54 patches); some coupling when roughness is set higher |
| [GAINS Phase 4](#gains-phase-4-perturbation-experiments) | Does the joint direction change relighting more than other directions, for the same change in captured views? | **Complete** | No: it fails the pre-set rule. Normal-only perturbation does as well or better |
| [GAINS Phase 4 audit](#gains-phase-4-audit) | Do mask errors or interpolation change the Phase 4 result? | **Complete** | No. Two mask errors confirmed and corrected; the verdict stands |
| [GAINS Phase 5](#gains-phase-5-relighting-aware-directions-and-correction-oracle) | Do relighting-aware joint corrections recover ground truth under held-out light? | **Complete** | No: even the seven-coordinate oracle gains nothing (-0.3%). Do not train a refiner yet; check lighting and geometry first |
| [GAINS Phase 6](#gains-phase-6-where-the-relighting-error-comes-from) | How much of the relighting error is normals, materials, light encoding, shadows? | **Complete**, hotdog not interpretable | Normals are a small part. Materials and light encoding dominate but are tied together; missing shadows matter once those are right |
| [GAINS Phase 7](#gains-phase-7-one-light-against-two) | Does a second observed light make a patch correction transfer to a third? | **Complete** | No: 1.5% gain against a 5% line, and no better than one light. **Patch-refinement experiment closed** |
| Learned refiner | | **Not started** | Closed by the Phase 7 decision |
| Roughness-collapse test (hotdog, without the suspected loss term) | Does that loss term cause the collapse? | **Proposed, not run** | Awaiting a decision |
| [Experiment 0](#experiment-0-shared-geometrypbr-representation) | Do frozen geometry and PBR features share a representation? | **Complete**, plan superseded | A shared code is sufficient; no evidence of a common embedding space |
| [Experiment 0B](#experiment-0b-learned-compatibility) | Can the two feature sets be mapped separately into compatible codes? | **Complete**, plan superseded | Not supported under the pre-registered rule |
| Experiment 0B-MV | The same question on ImageDream + IDArb features | **Never run**, superseded | Code and plan only; no results |
| [Experiments A and B](#experiments-a-and-b) | Single-flow Gaussian/PBR generation; stochastic interpolant refinement | **Stopped** after smoke tests, superseded | No scientific result |

Active plan: [GAINS_PLAN.md](GAINS_PLAN.md). GAINS data and checkpoints are under `/media/kavinder/hdd3/RAM/gaussian-splatting/outputs/gains`.

---

## GAINS Phase 1: baseline reproduction
**Status: complete (2026-12-11).** Official code at commit `d75b5af`, unmodified; official 8-view configuration; seed 0; 23,000 iterations; official scoring.

Each cell is PSNR / SSIM / LPIPS. Relighting is the mean of two environment maps.

| Scene | Novel view | Albedo | Relighting | Roughness MSE |
|---|---|---|---|---|
| hotdog | 28.53 / 0.934 / 0.096 | 22.35 / 0.913 / 0.132 | 25.36 / 0.912 / 0.105 | 0.059 |
| air_baloons | 28.02 / 0.934 / 0.106 | 18.82 / 0.895 / 0.141 | 25.07 / 0.900 / 0.131 | 0.033 |
| chair | 29.47 / 0.931 / 0.080 | 23.38 / 0.903 / 0.097 | 26.68 / 0.918 / 0.084 | 0.069 |
| jugs | 31.89 / 0.960 / 0.054 | 25.06 / 0.935 / 0.084 | 29.81 / 0.941 / 0.067 | 0.037 |
| **Mean (ours)** | **29.48 / 0.940 / 0.084** | **22.40 / 0.911 / 0.114** | **26.73 / 0.918 / 0.097** | **0.049** |
| Paper mean | 29.32 / 0.94 / 0.08 | 22.34 / 0.91 / 0.10 | 28.16 / 0.93 / 0.09 | 0.04 |

Official scoring rescales albedo and relighting to the ground truth. Without it, mean PSNR is 21.38 (albedo) and 25.94 (relighting).

| Scene | Training (min) | Peak GPU (GB) | Gaussians | Learned roughness, median | True roughness, median | MSE if roughness were 0 |
|---|---|---|---|---|---|---|
| hotdog | 54 | 14.9 | 47,411 | 0.002 | 0.118 | 0.056 |
| air_baloons | 36 | 14.9 | 41,165 | 0.002 | 0.298 | 0.027 |
| chair | 52 | 14.9 | 59,200 | 0.003 | 0.498 | 0.067 |
| jugs | 36 | 14.9 | 37,990 | 0.013 | 0.498 | 0.041 |

**Findings**
- Roughness falls to nearly zero during the material stage. The mean error (0.049) is no better than predicting zero everywhere (0.048).
- **Update (Phase 5):** the relighting gap is explained by a 90 degree light-orientation error in official scoring; corrected, the mean is 28.26 / 0.923 / 0.094. The table above is the original as-shipped score.
- Original note, now superseded: the relighting gap is unexplained. Untested candidates: our depth/normal prior settings (not stated in the paper), variation in the albedo priors, and differences between the released code and the paper's version.

**Open issues**
- 5 of 9 full training attempts crashed with a segmentation fault between iterations 12,560 and 13,970. Cause unknown. Every reported scene is a complete run from scratch.
- One seed, so run-to-run spread is unknown. Runtimes are not comparable with the paper because the GPU was shared for three scenes.
- Normal angular error could not be measured: the dataset has no ground-truth normals.

## GAINS Phase 2: rendering sensitivity
**Status: complete (2026-12-11).**

- **Parameters per patch (7):** two normal tilts, albedo RGB, roughness, metallic. One unit is 0.1 rad (5.7 deg) of tilt or 0.1 in a material value.
- **Patches (54):** 12 diffuse, 12 glossy, 18 semi-glossy, 12 mixed. Ground-truth roughness was used for these labels only.
- **Zero perturbation:** maximum difference from the official renderer is 0.0 on 8 output maps, all 8 captured views, all 4 scenes.
- **Independent shading normals:** a normal step changes the image but not opacity, depth, geometric normals, albedo or roughness (all 0.0).

## GAINS Phase 3: local Jacobian
**Status: complete (2026-12-11).** Captured views and fitted light only. Autodiff, checked against reverse autodiff through the whole renderer (agreement about 1e-6) and finite differences. Finite differences agree except for roughness at the trained values, where the signal is essentially zero.

v7 is the weakest direction. "Genuine" means the normal and material image changes cancel to at most half their combined size, a rule fixed before computing.

| Patches out of 54 | Trained | Roughness 0.15* | Roughness 0.3 | Roughness 0.5* |
|---|---|---|---|---|
| v7 is roughness alone | 53 | 19 | 5 | 5 |
| v7 is metallic alone | 0 | 23 | 26 | 25 |
| v7 is a material-only mix | 1 | 12 | 17 | 7 |
| v7 is normals alone | 0 | 0 | 0 | 2 |
| v7 mixes normal and material without cancelling | 0 | 0 | 4 | 9 |
| **v7 is genuine normal-material compensation** | **0** | **0** | **2** | **6** |
| Genuine in any of the three weakest directions | 0 | 0 | 4 | 18 |
| Materials can hide at least half of the easiest-to-hide tilt | 0 | 0 | 5 | 19 |

*Exploratory: added after seeing the trained and 0.3 results.

**Findings**
- **Trained solution:** the weakest direction is an individually unobservable parameter, not a coupled one. Trained roughness is below 0.08, where the renderer's light lookup stops responding to it. With roughness held fixed, metallic is the weakest alone in 49 of 54.
- **Coupling grows with roughness,** because rough surfaces blur the light and a tilt then resembles a smooth brightness change.

**Limits**
- Runs with roughness set by hand are not fitted solutions.
- At roughness 0.3 the class of v7 depends on the chosen units; the last table row does not.
- At the trained point the normal derivative holds only for very small tilts. A full 5.7 deg step changes the image by about 0.3 of the prediction.
- Unseen lighting was not part of this phase; see Phase 4.

## GAINS Phase 4: perturbation experiments
**Status: complete (2026-12-11).** Same 54 patches. Unseen lights: `envmap6`, `envmap12`, `sunset_000` and three Poly Haven maps; the 7 maps GAINS trained with are excluded. 8 captured and 16 held-out views. Strategies, rule and primary budget were fixed beforehand in [GAINS_PLAN.md](GAINS_PLAN.md). P5j (half normal, half material) was added because P5 turned out to be roughness alone at the trained solution.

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

Full tables: [phase4_analysis.txt](results/gains/phase4_analysis.txt).

---

## GAINS Phase 4 audit
**Status: complete (2026-12-11). The Phase 4 verdict stands.** Trained operating point, captured-view budget 0.005. Full tables: `results/gains/phase4_audit.txt`; raw rows: `results/gains/phase4_audit_rows.csv`.

Two mask errors were confirmed in the Phase 4 code, and one approximation was replaced:
1. The capture Jacobian summed over every pixel the patch touched; the RMS used patch weight > 0.5. Both now use > 0.5. P2, P3 and P5 do not change (|cosine| >= 0.999). P4 changes in 3 of 54 patches and P5j in 20 of 54 (|cosine| < 0.99).
2. The foreground RMS masked the pixel count but not the error sum. The median inflation was at most 0.05% (largest single case 1.5%).
3. Phase 4 interpolated the matched radius. The real capture RMS there was 0.00502 median, 0.00375 to 0.00559 range. The radius is now solved on real renders to 0.005000.

Paired ratios of relighting RMS, median [95% patch bootstrap]:

| Ratio | Historical (Phase 4 as published) | Corrected | hotdog / air_baloons / chair / jugs (corrected) | Leave-one-object-out |
|---|---|---|---|---|
| P5 / P1 | 1.19 [1.02, 1.39] | 1.14 [0.90, 1.36] | 0.96 / 2.09 / 0.72 / 1.23 | 0.96 to 1.26 |
| P5 / P4 | 0.74 [0.59, 0.78] | 0.73 [0.54, 0.85] | 0.65 / 0.88 / 0.52 / 0.71 | 0.65 to 0.77 |
| P5j / P1 | 1.66 [1.55, 1.81] | 1.68 [1.52, 1.79] | 1.63 / 2.18 / 1.32 / 1.93 | 1.55 to 1.84 |
| P5j / P3 | 1.49 [1.32, 1.81] | 1.57 [1.32, 1.88] | 1.58 / 1.21 / 1.93 / 1.63 | 1.32 to 1.66 |
| P5j / P4 | 1.03 [1.02, 1.05] | 1.04 [1.02, 1.05] | 1.03 / 1.06 / 1.02 / 1.14 | 1.03 to 1.04 |

- P5 beating random (P1) is no longer supported: the interval includes 1 and two objects are below 1.
- Reach: P5 reaches the budget with the + sign in 43 of 54 patches (jugs 2 of 6) and never with the - sign. P1, P4 and P5j reach it in all 54.

## GAINS Phase 5: relighting-aware directions and correction oracle
**Status: complete (2026-12-11). Decision under the frozen rule: little to gain. Do not train the refiner yet; investigate lighting and geometry error first.**
Protocol, frozen before any run (commit `608dea2`), with one later amendment (commit `8461256`): [experiments/PHASE5_PROTOCOL.md](experiments/PHASE5_PROTOCOL.md).

### A light-orientation error in official relighting
Official `set_envmap`, used for the relighting scores, turns the environment 90 degrees away from the orientation GAINS uses in training. The dataset's reference images do not match that turn. With ground-truth materials, all 8 object and light pairs have their lowest error when it is cancelled (within 10 degrees). Official scoring with only that line changed, same checkpoints:

| PSNR / SSIM / LPIPS | hotdog | air_baloons | chair | jugs | Mean |
|---|---|---|---|---|---|
| As shipped | 25.36 / 0.912 / 0.105 | 25.07 / 0.900 / 0.131 | 26.68 / 0.918 / 0.084 | 29.81 / 0.941 / 0.067 | 26.73 / 0.918 / 0.097 |
| Orientation corrected | 26.68 / 0.917 / 0.101 | 26.69 / 0.909 / 0.126 | 28.43 / 0.922 / 0.082 | 31.22 / 0.946 / 0.066 | **28.26 / 0.923 / 0.094** |
| Paper | | | | | 28.16 / 0.93 / 0.09 |

This accounts for the Phase 1 relighting gap. Phase 4 is not affected: it compares our renders with each other, and a turned light is still an unseen light.

Amendment 1 makes the corrected orientation primary for the oracle, because the references cannot score a correction under a different light. The as-shipped run gives the same decision.

### Oracle result
54 patches, coefficients fitted under one reference light at 16 cameras, scored under the other at 16 different cameras, both folds. Gain = reduction in ground-truth RMSE against unchanged GAINS. Tolerance 0.005, radius cap 0.2. Equal-object mean [95% patch bootstrap].

| Method | 1 direction, gain % | 2 directions, gain % | Gain % under the fitting light (1 / 2) |
|---|---|---|---|
| Random | 0.25 [-0.14, 0.65] | 0.10 [-0.51, 0.72] | 1.6 / 2.5 |
| Capture-only weakest | 1.62 [0.72, 2.58] | 0.82 [-0.34, 2.03] | 2.1 / 3.5 |
| Probe-only strongest | -0.02 [-1.18, 0.90] | 0.52 [-0.94, 1.89] | 1.4 / 2.6 |
| Relighting-aware normal-only | -2.82 [-7.07, 0.42] | -1.42 [-3.96, 1.73] | -0.0 / 0.6 |
| Relighting-aware material-only | 0.44 [-0.32, 1.24] | 0.28 [-0.83, 1.53] | 1.9 / 2.8 |
| **Relighting-aware joint** | **-0.34 [-1.97, 1.74]** | **-0.63 [-2.86, 1.84]** | 2.7 / 3.3 |
| Seven-coordinate oracle | -0.31 [-1.91, 1.61] | (same) | 7.1 |
| Seven-coordinate, no capture tolerance | -7.04 | (same) | 20.2 |

Per object, gain %, 1 direction / 2 directions:

| Object | Normal-only | Material-only | Joint | Capture-only | Seven-coordinate |
|---|---|---|---|---|---|
| hotdog | 0.31 / 0.45 | -0.16 / -0.27 | 0.80 / 0.22 | 0.10 / -0.17 | 0.42 |
| air_baloons | -2.05 / -1.45 | 0.87 / 0.58 | -0.03 / -0.23 | 1.41 / 0.58 | -0.45 |
| chair | -0.52 / 0.11 | -0.38 / -0.42 | -0.23 / -0.67 | 0.30 / 0.24 | 0.37 |
| jugs | -9.04 / -4.81 | 1.42 / 1.24 | -1.91 / -1.83 | 4.66 / 2.64 | -1.58 |

- **The oracle's held-out gain is -0.3%, far below the 5% line.** Same decision for 1 and 2 directions, tolerances 0.01 and 0.02, the as-shipped orientation (0.2%) and no alignment (2.0%).
- **Joint passes the pre-set comparison against normal-only with 1 direction (+2.5 points), but that is not a success for joint.** Normal-only made things worse. Joint itself gains nothing, and it loses to capture-only.
- Capture-only (positive roughness) is the only method whose interval excludes zero, with 1 direction. Most of that comes from jugs (6 patches), and it is below the 2-point margin.
- Corrections improve the light they were fitted to and do not carry over. Loosening the limits makes the fitted light better and the other light worse.
- Joint and seven-coordinate corrections hit the capture tolerance in most patches. Nearly every method slightly raises the error against the capture photographs.
- Directions behave as predicted only for tiny steps. At the 0.2 cap, the rendered change is 0.35 to 0.6 of the linear prediction for normal and joint directions.

Image panel (fixed view, chosen before looking): `results/gains/phase5_panel.png`.

### Why there is little to gain
`results/gains/phase5_diagnostics.txt`.
- **The pipeline works.** With planted errors and our own renders as references, the oracle without a tolerance recovers 96 to 98% under the other light (per-object medians). With the 0.005 tolerance it recovers only 15 to 50%, so the tolerance itself rules out most real corrections.
- *Exploratory, added afterwards:* fitted to **both** lights at once, the seven-coordinate oracle gains 4.5% at other cameras (tolerance 0.005), 10.6% (0.02) and 14.3% (none). So one fitting light is not enough to determine the correction, and even with two, patch shifts explain only a small part of the error.
- With ground-truth albedo and roughness, full-object error falls by only 15% (geometric mean). The rest comes from what patch materials cannot fix: normals and geometry, missing shadows and interreflections, and the light model. These were not separated.
- The official loader sRGB-encodes the light and clips it at 1. True linear HDR light does not fix this by itself: error rises 1.7 times with the learned materials, and matches the official light with ground-truth materials.

**Limits.** Development result: both reference lights, all four objects and all patches were used before. The orientation was chosen using reference images from both lights. Four objects cannot support claims about new objects. One seed, one shift per patch. The TensoIR synthetic objects are reserved for confirmation and have not been opened.

**Files.** Raw paired rows: `results/gains/phase5_rows_{native,native_noalign,shipped}.csv.gz`. Tables, including clipping and limit statistics per object: `results/gains/phase5_{native_orientation,native_orientation_noalign,shipped_orientation}.txt`. Checksums of everything kept outside git: `results/gains/MANIFEST.tsv`. Code: `gains_exp/{audit4,oracle5,diag5,orient5,ceiling5,panel5,eval_orient}.py`.

## GAINS Phase 6: where the relighting error comes from
**Status: complete (2026-12-11).** Protocol: [PHASE6_PROTOCOL.md](experiments/PHASE6_PROTOCOL.md), Part A, with amendment 2. Tables: [current](results/gains/phase6_error_split.txt), [first version](results/gains/phase6_error_split_v1.txt).

**Method.** The dataset has no ground-truth geometry, so a reference geometry is rebuilt from dense clean views (relit images and score cameras excluded). A Monte Carlo renderer with ground-truth albedo and roughness, linear light, shadows and interreflections is compared with the real relit images. Then GAINS factors are swapped for reference ones in all combinations.

**Trust check** (renderer error / GAINS error, at most 0.50 needed):

| Object | Official colour alignment (the frozen gate) | No alignment |
|---|---|---|
| chair | 0.36, pass | 0.35 |
| jugs | 0.43, pass | 0.27 |
| air_baloons | 0.54, fail | 0.37 |
| hotdog | 0.76, fail | 0.80 |

Air_baloons fails only because per-channel median alignment tints its cream balloons ([picture](results/gains/phase6_residual_air_baloons.png)). Hotdog fails both ways for a reason not found ([picture](results/gains/phase6_residual_hotdog.png): reference, renderer, GAINS, then 4x errors), so its split is not used. Before amendment 2 (Monte Carlo noise), only chair passed.

**Findings** (chair, jugs, air_baloons; official alignment, RMSE):
- **Normals are a small part.** Reference normals alone change GAINS error by -17% to +2%. The two reference normal estimates differ by 6 to 8 degrees, against 8 to 11 degrees for GAINS, so small effects are not resolved.
- **Materials and light encoding dominate, but are not separable.** Linear light alone raises the error 1.2 to 3.6 times, because the learned materials fit the clipped light. With every factor replaced the error is 0.27 to 0.74 of GAINS. Shapley shares are far above 100% with opposite signs, which is the same interaction. No factor is called dominant under the frozen rule, since the split is only trusted in part of the objects.
- **Shadows and interreflections matter once the rest is right.** Removing them from the reference raises the error 1.4 to 2.3 times. Added to GAINS alone they change little.

## GAINS Phase 7: one light against two
**Status: complete (2026-12-11).** Protocol, frozen and pushed before any fit: [PHASE7_PROTOCOL.md](experiments/PHASE7_PROTOCOL.md). [Tables](results/gains/phase7_results.txt), [raw rows](results/gains/phase7_rows.csv.gz).

**Question.** Does observing a patch under a second light help correct its normals or materials in a way that improves a third, unseen light? This would need a second observed lighting environment at inference.

**Data.** Synthetic4Relight has images under three lights at the same 200 cameras: the capture light C, `envmap6`, `envmap12`. Only the last two are unseen by GAINS, so they are the primary held-out lights. 54 patches, none excluded. Exposure comes from the light files, not from test images.

**Primary result**: reduction in linear RGB RMS under the held-out light, same cameras, capture change at most 0.005.

| Object | One light, 16 images | One light, 32 images | Two lights, 32 images | Two lights, 16 images | All three (in-sample ceiling) |
|---|---|---|---|---|---|
| hotdog | 1.32% | 1.26% | 1.47% | 1.32% | 2.12% |
| air_baloons | 1.14% | 0.99% | 1.30% | 1.32% | 3.18% |
| chair | 1.08% | 1.13% | 1.08% | 1.11% | 2.52% |
| jugs | 2.35% | 0.78% | 2.25% | 1.34% | 9.50% |
| **Equal-object mean** | **1.47%** | **1.04%** | **1.53%** [0.86, 2.23] | **1.27%** | **4.33%** |
| held-out `envmap12` | 1.54% | 1.60% | 2.17% | 1.63% | 4.59% |
| held-out `envmap6` | 1.40% | 0.48% | 0.89% | 0.92% | 4.08% |

**Paired differences** (points): two lights minus one light 0.06 [-0.35, 0.56]; against one light with the same image count 0.49 [0.06, 1.07], mostly jugs; two lights minus one at 16 images each -0.20 [-0.44, 0.04]. All fail the pre-set test (at least 2 points, both folds, 3 of 4 objects).

**Secondary** (two lights): new cameras 1.63%; official alignment 0.57%; tolerance 0.02 3.04%, or -1.44% with official alignment; held-out C (not unseen) 0.16%. Every accepted correction is within 0.005 capture RMS (median 0.0050), and no fit chose zero.

**Highlight panel** ([picture](results/gains/phase7_panel.png)): chair patch 17, `envmap12` held out. Patch RMSE 0.169 for GAINS, 0.172 fitted on C, 0.165 on `envmap6`, 0.170 on both. The error is a broad darkening and colour shift over the whole wooden seat, not a misplaced highlight. This is one patch chosen by a fixed rule.

**Decision.** The full oracle is below 5%, so the patch-refinement experiment is **closed**. The joint, normal-only and material-only comparison was not run, as the protocol requires. Even fitting on the test light itself gives 4.33%, so more lights under the same limit could not be expected to clear the line.

**Limits.** Four objects, one seed, two unseen lights, development data. The light orientation was adopted in Phase 5 after seeing that it fits both lights. One of the two fitting lights is always the capture light, so two *new* fitting lights were tested only with C held out. The result covers rigid patch shifts with the capture light and geometry frozen, not joint re-optimisation of materials, light and shadows. TensoIR was not opened.

---

## Experiment 0: shared geometry/PBR representation
**Status: complete (2026-11-03), including the controls round. Plan superseded 2026-12-10.** Procedural objects, frozen Marigold features, 3 seeds, test split evaluated once.

Shared code relative to separate codes that see the same inputs (k = 8, matched parameters, test, 95% CI; negative favours shared):

| Normal error | Depth | Albedo | Roughness |
|---|---|---|---|
| +2.7% [+1.8, +3.6] | +1.6% [+0.2, +3.1] | -4.3% [-6.6, -2.4] | -6.2% [-7.7, -4.9] |

- A shared code is **sufficient** for geometry. The small material benefit is inconclusive under the rule.
- There is **no evidence of a common embedding space**: feature similarity (CKA, up2, test) is 0.494 for the trained pair but 0.807 for randomly initialised networks.
- Metallic is not recovered by the extractor, so metallic results are not interpretable. The first run (v1) is void because it had only 3 training material palettes.

Details: [summary](results/exp0/EXP0_SUMMARY.md), [controls interpretation](results/exp0/ROUND2_INTERPRETATION.md), [plan](experiments/meeting/EXP0_PLAN.md). The summary predates the controls round, so its "not yet run" notes on the null and bottleneck controls are out of date.

## Experiment 0B: learned compatibility
**Status: complete. Plan superseded 2026-12-10.** Verdict: **not supported** under the pre-registered rule, on both the grey (primary) and black backgrounds. Test split, 3 seeds.

| Grey background, aligned codes (C2) | Normal error | Depth | Albedo | Roughness |
|---|---|---|---|---|
| Cross-decoding vs mean predictor | -53.2% | -13.6% | -32.7% | **+8.6%** |
| Own-modality decoding vs no alignment | -1.0% | +0.2% | -0.5% | **+3.7%** (CI up to +6.5%) |

- Geometry and albedo transfer between the two codes, and correct pairing matters.
- It fails because roughness transfer is worse than predicting the mean, and roughness reconstruction loss exceeds the +5% limit.

Details: `outputs/exp0b/{grey,black}/RESULTS.md`, [plan](experiments/meeting/EXP0B_PLAN.md).

## Experiments A and B
**Status: stopped, superseded 2026-12-10.** Only pipeline smoke tests (12 updates, 2 objects) were evaluated. Timing runs were made, and one pilot run (A0, seed 0) paused on its time budget and was never evaluated. The smoke-test numbers only check that the code runs and are not evidence for any method. Records: `outputs/gsi/`, [plan](Meeting_Experiment_Agent_Prompt.md).
