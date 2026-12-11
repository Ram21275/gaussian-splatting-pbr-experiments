# Phase 5 protocol: relighting-aware directions and correction oracle

**Frozen 2026-12-11, before any Phase 5 direction, fit or score was computed.** The commit that adds this file is the timestamp. Any later change goes in "Amendments" at the end, with its reason. Phases 1 to 4, including the negative Phase 4 result, stay as they are.

## Question
Do relighting-aware joint normal and material corrections recover more ground truth under held-out light than normal-only or capture-only corrections, when all obey the same limits?

This is an oracle: coefficients are fitted to relit reference images. It tests whether a learned refiner has something to learn. It is not a usable method.

## Reference inventory
| Light | Ground-truth relit images | Cameras |
|---|---|---|
| `envmap6`, `envmap12` | yes, all 4 objects | all 200 test cameras (8-bit sRGB PNG, 800 x 800; silhouettes match the test views exactly on the cameras checked) |
| `sunset_000`, `studio_small_08`, `kloofendal_48d_partly_cloudy_puresky`, `brown_photostudio_02` | none | none |
| 7 other GAINS maps | none, and GAINS trained with them | excluded |

## Roles
| Role | Lights | Cameras |
|---|---|---|
| Capture (B, tolerance) | GAINS fitted light | 8 captured views |
| Probe (A) | the 4 lights without references | the same 8 captured views, same pixels |
| Oracle fit | fold 1 `envmap6`; fold 2 `envmap12` | 16 test cameras, index 5 + 12i, i = 0..15 |
| Test score | fold 1 `envmap12`; fold 2 `envmap6` | 16 other test cameras, index 11 + 12i |

Reuse: all six lights were inspected in Phase 4, and both reference lights were scored in Phase 1. The four objects and 54 patches are also reused. So this is a **development result**. Reserved for confirmation and not opened: the TensoIR synthetic objects and their relit references (GAINS has a loader for them).

## Fixed settings
- Checkpoints: the four iteration-23,000 models. **Trained materials** are the only operating point.
- Parameters and units as in Phases 3 and 4: (n1, n2, albedo R, G, B, roughness, metallic), one unit = 0.1 rad or 0.1. Materials are clamped to [0, 1]; normals rotate rigidly.
- Error space: linear RGB. Pixels: patch weight > 0.5, plus reference alpha >= 250/255 for ground-truth errors. At least 100 pixels are needed in each camera set, otherwise the patch is excluded and counted.
- Lights: the official loader unchanged (clips at 1, then sRGB-encodes). Probe exposure 1, as published, equal weight.
- Radius cap rho = 0.2 (2 units) on the requested step. Capture tolerance tau = 0.005 local RMS change from baseline, on the actual render. Sensitivity runs: tau = 0.01 and 0.02.

## Directions
- A = mean over probe lights of J^T J / (3n). B = J_cap^T J_cap / (3n) + lambda I. Same n visible pixels for both.
- **lambda = (tau / rho)^2 = 6.25e-6 per squared unit** (tau 0.005, rho 2 units). With it, v^T B v <= 2 tau^2 approximates "inside both the capture tolerance and the radius cap". It stays fixed in the sensitivity runs.
- Directions are the leading generalised eigenvectors of A v = q B v, in the full space or with A and B restricted to a block.

| ID | Subspace for k = 1 or 2 directions |
|---|---|
| ZERO | unchanged GAINS |
| RAND | k random unit directions, 16 draws, scores averaged (never chosen by score) |
| CAP | k weakest eigenvectors of B (capture-only) |
| PROBE | k strongest eigenvectors of A (probe-only) |
| RA-N | relighting-aware, normal block only |
| RA-M | relighting-aware, material block only |
| RA-J | relighting-aware, joint |
| ORACLE7 | all 7 coordinates, same radius cap and tolerance |
| ORACLE7-free | all 7 coordinates, same radius cap, **no** capture tolerance (diagnostic) |

**Derivative check.** Actual against predicted RMS change for both signs at radii 0.001, 0.0125, 0.05 and 0.2, under capture and probe lights.

## Fit
- Minimise squared linear-RGB error to the fit references over the coefficients, subject to the radius cap and the tolerance. Zero is always a candidate.
- The same search for every restricted method: k = 1, 65 points on [-rho, rho] then two rounds of 33 around the best feasible point; k = 2, a 25 x 25 grid on the disk then two rounds of 13 x 13.
- ORACLE7: cross-entropy search, 15 rounds of 512, started from the best restricted solution, so its fit error is never worse than theirs.

## Score
- Alignment: as in official GAINS scoring, per-channel median ratio of reference to **unchanged baseline**, for each object, light and camera set. It is the same constant for every method, so a method cannot gain by changing it. Predictions are clamped to [0, 1] after scaling, like the references. Sensitivity run: no alignment in fit or score.
- **Primary metric**: gain g = 1 - RMSE(method) / RMSE(baseline), per patch, under the test light at the test cameras. Average the folds, then patches within an object, then objects equally.
- Also reported: each fold; k = 1 and 2; pooled-error gain; median; share of patches made worse; gain under the fit light at the test cameras; capture change from baseline; capture error against the photographs; clipped, zero, radius-limited and tolerance-limited solutions.
- Intervals: patch bootstrap within objects. With only 4 objects these do not support claims about new objects, so per-object values and leave-one-object-out ranges are always shown.

## Decision rule (primary tolerance; k = 1 and k = 2 judged separately)
Margin: 0.02 in equal-object mean gain. "X beats Y" means the difference is at least 0.02, positive in both folds, positive in at least 3 of 4 objects, and positive in every leave-one-object-out mean.

1. If the ORACLE7 gain is below 0.05 for the equal-object mean: **little to gain**. Investigate lighting or geometry error before training a network. If only ORACLE7-free is large, the capture tolerance is the limit, and that is reported.
2. Otherwise, if RA-J beats RA-N, RA-M and CAP: **proceed to the learned refiner**.
3. Otherwise, if RA-N beats CAP and RA-J does not beat RA-N: **simpler shading-normal method**.
4. Otherwise, if RA-M beats CAP and RA-N, and RA-J does not beat RA-M: **material-only** is enough (added; not in the request).
5. Otherwise: inconclusive, reported as such.

## Diagnostics of the remaining error (baseline only, do not affect the decision)
Full-object error at the test cameras with (a) the light in true linear HDR instead of the official encoding, (b) ground-truth albedo and roughness in place of the learned maps, (c) both.

## Order
Hotdog pilot to find bugs, then all four objects with this protocol. The pilot cannot change thresholds, directions or roles.

## Amendments
### Amendment 1 (2026-12-11): environment orientation
**What was seen before this was written:** the as-shipped hotdog pilot in full; the positive control, reference checks and baseline-only orientation sweeps; the official relighting score of hotdog with the corrected orientation. Not seen: any oracle result for the other three objects (those runs had finished but were not opened), and any oracle result with the corrected orientation.

**Problem.** Official `set_envmap`, used only for relighting scores, adds `rotation_y(90)` to the orientation that GAINS uses for its training environments and in its other relighting path in `render.py`. The references do not match the added turn:
- With ground-truth albedo and roughness, the baseline error is lowest at 260 to 280 degrees of extra yaw for all 8 object and light pairs, which cancels the added 90 degrees.
- With the learned materials the best yaw is 250 to 280 degrees for all 8 pairs.

As shipped, the oracle is therefore fitted and scored against images lit from a different direction. The positive control (planted errors, our own renders as references, no tolerance) recovers 96% (hotdog) and 98% (jugs) under the other light, so the oracle itself works.

**Change.** The primary analysis uses the native GAINS orientation (no added turn) for the reference and probe lights. This is one fixed, documented orientation for every object and light, not a fitted angle. Everything else is unchanged, including thresholds, directions, splits and the decision rule.

**Reporting.** The as-shipped run is reported next to it, under the same rule. The no-alignment sensitivity run is done only for the corrected orientation. The official sRGB-encoded light stays in use: with learned materials and the corrected orientation, linear HDR light gives a higher baseline error for all 8 pairs.

**Remaining bias.** The orientation was chosen using reference images from both lights, including test lights. It is a single choice shared by every method, so it cannot favour one direction type by tuning, but absolute gains are development numbers.
