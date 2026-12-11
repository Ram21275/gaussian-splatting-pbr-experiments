# Phase 7 protocol: does a second observed light make a patch correction transfer to a third?

**Frozen 2026-12-11, before any fit in this phase.** The commit that adds this file is the timestamp. Replaces Part B of `PHASE6_PROTOCOL.md`, which was withdrawn before it ran. The learned refiner stays paused.

**Seen before this was written:** all Phase 5 results (including the 4.5% two-light fit scored under its own fitting lights, and the official alignment scales), and a one-patch code test of the withdrawn Part B (jugs patch 0, lights C, 6, 12). No Phase 6 result had finished.

## Data
| Light | Role | Images at the test cameras |
|---|---|---|
| C | the capture light GAINS was trained under | 200 per object, 4 objects |
| `envmap6`, `envmap12` | never used in training | 200 per object, 4 objects |

Checked with silhouettes and metadata only (`gains_exp/verify7.py`, 48 cameras per object): silhouettes are identical across the three lights (IoU 1.0, zero alpha difference), same poses, size and file format.

So three lights are available, but only two of them are unseen. TensoIR is not on disk and has no GAINS checkpoints. It stays unopened and would be the confirmation set if this phase clears its threshold.

**Calibration without the test light**
- *Colour space*: references are sRGB PNGs premultiplied by alpha and converted to linear.
- *Orientation*: the fixed convention GAINS's own code uses for its training environments (`setup_novel_envs`, `train.py`). It needs no image. Disclosure: Phase 5 adopted it after seeing that it also fits the references of both lights, so it is not blind to them.
- *Exposure, primary*: a per-channel factor computed from the light file only, as the median over baseline pixels at the 8 capture views of (render with the linear light) / (render with the official encoded light). No relit image is used. For C it is 1.
- *Exposure, secondary*: official alignment, which uses test-light images. It removes any object-wide colour error, so it shows whether a gain is more than a global rescaling.

## Conditions
For each held-out light H with the other two lights A and B. All start from the same checkpoint; geometry and capture light are frozen.

| ID | Fitting images | Count |
|---|---|---|
| ONE | A at 16 cameras; B at 16 cameras (two fits, averaged) | 16 |
| ONE-32 | A at 32 cameras; B at 32 cameras (two fits, averaged) | 32 |
| TWO | A and B, both at the same 16 cameras | 32 |
| TWO-EQ | A at 8 cameras and B at the other 8 of the same 16, plus the swap (averaged) | 16 |
| ALL3 | A, B and H at the 16 cameras: in-sample ceiling, never used for the decision | 48 |

Cameras: 16 fit cameras 5 + 12i; extra 16 for ONE-32: 2 + 12i. With two lights each squared error is divided by its own baseline, then averaged.

**Folds.** H = `envmap12` (A = C, B = `envmap6`) and H = `envmap6` (A = C, B = `envmap12`) are primary, weighted equally. H = C is also run and reported separately, because C is the training light and the tolerance is defined on it, so it is not an unseen light.

## Oracle
Seven coordinates as in Phase 5, same 54 patches and trained materials. Capture RMS change at most 0.005 on the actual nonlinear render, radius at most 0.2, materials clamped to [0, 1], zero always allowed. Pixels: patch weight > 0.5 and reference alpha >= 250/255, the same for all conditions. Cross-entropy search from zero, two restarts, same random seed for every condition. Sensitivity: tolerance 0.02. Patches need 100 pixels in the fit and score sets, and 50 in each half of the split.

## Score
- **Primary**: percentage reduction in linear RGB RMS under H relative to unchanged GAINS, at the 16 fit cameras, so that only the light is new. Folds are averaged per patch, then patches per object, then objects equally.
- Secondary: the same at 16 new cameras (11 + 12i); official alignment; gain under the fitting lights; tolerance 0.02; fold H = C.
- Paired differences per patch: TWO - ONE, TWO - ONE-32 (same image count), TWO-EQ - ONE (same image count, same cameras).
- Also: achieved capture RMS, step length, share of zero solutions, patches made worse. Bootstrap intervals resample patches within objects; per-object and per-fold values and leave-one-object-out ranges are always shown.

## Decision
1. **TWO below 5%** (primary metric, equal-object mean): close the patch-refinement experiment and summarise the lighting and geometry diagnostics.
2. Otherwise run equal-rank (2 directions) relighting-aware joint, normal-only and material-only corrections, with the Phase 5 direction definitions (probe lights without references), under TWO:
   - joint at least 5% and at least 2 points above normal-only, positive in both folds and at least 3 of 4 objects: propose the next multi-light experiment;
   - otherwise normal-only within 2 points of joint: recommend the simpler normal correction;
   - otherwise report which block carries the gain.
3. If TWO clears 5% only without official alignment, say that the gain is mostly an object-wide colour correction.

"Two lights help" is reported separately from the 5% threshold: TWO - ONE at least 2 points, positive in both folds and at least 3 of 4 objects. "Lighting diversity helps" needs the same for TWO-EQ - ONE. If only the first holds, the benefit may be just more images.

A correction of this kind needs a second observed lighting environment at inference.

## Highlight panel
One patch chosen before looking at outcomes: the patch with the largest mean baseline specular radiance under `envmap12` at the fit cameras, at the camera where it covers most pixels. Reference, unchanged GAINS, ONE (C), ONE (`envmap6`), TWO.

## Amendments
None.
