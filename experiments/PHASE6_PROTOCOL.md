# Phase 6 protocol: lighting and geometry error, then lighting coverage

**Frozen 2026-12-11, before any reference geometry, decomposition or coverage fit was computed.** The commit that adds this file is the timestamp. Later changes go in "Amendments" with the reason. No network is trained as a refiner.

Already known when this was written: all Phase 5 results, including the exploratory two-light fit (4.5% at tolerance 0.005, scored under the *same* two lights at other cameras, so not a held-out-light result), the 15% effect of ground-truth albedo and roughness, and the 1.72x effect of linear HDR light with learned materials.

## Part A. Where does the relighting error come from?
**Instrument.** Synthetic4Relight has no ground-truth geometry (`normals_npy` and `depth_npy` are learned priors). So a *reference geometry* is rebuilt per object from dense clean views: all train views plus 184 of the 200 test views (RGB under the capture light, albedo, roughness, silhouette). The 16 score cameras and all relit images (`envmap6`, `envmap12`) are excluded. It is an estimate, not ground truth. Two normal estimates are kept: blended surfel normals (primary) and fused-mesh normals (uncertainty check).

A Monte Carlo integrator evaluates Lambert + GGX (F0 0.04, alpha = roughness^2) on that geometry, with ray-traced shadows and interreflections.

**Closure gate.** With reference normals, ground-truth albedo and roughness, metallic 0, linear HDR light, shadows and interreflections, the integrator's error against the real relit images must be at most **half** the GAINS error (native orientation), for each object, averaged over the two lights. Objects that fail are reported but their split is marked "not interpretable", because the instrument error is as large as what it should explain.

**Factors**, each switched between the GAINS and the reference version:

| Factor | GAINS | Reference |
|---|---|---|
| M materials | learned albedo, roughness, metallic | ground-truth albedo and roughness, metallic 0 |
| N normals | learned blended normals | reference normals |
| L light | official encoding (clip at 1, sRGB curve) | linear HDR |
| T transport | none (unshadowed) | shadows + interreflections |
| S integration | split-sum approximation | Monte Carlo |

S and T are combined in one four-level factor: split-sum, Monte Carlo unshadowed, + shadows, + interreflections. Shadows use the reference mesh in all cases. All combinations are rendered at the 16 score cameras on the same pixels.

**Metric.** Foreground linear RMSE after the official per-channel median alignment, recomputed for each combination; also without alignment. Attribution: Shapley value of each factor on mean squared error, averaged over all orders, as a share of (GAINS MSE - closure MSE). Also reported: each factor alone from GAINS, and each factor reverted alone from the reference. Shares can be negative when a GAINS error is compensated by another.

**Reading.** A factor is called *dominant* if it has the largest mean share over objects and lights and is the largest in at least 3 of 4 objects. Otherwise the error is called mixed.

## Part B. Does lighting coverage make the correction transfer?
Same oracle, patches, radius cap (0.2), fit and score cameras as Phase 5. Only the fitting lights change. Primary tolerance 0.005; sensitivity 0.02 and none.

**B1, real references.** The capture light also has ground-truth images at all test cameras, so there are three lights: C (capture), 6, 12. Score light held out: 12 or 6. Fitting sets: {C}, {other}, {C, other}. Each light's squared error is divided by its baseline before averaging. The renderer uses the GAINS fitted light for C.

**B2, simulated references.** More fitting lights than exist in the data: references for 8 other environments rendered by the Part A reference integrator at the fit cameras (4 Phase 5 probes + bridge, courtyard, forest, snow), each scaled to mean radiance 0.3. Nested sets K = 1, 2, 4, 8, with 4 fixed random orders (seed 6000), averaged. Scored on the **real** `envmap6` and `envmap12` images. Only run for objects that pass the closure gate. Caveat: GAINS training used bridge, courtyard, forest and snow as environments, without relit images.

**Rule for B.** Primary is the equal-object mean gain of ORACLE7 at tolerance 0.005 on held-out real lights.
- *Coverage helps*: the largest fitting set reaches at least 0.05, beats the mean single-light fit by at least 0.02, and is positive for both score lights and at least 3 of 4 objects.
- *Coverage helps but stays small*: beats single-light by at least 0.02 and the sign conditions hold, but is below 0.05.
- Otherwise: *coverage does not rescue the local correction*.

Only "coverage helps" reopens the refiner question. Intervals and per-object values are reported as in Phase 5.

## Limits fixed in advance
Same four objects, 54 patches, lights and one training seed as before: a development result. TensoIR stays unopened.

## Amendments
**Amendment 1 (2026-12-11).** Part B is withdrawn before it ran and replaced by `PHASE7_PROTOCOL.md`, at the user's request: it had no equal-image-count control. Only a one-patch code test (jugs patch 0) had been seen. Part A is unchanged and was running at the time, with no result yet.

**Amendment 2 (2026-12-11), after seeing the first Part A result.** Residual images showed Monte Carlo noise: bright dots next to small bright light texels, and grain. Light sampling now covers bilinear neighbours of bright texels and the sample counts are tripled. Nothing else changes, including the gate. The first version is kept in `phase6/v1` and reported next to the new one. The first hotdog attempt ran out of GPU memory and was repeated.

Also seen: on multi-coloured objects the official per-channel median alignment adds error of its own (red balloons set the scale, cream ones turn green). The gate stays on the aligned metric as frozen; the unaligned result, which was already a planned output, is reported beside it.
