# 4-bit appearance follow-up: protocol (committed before any new held-out score)

Branch `appearance-4bit` from `appearance-pilot` 0f3bb25. Development scenes bicycle, garden, room only; the ten reserved scenes are
not touched; no flow is trained. Inputs reused unchanged: fitted coefficients `appear/<scene>/fit/A_star.npy` (A*), frozen
geometry and opacity of `runs/<scene>/A_0.1`, Stage 1 camera split, dense training renders, `s1.metrics` (official PSNR,
LPIPS-VGG on the real held-out photos). Quality reference: fitted 6-bit A* (the pilot's `Astar_b6` stream). Code `s5/`, heavy
artefacts `q4/` on hdd3.

## 0. Baseline reproduction
Re-encode A* at 4 bits with per-channel min/max and nearest rounding; the file must be byte-identical to the committed
`appear/<scene>/streams/Astar_b4.gsap`, and its held-out PSNR/LPIPS equal to the pilot's (|Δ| ≤ 1e-6). Same for the 6-bit reference.

## 1. Clipped ranges (stage B)
Same container, header size, bit packing, splat count and decoder (`s4/codec.decode`, unchanged): only the stored per-channel
[min, max] change, values outside are clamped to codes 0 / 15. Range of channel c = [quantile(p), quantile(1 − p)] of A*[:, c],
p shared within each SH band (DC; band 1; band 2; band 3), p ∈ {0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2}. Selection on training
views only: coordinate descent over the four bands starting from min/max (p = 0), 2 sweeps, criterion = training data term
(mean over training cameras of the per-pixel MSE against the dense renders) of the nearest-rounded coefficients; ties keep the
smaller p. **Strongest grid** = the grid with the lower training data term (the clipped grid by construction, = min/max if all p = 0).

Error attribution (diagnostic, not encodable variants): on each grid, quantize only the DC coefficients (view-dependent kept at
full precision) and only the 45 view-dependent coefficients (DC full precision); report held-out ΔPSNR/ΔLPIPS and the training
data term relative to A* fp32.

## 2. Rounding (stage C), only if substantial loss remains
Trigger: the strongest-grid nearest 4-bit model still trails the fitted 6-bit reference by ≥ 0.2 dB equal-scene mean held-out
PSNR. Grid fixed (strongest). Compared, all writing 4-bit codes into the same container/decoder:
- independent rounding: nearest (the stage-B model);
- single-splat rounding (equal-compute control): each splat's floor/ceil choices (16 per colour channel) chosen by coordinate
  descent on a quadratic model of the training-view loss using only its own curvature block;
- joint pair rounding: splats matched into disjoint pairs by normalised training-pixel overlap (among 8 nearest 3D neighbours),
  each pair's 32 choices per channel chosen with both own blocks and the cross block.
Model (exact up to the colour clamp, since rendered colour is linear in the SH coefficients): change of 0.5·Σ_cams Σ_pix
(render − target)² ≈ gᵀd + ½ dᵀHd, g = exact gradient at A*, H_ij,c = Σ_cams Ω_ij·m_ic·m_jc·Y_i Y_jᵀ, Ω_ij = Σ_pix w_i w_j
(alpha-blending weights), estimated with Rademacher probes through the official rasterizer (P backward passes × 3 channels
per camera, two independent probe passes; pass 1 also selects the pairs, pass 2 gives the cross blocks). Both methods use the
same probes and the same number of coordinate updates (S sweeps). Defaults P = 4, S = 4, k = 8, seed 0; **P, S may only be
changed by a dated amendment after a training-only smoke test (garden), before any held-out score of a stage-C model.**

## 3. Reporting
Per scene and equal-scene mean, held-out PSNR / LPIPS for: A* fp32 (context), A* 6-bit reference, A* 4-bit min/max nearest
(baseline), clipped nearest, and (if run) single-splat and pair rounding; actual file bytes (header, geometry, appearance,
total), encoder time (range selection, rounding), decode time, training data term. Recovery of the 4→6-bit gap per method:
(PSNR_method − PSNR_4,minmax) / (PSNR_6 − PSNR_4,minmax), and the same for LPIPS (lower is better). The value of pairing =
pair − single at equal compute.

## Amendments
**A1 (2026-12-13, after the training-only smoke test on garden; no held-out score of any new model exists yet).** Garden, training
views only. Clip selection (`q4/garden/clip.json`, 43 evaluations, 67 s): p = (DC 0.03, band1 0.001, band2 0.003, band3 0.01);
the DC choice is at the edge of the pre-registered grid — the grid is kept and this is reported. Training data term: A* fp32
0.003244, 4-bit min/max 0.004200, clipped 0.003395. Rounding on the clipped grid (`q4/smoke/garden_{single,pair}/round.json`):
single 0.002976, pair 0.002964 (91% of splats paired; both 112.0 M coordinate updates and identical probes; 43% of codes differ
from nearest). Both fall below the A* fp32 training term: the model includes the exact data-term gradient at A*, which A* (fit with
a ridge, decayed schedule) does not zero, so rounding partly continues the fit; this is reported, not corrected. Equal compute is
defined as identical probes and coordinate updates; pair wall time is about 2x single (extra cross-block construction: 324 s vs
171 s), reported. **Frozen: P = 4, S = 4, k = 8, seed 0 for all scenes**; garden's smoke outputs are its stage-C models (same settings).
