# Fixed-geometry appearance pilot: protocol (written and committed before any fitted model is scored on held-out photos)

Branch `appearance-pilot` from `assign-pilot` f16847f. Development scenes bicycle, garden and room only; the ten reserved scenes
are not touched. No flow is trained. Code `s4/`; heavy artefacts under `/media/kavinder/hdd3/RAM/compress_stage1/appear/`.

## 1. Baseline
The 10% merge-only NanoGS model `runs/<scene>/A_0.1/point_cloud.ply` (Stage 1 arm A). Stage 1 renderer (official 3DGS rasterizer,
no antialiasing, black background), camera split (LLFF hold), dense training-view renders `runs/<scene>/dense_train_renders.pt`
(clamped fp16 renders of the dense model) and evaluator `s1.metrics` (PSNR and LPIPS-VGG against the real held-out photos,
render clamped to [0, 1]). Reproduction check: the original coefficients A0, written to and decoded from our full-precision
stream, must give exactly the Stage 1 A PSNR and LPIPS (|Δ| ≤ 1e-6) and the same K.

Frozen: splat count, order, positions, log-scales, quaternions, opacity logits (stored values, bit-identical). Trainable: the 48
stored degree-3 SH coefficients per splat (3 DC + 45 rest), A ∈ R^{K×48}.

## 2. Fit
Per step one training camera (shuffled order per epoch, seed 0), official `render` with active SH degree 3 and its normal clamps
(SH colour clamped at 0 inside the rasterizer; output not clamped, as in official training):

    loss = mean_pixels,channels (render − dense_target)²  +  λ · ||A − A0||²_F / (3·H·W),    λ = 0.1

The ridge is in per-pixel units (comparable to one image's MSE gradient); λ is fixed here and not tuned. Solver: Adam (official
3DGS betas/eps), learning rate 2.5e-3 for DC and 2.5e-3/20 for rest (official 3DGS feature rates), decayed exponentially to 0.1×
over the run; E epochs over the training cameras. Loss curve: the full training objective (data term over all training cameras,
no grad) and the ridge term at epoch 0 and after every epoch. **E and the convergence check are chosen on a training-only smoke
test (garden; training cameras only, no held-out data read) and frozen by a dated amendment below, before any held-out score of a
fitted model.** Default convergence check: a fit is flagged "still improving materially" if the training data term falls by more
than 1% of its total reduction (epoch 0 → end) over the last 10% of epochs. The endpoint is the coefficients after epoch E,
scored regardless of outcome.

## 3. Variants and codec (8 per scene)
A0 and A*, each at full precision (float32) and at b ∈ {4, 6, 8} bits per coefficient. Quantization rule, identical for both
sets: per channel (each of the 48 stored coefficient fields) uniform min–max over the K splats, q = round((x − min)/(max − min)
· (2^b − 1)), dequantized to min + q·(max − min)/(2^b − 1); per-channel min and max stored as float32. Values are bit-packed
(b bits each, contiguous). Container (one file per variant): magic + JSON header (K, b, field names, offsets) + geometry stream
(float32 K×11: xyz, log-scale, quaternion, opacity logit; identical in all variants) + appearance stream. Each file is decoded
independently into a fresh model; checks: K exact, geometry and opacity bit-identical to the baseline. Reported: appearance
bytes (stream + its min/max), total file bytes (header + geometry + appearance), decode time (file → raw arrays on CPU, median
of 3) and the training data term.

## 4. Scoring and comparisons
Every variant: held-out PSNR and LPIPS-VGG per scene and the equal-scene mean. Explicit comparisons:
(a) fitting at full precision: A*_fp − A0_fp; (b) quantization loss after fitting: A*_b − A*_fp; (c) fitting at the same bytes:
A*_b − A0_b (same b ⇒ identical byte count). Context: Stage 1 B500 (500-step full refinement).

## 5. Screen (primary b = 6)
Pass iff full-precision A* beats each of the two 6-bit controls — quantized A* (A*_6) and quantized A0 (A0_6) — by ≥ 0.3 dB PSNR
on ≥ 2 of 3 scenes, with lower equal-scene mean LPIPS, in each of the two comparisons. 4- and 8-bit results are reported
regardless. A pass justifies testing a learned decoder; it does not establish a flow advantage.

## Amendments
**A1 (2026-12-13, after the training-only smoke test; no held-out score of any fitted model exists yet).** Smoke test: garden,
E = 30, settings of section 2 (`appear/smoke/garden/fit.json`; training cameras and dense training renders only). Training data
term 0.006276 -> 0.003244 (-48.3%); the last 10% of epochs (27 -> 30) gave 0.37% of the total reduction (below the 1% flag);
5.4 min, peak 2.3 GB on the shared GPU. Ridge term at the end = 9.8% of the objective (larger than "small" suggests); λ stays at
the pre-registered 0.1 and this is reported as a caveat, not tuned. The flattening is partly the scheduled 10x learning-rate
decay, so the flag measures convergence under this schedule. **Frozen for all three scenes: E = 30 epochs, λ = 0.1, Adam with
lr 2.5e-3 (DC) / 1.25e-4 (rest) decayed exponentially to 0.1x, seed 0; convergence flag as in section 2 (last 10% of epochs >
1% of the total reduction).** Evaluation (section 3-5) follows unchanged.
