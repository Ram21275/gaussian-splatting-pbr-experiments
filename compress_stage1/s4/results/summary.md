# Fixed-geometry appearance pilot: summary (bicycle, garden, room; 10% NanoGS merge-only geometry)

Held-out photos (LLFF hold), official PSNR (dB) / LPIPS-VGG. A0 = original SH coefficients, A* = fitted (E = 30, λ = 0.1, amendment A1).
Bytes are the actual container files (header + float32 geometry/opacity + appearance stream). GPU shared with other jobs.

## Fits (training cameras only)

| scene | K | train MSE start → end | still improving at end? | last-10% share | ridge share of objective | coef RMS change | fit time | peak mem |
|---|---|---|---|---|---|---|---|---|
| bicycle | 613,195 | 0.010800 → 0.006640 (-38.5%) | no | 0.60% | 6.5% | 0.0218 | 5.1 min | 2.3 GB |
| garden | 583,478 | 0.006276 → 0.003244 (-48.3%) | no | 0.37% | 9.8% | 0.0203 | 5.2 min | 2.3 GB |
| room | 159,338 | 0.001658 → 0.000774 (-53.3%) | no | 0.27% | 6.4% | 0.0184 | 8.3 min | 3.1 GB |

## Per-scene results (all 8 variants)

| variant | bicycle PSNR | bicycle LPIPS | garden PSNR | garden LPIPS | room PSNR | room LPIPS | mean PSNR | mean LPIPS | mean total MB | mean appearance MB | mean decode s | mean train MSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 fp32 | 20.188 | 0.4557 | 21.205 | 0.4030 | 26.222 | 0.3761 | 22.538 | 0.4116 | 106.67 | 86.78 | 0.074 | 0.006244 |
| A0 8-bit | 20.187 | 0.4559 | 21.203 | 0.4031 | 26.218 | 0.3761 | 22.536 | 0.4117 | 41.58 | 21.70 | 0.553 | 0.006247 |
| A0 6-bit | 20.161 | 0.4576 | 21.179 | 0.4054 | 26.167 | 0.3786 | 22.502 | 0.4139 | 36.16 | 16.27 | 0.483 | 0.006286 |
| A0 4-bit | 19.738 | 0.4916 | 20.740 | 0.4463 | 25.122 | 0.4140 | 21.867 | 0.4506 | 30.74 | 10.85 | 0.427 | 0.007061 |
| A* fp32 | 21.953 | 0.4265 | 23.366 | 0.3559 | 28.132 | 0.3529 | 24.483 | 0.3784 | 106.67 | 86.78 | 0.079 | 0.003553 |
| A* 8-bit | 21.951 | 0.4266 | 23.363 | 0.3562 | 28.127 | 0.3531 | 24.480 | 0.3786 | 41.58 | 21.70 | 0.567 | 0.003555 |
| A* 6-bit | 21.912 | 0.4295 | 23.316 | 0.3605 | 28.042 | 0.3561 | 24.423 | 0.3820 | 36.16 | 16.27 | 0.470 | 0.003598 |
| A* 4-bit | 21.252 | 0.4761 | 22.523 | 0.4171 | 26.580 | 0.3960 | 23.452 | 0.4297 | 30.74 | 10.85 | 0.431 | 0.004419 |
| *context:* Stage 1 B500 (full 500-step refinement, fp32 PLY) | 22.930 | 0.3636 | 25.253 | 0.2606 | 29.467 | 0.3090 | 25.883 | 0.3110 | | | | |

## Bytes per scene (actual files)

| scene | K | geometry+opacity MB | header B | appearance MB fp32 / 8 / 6 / 4-bit | total MB fp32 / 8 / 6 / 4-bit |
|---|---|---|---|---|---|
| bicycle | 613,195 | 26.98 | 94 | 117.73 / 29.43 / 22.08 / 14.72 | 144.71 / 56.41 / 49.06 / 41.70 |
| garden | 583,478 | 25.67 | 94 | 112.03 / 28.01 / 21.01 / 14.00 | 137.70 / 53.68 / 46.68 / 39.68 |
| room | 159,338 | 7.01 | 92 | 30.59 / 7.65 / 5.74 / 3.82 | 37.60 / 14.66 / 12.75 / 10.84 |

## (a) What fitting gains at full precision

| comparison | bicycle ΔPSNR | bicycle ΔLPIPS | garden ΔPSNR | garden ΔLPIPS | room ΔPSNR | room ΔLPIPS | mean ΔPSNR | mean ΔLPIPS |
|---|---|---|---|---|---|---|---|---|
| A* fp32 − A0 fp32 | +1.764 | -0.0292 | +2.161 | -0.0471 | +1.910 | -0.0232 | +1.945 | -0.0332 |

## (b) What quantization loses after fitting (and, for reference, before)

| comparison | bicycle ΔPSNR | bicycle ΔLPIPS | garden ΔPSNR | garden ΔLPIPS | room ΔPSNR | room ΔLPIPS | mean ΔPSNR | mean ΔLPIPS |
|---|---|---|---|---|---|---|---|---|
| A* 8-bit − A* fp32 | -0.002 | +0.0001 | -0.003 | +0.0003 | -0.005 | +0.0002 | -0.003 | +0.0002 |
| A* 6-bit − A* fp32 | -0.041 | +0.0030 | -0.049 | +0.0046 | -0.090 | +0.0032 | -0.060 | +0.0036 |
| A* 4-bit − A* fp32 | -0.701 | +0.0496 | -0.843 | +0.0612 | -1.552 | +0.0431 | -1.032 | +0.0513 |
| A0 8-bit − A0 fp32 | -0.002 | +0.0001 | -0.002 | +0.0002 | -0.003 | +0.0001 | -0.002 | +0.0001 |
| A0 6-bit − A0 fp32 | -0.027 | +0.0019 | -0.026 | +0.0024 | -0.055 | +0.0026 | -0.036 | +0.0023 |
| A0 4-bit − A0 fp32 | -0.450 | +0.0359 | -0.465 | +0.0433 | -1.100 | +0.0379 | -0.672 | +0.0390 |

## (c) Does fitting still help at the same byte count

| comparison | bicycle ΔPSNR | bicycle ΔLPIPS | garden ΔPSNR | garden ΔLPIPS | room ΔPSNR | room ΔLPIPS | mean ΔPSNR | mean ΔLPIPS |
|---|---|---|---|---|---|---|---|---|
| A* 8-bit − A0 8-bit | +1.764 | -0.0292 | +2.160 | -0.0469 | +1.909 | -0.0230 | +1.944 | -0.0331 |
| A* 6-bit − A0 6-bit | +1.751 | -0.0281 | +2.137 | -0.0449 | +1.875 | -0.0225 | +1.921 | -0.0318 |
| A* 4-bit − A0 4-bit | +1.514 | -0.0155 | +1.783 | -0.0291 | +1.458 | -0.0180 | +1.585 | -0.0209 |

## Screen (primary 6 bits; pre-registered)

Pass iff A* fp32 beats each 6-bit control by ≥ 0.3 dB on ≥ 2 of 3 scenes AND has lower equal-scene mean LPIPS in each comparison.

| control | bicycle ΔPSNR | garden ΔPSNR | room ΔPSNR | scenes ≥ +0.3 dB | mean ΔLPIPS | passes |
|---|---|---|---|---|---|---|
| A* fp32 − A* 6-bit | +0.041 | +0.049 | +0.090 | 0/3 | -0.0036 | no |
| A* fp32 − A0 6-bit | +1.792 | +2.187 | +1.965 | 3/3 | -0.0354 | yes |

Checks: baseline A0 fp32 reproduces Stage 1 A exactly on all scenes: True. Every stream decoded independently with exact K and bit-identical geometry/opacity: True (asserted).
Fits flagged still improving: none.

**Screen: FAIL**
