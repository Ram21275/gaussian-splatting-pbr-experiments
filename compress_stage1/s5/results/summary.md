# 4-bit appearance follow-up: summary (bicycle, garden, room; fitted A*, frozen 10% NanoGS geometry)

Held-out photos (LLFF hold), official PSNR (dB) / LPIPS-VGG. All 4-bit variants use the same container, header size, bit packing and decoder;
only the stored per-channel ranges (clipping) or the chosen codes (rounding) differ. GPU shared with other jobs (times contended).

## Held-out quality

| variant | bicycle PSNR | bicycle LPIPS | garden PSNR | garden LPIPS | room PSNR | room LPIPS | mean PSNR | mean LPIPS |
|---|---|---|---|---|---|---|---|---|
| A* fp32 (context) | 21.953 | 0.4265 | 23.366 | 0.3559 | 28.132 | 0.3529 | 24.483 | 0.3784 |
| A*6 reference | 21.912 | 0.4295 | 23.316 | 0.3605 | 28.042 | 0.3561 | 24.423 | 0.3820 |
| A*4 min/max nearest | 21.252 | 0.4761 | 22.523 | 0.4171 | 26.580 | 0.3960 | 23.452 | 0.4297 |
| A*4 clipped nearest | 21.832 | 0.4372 | 23.231 | 0.3669 | 27.814 | 0.3609 | 24.292 | 0.3883 |

## Recovery of the 4→6-bit gap (0% = min/max 4-bit, 100% = fitted 6-bit)

| method | bicycle PSNR | bicycle LPIPS | garden PSNR | garden LPIPS | room PSNR | room LPIPS | mean-gap PSNR | mean-gap LPIPS |
|---|---|---|---|---|---|---|---|---|
| A*4 clipped nearest | 88% | 83% | 89% | 89% | 84% | 88% | 87% | 87% |

4→6-bit gap being recovered (6-bit − min/max 4-bit): bicycle +0.660 dB / -0.0466, garden +0.793 dB / -0.0567, room +1.462 dB / -0.0398

## Bytes, time, training loss

| scene | variant | header B | geometry MB | appearance MB | total B | encoder s | decode s | train MSE |
|---|---|---|---|---|---|---|---|---|
| bicycle | A*6 reference | 94 | 26.98 | 22.075 | 49,056,078 | 0.8 | 0.724 | 0.006698 |
| bicycle | A*4 min/max nearest | 94 | 26.98 | 14.717 | 41,697,738 | 0.8 | 0.557 | 0.007674 |
| bicycle | A*4 clipped nearest | 94 | 26.98 | 14.717 | 41,697,738 | 115.0 | 0.588 | 0.006851 |
| bicycle | A* fp32 | | | | | | | 0.006640 |
| garden | A*6 reference | 94 | 25.67 | 21.006 | 46,678,718 | 0.4 | 0.643 | 0.003294 |
| garden | A*4 min/max nearest | 94 | 25.67 | 14.004 | 39,676,982 | 0.4 | 0.545 | 0.004200 |
| garden | A*4 clipped nearest | 94 | 25.67 | 14.004 | 39,676,982 | 67.7 | 0.522 | 0.003395 |
| garden | A* fp32 | | | | | | | 0.003244 |
| room | A*6 reference | 92 | 7.01 | 5.737 | 12,747,516 | 0.1 | 0.154 | 0.000803 |
| room | A*4 min/max nearest | 92 | 7.01 | 3.824 | 10,835,460 | 0.1 | 0.134 | 0.001383 |
| room | A*4 clipped nearest | 92 | 7.01 | 3.824 | 10,835,460 | 92.0 | 0.133 | 0.000873 |
| room | A* fp32 | | | | | | | 0.000774 |

Encoder time: min/max = quantize + pack; clipped = range selection (training renders) + quantize + pack; rounding = clipped selection + gradient + probes + solve.

## Error attribution: constant-colour (DC) vs view-dependent coefficients (nearest rounding; relative to A* fp32)

| grid | quantized part | bicycle ΔPSNR | bicycle ΔLPIPS | garden ΔPSNR | garden ΔLPIPS | room ΔPSNR | room ΔLPIPS | mean ΔPSNR | mean ΔLPIPS | mean Δtrain MSE |
|---|---|---|---|---|---|---|---|---|---|
| min/max | DC only quantized | -0.577 | +0.0429 | -0.706 | +0.0545 | -1.259 | +0.0339 | -0.847 | +0.0438 | +0.000713 |
| min/max | view-dependent only quantized | -0.149 | +0.0112 | -0.162 | +0.0132 | -0.456 | +0.0115 | -0.256 | +0.0120 | +0.000171 |
| min/max | all quantized | -0.701 | +0.0496 | -0.843 | +0.0612 | -1.552 | +0.0431 | -1.032 | +0.0513 | +0.000866 |
| clipped | DC only quantized | -0.098 | +0.0092 | -0.112 | +0.0096 | -0.269 | +0.0067 | -0.160 | +0.0085 | +0.000126 |
| clipped | view-dependent only quantized | -0.026 | +0.0011 | -0.023 | +0.0015 | -0.056 | +0.0014 | -0.035 | +0.0013 | +0.000029 |
| clipped | all quantized | -0.121 | +0.0107 | -0.135 | +0.0110 | -0.318 | +0.0080 | -0.191 | +0.0099 | +0.000154 |

## Selected clip fractions (training views only)

| scene | p DC | p band 1 | p band 2 | p band 3 | values clipped | range / min-max range (DC, b1, b2, b3) | train MSE min/max → clipped |
|---|---|---|---|---|---|---|---|
| bicycle | 0.03 | 0.003 | 0.003 | 0.01 | 1.55% | 0.40, 0.38, 0.40, 0.31 | 0.007674 → 0.006851 |
| garden | 0.03 | 0.001 | 0.003 | 0.01 | 1.48% | 0.34, 0.40, 0.36, 0.28 | 0.004200 → 0.003395 |
| room | 0.03 | 0.003 | 0.003 | 0.003 | 0.94% | 0.39, 0.33, 0.31, 0.31 | 0.001383 → 0.000873 |

## Stage C computed on training views only (not scored on held-out photos: trigger not met)

| scene | train MSE: fp32 / clipped nearest / single / pair | pairs (frac splats paired) | coord updates (each) | codes changed vs nearest: single / pair | rounding time single / pair |
|---|---|---|---|---|---|
| bicycle | 0.006640 / 0.006851 / 0.006022 / 0.006007 | 278,224 (91%) | 117,733,440 | 44.0% / 44.3% | 197 s / 298 s |
| garden | 0.003244 / 0.003395 / 0.002976 / 0.002964 | 266,749 (91%) | 112,027,776 | 43.1% / 43.4% | 170 s / 324 s |
| room | 0.000774 / 0.000873 / 0.000757 / 0.000754 | 73,455 (92%) | 30,592,896 | 39.0% / 39.6% | 123 s / 139 s |

Checks: {'baseline_byte_identical': True, 'baseline_reproduced': True, 'ref6_reproduced': True}; every stream decoded independently with exact K, bit-identical geometry/opacity, equal header and total bytes (asserted).
Stage-C trigger (clipped nearest trails 6-bit by ≥ 0.2 dB mean): gap +0.131 dB → stage C not run.
