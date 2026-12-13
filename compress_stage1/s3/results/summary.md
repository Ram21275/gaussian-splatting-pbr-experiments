# Assignment pilot: summary (development scenes bicycle, garden, room; 10% of original count)

Held-out photos, LLFF hold, PSNR (dB) / LPIPS-VGG. Fixed endpoint R = 100 (amendment A1). GPU shared with other jobs: times are contended.

| arm | bicycle PSNR | bicycle LPIPS | garden PSNR | garden LPIPS | room PSNR | room LPIPS | mean PSNR | mean LPIPS |
|---|---|---|---|---|---|---|---|---|
| official NanoGS (Stage 1 A) | 20.188 | 0.4557 | 21.205 | 0.4030 | 26.222 | 0.3761 | 22.538 | 0.4116 |
| unchanged replay (instrumented tree) | 20.188 | 0.4557 | 21.205 | 0.4030 | 26.222 | 0.3761 | 22.538 | 0.4116 |
| optimized assignments (R = 100) | 20.783 | 0.4712 | 21.821 | 0.4188 | 26.148 | 0.3884 | 22.917 | 0.4261 |
| *context:* predicted opacity only (Stage 2 diagnosis, ΔPSNR vs NanoGS) | +0.475 | n/a | +0.392 | n/a | +0.587 | n/a | +0.485 | n/a |
| *context:* 500-step refinement (Stage 1 B500) | 22.930 | 0.3636 | 25.253 | 0.2606 | 29.467 | 0.3090 | 25.883 | 0.3110 |

## Optimized minus official NanoGS

| scene | ΔPSNR | ΔLPIPS | ≥ +0.5 dB |
|---|---|---|---|
| bicycle | +0.595 | +0.0155 | yes |
| garden | +0.616 | +0.0158 | yes |
| room | -0.074 | +0.0124 | no |
| equal-scene mean | +0.379 | +0.0145 | 2/3 |

## Search and integrity

| scene | K | K after reload | kept splats | changed group | groups touched / eligible | moves tested (distinct) | accepted | zero-accept rounds | train obj start → end | fresh − loop | replay vs loop | group sizes fixed | search time | peak mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bicycle | 613,195 | 613,195 | 3,225,924 | 15.75% | 299,367 / 613,195 | 1,128,777 | 370,688 | 28/100 | 0.13704 → 0.13158 (-3.98%) | 0.0e+00 | 0.0e+00 | True | 1.16 h | 2.64 GB |
| garden | 583,478 | 583,478 | 3,063,711 | 18.64% | 316,617 / 583,478 | 1,140,410 | 428,032 | 30/100 | 0.13433 → 0.12752 (-5.07%) | 0.0e+00 | 0.0e+00 | True | 1.10 h | 2.58 GB |
| room | 159,338 | 159,338 | 846,189 | 8.42% | 55,715 / 159,338 | 508,100 | 40,960 | 85/100 | 0.04944 → 0.04875 (-1.38%) | 0.0e+00 | 0.0e+00 | True | 1.70 h | 3.55 GB |

Replay check (exact K, bitwise PLY, zero pixel difference, ΔPSNR = ΔLPIPS = 0): passed on all scenes.

## Decision

Gate: ≥ +0.5 dB over NanoGS on ≥ 2 of 3 scenes AND lower equal-scene mean LPIPS; inconclusive if replay fails or < 1% of kept splats change group.
Scenes with ≥ +0.5 dB: 2/3. Mean ΔLPIPS: +0.0145. Minimum reassignment: 8.42%.

**CLOSE (gate missed)**
