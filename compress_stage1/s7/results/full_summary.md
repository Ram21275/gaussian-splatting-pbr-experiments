# Prompt 3 full-scene result: FAIL

Frozen rule (protocol section 9, commit 92e3042, committed before any full-scene score was viewed).
Arms: A = official NanoGS (unmodified; byte-identical to Stage 1 in all three scenes), B = sharpness-only,
C = frozen merge-damage score, Calpha = opacity-change-only (secondary ablation). 10% retained splats, exact K, float32,
no refit, no quantization change, no post-merge optimization. Reserved scenes untouched.

## Decision: FAIL
Both FAIL clauses hold:
- mean ΔLPIPS(C − A) = +0.00009 ≥ 0
- ΔLPIPS ≥ 0 on garden (+0.00016) and on room (+0.00039)

Per-view sign test (garden + room, 63 views): C better on 23, worse on 40, p = 0.043. The difference is significant, but it favours the official arm.

## Garden and room (new scenes; bicycle supplied the diagnostic)
LPIPS: lower is better. PSNR: higher is better.

| scene | ΔLPIPS C−A | ΔLPIPS C−B | ΔPSNR C−A (dB, + favours C) | ΔMAE edge C−A | ΔMAE off-edge C−A |
|---|---|---|---|---|---|
| garden | +0.00016 | +0.00004 | −0.0023 | +0.00015 | −0.00008 |
| room | +0.00039 | +0.00005 | −0.0219 | +0.00008 | +0.00002 |
| bicycle (diagnostic scene) | −0.00028 | +0.00004 | +0.0099 | −0.00016 | −0.00003 |

C is never better than the sharpness control B on LPIPS, in any scene. Calpha − A averages +0.00017 LPIPS.

## Why the effect is small
Only about 2.7–3.4% of accepted merges change per round, measured by rescoring the same snapshot. The score only reorders
edges inside 1e-3 near-tie cost bins, so the official cost decides almost every merge. The retention maps show
the changes as fine salt-and-pepper noise, with no spatial concentration.

## Encoder
Measured on an RTX 6000 Ada (shared, load ≈ 10 on 24 CPUs). Official NanoGS takes 155 s (bicycle/garden) and 41 s (room).
B, C and Calpha take 413–454 s and 106 s, about 2.6–2.8× slower. Peak RSS 8.0 GB vs 5.7 GB; peak GPU 1.9 GB.

## Checks
- All 12 files have count = K, layout identical to official, all float32, bytes equal to official, and all values finite.
- Deviation D-full-1: a dtype-string bug in the checker was corrected; no scores were affected.
- The optimized selection equals the reference implementation on the 20k crop for all arms (equiv.json).

Full tables: full_report.md. Figures: fig_{bicycle,garden,room}.png.
