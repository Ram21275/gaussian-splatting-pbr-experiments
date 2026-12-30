# S12 forward shaded NanoGS: held-out results

Status: completed image experiment on the existing GAINS environment. No prior Stage 1/S7/S9 checkpoint or result was changed. Exact commands and frozen settings are in [protocol.md](protocol.md). The full per-scene/arm resource and quality table is [quality_summary.csv](image_results/quality_summary.csv); all 704 per-view/arm rows are [per_view.csv](image_results/per_view.csv), with [quality_deltas.csv](image_results/quality_deltas.csv) for comparison arithmetic. Each scene/count directory also contains its full `quality.json`, two full-frame comparison panels, and four fixed Stage 1 crop panels.

## Gates and implementation notes

- Analytic smoke passed; 3,000-edge CSVs for Bicycle, Garden and Room remain separate in `analytic_results/`. Their colour-error reductions are not reconstruction gains.
- The S12 CUDA rasterizer matched the installed official rasterizer bit-for-bit for zero gradients in the synthetic test. All held-out real views also matched bit-for-bit at both counts: Bicycle 25 views, Garden 24, Room 39 per setting.
- B's PLY SHA exactly equals existing official A for all six scene/count settings, and all six isolated official re-encodes reproduced the saved Stage 1 PLY SHA. Independent replay of every saved pair trace regenerated each B/C gradient sidecar row exactly from the exported PLY quaternion bytes, including after reload.
- During the first Room 25% all-view gate, the screen-gradient projector attempted a singular float32 solve for a zero-gradient splat. No quality result was accepted then. The projector now bypasses zero gradients and regularizes a float64 solve for nonzero gradients; all six all-view gates subsequently passed. The official CUDA compositing path itself was unchanged by this fix.
- File bytes below include the complete version-1 compressed gradient sidecar for B/C. A_bytes is the closest attainable official NanoGS PLY size to B, within 112 bytes in all six cases. No refinement, learned colour optimization, mask, or resolution change was used.

## Primary comparisons

Positive PSNR/SSIM and negative LPIPS mean improvement. Values are held-out means; the per-view values and absolute metrics for A, A_bytes, B, C are in the linked CSVs.

| Scene | Count | B−A PSNR dB | B−A SSIM | B−A LPIPS | B−A_bytes PSNR dB | C−B PSNR dB |
|---|---:|---:|---:|---:|---:|---:|
| Bicycle | 10% | −0.004 | +0.0018 | −0.0021 | −0.131 | +0.135 |
| Bicycle | 25% | −0.010 | +0.0003 | −0.0012 | −0.114 | −0.002 |
| Garden | 10% | +0.007 | +0.0029 | −0.0030 | −0.142 | −0.023 |
| Garden | 25% | −0.012 | +0.0006 | −0.0011 | −0.262 | −0.067 |
| Room | 10% | +0.034 | +0.0028 | −0.0015 | −0.104 | −0.171 |
| Room | 25% | +0.011 | +0.0010 | −0.0008 | −0.116 | −0.056 |

At equal count, B improves SSIM and LPIPS in all six settings, but PSNR in only three, and the changes are small. At matched bytes, official NanoGS beats B on PSNR, SSIM, and LPIPS in all six settings. C improves PSNR over B only on Bicycle 10%; its changed pair choices do not help consistently. B/C rendering is much slower than official A because screen-gradient projection currently runs for every splat and camera; measured FPS and peak GPU/CPU memory are in `quality_summary.csv`.

Decision: shaded parents show a small representation benefit at equal splat count, but **do not improve rate–distortion at equal file bytes** with this six-float sidecar and forward analytic fit. The shaded merge criterion is not supported as a general improvement. Do not present the analytic pilot reductions as image-quality gains.
