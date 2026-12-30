# S12 forward shaded NanoGS image experiment

Status: all CPU and GPU gates, six image evaluations, and per-view/resource aggregations completed. All six exact official reruns match prior Stage 1 PLY SHA-256 values; matched-byte official encodes differ from B's total by at most 112 bytes. See `image_results/cpu_summary.json` and `report.md`. No commit or push has been made.

## Frozen inputs and environment

- Run from the repository root after `source /media/kavinder/hdd3/RAM/compress_stage1/env.sh`.
- `S1` is `/media/kavinder/hdd3/RAM/compress_stage1`; its `env.sh` selects the existing GAINS Conda environment and local Bicycle, Garden, and Room assets. No network downloads or retraining are used.
- Dense 30k PLYs, Stage 1 split JSON, crops JSON, held-out photos, official NanoGS implementation, and official 3DGS renderer are immutable inputs. All S12 artifacts are written under `compress_stage1/s12/`.
- No refinement. NanoGS k=16, merge cap=0.5, opacity threshold=0.1, geometry/SH cost weights=1. At each count K=round(fraction times original N), fractions 0.1 and 0.25.

## Comparison arms

- A: official NanoGS pair choices and official PLY, exact K. `baseline.py ... exact` independently re-encodes to verify its SHA and measure time/RSS.
- B: replay the official pair choices, preserving official geometry, opacity and all SH coefficients, and fit one 3x2 spatial SH-DC gradient to every output. Its PLY SHA must equal A's. The version-1 sidecar carries the gradient and the PLY SHA; PLY plus sidecar are charged as actual bytes.
- C: use the fitted shaded residual to discount the DC colour component in the NanoGS merge criterion, then fit and render the resulting shaded parents. Geometry, opacity and higher-order SH still use official NanoGS merge formulas.
- A_bytes: independently run official NanoGS to the closest achievable PLY byte count to B's total PLY-plus-sidecar bytes; exact byte delta is recorded. This is a byte comparison, not a count comparison.

## Gates before image quality

1. `python compress_stage1/s12/pilot.py smoke` and the 3,000-edge analytic pilots are diagnostic only; their CSVs live in `analytic_results`, separate from image metrics.
2. `python compress_stage1/s12/check_renderer.py` checks the installed official and S12 rasterizers, including a zero-gradient bitwise test.
3. For every scene and target K, B's PLY SHA must match A's official PLY SHA; the exact baseline rerun must also match. The sidecar's version, dtype, shape, finiteness and bound PLY SHA are checked after export/reload. `check_alignment.py` independently replays every stored pair trace and checks the gradient array exactly against the exported raw PLY quaternions.
4. `python compress_stage1/s12/check_real.py SCENE FRACTION` compares zero-gradient S12 and official renders on held-out real views. Any zero-gradient mismatch blocks all image-quality claims.

## Image evaluation

`python compress_stage1/s12/evaluate.py SCENE FRACTION` measures A, A_bytes, B, C on precisely the Stage 1 held-out camera order, image resolution, renderer settings and full-frame (no mask) photos. PSNR, fused SSIM and LPIPS-VGG are per-view and averaged by scene/arm. FPS is a second full-view render pass with CUDA synchronization. Record actual PLY, sidecar and total bytes, exact counts, encode wall time and peak RSS, plus peak GPU allocation during rendering. Full-frame panels use the first and middle held-out views; detail crops use the frozen Stage 1 crop definitions. Never use analytic colour-error reductions as reconstruction metrics.

## Commands

```bash
source /media/kavinder/hdd3/RAM/compress_stage1/env.sh
python compress_stage1/s12/pilot.py smoke
python compress_stage1/s12/check_renderer.py
for scene in bicycle garden room; do
  python compress_stage1/s12/pilot.py "$scene" --edges 3000 --output compress_stage1/s12/analytic_results
  for fraction in 0.1 0.25; do
    python compress_stage1/s12/rollout.py "$scene" B "$fraction"
    python compress_stage1/s12/rollout.py "$scene" C "$fraction"
    python compress_stage1/s12/baseline.py "$scene" "$fraction" exact
    python compress_stage1/s12/baseline.py "$scene" "$fraction" bytes
    python compress_stage1/s12/check_alignment.py "$scene" "$fraction" B
    python compress_stage1/s12/check_alignment.py "$scene" "$fraction" C
    python compress_stage1/s12/check_real.py "$scene" "$fraction"
    python compress_stage1/s12/evaluate.py "$scene" "$fraction"
  done
done
```

The commands are shown in logical order; completed output directories are intentionally not overwritten. A rerun needs a new output location/branch. No result is considered complete until all gates and per-view image metrics pass.
