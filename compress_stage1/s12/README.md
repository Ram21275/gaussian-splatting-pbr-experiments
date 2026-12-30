# S12: forward shaded NanoGS merges

The full experiment now compares official NanoGS (A), exact official pair replay with shaded parents (B), shaded-residual pair choices (C), and an official matched-byte baseline. The isolated rasterizer fork, versioned sidecar, CPU alignment checks and held-out evaluator are implemented. See [protocol.md](protocol.md) for the current settings and commands. Analytic CSVs are diagnostics, not reconstruction gains.

The original pilot notes below are retained as historical context:

This directory contains a working analytic candidate scorer and a smoke check.
It reads the pinned NanoGS inputs and uses its candidate graph and edge cost.
The selected parent can carry a spatial RGB gradient over its tangent plane.

## Run on the lab system

From the existing repository checkout, put `s12/` under `compress_stage1/`.
The paths in `env.sh` name the existing GAINS Conda environment and the large
scene files on the lab disk. Check and adjust these paths if this checkout uses
another mount point. No pip installation is implied.

```bash
cd /media/kavinder/hdd3/RAM/compress_stage1
sed -n '1,25p' env.sh
ls -ld /media/kavinder/hdd3/RAM/gaussian-splatting/envs/gains
find /media/kavinder/hdd3/RAM/gaussian-splatting/envs -maxdepth 2 -type f -name python
source env.sh
which python
python -c 'import nanogs, numpy, scipy; print(nanogs.__file__)'
python s12/pilot.py smoke
python s12/pilot.py bicycle --edges 3000 --output s12/results
python s12/pilot.py garden --edges 3000 --output s12/results
python s12/pilot.py room --edges 3000 --output s12/results
```

The CSV records NanoGS cost, corrected cost, and analytically estimated colour
loss for seeded candidates. `--byte-penalty` adds a per gradient coefficient
cost in the original score units. Zero is appropriate for inspecting upper
bounds, while a byte matched decision requires a calibrated penalty and an
actual codec. Preserve every scene result and the `env.sh` content used.

## Next implementation required for image comparisons

The official 3DGS rasterizer evaluates one SH colour per primitive. It cannot
display the gradient in this pilot's `shaded.py`. Implement a per-pixel tangent
coordinate in that rasterizer, propagate `gradient` with every chosen merge,
and save it in an explicitly versioned sidecar or extended file. Render the
official merge trace with gradients zero and verify exact image agreement.
Then compare the official trace with the same trace and shaded output, followed
by the shaded score choosing pairs, all at identical K. Report actual bytes,
held-out PSNR, SSIM, LPIPS, rendering speed, and scenes. A scalar cost
improvement in this script does not establish image quality or compression.

The analytic colour fit is in raw SH DC units. For rendered linear RGB, the
SH constant multiplier applies to the gradient and standard renderer clamping
applies afterward. SH view-dependent terms remain unchanged in this pilot.
