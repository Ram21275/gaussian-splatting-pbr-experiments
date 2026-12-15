# Camera-pose recovery pilot: protocol (committed before any compressed map is used for pose recovery)

Development scenes bicycle, garden, room only; the ten reserved scenes are not touched; flow training stays paused. Shared lab
GPU 0 (RTX 6000 Ada). Code `s6/`, artefacts `pose/` on hdd3.

## Maps (existing, unchanged)
dense pretrained 3DGS (iteration 30000); 500-step refined 10% map (Stage 1 B500, `runs/<scene>/B_0.1/ckpt_500`);
**primary pair**: fitted-A* 4-bit original (min/max) range `q4/<scene>/streams/minmax_nearest.gsap` and clipped range
`q4/<scene>/streams/clip_nearest.gsap` (identical geometry, opacity, header and byte count; clipped renders better on every scene).
Image quality reported from the existing held-out evaluations at ground-truth poses; bytes = actual file sizes.

## Pose model and solver
Ground-truth poses = the COLMAP poses of the dataset (same as all earlier evaluation). Estimated camera W = M·W_gt, M a
camera-frame rigid perturbation. The official rasterizer gives no camera gradients, so the scene is moved instead: rendering
the scene transformed by G = W_gt⁻¹·M·W_gt with the ground-truth camera equals rendering with camera W (verified numerically
against the official renderer with a camera placed at W, `check_equiv.py`); view-dependent colour uses the estimated camera
centre. Solver: Adam on a camera-frame increment (axis-angle w, translation v in scene-scale units) composed with the starting
pose, loss 0.8·L1 + 0.2·(1 − SSIM) between the render and the real photo at the dataset resolution, learning rates decayed
exponentially to 0.1× over the run, optional box-filter pyramid (factor k for the first half of the iterations).
Errors: rotation = geodesic angle (deg); translation = camera-centre distance / s, where s = scene scale = camera-rig radius
(3DGS nerf_normalization radius = cameras_extent / 1.1). Metric scale is not verified (COLMAP is up to scale), so translation is
always reported relative to s.

## Offsets
Starting pose = offset·W_gt: rotation of θ about a uniformly random axis through the camera centre and a centre displacement of
τ·s in a uniformly random direction, one draw per (scene, view, level) from a fixed seed, **identical for every map**.

## Calibration (dense map, training views only; no compressed map involved)
Calibration views: 6 training cameras per scene, evenly spaced in the training list. Offset ladder (θ°, τ%):
(1,1), (2.5,2.5), (5,5), (10,10), (15,15), (20,20), (30,30). Sanity check: the same solver with the target = the dense render at
the ground-truth pose (no photometric mismatch), levels (2.5,2.5) and (10,10).
Candidate solver settings (300 iterations each): c1 lr_rot 2e-3, lr_trans 2e-3, no pyramid; c2 as c1 with pyramid k = 4;
c3 lr 5e-3 / 5e-3 with pyramid k = 4. Selection rule: the setting with the most calibration trials (all ladder levels) reaching
rotation < 1° and translation < 1% of s (provisional criterion, selection only); ties → the earlier setting.
Success thresholds (frozen from calibration): the smallest τ_r ∈ {0.1, 0.2, 0.5, 1, 2}° and τ_t ∈ {0.1, 0.2, 0.5, 1, 2}% of s such
that ≥ 95% of the selected setting's dense calibration trials at the smallest ladder level satisfy each, separately.
Offset levels (frozen from calibration): the ladder levels up to and including the first at which the dense calibration success
rate (frozen thresholds) falls below 50%, at least 4 levels (if none falls below 50%, all 7).
**The setting, thresholds and levels are frozen by a dated amendment before any compressed map is used for pose recovery.**

## Evaluation
All held-out (test) views of the three scenes, every frozen level, one draw each; all four maps get exactly the same photos and
starting poses. Per scene and pooled: success rate per level; final rotation / translation errors (median and 90th percentile
over all trials, and median over successes); paired comparison clipped vs original-range 4-bit (trials where only one succeeds);
image quality (held-out PSNR / LPIPS at ground-truth poses) and actual bytes; solver time. Descriptive pilot: no pass/fail gate.

Correction noted while writing this pilot: in this official 3DGS version `render` clamps its output to [0, 1]; earlier protocols
in this project described the training objective as using an unclamped render. All arms used the same function, so earlier
comparisons are unaffected.

## Amendments
(none yet)
