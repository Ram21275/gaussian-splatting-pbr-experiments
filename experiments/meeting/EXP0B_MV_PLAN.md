> **DEPRECATED (2026-12-10).** Superseded before it was run. The ImageDream + IDArb experiment has code and a pre-registration but NO results.
> The active plan is [GAINS_PLAN.md](../../GAINS_PLAN.md). The text below is kept unchanged for the record.

# Experiment 0B-MV: learned compatibility on DreamLifting's actual multi-view priors

Pre-registered 2026-11-04, before any 0B-MV feature was extracted. Design and decision rule are inherited from `EXP0B_PLAN.md` (including R1) unless stated here. The verdict on Marigold (P1-black, P2-grey) is preserved and not altered by this run.

**Why.** Experiment 0B used single-view Marigold models. DreamLifting's LGAA wraps an RGB multi-view prior (MVDream or ImageDream) as its geometry branch and IDArb as its appearance branch. This run asks the 0B question on those models.

## Models
| role | model | notes |
|---|---|---|
| G, primary pair | `ashawkey/imagedream-ipmv-diffusers` | image-conditioned RGB prior, the model behind the paper's paired-metric table |
| M | `lizb6626/IDArb` | albedo and metallic-roughness domain streams, concatenated |
| G, secondary pair | `lizb6626/IDArb` | its own normal-domain stream: a within-model reference, not LGAA's configuration |

Upstream source is unmodified. Python 3.13 cannot import `kiui`, and `xformers` is not installed, so `gsm/mv_models.py` supplies `orbit_camera` and `memory_efficient_attention` through a documented shim (the same formulas as upstream).

## Inputs
- **Objects:** the identical shape and material lists and shape-grouped splits as Experiment 0 v2 (80/16/32 shapes × 3 draws × 2 regimes).
- **Views:** 4 views at 90° spacing, elevation 5°, 256 px (LGAA's training resolution and ImageDream's elevation). Light L0_train, **white background** (the convention of both upstream inference paths). This is a new protocol, labelled **P3-white-mv**.
- **ImageDream:** the 4 real views are VAE-encoded (posterior mean), noised to **t = 150** (the paper's stated feature timestep) with fixed noise; the view at azimuth 0 is the reference frame; empty prompt; single conditional pass. The reference frame's features are discarded.
- **IDArb:** 4-view multi-domain sampling with the upstream camera pose. The radius is clipped to its allowed range by upstream's own rule. 20 DDIM steps (upstream default 50, reduced for cost), eta 0, fixed noise. Features are taken at the **step whose timestep is nearest 150**.
- **Features:** `up1`, `up2` block outputs of both UNets (LDM `output_blocks[5]`, `[8]`), pooled to the 16×16 grid. Bottlenecks use `up2`, PCA-256, standardised on train only.

**Disclosed gaps.** The paper does not specify how IDArb receives inputs inside LGAA, so the path above is my choice. ImageDream sees noised real views, not its own samples. Procedural objects, not Objaverse. Local shading only.

## Sanity checks (reported, do not change the design)
IDArb's decoded albedo, normal, roughness and metallic vs GT on val (Pearson and MAE, with colour-space and axis conventions measured), plus a 512 px comparison on 24 val objects.

## Analysis
Variants C1–C6, k ∈ {8, 16, 32}, λ ∈ {0.1, 1, 10}, 3 seeds, 3,000 updates, shape-grouped paired bootstrap: all as `EXP0B_PLAN.md` R1. λ selected on val, conditions judged on test. Also the material-driven variance fraction of each feature stream.

## Outcomes
1. **Inherited 0B verdict** (compatibility supported / partial sharing / not supported), reported unchanged.
2. **Go/no-go for the adapter direction**, decided from the primary pair on test, at k = 16. **GO** if C2 or C4 at its selected λ meets all of:
   - cross-decoding beats the mean predictor (paired 95% CI excludes 0) on both normal° and albedo;
   - cross-decoding recovers ≥ 50% of the C6 ceiling on both;
   - shuffled alignment (C5) is significantly worse on both;
   - native normal°, depth and albedo stay within +5% of C1 (upper CI).

   Otherwise **NO-GO**. Roughness and metallic are reported separately. If roughness does not transfer, a GO still requires any adapter to have a private path for it.

Neither outcome is evidence that the native feature spaces are identical.
