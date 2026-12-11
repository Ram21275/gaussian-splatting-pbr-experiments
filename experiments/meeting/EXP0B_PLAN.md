> **DEPRECATED (2026-12-10).** Superseded. Experiment 0B was completed (Marigold features); results in `outputs/exp0b/{black,grey}/` stay valid as recorded.
> The active plan is [GAINS_PLAN.md](../../GAINS_PLAN.md). The text below is kept unchanged for the record.

# Experiment 0B: learned shared representation (pre-registered 2026-11-03, before any 0B code ran)

**Question.** Can frozen geometry features G and PBR features M be mapped *independently* into compatible latent coordinates while keeping useful geometry and material information?

Success here would show **learned compatibility**. It would not show that the frozen native spaces were identical. Experiment 0's controls round already found no evidence of that: CKA is explained by common cause and retrieval by the shared SD2 initialisation.

Reused from Experiment 0 v2:
- the same factorial procedural data, with shape-grouped splits (80/16/32 shapes, 3 material draws × 2 regimes per shape, no shape shared across splits);
- frozen Marigold v1-1 normals (G) and IID-appearance (M) features at up2, on the 16×16 patch grid;
- GT camera-normal, depth, albedo, roughness and metallic maps as targets. Extractor predictions are never treated as truth;
- PCA-256 per modality and per-dimension standardisation, both fit on **training objects only**.

## 0. Material-extraction protocol
- **P1-black:** the original protocol (black background). All completed Exp 0 results use it and are preserved.
- **P2-grey:** the same renders composited on a mid-grey sRGB background (0.5) before the frozen extractors. Only normals and IID are re-extracted, and the output is labelled `*_grey`.
- **Validation of P2 (val split, fixed before extraction):**
  - P2 counts as validated if the IID albedo Pearson against GT improves by ≥ 0.1 over P1;
  - and Marigold normal error does not worsen by more than 2°.
- If P2 is validated, it is the **primary** 0B protocol and P1 is reported as a secondary run with the identical design. If not, P1 is primary and P2 is reported as failed.

## 1. Variants (common decoders D_geo, D_mat; every code has total dimension k)
| id | encoders | loss |
|---|---|---|
| **C1 indep** | E_g(G)→z_g and E_m(M)→z_m, each source only | native recon: L_geo(D_geo(z_g)) + L_mat(D_mat(z_m)) + the same anti-collapse terms as C2 (no alignment) |
| **C2 align(λ)** | as C1 | native recon + λ·L_align(z_g, z_m) on paired patches + anti-collapse |
| **C3 joint** | E([G,M])→z (both inputs, the existing reference) | L_geo(D_geo(z)) + L_mat(D_mat(z)) |
| **C4 shared+private align(λ)** | z_c = [s_c (k/2), p_c (k/2)] for c ∈ {g, m} | native recon + λ·L_align on s_g, s_m only + anti-collapse; private halves zeroed with probability 0.5 during training so the decoders also work from the shared half alone |
| **C5 shuffled-align** | as C2 at C2's selected λ | alignment between z_g of a patch and z_m of the **same grid position in a different object** (any-object shuffle); recon on true pairs |
| **C6 all-paths ceiling** | as C1 | all four paths supervised: D_geo and D_mat applied to both z_g and z_m (no alignment). This is the reference for how much each source can transfer at all |

**Definitions**
- **L_align** is the MSE between z_g and z_m, divided by k.
- **Anti-collapse** (VICReg-style, on each code separately, weight 1):
  - variance hinge: mean(relu(1 − std_d));
  - covariance: the sum of squared off-diagonal entries of the code covariance, divided by k.
- **Cross-decoding**, a diagnostic only:
  - D_mat(z_g): material from the geometry code;
  - D_geo(z_m): geometry from the material code.

  These paths are **never trained** in C1–C5. In C4, cross-decoding is reported both from the full code and from the shared half with the private half zeroed.
- **Losses:** cosine for normals and L1 for depth (geometry); L1 for albedo, roughness and metallic (material).

**Matching**
- All variants: the same decoders (MLP, hidden 256), 3,000 AdamW updates, batch 4,096, lr 1e-3 with cosine decay.
- Total trainable parameters within ±2%. C3's single encoder is widened to match the two encoders of C1/C2/C4–C6.
- **Disclosed tuning-budget difference:** λ is tuned only for C2 and C4 (3 values each). C1, C3 and C6 have no tuned hyperparameter.

## 2. Grid, seeds, splits
- k ∈ {8, 16, 32}; λ ∈ {0.1, 1, 10}; seeds {0, 1, 2}.
- λ is selected on **val** at k = 16 by this rule:
  - the largest mean cross-decoding improvement over C1, averaged over normal°, albedo and roughness and taken relative to C1;
  - subject to every native metric of the aligned variant being ≤ +5% worse than C1;
  - ties go to the smallest λ.
- **Test** is evaluated once, with the selected λ and all variants.

## 3. Evaluation (unseen shapes and unseen material draws)
- **Reconstruction from each code:**
  - native: geometry from z_g, material from z_m;
  - cross: geometry from z_m, material from z_g;
  - joint: from z;
  - metrics: normal°, depth, albedo, roughness, with metallic reported separately.
- **Retrieval:** object-level embedding = per-view mean of the foreground-patch code, concatenated over the 3 views. Report z_g→z_m R@1 among all objects and among same-shape draws (chance 1/3).
- **Curves:** reconstruction against λ, and against k.
- **Collapse:** per-dimension standard deviation, the fraction of dimensions with std < 0.05, and effective rank (exp of the singular-value entropy) of z_g and z_m.
- **Cost:** parameters and latency (batch of 4,096 patches, median and p95 over 50 runs after warm-up).
- **Uncertainty:**
  - 3 seeds, with per-seed values shown;
  - paired contrasts (same eval rows) with a shape-grouped bootstrap (2,000 replicates; every material draw and regime of a shape resampled together).

## 4. Decision rule (val selects λ; test confirms)
**Learned compatibility is supported** if C2 at the selected λ and k = 16 meets all four conditions:
1. **Transfer.** Both cross-decoding directions improve over C1 on normal°, albedo and roughness, with paired 95% CIs excluding 0.
2. **No unacceptable reconstruction loss.** Every native metric (normal°, depth, albedo, roughness) is ≤ +5% vs C1, measured by the upper end of the paired CI. The gap to C3 joint is reported.
3. **No collapse.** Effective rank ≥ k/2 for both codes, and no more than 10% of dimensions with std < 0.05.
4. **Correspondence matters.** C5 (shuffled alignment) has significantly worse cross-decoding than C2 (paired CI excludes 0) on at least two of normal°, albedo and roughness.

**Other outcomes**
- **Partial sharing:** C2 fails condition 2 or 3, but C4 meets all four (cross-decoding judged from the shared half).
- **Not supported:** otherwise.
- Higher similarity or retrieval alone never counts as support.

## 5. Outputs
`outputs/exp0b/{protocol}/`:
- configs;
- checkpoints for every variant, k, λ and seed;
- per-object CSV;
- summary JSON and markdown;
- curves, qualitative cross-decoding panels;
- `INTERPRETATION.md`.

Generator training (Experiment A) stays queued until this result selects the representation.

## Revision R1 (2026-11-03, still before any 0B code ran). Supersedes §0, §2 and §4 where they conflict
- **P2 disclosure.** The ≥ 0.1 Pearson criterion was set *after* the 24-object val check (Exp 0, Amendment 2, part 3) showed about +0.29 for a grey background. It is a confirmation of that check on the full val split, not a blind test.
- **Selection and judging**
  - Selection uses **seed-mean point estimates on val**.
  - **All decision conditions are judged on test**, at the selected λ, for every variant, so the aligned variants carry no val-selection bias in the verdict.
  - If no λ meets the +5% native constraint on val, C2 is recorded as failing condition 2, and the verdict moves to C4.
  - **C4 has its own λ selection**, by the same rule, with cross-decoding measured from the shared half (private half zeroed).
- **C4 implementation.** Both halves of z_g come from E_g(G) only, and both halves of z_m from E_m(M) only. There is no concatenated encoder.
- **C5 rows.** C5's alignment rows are patches that are foreground in both paired objects, so its alignment rows differ from C2's. Its reconstruction rows and targets are each source's own object, identical to C2. Disclosed.
- **Revised decision conditions** (replacing §4 items 1 and 3):
  1. **Transfer.**
     - Both cross-decoding directions must beat (a) C1 and (b) the **mean predictor**, with paired 95% CIs excluding 0, on normal°, albedo and roughness.
     - The **fraction of the C6 all-paths ceiling** recovered is reported: (mean predictor − cross) / (mean predictor − C6 path).
     - Beating C1 alone is near-automatic, because C1's cross paths feed decoders codes they never saw, so it is not sufficient on its own.
  3. **Collapse.**
     - Effective rank and low-variance dimensions are a **sanity check only**, since the anti-collapse term enforces them by construction.
     - Actual collapse evidence is native reconstruction loss (condition 2) and loss of **same-shape retrieval**: z_g→z_m same-shape R@1 must stay above chance (1/3), with its CI excluding chance.
  - Condition 4 (C5 shuffled alignment) is unchanged and is the discriminating test.
- **Seeds.** Per-seed paired contrasts are shown next to the seed-mean shape-bootstrap CI.
- **Latency.** Reported separately for the heads only (encoder + decoder on 4,096 patches) and end to end per object (2 frozen Marigold passes on 3 views + PCA + heads).
- **Artifacts.**
  - Per-object CSV.
  - Per-run checkpoints.
  - A loadable **representation bundle** for Experiment A: PCA bases, standardiser statistics, selected encoders and decoders, and config.
  - Checkpoints and bundles stay on hdd2 (`*.pt` is git-ignored); configs, CSVs, JSON and figures are committed.
