# Audit of the external "Research Bottleneck Analysis" against the repository records (2026-12-16)

**What this is.** A claim-by-claim check of an external reviewer's analysis (produced without repository
access, from the Experiment Record PDF) against the committed records in this repository. Nothing was run,
nothing was trained, no file outside this document was modified. Sources checked:

- `report/report.md`, `report/tables.md`, `protocol.md` (Stage 1)
- `protocol_stage2.md`, `s2/README.md`, `s2/dev_results/report_dev.md` (Stage 2)
- `s3/results/summary.md`, `s3/protocol_assign.md` (assignment pilot)
- `s4/results/summary.md`, `s4/protocol_appear.md`, `s4/results/*/fit.json` (appearance pilot)
- `s5/results/summary.md` (4-bit follow-up)
- `s6/protocol_pose.md`, `s6/results/equiv_room.json` (pose pilot)
- branch `gains`: `experiment_results.md` (GAINS phases 1–7, Exp 0, Exp 0B)

**Headline.** Every quantitative claim I could check is correct, including the ones that required
re-ordering the diagnosis table's garden/bicycle/room columns into bicycle/garden/room. I found no
arithmetic error. The problems are all in framing and in what the analysis leaves out: six corrections
and four gaps are listed below.

---

## 1. Verified correct

| # | Claim | Record | Verdict |
|---|---|---|---|
| 1 | 10% equal-scene means: merge 22.538, B500 25.883, B5000 27.183, dense 27.968 | `report/tables.md` averages; `s2/dev_results/report_dev.md` | correct |
| 2 | Available optimization gain 4.644 dB; residual gap to dense 0.79 dB | same | correct |
| 3 | Direct predictor 22.543 / 0.3983 (+0.005 dB); iterative T=2 22.466; flow 2 steps 22.410; flow 4 steps 21.668 (−0.870) | `report_dev.md` development table | correct |
| 4 | Flow gets worse with more steps and does not advance | `report_dev.md` Q1 (NFE 1 −0.19, NFE 2 −0.06, NFE 4 −0.82) | correct |
| 5 | Parameter-intervention table: full prediction ≈0.00; all-except-position +0.327; predicted position only −0.303; target position only +0.563; predicted opacity only +0.487 | `report_dev.md` diagnosis, g/b/r columns | correct, and correctly re-ordered |
| 6 | Position cosine 0.03–0.06; position−optimized difference ≈0.866 dB | diagnosis table; 0.563 − (−0.303) = 0.866 | correct |
| 7 | Removing predicted position improves every scene; opacity prediction improves every scene | −0.39→−0.05, +0.15→+0.42, +0.25→+0.61; +0.39/+0.48/+0.59 | correct |
| 8 | Predictor inputs: 16 dense + 8 merged neighbours, 59-dim target, no cameras | `protocol_stage2.md` | correct |
| 9 | 48 development runs; 3 dev scenes, 2 per fold; 10 reserved scenes, 0 evaluated | `s2/README.md`, `protocol_stage2.md`, `report_dev.md` recommendation | correct |
| 10 | Assignment: 15.75 / 18.64 / 8.42% reassigned; +0.595 / +0.616 / −0.074 dB; mean +0.379; LPIPS worse on all three (+0.0155 / +0.0158 / +0.0124) | `s3/results/summary.md` | correct |
| 11 | Assignment preserved merge-tree shapes and group sizes; replay exact | `s3` summary ("group sizes fixed: True", zero pixel difference) | correct |
| 12 | Appearance/quantization ladder 23.452 / 24.292 / 24.423 / 24.483 | `s4`, `s5` summaries | correct |
| 13 | Clipping: +0.840 dB and −0.0414 LPIPS at identical file size; 87% of the 4→6-bit gap; geometry and opacity untouched | `s5` summary (byte counts identical, 41,697,738 B etc.) | correct |
| 14 | Remaining gaps 0.131 / 0.191 / 2.700 / 0.790 dB | arithmetic on the above | correct |
| 15 | Recovery shares 0.1 / 8.2 / 37.8 / 41.9 / 72.0 / 100% of 4.644 dB | arithmetic | correct |
| 16 | Constant (DC) SH term more quantization-sensitive than directional terms | `s5` attribution: −0.847 vs −0.256 (min/max), −0.160 vs −0.035 (clipped) | correct |
| 17 | Encoding 68–115 s per scene; CPU merge 32–143 s | `s5` (67.7–115.0 s); `report/tables.md` (30.9–143.1 s) | correct |
| 18 | Rounding stage not triggered | `s5` (gap +0.131 dB < 0.2 dB trigger) | correct |
| 19 | GAINS third-light gain 1.53% against a 5% line | `gains:experiment_results.md` Phase 7 | correct |
| 20 | Shared geometry/material representation: roughness transferred poorly | Exp 0B: roughness transfer worse than the mean predictor (+8.6%), fails the +5% limit | correct |
| 21 | No measured pose-recovery results yet | `s6/results/` holds only `equiv_room.json` (renderer equivalence, max diff 1.8e-7) | correct |

---

## 2. Corrections and mis-framings

**C1 — The dense reference is measured, not inferred.** The analysis says 27.973 dB was "inferred from
the reported 0.79 dB gap". `report/tables.md` reports it directly as 27.9679. Immaterial, but it means
the gap is not an inference chain.

**C2 — "No camera information" is the protocol, not an oversight.** `protocol_stage2.md` states the
predictor "sees no cameras and no photos", and Stage 1's report names that as the whole practical point:
"Refinement here needs the training camera poses and dense renders... A predictor that needs neither would
remove that requirement; that is the practical case for Stage 2." The proposed Components A and B
(image-space interaction graph, rendering-Jacobian loss) both reintroduce camera access at inference or at
training time. That may well be the right move, but it is a change of question, not a fix to the old one,
and it needs a restated baseline: once cameras are available, 500-step refinement at 19.4 s is already
competitive and the predictor must beat it end to end, not beat merge-only.

**C3 — The PSNR-only reading of the predictor understates it.** "Recovers only 0.005 dB" is true for
PSNR, but the same model improved LPIPS by 0.0133, which `report_dev.md` records as 13% of the 500-step
LPIPS gain, at 7.6 s. The predictor is not at zero on every axis; it is at zero on the axis the selection
rule used. Worth stating, because it also means PSNR-led selection may have picked the wrong configuration.

**C4 — The 2.700 dB comparison is cleaner than the analysis allows.** The caveat offered is that "the
fitting objectives and optimization procedures also differ". They do (MSE + ridge vs 0.8·L1 + 0.2·(1−SSIM)),
but the update budget does not: `s4/results/*/fit.json` gives 5,070 / 4,830 / 8,160 optimizer steps for
bicycle / garden / room, i.e. at or above refinement's 5,000, against the same dense training-view targets.
The appearance fit was not update-starved and was flagged "still improving: no" on all three scenes. So the
2.700 dB really is attributable to the frozen parameters rather than to a smaller budget. This strengthens
the recommendation.

**C5 — The storage caveat points the other way.** The analysis notes the arms "do not all share an
identical storage budget" without saying in whose favour. A* 4-bit clipped totals 41.70 / 39.68 / 10.84 MB
(`s4` byte table); the refined B models are plain fp32 PLYs at 152 / 145 / 40 MB (`report/tables.md`).
Refinement is being credited at roughly 3.5× the bytes of the arm it is beating. At matched bytes the
2.700 dB gap would shrink by an unknown amount — see G1.

**C6 — The proposed E-grid double-counts work already done, and the roadmap target is budget-free.**
E2 (appearance only) is the appearance pilot: already run, +1.945 dB at fp32. Eight cells are new, not
nine. Separately, the target "dense-reference gap 0.79 → ≤0.5 dB" is already met at the 25% budget
(`report/tables.md`: gap 0.28 dB), so it only means something stated at a fixed budget or byte count.
Also not mentioned anywhere in the analysis: the appearance pilot's pre-registered screen is a **FAIL**
(`s4`, A* fp32 − A* 6-bit, 0/3 scenes at ≥0.3 dB). The failure is on the quantization control, not on the
fitting control (A* fp32 − A0 6-bit passes 3/3), so +1.945 dB stands — but any write-up quoting it should
carry the registered outcome.

---

## 3. Gaps the analysis missed

**G1 — The codec has never been applied to refined geometry.** `s4` freezes merge-only geometry by
construction; `s5` operates on fitted A* only; `s6` lists B500 as a context map. There is no arm anywhere
in the record that compresses B500 or B5000. Consequently every byte count in the project comes from
merge-only geometry, and the project has no measured quality-versus-bytes frontier at all. Refining then
applying the existing clipped 4-bit appearance codec to B500 is a cheap experiment with no new method in
it, and it is the one that would tell you whether the 2.700 dB gap survives at matched bytes. I would run
it before the eight-cell grid.

**G2 — A sharper version of the main finding is available from the existing numbers.** Appearance-only
fitting with a full optimization budget (≈5,000 updates, same targets) reaches 24.483, while 500
all-parameter updates reach 25.883. Spending 10× the optimization on appearance alone still loses 1.4 dB
to a short run that is allowed to touch geometry and opacity. That is a stronger and more defensible way
to state the priority than the 2.700 dB figure, because the budgets are lopsided in the losing arm's favour.

**G3 — Opacity is the whole of the learned signal, and it is also the cheapest field to store.**
Opacity is the only group with a useful cosine (0.52–0.62), the only one with clearly positive R²
(+0.27–0.39), and alone it yields +0.487 dB — roughly 100× the full prediction's +0.005 and about 10% of
the available gain, with no cameras. It is also one scalar per splat. A predictor restricted to opacity
(or opacity plus scale, dropping position entirely) is a near-free reframing of Stage 2 that was never
scored on the reserved scenes. It would still lose to 500-step refinement by about 7×, so it does not
rescue the direction — but it is the honest floor, and it belongs in the record before Stage 2 is written
off.

**G4 — Room dissents in four independent pilots, and the analysis treats scene variance as generic.**
Room is the only indoor scene, the only one at images_2, the only one that scored above its published
PSNR (triggering Stage 1 Amendment 1), and it is the outlier in: the assignment pilot (−0.074 dB, the only
negative, and only 8.42% reassignment against 15.75–18.64%); flow vs direct at NFE 1 (−1.23 against
+0.49 / +0.18); 4-bit quantization loss (−1.552 against −0.701 / −0.843); and it has the largest
predicted-position damage (−0.34). The analysis's "large differences between scenes → develop
scene-adaptive strategies" row is too weak a reading: with three development scenes, one of which is
systematically different in capture type, resolution and content, any method selected on the mean is
selected on two outdoor scenes. This is a direct threat to the leave-one-scene-out selection and is a
better argument for the ten reserved scenes than the analysis's "limited diversity" section makes.

---

## 4. Not checkable from this repository

- Page references to the Experiment Record ("pages 5–12", "page 8") — the PDF is not in the repository.
- `Gaussian_Splatting_Atlas_2025_2026.html` — not present on this machine.
- The related-work names cited for the novelty caveat (PUP 3D-GS, OccluGaussian, CoverPruneGS) — not
  present in any record here; unverified.
- "Thin geometry: false connection disappeared at finer extraction" — not found in `main` or `gains`
  records; unverified.

## 5. Where I agree with the analysis

The direction is right and the evidence for it is in the record. Position prediction is measurably harmful
and near-orthogonal to the useful direction; opacity is learnable; the remaining appearance-quantization
headroom is 0.131–0.191 dB and not worth the next block of effort; the largest identified unresolved gap
is between appearance-only fitting and full refinement. Subject to C2 (the restated baseline) and G1 (the
matched-bytes measurement first), the parameter-group investigation is a reasonable next step.
