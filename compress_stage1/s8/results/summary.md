# Learned merge ranking from render-edit labels: STOP

Protocol `../protocol.md` (frozen before labels; amendment A1 before full labels). Scenes bicycle, garden, room, leave one
scene out, 192 labelled edges per scene. Reserved scenes untouched.

## Decision: STOP
- Ranking criterion (MLP beats best control by median Spearman >= 0.10): **failed**, median -0.30.
- Ridge rollout test (+0.25 dB over best model-only comparator on 2 of 3 scenes, LPIPS not worse): **failed**, 0 of 3.
- HOLD diagnostic not triggered (it needs the ranking criterion). No arm survived, so no 25% rollout.

## Edge ranking on the held-out scene (Spearman, mean of 3 snapshots; all edges / frontier)
| scorer | bicycle | garden | room |
|---|---|---|---|
| official (1-sample KL + SH) | 0.16 / -0.01 | 0.24 / 0.11 | 0.26 / 0.12 |
| analytic Runnalls + SH | 0.19 / 0.03 | 0.25 / 0.16 | 0.28 / 0.16 |
| official, 256-sample KL | 0.15 / -0.04 | 0.26 / 0.17 | 0.26 / 0.15 |
| ridge | 0.35 / 0.32 | 0.32 / 0.28 | 0.32 / 0.21 |
| MLP | 0.05 / -0.04 | 0.02 / 0.05 | 0.26 / 0.17 |
| ridge, small offset (secondary) | 0.37 / 0.32 | 0.33 / 0.26 | 0.28 / 0.22 |
| MLP, small offset (secondary) | 0.20 / 0.06 | 0.18 / 0.12 | 0.12 / 0.04 |

## 10% rollout, difference from official on held-out views
PSNR dB against photos / LPIPS-VGG (positive = worse) / PSNR dB against the dense render.
| arm | bicycle | garden | room |
|---|---|---|---|
| official (absolute) | 20.19 / .4557 / 21.39 | 21.20 / .4030 / 22.02 | 26.22 / .3761 / 27.87 |
| analytic | -0.11 / +.0047 / -0.14 | -0.16 / +.0064 / -0.21 | -0.11 / +.0065 / -0.15 |
| ridge | +0.04 / -.0038 / +0.07 | -0.04 / +.0102 / -0.09 | -0.19 / +.0198 / -0.32 |
| MLP | -1.02 / +.0653 / -1.34 | -0.56 / +.0651 / -0.80 | -0.52 / +.0269 / -0.75 |
| ridge, small offset | -0.31 / +.0136 / -0.41 | -0.39 / +.0277 / -0.53 | -0.68 / +.0333 / -0.97 |
| MLP, small offset | -0.86 / +.0485 / -1.12 | -0.43 / +.0400 / -0.61 | -0.93 / +.0293 / -1.26 |

Encode time was 0.99-1.15 x official (within 1.5 x), on a shared machine with load 4-16.

## What this shows
- **Ridge ranks sampled edges better than the official cost, but that does not carry to rollout.** Ranking on 192 edges per
  scene is a weak proxy for a greedy that picks from millions. Why it does not carry over was not tested.
- **The MLP overfits.** Spearman 0.35-0.99 on its source scenes, 0.02-0.26 on the held-out one.
- **Not estimator noise.** 256-sample KL ranks no better than 1-sample.
- **Labels are stable** (4 vs 8 views: Spearman 0.90-0.97; 4 vs a different 4: 0.73-0.91).
- **Labels are a partial target.** Spearman with the edit's photo-error change is 0.39-0.51, and 20-30% of edits lower the
  error against the dense render, which the label cannot express.

## Post-hoc, outside the decision: the features lack size (`explore_size.py`, ranking only)
Adding log merged size, relative to the snapshot median, raises MLP to 0.42 / 0.35 / 0.39 and ridge to 0.43 / 0.37 / 0.41
(bicycle / garden / room). Size alone gives 0.28 / 0.18 / 0.19. The MLP still does not beat ridge. No rollout was run with it,
and these scenes have now been seen, so it is a hypothesis for a new test, not a result.

## Notes and deviations
- The plan's offset in log(t + 1e-8) is above most labels (median about 5e-10 to 5e-9); see amendment A1.
- "Linear RGB" was taken to mean the render after the inverse sRGB curve. Full frames only, no ROI shortcut. All edges, not a
  subset, got 8 views.
- A loader bug made the first ridge_eps encodes fail before writing anything; fixed and rerun. No other arm was affected.
- Checks: buffer edit = explicit official merge (max pixel difference 0); S25 snapshot and official 10% PLY byte-identical to
  Stage 1.

## Image comparisons (added after the results; no score changed)
Full view = the median ridge-versus-official test view. Crops: thin structure, then where ridge is most better and most worse
than official.

### bicycle
![full](full_bicycle.png)
![crops](crops_bicycle.png)

### garden
![full](full_garden.png)
![crops](crops_garden.png)

### room
![full](full_room.png)
![crops](crops_room.png)
