# Many-to-one fusion with stored leaf moments: STOP

Protocol `../protocol.md` (frozen before any arm was scored). Scenes bicycle, garden, room, 10% of N, exact K. Arms:
A = official NanoGS (byte-identical to Stage 1), B = pairs with stored leaf moments and E, C = B plus size-3/4 proposals,
D = B with k = 22 (candidate work matched to C on bicycle). Reserved scenes untouched.

## Decision: STOP
| condition | required | result |
|---|---|---|
| C vs official, PSNR | >= +0.25 dB on 2 of 3 | -0.95 / -0.19 / -0.36 (fails) |
| C vs B, PSNR | >= +0.25 dB on 2 of 3 | -0.03 / -0.00 / -0.00 (fails) |
| mean LPIPS | not worse than B and official | worse than official; equal to B within 0.001 |
| removals from size-3/4 groups | >= 10% | 0.26% / 0.25% / 0.24% (fails) |
| C time | <= 1.5 x official | 0.45-0.50 x (GPU scoring vs CPU official) |

(bicycle / garden / room). B does not beat official either, so there is no separate leaf-statistics result. D is worse than
B, so candidate coverage does not explain the result. 25% was not run (C is below official minus 0.1 dB on all three).

## Held-out views, difference from official
PSNR dB against photos / LPIPS-VGG (positive = worse) / PSNR dB against the dense render.
| arm | bicycle | garden | room |
|---|---|---|---|
| A official (absolute) | 20.19 / .4557 / 21.39 | 21.20 / .4030 / 22.02 | 26.22 / .3761 / 27.87 |
| B binary | -0.92 / +.0420 / -1.16 | -0.18 / +.0209 / -0.24 | -0.35 / +.0055 / -0.45 |
| C multiway | -0.95 / +.0426 / -1.20 | -0.19 / +.0208 / -0.24 | -0.36 / +.0055 / -0.45 |
| D more KNN | -1.13 / +.0520 / -1.44 | -0.43 / +.0319 / -0.54 | -0.47 / +.0089 / -0.67 |

## Image comparisons
Full view = the median C-minus-B test view. Crops: highest photo edge density in that view, then where C is most better and
most worse than B. B, C and D blur spokes, grass and the metal grille more than official; B and C are nearly the same.

### bicycle
![full](full_bicycle.png)
![crops](crops_bicycle.png)

### garden
![full](full_garden.png)
![crops](crops_garden.png)

### room
![full](full_room.png)
![crops](crops_room.png)

## Why the groups had no effect
- Extra proposals were not all rejected, and some rank near the top of the score order (best rejected rank 2-72), but only
  1,700-6,800 removals per scene came from them, against 0.7-2.6 million from pairs.
- About 2.9 million size-3 and size-4 proposals each were offered in bicycle's first round; 2,269 and 56 were accepted.
- Of the accepted size-3/4 groups, about 10% end as their own output primitive; the rest are absorbed by later merges.
- First divergence from B: C takes a triple where B takes one of its pairs and matches the third item elsewhere.

## Group-score check (first round, 64 proposals per size)
| Spearman of E score with | bicycle | garden | room |
|---|---|---|---|
| leaf-mixture KL per removal | 0.94 | 0.92 | 0.87 |
| single-edit render error per removal | 0.29 | 0.21 | 0.12 |

The surrogate tracks the mixture KL closely and render damage poorly.

## Drift and overlap (final models)
| | bicycle A / B / C / D | garden | room |
|---|---|---|---|
| overlap (neighbours within Mahalanobis 1) | .60 / 1.04 / 1.05 / 1.19 | .62 / 1.03 / 1.03 / 1.16 | 1.11 / 1.57 / 1.56 / 1.69 |
| share alpha > 0.99 | .74 / .82 / .82 / .82 | .74 / .80 / .80 / .81 | .79 / .83 / .83 / .83 |
| implied mass relative to A | 1 / 1.24 / 1.25 / 1.33 | 1 / 1.15 / 1.15 / 1.23 | 1 / 1.17 / 1.16 / 1.24 |

B/C/D exports have 1.8-2.3 x the implied rendered mass of the stored leaf mass W. Their splats are larger (median log scale
higher by 0.24-0.35), overlap more and saturate more than official's. Which part of B (the E score or the stored moments)
causes the loss against official was not separated.

## Checks
- 2,000 output groups per B/C/D model recomputed from their leaves and in permuted order: relative error <= 8e-13.
- Exact K in all files, no fallback, no padding or pruning beyond the opacity filter.
- Room's official run shared the machine with load about 28, so its time ratios are less reliable.

## Related work
GHAP (arXiv:2506.09534) reduces groups of Gaussians by optimal transport over KD-tree blocks of centres, then fine-tunes
opacity and colour against images. It differs in partitioning, objective and appearance handling. Group aggregation itself is
not a new idea here.
